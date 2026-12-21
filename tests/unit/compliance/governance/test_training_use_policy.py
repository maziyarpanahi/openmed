"""Tests for compiled private-training data-use policies."""

from __future__ import annotations

import copy
import hashlib
import json
import socket
from dataclasses import dataclass, replace
from typing import Any

import pytest

from openmed.compliance.data_use import DataUseAction, DataUsePolicy, DataUseTag
from openmed.compliance.governance import training_use_policy
from openmed.compliance.governance.training_use_policy import (
    COMPILED_TRAINING_USE_POLICY_SCHEMA_VERSION,
    DEFAULT_STAGE_ACTIONS,
    TRAINING_USE_TERMS_SCHEMA_VERSION,
    CharterDigest,
    CompiledTrainingUsePolicy,
    DerivativeArtifact,
    TrainingCharter,
    TrainingStage,
    TrainingUseCheck,
    TrainingUseOutcome,
    TrainingUsePolicyError,
    TrainingUsePolicyViolation,
    TrainingUseReason,
    TrainingUseRequest,
    TrainingUseTerms,
    compile_training_use_policy,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

_MARKERS = tuple(case.marker for case in FORBIDDEN_FIELD_CASES if case.marker)
_CHARTER_DIGEST = "sha256:" + hashlib.sha256(b"synthetic-charter").hexdigest()
_OTHER_DIGEST = "sha256:" + hashlib.sha256(b"other-charter").hexdigest()
_TERMS_TEXT_DIGEST = "sha256:" + hashlib.sha256(b"synthetic-terms").hexdigest()


@dataclass(frozen=True)
class _SyntheticCharter:
    """Charter double exposing the protocol surface the policy reads."""

    permitted_tasks: tuple[str, ...]
    charter_digest: str = _CHARTER_DIGEST

    @property
    def digest(self) -> str:
        return self.charter_digest


class _BrokenCharter:
    @property
    def digest(self) -> str:
        raise RuntimeError("placeholder free-form message")

    permitted_tasks = ("deid",)


def _terms(**overrides: Any) -> TrainingUseTerms:
    values: dict[str, Any] = {
        "policy_id": "site-terms.v1",
        "version": 1,
        "data_use_tags": (),
        "permitted_stages": tuple(TrainingStage),
        "permitted_tasks": ("deid", "ner"),
        "permitted_model_families": ("clinical-encoder",),
        "permitted_artifacts": (
            DerivativeArtifact.ADAPTER,
            DerivativeArtifact.EVALUATION_METRICS,
        ),
        "max_retention_days": 30,
        "effective_round": 2,
        "expires_round": 20,
        "source_terms_digest": _TERMS_TEXT_DIGEST,
    }
    values.update(overrides)
    return TrainingUseTerms(**values)


def _request(**overrides: Any) -> TrainingUseRequest:
    values: dict[str, Any] = {
        "stage": TrainingStage.TRAINING,
        "task": "deid",
        "model_family": "clinical-encoder",
        "round_index": 5,
    }
    values.update(overrides)
    return TrainingUseRequest(**values)


def _denials(policy: CompiledTrainingUsePolicy, request: TrainingUseRequest) -> set:
    return set(policy.preflight(request).reason_codes)


def test_compilation_is_deterministic_and_order_independent() -> None:
    first = compile_training_use_policy(_terms())
    shuffled = _terms(
        permitted_stages=tuple(reversed(tuple(TrainingStage))),
        permitted_tasks=("ner", "deid"),
        permitted_artifacts=(
            DerivativeArtifact.EVALUATION_METRICS,
            DerivativeArtifact.ADAPTER,
        ),
    )
    second = compile_training_use_policy(shuffled)

    assert first == second
    assert first.digest == second.digest
    assert first.to_json() == second.to_json()
    assert first.digest.startswith("sha256:")
    assert first.to_dict()["schema_version"] == (
        COMPILED_TRAINING_USE_POLICY_SCHEMA_VERSION
    )


def test_terms_round_trip_through_a_closed_mapping() -> None:
    terms = _terms(data_use_tags=(DataUseTag.NO_RETENTION,))
    payload = json.loads(json.dumps(terms.to_dict()))

    restored = TrainingUseTerms.from_mapping(payload)

    assert restored == terms
    assert restored.digest == terms.digest
    assert compile_training_use_policy(payload) == compile_training_use_policy(terms)


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda p: p.update({"schema_version": "v0"}), "unsupported_schema_version"),
        (lambda p: p.update({"examples": ["placeholder"]}), "unsupported_field"),
        (lambda p: p.pop("permitted_tasks"), "missing_field"),
        (lambda p: p.update({"data_use_tags": ["not-a-tag"]}), "unknown_value"),
        (lambda p: p.update({"permitted_stages": ["deploy"]}), "unknown_value"),
        (lambda p: p.update({"permitted_tasks": "deid"}), "invalid_collection"),
        (lambda p: p.update({"permitted_tasks": ["deid", "deid"]}), "duplicate_value"),
        (lambda p: p.update({"version": 0}), "invalid_integer"),
        (lambda p: p.update({"max_retention_days": True}), "invalid_integer"),
        (lambda p: p.update({"expires_round": 1}), "invalid_policy_window"),
        (lambda p: p.update({"source_terms_digest": "md5:abc"}), "invalid_digest"),
    ],
)
def test_malformed_terms_fail_closed_with_codes(mutate: Any, code: str) -> None:
    payload = _terms().to_dict()
    mutate(payload)

    with pytest.raises(TrainingUsePolicyError) as caught:
        TrainingUseTerms.from_mapping(payload)

    assert caught.value.code == code


def test_permitted_request_passes_every_check_in_trace_order() -> None:
    charter = CharterDigest(digest=_CHARTER_DIGEST, permitted_tasks=("deid",))
    policy = compile_training_use_policy(_terms(), charter=charter)

    decision = policy.preflight(
        _request(
            stage=TrainingStage.RELEASE,
            artifact=DerivativeArtifact.ADAPTER,
            retention_days=10,
            charter_digest=_CHARTER_DIGEST,
        )
    )

    assert decision.allowed
    assert decision.decision == "allow"
    assert decision.reason_codes == ("allowed",)
    assert tuple(step.check for step in decision.trace) == tuple(TrainingUseCheck)
    assert {step.outcome for step in decision.trace} == {TrainingUseOutcome.PASS}
    enforced = policy.enforce(
        _request(
            stage="release",
            artifact="adapter",
            retention_days=10,
            charter_digest=_CHARTER_DIGEST,
        )
    )
    assert enforced.digest == decision.digest


@pytest.mark.parametrize("stage", list(TrainingStage))
def test_every_stage_runs_its_preflight(stage: TrainingStage) -> None:
    policy = compile_training_use_policy(_terms())
    request = _request(
        stage=stage,
        artifact=DerivativeArtifact.ADAPTER,
        retention_days=1,
    )

    assert policy.preflight(request).allowed


def test_stage_task_model_family_and_window_rules_deny() -> None:
    policy = compile_training_use_policy(
        _terms(permitted_stages=(TrainingStage.TRAINING, TrainingStage.EVALUATION))
    )

    assert _denials(policy, _request(stage="aggregation")) == {"stage_not_permitted"}
    assert _denials(policy, _request(task="summarise")) == {"task_not_permitted"}
    assert _denials(policy, _request(model_family="decoder-xl")) == {
        "model_family_not_permitted"
    }
    assert _denials(policy, _request(round_index=1)) == {"policy_not_yet_effective"}
    assert _denials(policy, _request(round_index=21)) == {"policy_expired"}
    assert policy.preflight(_request(round_index=2)).allowed
    assert policy.preflight(_request(round_index=20)).allowed


def test_artifact_and_retention_rules_deny() -> None:
    policy = compile_training_use_policy(_terms(max_retention_days=14))

    assert _denials(policy, _request(stage="release")) == {"artifact_required"}
    assert _denials(
        policy, _request(stage="release", artifact=DerivativeArtifact.CHECKPOINT)
    ) == {"artifact_not_permitted"}
    assert _denials(policy, _request(artifact=DerivativeArtifact.SYNTHETIC_DATA)) == {
        "artifact_not_permitted"
    }
    assert _denials(policy, _request(stage="retention")) == {"retention_days_required"}
    assert _denials(policy, _request(stage="retention", retention_days=15)) == {
        "retention_exceeds_ceiling"
    }
    assert _denials(policy, _request(retention_days=15)) == {
        "retention_exceeds_ceiling"
    }
    assert policy.preflight(_request(stage="retention", retention_days=14)).allowed


def test_zero_retention_ceiling_forbids_any_kept_artifact() -> None:
    policy = compile_training_use_policy(_terms(max_retention_days=0))

    assert policy.preflight(_request(retention_days=0)).allowed
    assert _denials(policy, _request(stage="retention", retention_days=1)) == {
        "retention_exceeds_ceiling"
    }


def test_data_use_tags_reuse_the_shared_denied_action_map() -> None:
    policy = compile_training_use_policy(
        _terms(data_use_tags=(DataUseTag.NO_RETENTION, DataUseTag.NO_EXPORT))
    )

    assert dict(policy.blocked_stages) == {
        TrainingStage.RETENTION: ("no-retention:retention",),
        TrainingStage.RELEASE: ("no-export:export",),
    }
    denied = policy.preflight(_request(stage="retention", retention_days=1))
    assert denied.reason_codes == ("data_use_denied",)
    step = denied.trace[list(TrainingUseCheck).index(TrainingUseCheck.DATA_USE_TAGS)]
    assert step.data_use_denials == ("no-retention:retention",)
    assert policy.preflight(_request(stage="evaluation")).allowed


def test_consent_withdrawn_tag_blocks_every_stage() -> None:
    policy = compile_training_use_policy(
        _terms(data_use_tags=(DataUseTag.CONSENT_WITHDRAWN,))
    )

    assert set(policy.blocked_stages) == set(TrainingStage)
    for stage in TrainingStage:
        request = _request(stage=stage, artifact="adapter", retention_days=1)
        assert _denials(policy, request) == {"data_use_denied"}


def test_custom_data_use_policy_changes_the_policy_digest() -> None:
    custom = DataUsePolicy(
        denied_actions={DataUseTag.RESEARCH_ONLY: [DataUseAction.SECONDARY_USE]}
    )
    terms = _terms(data_use_tags=(DataUseTag.RESEARCH_ONLY,))

    default_policy = compile_training_use_policy(terms)
    custom_policy = compile_training_use_policy(terms, data_use_policy=custom)

    assert default_policy.preflight(_request()).allowed
    assert custom_policy.data_use_policy_digest != default_policy.data_use_policy_digest
    assert custom_policy.digest != default_policy.digest
    assert _denials(custom_policy, _request()) == {"data_use_denied"}
    assert custom_policy.preflight(_request(stage="evaluation")).allowed


def test_stage_action_override_must_cover_every_stage() -> None:
    override = {stage: DEFAULT_STAGE_ACTIONS[stage] for stage in TrainingStage}
    override[TrainingStage.EVALUATION] = frozenset({DataUseAction.SECONDARY_USE})
    terms = _terms(data_use_tags=(DataUseTag.NO_SECONDARY_USE,))

    policy = compile_training_use_policy(terms, stage_actions=override)

    assert TrainingStage.EVALUATION in policy.blocked_stages
    incomplete = dict(override)
    incomplete.pop(TrainingStage.RELEASE)
    with pytest.raises(TrainingUsePolicyError) as caught:
        compile_training_use_policy(terms, stage_actions=incomplete)
    assert caught.value.code == "invalid_stage_actions"
    empty = dict(override)
    empty[TrainingStage.RELEASE] = ()
    with pytest.raises(TrainingUsePolicyError):
        compile_training_use_policy(terms, stage_actions=empty)


def test_charter_binding_narrows_tasks_and_requires_its_digest() -> None:
    charter = _SyntheticCharter(permitted_tasks=("deid", "triage"))
    assert isinstance(charter, TrainingCharter)
    policy = compile_training_use_policy(_terms(), charter=charter)

    assert policy.charter_digest == _CHARTER_DIGEST
    assert policy.permitted_tasks == ("deid",)
    assert policy.unchartered_tasks == ("ner",)
    assert policy.preflight(_request(charter_digest=_CHARTER_DIGEST)).allowed
    assert _denials(policy, _request()) == {"charter_required"}
    assert _denials(policy, _request(charter_digest=_OTHER_DIGEST)) == {
        "charter_mismatch"
    }
    assert _denials(policy, _request(task="ner", charter_digest=_CHARTER_DIGEST)) == {
        "task_not_chartered"
    }
    assert _denials(
        policy, _request(task="triage", charter_digest=_CHARTER_DIGEST)
    ) == {"task_not_permitted"}


def test_unbound_policy_refuses_a_request_that_claims_a_charter() -> None:
    policy = compile_training_use_policy(_terms())

    assert _denials(policy, _request(charter_digest=_CHARTER_DIGEST)) == {
        "charter_not_bound"
    }


def test_charter_digest_record_matches_a_charter_object() -> None:
    record = CharterDigest(digest=_CHARTER_DIGEST, permitted_tasks=("triage", "deid"))
    charter = _SyntheticCharter(permitted_tasks=("deid", "triage"))

    assert isinstance(record, TrainingCharter)
    assert compile_training_use_policy(_terms(), charter=record) == (
        compile_training_use_policy(_terms(), charter=charter)
    )


@pytest.mark.parametrize(
    "charter",
    [
        _SyntheticCharter(permitted_tasks=("deid",), charter_digest="sha256:short"),
        _SyntheticCharter(permitted_tasks=("Not A Code",)),
        _BrokenCharter(),
    ],
)
def test_invalid_charters_fail_closed(charter: Any) -> None:
    with pytest.raises(TrainingUsePolicyError) as caught:
        compile_training_use_policy(_terms(), charter=charter)

    assert caught.value.code == "invalid_charter"
    assert "placeholder" not in str(caught.value)


def test_enforce_raises_a_value_free_violation() -> None:
    policy = compile_training_use_policy(_terms())
    marker_task = "placeholder-site-id"

    with pytest.raises(TrainingUsePolicyViolation) as caught:
        policy.enforce(_request(task=marker_task))

    assert caught.value.decision.reason_codes == ("task_not_permitted",)
    assert str(caught.value) == (
        "training-use policy denied training: task_not_permitted"
    )
    assert marker_task not in caught.value.decision.to_json()


def test_decisions_carry_digests_not_request_values() -> None:
    policy = compile_training_use_policy(
        _terms(permitted_tasks=("placeholder-client-id",))
    )
    request = _request(task="placeholder-client-id", model_family="clinical-encoder")

    decision = policy.preflight(request)
    payload = decision.to_json()

    assert decision.allowed
    assert "placeholder-client-id" not in payload
    assert "clinical-encoder" not in payload
    assert decision.request_digest == request.digest
    assert decision.policy_digest == policy.digest
    assert json.loads(payload)["digest"] == decision.digest
    assert policy.preflight(request).digest == decision.digest
    assert policy.preflight(replace(request, round_index=6)).digest != decision.digest


@pytest.mark.parametrize("marker", _MARKERS)
def test_rejected_values_are_never_echoed(marker: str) -> None:
    attempts = [
        lambda: _terms(policy_id=marker + " x"),
        lambda: _terms(permitted_tasks=(marker + " x",)),
        lambda: _terms(data_use_tags=(marker,)),
        lambda: _terms(source_terms_digest=marker),
        lambda: _request(task=marker + " x"),
        lambda: _request(stage=marker),
        lambda: _request(charter_digest=marker),
        lambda: TrainingUseTerms.from_mapping({marker: marker}),
    ]
    for attempt in attempts:
        with pytest.raises(TrainingUsePolicyError) as caught:
            attempt()
        assert marker not in str(caught.value)
        assert marker not in repr(caught.value.args)


def test_stored_policy_round_trips_and_detects_tampering() -> None:
    policy = compile_training_use_policy(
        _terms(data_use_tags=(DataUseTag.NO_RETENTION,)),
        charter=CharterDigest(digest=_CHARTER_DIGEST, permitted_tasks=("deid",)),
    )
    stored = json.loads(policy.to_json())

    assert CompiledTrainingUsePolicy.from_dict(stored) == policy

    widened = copy.deepcopy(stored)
    widened["max_retention_days"] = 3650
    with pytest.raises(TrainingUsePolicyError) as caught:
        CompiledTrainingUsePolicy.from_dict(widened)
    assert caught.value.code == "policy_digest_mismatch"

    unblocked = copy.deepcopy(stored)
    unblocked["blocked_stages"] = {}
    with pytest.raises(TrainingUsePolicyError) as caught:
        CompiledTrainingUsePolicy.from_dict(unblocked)
    assert caught.value.code == "policy_digest_mismatch"

    extra = copy.deepcopy(stored)
    extra["message"] = "placeholder free-form message"
    with pytest.raises(TrainingUsePolicyError) as caught:
        CompiledTrainingUsePolicy.from_dict(extra)
    assert caught.value.code == "unsupported_field"

    missing = copy.deepcopy(stored)
    missing.pop("stage_actions")
    with pytest.raises(TrainingUsePolicyError) as caught:
        CompiledTrainingUsePolicy.from_dict(missing)
    assert caught.value.code == "missing_field"


def test_redigested_stored_policy_is_refused_against_a_trusted_digest() -> None:
    policy = compile_training_use_policy(
        _terms(data_use_tags=(DataUseTag.NO_RETENTION,))
    )
    stored = json.loads(policy.to_json())
    trusted = policy.digest

    assert CompiledTrainingUsePolicy.from_dict(stored, expected_digest=trusted) == (
        policy
    )

    # The stored digest is unkeyed, so an edited policy can carry a
    # recomputed digest; only the trusted digest catches it.
    widened = copy.deepcopy(stored)
    widened["blocked_stages"] = {}
    widened["max_retention_days"] = 3650
    del widened["digest"]
    widened["digest"] = training_use_policy._digest(
        training_use_policy._POLICY_DOMAIN, widened
    )
    assert CompiledTrainingUsePolicy.from_dict(widened).digest != trusted
    with pytest.raises(TrainingUsePolicyError) as caught:
        CompiledTrainingUsePolicy.from_dict(widened, expected_digest=trusted)
    assert caught.value.code == "policy_digest_mismatch"

    with pytest.raises(TrainingUsePolicyError) as caught:
        CompiledTrainingUsePolicy.from_dict(stored, expected_digest="sha256:" + "Z")
    assert caught.value.code == "invalid_digest"


def test_direct_construction_with_a_wrong_digest_is_refused() -> None:
    policy = compile_training_use_policy(_terms())

    with pytest.raises(TrainingUsePolicyError) as caught:
        replace(policy, max_retention_days=3650)

    assert caught.value.code == "policy_digest_mismatch"


def test_compiled_policy_carries_no_source_text() -> None:
    policy = compile_training_use_policy(_terms())
    payload = policy.to_json()

    assert policy.source_terms_digest == _TERMS_TEXT_DIGEST
    assert "synthetic-terms" not in payload
    assert policy.terms_digest == _terms().digest


def test_compile_and_preflight_make_no_network_call(monkeypatch) -> None:
    def _refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)

    policy = compile_training_use_policy(_terms().to_dict())
    assert policy.preflight(_request()).allowed


def test_compile_entry_point_is_marked_experimental() -> None:
    metadata = compile_training_use_policy.__openmed_stability__

    assert metadata["level"] == "experimental"
    assert metadata["feature"] == "private_learning"
    assert metadata["ga_target"] == "7.0"


def test_preflight_rejects_non_request_inputs() -> None:
    policy = compile_training_use_policy(_terms())

    with pytest.raises(TrainingUsePolicyError) as caught:
        policy.preflight({"stage": "training"})  # type: ignore[arg-type]

    assert caught.value.code == "invalid_request"
    assert TrainingUseReason.ALLOWED.value == "allowed"
    assert TRAINING_USE_TERMS_SCHEMA_VERSION.endswith(".v1")


def test_policy_errors_are_rooted_under_openmed_error() -> None:
    from openmed.core.errors import OpenMedError

    for error_type, builtin in (
        (TrainingUsePolicyError, ValueError),
        (TrainingUsePolicyViolation, PermissionError),
    ):
        assert issubclass(error_type, OpenMedError)
        assert error_type.__mro__[1] is builtin
    error = TrainingUsePolicyError("invalid_request", "task")
    assert error.code == "invalid_request"
    assert error.to_dict()["message"] == str(error)
