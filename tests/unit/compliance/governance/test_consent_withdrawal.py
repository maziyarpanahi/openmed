"""Tests for consent-withdrawal tombstones and lineage impact."""

from __future__ import annotations

import copy
import hashlib
import json
import socket
from dataclasses import dataclass
from typing import Any

import pytest

from openmed.clinical.consent_cache import (
    ConsentCache,
    fingerprint_consent_revision,
    fingerprint_consent_scope,
)
from openmed.compliance.data_use import DataUseTag
from openmed.compliance.governance.consent_withdrawal import (
    ConsentWithdrawalError,
    ConsentWithdrawalRegister,
    ConsentWithdrawalTombstone,
    LineageNode,
    ParticipationReason,
    RemediationClass,
    RoundContribution,
    WithdrawalEvidence,
    WithdrawalEvidenceReceipt,
    WithdrawalLimitation,
    WithdrawalScope,
    assess_withdrawal_impact,
    with_withdrawal_tags,
)
from openmed.compliance.governance.training_use_policy import (
    TrainingStage,
    TrainingUseRequest,
    TrainingUseTerms,
    compile_training_use_policy,
)
from openmed.mcp.consent_receipts import issue_consent_receipt
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

_MARKERS = tuple(case.marker for case in FORBIDDEN_FIELD_CASES if case.marker)
_SCOPE = "private-training:deid"
_OTHER_SCOPE = "private-training:ner"


def _ref(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode("utf-8")).hexdigest()


SITE_A = _ref("site-a")
SITE_B = _ref("site-b")
SUBJECT_1 = _ref("subject-1")
SUBJECT_2 = _ref("subject-2")


@dataclass(frozen=True)
class _Node:
    """Lineage double with the protocol surface the assessor reads."""

    digest: str
    kind: str
    parent_digests: tuple[str, ...] = ()


BASE = _Node(_ref("base"), "base_model")
R1 = _Node(_ref("round-1"), "round_manifest", (BASE.digest,))
AGG1 = _Node(_ref("aggregate-1"), "aggregate", (R1.digest,))
AD1 = _Node(_ref("adapter-1"), "released_adapter", (AGG1.digest,))
R2 = _Node(_ref("round-2"), "round_manifest", (AD1.digest,))
AGG2 = _Node(_ref("aggregate-2"), "aggregate", (R2.digest,))
AD2 = _Node(_ref("adapter-2"), "released_adapter", (AGG2.digest,))
R3 = _Node(_ref("round-3"), "round_manifest", (BASE.digest,))
AGG3 = _Node(_ref("aggregate-3"), "aggregate", (R3.digest,))
CHAIN = (BASE, R1, AGG1, AD1, R2, AGG2, AD2, R3, AGG3)


def _register_with(**kwargs: Any) -> tuple[ConsentWithdrawalRegister, Any]:
    register = ConsentWithdrawalRegister()
    values: dict[str, Any] = {
        "site_ref": SITE_A,
        "consent_scope": _SCOPE,
        "effective_round": 5,
    }
    values.update(kwargs)
    return register, register.record(**values)


def test_tombstone_is_opaque_and_keeps_only_fingerprints() -> None:
    register, tombstone = _register_with(consent_revision="consent-v2")

    assert tombstone.scope is WithdrawalScope.SITE
    assert tombstone.consent_scope_fingerprint == fingerprint_consent_scope(_SCOPE)
    assert tombstone.consent_revision_fingerprint == fingerprint_consent_revision(
        "consent-v2"
    )
    assert tombstone.sequence == 1
    assert tombstone.previous_digest is None
    payload = register.to_json()
    assert _SCOPE not in payload
    assert "consent-v2" not in payload
    assert tombstone.digest in payload


def test_recording_is_deterministic_and_idempotent() -> None:
    first, tombstone = _register_with()
    second, again = _register_with()

    assert tombstone == again
    assert first.to_json() == second.to_json()
    assert first.record(site_ref=SITE_A, consent_scope=_SCOPE, effective_round=9) == (
        tombstone
    )
    assert len(first) == 1
    earlier = first.record(site_ref=SITE_A, consent_scope=_SCOPE, effective_round=3)
    assert earlier.sequence == 2
    assert earlier.previous_digest == tombstone.digest
    assert first.head_digest == earlier.digest


def test_site_withdrawal_blocks_every_later_round() -> None:
    register, tombstone = _register_with()

    before = register.check_participation(
        site_ref=SITE_A, round_index=4, consent_scope=_SCOPE
    )
    at = register.check_participation(
        site_ref=SITE_A, round_index=5, consent_scope=_SCOPE
    )
    later = register.check_participation(
        site_ref=SITE_A, round_index=50, consent_scope=_SCOPE, subject_ref=SUBJECT_1
    )

    assert before.allowed
    assert not at.allowed
    assert at.reason is ParticipationReason.SITE_WITHDRAWN
    assert at.tombstone_digests == (tombstone.digest,)
    assert later.reason is ParticipationReason.SITE_WITHDRAWN
    assert at.data_use_tags == (DataUseTag.CONSENT_WITHDRAWN,)
    assert register.check_participation(
        site_ref=SITE_B, round_index=50, consent_scope=_SCOPE
    ).allowed
    assert register.check_participation(
        site_ref=SITE_A, round_index=50, consent_scope=_OTHER_SCOPE
    ).allowed


def test_revision_specific_withdrawal_leaves_a_renewed_consent_usable() -> None:
    register, _ = _register_with(consent_revision="consent-v1")

    assert not register.check_participation(
        site_ref=SITE_A,
        round_index=6,
        consent_scope=_SCOPE,
        consent_revision="consent-v1",
    ).allowed
    assert register.check_participation(
        site_ref=SITE_A,
        round_index=6,
        consent_scope=_SCOPE,
        consent_revision="consent-v2",
    ).allowed

    every, _ = _register_with()
    assert not every.check_participation(
        site_ref=SITE_A,
        round_index=6,
        consent_scope=_SCOPE,
        consent_revision="consent-v2",
    ).allowed


def test_unknown_revision_fails_closed_against_a_named_revision() -> None:
    register, tombstone = _register_with(consent_revision="consent-v1")

    decision = register.check_participation(
        site_ref=SITE_A, round_index=6, consent_scope=_SCOPE
    )
    assert not decision.allowed
    assert decision.tombstone_digests == (tombstone.digest,)

    subjects, _ = _register_with(consent_revision="consent-v1", subject_ref=SUBJECT_1)
    assert subjects.excluded_subject_refs(
        site_ref=SITE_A, round_index=6, consent_scope=_SCOPE
    ) == (SUBJECT_1,)
    assert (
        subjects.excluded_subject_refs(
            site_ref=SITE_A,
            round_index=6,
            consent_scope=_SCOPE,
            consent_revision="consent-v2",
        )
        == ()
    )


def test_subject_withdrawal_excludes_the_subject_not_the_site() -> None:
    register, tombstone = _register_with(subject_ref=SUBJECT_1)
    register.record(
        site_ref=SITE_A,
        consent_scope=_SCOPE,
        effective_round=8,
        subject_ref=SUBJECT_2,
    )

    site = register.check_participation(
        site_ref=SITE_A, round_index=6, consent_scope=_SCOPE
    )
    subject = register.check_participation(
        site_ref=SITE_A, round_index=6, consent_scope=_SCOPE, subject_ref=SUBJECT_1
    )
    other = register.check_participation(
        site_ref=SITE_A, round_index=6, consent_scope=_SCOPE, subject_ref=SUBJECT_2
    )

    assert tombstone.scope is WithdrawalScope.SUBJECT
    assert site.allowed
    assert site.excluded_subject_count == 1
    assert site.data_use_tags == ()
    assert subject.reason is ParticipationReason.SUBJECT_WITHDRAWN
    assert other.allowed
    assert register.excluded_subject_refs(
        site_ref=SITE_A, round_index=8, consent_scope=_SCOPE
    ) == tuple(sorted((SUBJECT_1, SUBJECT_2)))
    assert "subject-1" not in json.dumps(site.to_dict())


def test_blocked_site_turns_into_a_consent_withdrawn_training_policy() -> None:
    register, _ = _register_with()
    terms = TrainingUseTerms(
        policy_id="site-terms.v1",
        version=1,
        data_use_tags=(),
        permitted_stages=tuple(TrainingStage),
        permitted_tasks=("deid",),
        permitted_model_families=("clinical-encoder",),
    )
    request = TrainingUseRequest(
        stage="training", task="deid", model_family="clinical-encoder", round_index=6
    )
    allowed = register.check_participation(
        site_ref=SITE_A, round_index=4, consent_scope=_SCOPE
    )
    blocked = register.check_participation(
        site_ref=SITE_A, round_index=6, consent_scope=_SCOPE
    )

    assert with_withdrawal_tags(terms, allowed) is terms
    withdrawn = with_withdrawal_tags(terms, blocked)
    assert withdrawn.data_use_tags == (DataUseTag.CONSENT_WITHDRAWN,)
    decision = compile_training_use_policy(withdrawn).preflight(request)
    assert decision.reason_codes == ("data_use_denied",)


def test_recording_revokes_the_shared_consent_cache() -> None:
    cache: ConsentCache[str] = ConsentCache()
    cache.put("derived-output", "cached", _SCOPE, "consent-v1")
    cache.put("other-output", "kept", _OTHER_SCOPE, "consent-v1")

    _register_with(cache=cache)

    assert cache.get("derived-output", _SCOPE, "consent-v1") is None
    assert cache.get("other-output", _OTHER_SCOPE, "consent-v1") == "kept"
    assert cache.audit_log()[-1]["invalidated_count"] == 1


def test_signed_deny_receipt_is_kept_only_as_a_digest() -> None:
    receipt = issue_consent_receipt(
        key_provider=b"synthetic-test-key-material-0001",
        client="synthetic-client",
        tool="consent.withdraw",
        resource="openmed://private-training",
        scope="private-training",
        arguments={"scope": "private-training"},
        decision="deny",
        issued_at=1_000.0,
        expires_at=2_000.0,
        receipt_id="synthetic-receipt",
    )
    assert isinstance(receipt, WithdrawalEvidenceReceipt)

    register, tombstone = _register_with(evidence=receipt)

    assert tombstone.evidence_digest is not None
    payload = register.to_json()
    for value in ("synthetic-client", "synthetic-receipt", receipt.signature):
        assert value not in payload
    _, again = _register_with(evidence=receipt)
    assert again.evidence_digest == tombstone.evidence_digest

    allow = issue_consent_receipt(
        key_provider=b"synthetic-test-key-material-0001",
        client="synthetic-client",
        tool="consent.withdraw",
        resource="openmed://private-training",
        scope="private-training",
        arguments={},
        issued_at=1_000.0,
        expires_at=2_000.0,
    )
    with pytest.raises(ConsentWithdrawalError) as caught:
        _register_with(evidence=allow)
    assert caught.value.code == "evidence_not_a_withdrawal"
    with pytest.raises(ConsentWithdrawalError) as caught:
        _register_with(evidence=receipt, evidence_digest=_ref("other"))
    assert caught.value.code == "ambiguous_evidence"


def test_register_round_trips_and_detects_edits() -> None:
    register, _ = _register_with(subject_ref=SUBJECT_1)
    register.record(site_ref=SITE_B, consent_scope=_SCOPE, effective_round=2)
    stored = json.loads(register.to_json())

    restored = ConsentWithdrawalRegister.from_dict(stored)
    assert restored.tombstones == register.tombstones
    assert restored.head_digest == register.head_digest

    edited = copy.deepcopy(stored)
    edited["tombstones"][0]["effective_round"] = 99
    with pytest.raises(ConsentWithdrawalError) as caught:
        ConsentWithdrawalRegister.from_dict(edited)
    assert caught.value.code == "tombstone_digest_mismatch"

    reordered = copy.deepcopy(stored)
    reordered["tombstones"].reverse()
    with pytest.raises(ConsentWithdrawalError):
        ConsentWithdrawalRegister.from_dict(reordered)

    truncated = copy.deepcopy(stored)
    truncated["tombstones"] = truncated["tombstones"][:1]
    with pytest.raises(ConsentWithdrawalError) as caught:
        ConsentWithdrawalRegister.from_dict(truncated)
    assert caught.value.code == "invalid_chain"

    extra = copy.deepcopy(stored)
    extra["tombstones"][0]["message"] = "placeholder free-form message"
    with pytest.raises(ConsentWithdrawalError) as caught:
        ConsentWithdrawalRegister.from_dict(extra)
    assert caught.value.code == "unsupported_field"


def test_truncated_register_is_refused_against_a_trusted_head() -> None:
    register, first = _register_with(subject_ref=SUBJECT_1)
    register.record(site_ref=SITE_B, consent_scope=_SCOPE, effective_round=2)
    stored = json.loads(register.to_json())
    trusted = register.head_digest
    assert trusted is not None

    restored = ConsentWithdrawalRegister.from_dict(stored, expected_head_digest=trusted)
    assert restored.tombstones == register.tombstones

    # Dropping the newest tombstone and rewriting the head keeps the stored
    # chain consistent; only the trusted head catches it.
    truncated = copy.deepcopy(stored)
    truncated["tombstones"] = truncated["tombstones"][:1]
    truncated["head_digest"] = first.digest
    assert len(ConsentWithdrawalRegister.from_dict(truncated)) == 1
    for payload in (truncated, {**stored, "tombstones": [], "head_digest": None}):
        with pytest.raises(ConsentWithdrawalError) as caught:
            ConsentWithdrawalRegister.from_dict(payload, expected_head_digest=trusted)
        assert caught.value.code == "invalid_chain"

    with pytest.raises(ConsentWithdrawalError) as caught:
        ConsentWithdrawalRegister.from_dict(stored, expected_head_digest="sha256:")
    assert caught.value.code == "invalid_digest"


def test_no_recorded_contribution_needs_no_remediation() -> None:
    _, tombstone = _register_with()

    report = assess_withdrawal_impact(
        tombstone,
        contributions=[RoundContribution(R1.digest, SITE_B, 1)],
        lineage=CHAIN,
    )

    assert report.remediation is RemediationClass.NO_ACTION
    assert report.evidence == (WithdrawalEvidence.NO_RECORDED_CONTRIBUTION,)
    assert WithdrawalLimitation.AGGREGATE_NOT_UNLEARNED in report.limitations


def test_terminal_contribution_is_classified_as_adapter_removal() -> None:
    _, tombstone = _register_with()

    report = assess_withdrawal_impact(
        tombstone,
        contributions=[RoundContribution(R1.digest, SITE_A, 1)],
        lineage=(BASE, R1, AGG1, AD1, R3, AGG3),
    )

    assert report.remediation is RemediationClass.ADAPTER_REMOVAL
    assert report.contributed_round_digests == (R1.digest,)
    assert dict(report.affected_digests or {}) == {
        "aggregate": (AGG1.digest,),
        "released_adapter": (AD1.digest,),
        "round_manifest": (R1.digest,),
    }
    assert report.restart_digests == (BASE.digest,)
    assert WithdrawalEvidence.AFFECTED_ARTIFACTS_TERMINAL in report.evidence
    assert WithdrawalLimitation.REMOVAL_AFFECTS_ALL_CONTRIBUTORS in report.limitations


def test_unreleased_aggregate_is_removed_without_retraining() -> None:
    _, tombstone = _register_with()

    report = assess_withdrawal_impact(
        tombstone,
        contributions=[RoundContribution(R3.digest, SITE_A, 3)],
        lineage=CHAIN,
    )

    assert report.remediation is RemediationClass.ADAPTER_REMOVAL
    assert WithdrawalEvidence.CONTRIBUTION_NOT_RELEASED in report.evidence


def test_reused_adapter_requires_retraining_from_the_restart_point() -> None:
    _, tombstone = _register_with()

    report = assess_withdrawal_impact(
        tombstone,
        contributions=[RoundContribution(R1.digest, SITE_A, 1)],
        lineage=CHAIN,
    )

    assert report.remediation is RemediationClass.RETRAIN
    affected = dict(report.affected_digests or {})
    assert affected["released_adapter"] == tuple(sorted((AD1.digest, AD2.digest)))
    assert affected["round_manifest"] == tuple(sorted((R1.digest, R2.digest)))
    assert R3.digest not in json.dumps(report.to_dict())
    assert report.restart_digests == (BASE.digest,)
    assert WithdrawalEvidence.AFFECTED_ARTIFACT_REUSED_DOWNSTREAM in report.evidence


def test_contribution_after_the_effective_round_is_flagged() -> None:
    _, tombstone = _register_with(effective_round=2)

    report = assess_withdrawal_impact(
        tombstone,
        contributions=[RoundContribution(R3.digest, SITE_A, 3)],
        lineage=CHAIN,
    )

    assert report.post_withdrawal_round_digests == (R3.digest,)
    assert report.contributed_round_digests == ()
    assert WithdrawalEvidence.CONTRIBUTION_AFTER_WITHDRAWAL in report.evidence
    assert report.remediation is RemediationClass.ADAPTER_REMOVAL


@pytest.mark.parametrize(
    ("lineage", "evidence"),
    [
        ((BASE, AGG1, AD1), WithdrawalEvidence.LINEAGE_INCOMPLETE),
        ((R1, AGG1, AD1), WithdrawalEvidence.LINEAGE_INCOMPLETE),
        ((BASE, R1, R1), WithdrawalEvidence.LINEAGE_INVALID),
        ((BASE, _Node(R1.digest, "dataset", (BASE.digest,))), None),
        (
            (
                BASE,
                _Node(R1.digest, "round_manifest", (AGG1.digest,)),
                _Node(AGG1.digest, "aggregate", (R1.digest,)),
            ),
            WithdrawalEvidence.LINEAGE_INVALID,
        ),
        (
            (BASE, _Node("not-a-digest", "aggregate")),
            WithdrawalEvidence.LINEAGE_INVALID,
        ),
    ],
)
def test_incomplete_or_invalid_lineage_is_unsupported(
    lineage: tuple[Any, ...], evidence: WithdrawalEvidence | None
) -> None:
    _, tombstone = _register_with()

    report = assess_withdrawal_impact(
        tombstone,
        contributions=[RoundContribution(R1.digest, SITE_A, 1)],
        lineage=lineage,
    )

    assert report.remediation is RemediationClass.UNSUPPORTED
    assert report.evidence == (evidence or WithdrawalEvidence.LINEAGE_INVALID,)
    assert WithdrawalLimitation.AGGREGATE_NOT_UNLEARNED in report.limitations


def test_artifact_beyond_federation_control_is_unsupported() -> None:
    _, tombstone = _register_with()

    report = assess_withdrawal_impact(
        tombstone,
        contributions=[RoundContribution(R1.digest, SITE_A, 1)],
        lineage=CHAIN,
        uncontrolled_digests=[AD2.digest],
    )

    assert report.remediation is RemediationClass.UNSUPPORTED
    assert WithdrawalEvidence.ARTIFACT_BEYOND_CONTROL in report.evidence
    assert WithdrawalLimitation.RELEASED_COPIES_NOT_RECALLED in report.limitations


def test_subject_withdrawal_with_site_level_records_assumes_membership() -> None:
    _, tombstone = _register_with(subject_ref=SUBJECT_1)

    assumed = assess_withdrawal_impact(
        tombstone,
        contributions=[RoundContribution(R1.digest, SITE_A, 1)],
        lineage=CHAIN,
    )
    precise = assess_withdrawal_impact(
        tombstone,
        contributions=[RoundContribution(R1.digest, SITE_A, 1, SUBJECT_2)],
        lineage=CHAIN,
    )

    assert assumed.remediation is RemediationClass.RETRAIN
    assert WithdrawalLimitation.SUBJECT_MEMBERSHIP_ASSUMED in assumed.limitations
    assert precise.remediation is RemediationClass.NO_ACTION
    assert WithdrawalLimitation.SUBJECT_MEMBERSHIP_ASSUMED not in precise.limitations


def test_impact_reports_are_deterministic_and_value_free() -> None:
    _, tombstone = _register_with()
    contributions = [
        RoundContribution(R1.digest, SITE_A, 1),
        RoundContribution(R1.digest, SITE_B, 1),
    ]

    first = assess_withdrawal_impact(
        tombstone, contributions=contributions, lineage=CHAIN
    )
    second = assess_withdrawal_impact(
        tombstone,
        contributions=list(reversed(contributions)),
        lineage=tuple(reversed(CHAIN)),
    )

    assert first.to_json() == second.to_json()
    assert first.digest == second.digest
    payload = first.to_json()
    assert SITE_A not in payload and SITE_B not in payload
    assert json.loads(payload)["affected_counts"]["released_adapter"] == 2
    assert all(isinstance(node, LineageNode) for node in CHAIN)


@pytest.mark.parametrize("marker", _MARKERS)
def test_rejected_values_are_never_echoed(marker: str) -> None:
    register = ConsentWithdrawalRegister()
    attempts = [
        lambda: register.record(
            site_ref=marker, consent_scope=_SCOPE, effective_round=1
        ),
        lambda: register.record(
            site_ref=SITE_A,
            consent_scope=_SCOPE,
            effective_round=1,
            subject_ref=marker,
        ),
        lambda: register.record(
            site_ref=SITE_A, consent_scope=[marker, 7], effective_round=1
        ),
        lambda: register.record(
            site_ref=SITE_A,
            consent_scope=_SCOPE,
            effective_round=1,
            evidence_digest=marker,
        ),
        lambda: register.check_participation(
            site_ref=SITE_A, round_index=1, consent_scope=_SCOPE, subject_ref=marker
        ),
        lambda: RoundContribution(marker, SITE_A, 1),
        lambda: ConsentWithdrawalTombstone.from_dict({marker: marker}),
    ]
    for attempt in attempts:
        with pytest.raises(ConsentWithdrawalError) as caught:
            attempt()
        assert marker not in str(caught.value)
    assert len(register) == 0


def test_register_and_assessment_make_no_network_call(monkeypatch) -> None:
    def _refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)

    register, tombstone = _register_with()
    assert not register.check_participation(
        site_ref=SITE_A, round_index=6, consent_scope=_SCOPE
    ).allowed
    assess_withdrawal_impact(
        tombstone,
        contributions=[RoundContribution(R1.digest, SITE_A, 1)],
        lineage=CHAIN,
    )


def test_public_entry_points_are_marked_experimental() -> None:
    for target in (ConsentWithdrawalRegister, assess_withdrawal_impact):
        metadata = target.__openmed_stability__
        assert metadata["feature"] == "private_learning"
        assert metadata["ga_target"] == "7.0"


def test_withdrawal_errors_are_rooted_under_openmed_error() -> None:
    from openmed.core.errors import OpenMedError

    assert issubclass(ConsentWithdrawalError, OpenMedError)
    assert ConsentWithdrawalError.__mro__[1] is ValueError
    error = ConsentWithdrawalError("invalid_digest", "site_ref")
    assert error.code == "invalid_digest"
    assert error.to_dict()["message"] == str(error)
