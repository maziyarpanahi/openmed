"""The private-model promotion gate is explicit, separated and fail-closed."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from typing import Any

import pytest

from openmed.eval.cross_site_drift import (
    CrossSiteDriftPolicy,
    DriftAction,
    DriftDirection,
    DriftMetricRule,
    detect_cross_site_drift,
)
from openmed.eval.private_model_promotion import (
    DEFAULT_REQUIRED_ASSURANCE_KINDS,
    REASON_APPROVAL_INVALID,
    REASON_APPROVAL_MISMATCH,
    REASON_APPROVAL_REQUIRED,
    REASON_CANDIDATE_MISMATCH,
    REASON_DECISION_ID_MISMATCH,
    REASON_INVALID_DECISION,
    REASON_SIGNATURE_INVALID,
    REASON_SIGNATURE_MISSING,
    REASON_VALID,
    LaneStatus,
    PrivateModelPromotionDecision,
    PrivateModelPromotionError,
    PrivateModelPromotionPolicy,
    PromotionLane,
    PromotionMetricFloor,
    PromotionOutcome,
    decide_private_model_promotion,
    memorization_evidence_from_report,
    verify_private_model_promotion_decision,
)
from openmed.eval.sealed_federated_client import HmacSealedKey
from openmed.eval.synthetic_memorization import (
    audit_synthetic_memorization,
    fingerprint_reference,
)
from tests.fixtures.private_learning_forbidden import (
    FORBIDDEN_FIELD_CASES,
    ForbiddenFieldCase,
)
from tests.fixtures.sealed_evaluation_sites import (
    BASELINE_MODEL,
    CANDIDATE_MODEL,
    KEYRING,
    LEAKAGE,
    RECALL,
    RECALL_DE,
    SITES,
    UTILITY,
    sealed_result,
)

MARKER = "placeholder-adapter-detail"
OTHER_MODEL = "sha256:" + "9" * 64
VALUES = {LEAKAGE: 0.0, RECALL: 0.98, RECALL_DE: 0.97, UTILITY: 0.85}
POLICY = PrivateModelPromotionPolicy(
    metric_floors=(
        PromotionMetricFloor(RECALL, PromotionLane.PRIVACY, 0.9),
        PromotionMetricFloor(
            LEAKAGE,
            PromotionLane.PRIVACY,
            0.08,
            direction=DriftDirection.LOWER_IS_BETTER,
        ),
        PromotionMetricFloor(UTILITY, PromotionLane.UTILITY, 0.75),
        PromotionMetricFloor(RECALL_DE, PromotionLane.LANGUAGE, 0.85),
    ),
    epsilon_budget=8.0,
    delta_budget=1e-6,
    required_device_profiles=("phone-int8",),
    max_device_recall_drop=0.01,
)
DRIFT_POLICY = CrossSiteDriftPolicy(
    rules=(
        DriftMetricRule(RECALL, tolerance=0.01, critical=True),
        DriftMetricRule(RECALL_DE, tolerance=0.01, critical=True),
        DriftMetricRule(
            LEAKAGE, direction=DriftDirection.LOWER_IS_BETTER, critical=True
        ),
        DriftMetricRule(UTILITY, tolerance=0.02),
    )
)
AUTHORITY_KEY = HmacSealedKey(
    key_id="promotion-authority-1", key=b"synthetic-promotion-authority"
)


def _digest(label: str) -> str:
    import hashlib

    return "sha256:" + hashlib.sha256(label.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Evidence:
    evidence_kind: str
    subject_digest: str = CANDIDATE_MODEL
    ok: bool = True

    @property
    def evidence_digest(self) -> str:
        return _digest(f"{self.evidence_kind}-{self.subject_digest}")

    def verify(self) -> bool:
        return self.ok


@dataclass(frozen=True)
class Account(Evidence):
    evidence_kind: str = "privacy_account"
    epsilon_spent: float = 3.0
    delta_spent: float = 1e-6
    eligible: object = True


@dataclass(frozen=True)
class AccountWithoutEligibility(Evidence):
    evidence_kind: str = "privacy_account"
    epsilon_spent: float = 3.0
    delta_spent: float = 1e-6


@dataclass(frozen=True)
class Release:
    """Shaped like ``FederatedDpEvidence`` (#3686)."""

    label: str = "release"
    eligible: object = True
    ineligibility_reasons: tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        return _digest(self.label)


@dataclass(frozen=True)
class Memorization(Evidence):
    evidence_kind: str = "synthetic_memorization"
    blocked: bool = False


@dataclass(frozen=True)
class Device(Evidence):
    evidence_kind: str = "device_evaluation"
    device_profile: str = "phone-int8"
    recall_drop: float = 0.0


@dataclass(frozen=True)
class Approval:
    gate_digest: str
    subject_digest: str = CANDIDATE_MODEL
    ok: bool = True

    @property
    def approval_digest(self) -> str:
        return _digest(f"approval-{self.gate_digest}")

    def verify(self) -> bool:
        return self.ok


class Exploding(Evidence):
    def verify(self) -> bool:
        raise RuntimeError(MARKER)


def _sealed(overrides: dict[int, dict[str, float]] | None = None, **kwargs: Any):
    overrides = overrides or {}
    return [
        sealed_result(
            site, values={**VALUES, **overrides.get(site.index, {})}, **kwargs
        )
        for site in SITES
    ]


def _drift(current):
    baselines = [
        sealed_result(site, values=VALUES, model_digest=BASELINE_MODEL)
        for site in SITES
    ]
    return detect_cross_site_drift(
        current, baselines, policy=DRIFT_POLICY, verifier=KEYRING
    )


SEALED = _sealed()
DRIFT = _drift(SEALED)


def _inputs(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "candidate_digest": CANDIDATE_MODEL,
        "policy": POLICY,
        "sealed_results": SEALED,
        "sealed_verifier": KEYRING,
        "drift_report": DRIFT,
        "privacy_account": Account(),
        "memorization": Memorization(),
        "device_evidence": (Device(),),
        "assurance_evidence": tuple(
            Evidence(kind) for kind in DEFAULT_REQUIRED_ASSURANCE_KINDS
        ),
    }
    values.update(overrides)
    return values


def _decide(**overrides: Any) -> PrivateModelPromotionDecision:
    return decide_private_model_promotion(**_inputs(**overrides))


def _approved(**overrides: Any) -> PrivateModelPromotionDecision:
    pending = _decide(**overrides)
    return _decide(approval=Approval(pending.gate_digest), **overrides)


def _lanes(decision: PrivateModelPromotionDecision) -> dict[str, str]:
    return {lane.lane.value: lane.status.value for lane in decision.lanes}


def _assert_value_free(payload: Any) -> None:
    def walk(node: Any) -> None:
        assert type(node) is not float
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(payload)
    assert MARKER not in json.dumps(payload)


def test_passing_gates_without_approval_hold_and_never_promote() -> None:
    decision = _decide()

    assert decision.outcome is PromotionOutcome.HOLD
    assert decision.promoted is False
    assert decision.reason_codes == (REASON_APPROVAL_REQUIRED,)
    assert _lanes(decision) == {
        "privacy": "pass",
        "utility": "pass",
        "language": "pass",
        "device": "pass",
        "assurance": "pass",
    }
    assert decision.approval_digest is None


def test_explicit_approval_of_the_assessed_gate_promotes() -> None:
    pending = _decide()
    decision = _decide(approval=Approval(pending.gate_digest))

    assert decision.outcome is PromotionOutcome.PROMOTE
    assert decision.promoted is True
    assert decision.reason_codes == ()
    assert decision.gate_digest == pending.gate_digest
    assert decision.approval_digest == Approval(pending.gate_digest).approval_digest
    assert decision.decision_id != pending.decision_id
    assert decision.candidate_digest == CANDIDATE_MODEL
    assert decision.drift_report_digest == DRIFT.report_digest
    assert len(decision.sealed_result_digests) == 3
    assert verify_private_model_promotion_decision(
        decision, candidate_digest=CANDIDATE_MODEL
    ).reason_codes == (REASON_VALID,)
    _assert_value_free(decision.to_dict())


def test_decision_record_is_deterministic_and_round_trips() -> None:
    first = _approved()
    second = _approved()

    assert first.to_json() == second.to_json()
    parsed = PrivateModelPromotionDecision.from_json(first.to_json())
    assert parsed == first
    assert set(first.to_dict()) == {
        "approval_digest",
        "candidate_digest",
        "decision_id",
        "drift_report_digest",
        "evidence_digests",
        "gate_digest",
        "lanes",
        "outcome",
        "policy_digest",
        "reason_codes",
        "schema_version",
        "sealed_result_digests",
        "signature",
    }


@pytest.mark.parametrize(
    ("approval_factory", "code"),
    [
        (lambda gate: Approval("sha256:" + "0" * 64), REASON_APPROVAL_MISMATCH),
        (
            lambda gate: Approval(gate, subject_digest=OTHER_MODEL),
            REASON_APPROVAL_MISMATCH,
        ),
        (lambda gate: Approval(gate, ok=False), REASON_APPROVAL_INVALID),
    ],
)
def test_approval_must_verify_and_bind_to_this_gate(approval_factory, code) -> None:
    gate = _decide().gate_digest

    decision = _decide(approval=approval_factory(gate))

    assert decision.outcome is PromotionOutcome.HOLD
    assert decision.reason_codes == (code,)


def test_approval_cannot_override_a_failed_safety_lane() -> None:
    inputs = {"privacy_account": Account(epsilon_spent=9.5)}
    gate = _decide(**inputs).gate_digest

    decision = _decide(approval=Approval(gate), **inputs)

    assert decision.outcome is PromotionOutcome.REJECT
    assert decision.approval_digest is None
    assert _lanes(decision)["privacy"] == "fail"
    assert _lanes(decision)["utility"] == "pass"
    assert "privacy.privacy_budget_exceeded" in decision.reason_codes


@pytest.mark.parametrize(
    ("overrides", "lane", "code"),
    [
        (
            {"privacy_account": Account(delta_spent=1e-4)},
            "privacy",
            "privacy_budget_exceeded",
        ),
        (
            {"memorization": Memorization(blocked=True)},
            "privacy",
            "memorization_detected",
        ),
        (
            {"device_evidence": (Device(recall_drop=0.05),)},
            "device",
            "device_recall_drop_exceeded",
        ),
    ],
)
def test_verified_violations_reject(
    overrides: dict[str, Any], lane: str, code: str
) -> None:
    decision = _approved(**overrides)

    assert decision.outcome is PromotionOutcome.REJECT
    assert _lanes(decision)[lane] == "fail"
    assert f"{lane}.{code}" in decision.reason_codes


def test_one_site_below_a_floor_rejects_despite_good_aggregates() -> None:
    sealed = _sealed({2: {RECALL: 0.7}})
    decision = _approved(sealed_results=sealed, drift_report=_drift(sealed))

    assert decision.outcome is PromotionOutcome.REJECT
    privacy = decision.lane(PromotionLane.PRIVACY)
    assert privacy.status is LaneStatus.FAIL
    assert privacy.reason_codes == ("drift_rollback", "metric_below_floor")
    assert _lanes(decision)["utility"] == "pass"
    assert _lanes(decision)["language"] == "pass"


def test_utility_drift_reports_in_its_own_lane() -> None:
    sealed = _sealed({0: {UTILITY: 0.825}})
    drift = _drift(sealed)
    assert drift.action is DriftAction.REVIEW

    decision = _approved(sealed_results=sealed, drift_report=drift)

    assert decision.outcome is PromotionOutcome.HOLD
    assert decision.lane(PromotionLane.UTILITY).reason_codes == ("drift_review",)
    assert _lanes(decision)["privacy"] == "pass"


def test_suppressed_language_slice_holds_the_language_lane() -> None:
    sealed = _sealed(applicable={RECALL_DE: 30})
    decision = _approved(sealed_results=sealed, drift_report=_drift(sealed))

    assert decision.outcome is PromotionOutcome.HOLD
    language = decision.lane(PromotionLane.LANGUAGE)
    assert language.status is LaneStatus.HOLD
    assert "metric_suppressed" in language.reason_codes


@pytest.mark.parametrize(
    ("overrides", "lane", "code"),
    [
        ({"privacy_account": None}, "privacy", "privacy_account_missing"),
        (
            {"privacy_account": Account(ok=False)},
            "privacy",
            "privacy_account_unverified",
        ),
        (
            {"privacy_account": Account(subject_digest=OTHER_MODEL)},
            "privacy",
            "privacy_account_subject_mismatch",
        ),
        (
            {"privacy_account": Account(eligible=False)},
            "privacy",
            "privacy_account_ineligible",
        ),
        (
            {"privacy_account": Account(eligible=1)},
            "privacy",
            "privacy_account_ineligible",
        ),
        (
            {"privacy_account": AccountWithoutEligibility()},
            "privacy",
            "privacy_account_ineligible",
        ),
        ({"memorization": None}, "privacy", "memorization_missing"),
        ({"device_evidence": ()}, "device", "device_evidence_missing"),
        ({"drift_report": None}, "assurance", "drift_report_missing"),
        ({"sealed_results": SEALED[:1]}, "assurance", "insufficient_sealed_sites"),
        (
            {"assurance_evidence": (Evidence("license"),)},
            "assurance",
            "checkpoint_lineage_missing",
        ),
        (
            {
                "assurance_evidence": tuple(
                    Evidence(kind, ok=kind != "consent")
                    for kind in DEFAULT_REQUIRED_ASSURANCE_KINDS
                )
            },
            "assurance",
            "consent_unverified",
        ),
        (
            {
                "assurance_evidence": tuple(
                    Evidence(kind)
                    for kind in (*DEFAULT_REQUIRED_ASSURANCE_KINDS, "unlisted_kind")
                )
            },
            "assurance",
            "unexpected_assurance_evidence",
        ),
        (
            {
                "assurance_evidence": tuple(
                    Exploding(kind) for kind in DEFAULT_REQUIRED_ASSURANCE_KINDS
                )
            },
            "assurance",
            "round_evidence_unverified",
        ),
    ],
)
def test_missing_or_unverifiable_evidence_holds(
    overrides: dict[str, Any], lane: str, code: str
) -> None:
    decision = _approved(**overrides)

    assert decision.outcome is PromotionOutcome.HOLD
    assert _lanes(decision)[lane] == "hold"
    assert f"{lane}.{code}" in decision.reason_codes
    _assert_value_free(decision.to_dict())


def test_sealed_results_must_verify_and_name_the_candidate() -> None:
    tampered = replace(SEALED[0], result_digest="sha256:" + "0" * 64)
    other = sealed_result(SITES[1], values=VALUES, model_digest=OTHER_MODEL)

    decision = _approved(sealed_results=[tampered, other, SEALED[2]])

    reasons = decision.lane(PromotionLane.ASSURANCE).reason_codes
    assert "sealed_result_unverified" in reasons
    assert "sealed_result_subject_mismatch" in reasons
    assert "insufficient_sealed_sites" in reasons
    assert decision.outcome is PromotionOutcome.HOLD


def test_drift_report_must_verify_and_name_the_candidate() -> None:
    forged = replace(DRIFT, action=DriftAction.PROCEED, findings=())
    tampered = _approved(drift_report=forged)
    assert "assurance.drift_report_unverified" in tampered.reason_codes

    elsewhere = _sealed(model_digest=OTHER_MODEL)
    mismatched = _approved(drift_report=_drift(elsewhere))
    assert "assurance.drift_report_subject_mismatch" in mismatched.reason_codes


def test_drift_report_must_cover_every_sealed_result_the_gate_uses() -> None:
    partial = _approved(drift_report=_drift(SEALED[:2]))

    assert partial.outcome is PromotionOutcome.HOLD
    assert _lanes(partial)["assurance"] == "hold"
    assert "assurance.drift_report_results_mismatch" in partial.reason_codes

    covered = _approved(sealed_results=SEALED[:2], drift_report=DRIFT)
    assert "assurance.drift_report_results_mismatch" not in covered.reason_codes


def test_device_lane_is_reported_as_not_required_when_no_profile_is() -> None:
    policy = replace(POLICY, required_device_profiles=())
    decision = _approved(policy=policy, device_evidence=())

    assert decision.outcome is PromotionOutcome.PROMOTE
    assert _lanes(decision)["device"] == "not_required"


def test_signed_decisions_verify_and_tampering_is_detected() -> None:
    gate = _decide(signer=AUTHORITY_KEY).gate_digest
    decision = _decide(approval=Approval(gate), signer=AUTHORITY_KEY)

    assert verify_private_model_promotion_decision(
        decision, candidate_digest=CANDIDATE_MODEL, verifier=AUTHORITY_KEY
    ).valid

    unsigned = replace(decision, signature=None)
    assert verify_private_model_promotion_decision(
        unsigned, verifier=AUTHORITY_KEY
    ).reason_codes == (REASON_SIGNATURE_MISSING,)

    forged = replace(decision, signature=KEYRING_SIGNATURE)
    assert verify_private_model_promotion_decision(
        forged, verifier=AUTHORITY_KEY
    ).reason_codes == (REASON_SIGNATURE_INVALID,)

    held = decision.to_dict()
    held["outcome"] = "promote" if not decision.promoted else "reject"
    assert verify_private_model_promotion_decision(held).reason_codes == (
        REASON_DECISION_ID_MISMATCH,
    )
    assert verify_private_model_promotion_decision(
        decision, candidate_digest=OTHER_MODEL
    ).reason_codes == (REASON_CANDIDATE_MISMATCH,)
    assert verify_private_model_promotion_decision(
        {"outcome": "promote"}
    ).reason_codes == (REASON_INVALID_DECISION,)


KEYRING_SIGNATURE = SITES[0].key.sign(b"unrelated payload")


@pytest.mark.parametrize(
    "case", FORBIDDEN_FIELD_CASES, ids=[c.reason_code for c in FORBIDDEN_FIELD_CASES]
)
def test_decision_parser_rejects_each_forbidden_field(case: ForbiddenFieldCase) -> None:
    payload = _approved().to_dict()
    original = copy.deepcopy(payload)
    payload[case.field] = copy.deepcopy(case.value)

    with pytest.raises(PrivateModelPromotionError) as error:
        PrivateModelPromotionDecision.from_dict(payload)

    assert error.value.code == "invalid_decision_fields"
    if case.marker is not None:
        assert case.marker not in str(error.value)
    del payload[case.field]
    assert PrivateModelPromotionDecision.from_dict(payload).to_dict() == original


def test_memorization_report_adapter_feeds_the_privacy_lane() -> None:
    reference = fingerprint_reference(
        "protected-001",
        "Patient reports severe chest pain radiating to the left arm since morning.",
    )
    clean = audit_synthetic_memorization(
        {"candidate-001": "Routine annual review; blood pressure within limits."},
        (reference,),
    )
    leaked = audit_synthetic_memorization(
        {
            "candidate-001": (
                "Patient reports severe chest pain radiating to the left arm "
                "since morning."
            )
        },
        (reference,),
    )

    passing = _approved(
        memorization=memorization_evidence_from_report(
            clean, subject_digest=CANDIDATE_MODEL
        )
    )
    blocked = _approved(
        memorization=memorization_evidence_from_report(
            leaked, subject_digest=CANDIDATE_MODEL
        )
    )

    assert passing.outcome is PromotionOutcome.PROMOTE
    assert blocked.outcome is PromotionOutcome.REJECT
    assert "privacy.memorization_detected" in blocked.reason_codes
    with pytest.raises(PrivateModelPromotionError):
        memorization_evidence_from_report(
            {"verdict": "clear"}, subject_digest=CANDIDATE_MODEL
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"metric_floors": ()},
        {"metric_floors": (PromotionMetricFloor(UTILITY, PromotionLane.UTILITY, 0.7),)},
        {"epsilon_budget": 0.0},
        {"delta_budget": 1.0},
        {"minimum_sealed_sites": 0},
        {"required_assurance_kinds": ()},
        {"max_device_recall_drop": -0.1},
    ],
)
def test_malformed_policies_are_rejected(kwargs: dict[str, Any]) -> None:
    values: dict[str, Any] = {
        "metric_floors": POLICY.metric_floors,
        "epsilon_budget": 8.0,
        "delta_budget": 1e-6,
    }
    values.update(kwargs)
    with pytest.raises(PrivateModelPromotionError):
        PrivateModelPromotionPolicy(**values)


def test_metric_floors_cannot_sit_in_device_or_assurance_lanes() -> None:
    with pytest.raises(PrivateModelPromotionError):
        PromotionMetricFloor(RECALL, PromotionLane.DEVICE, 0.9)


def test_structurally_unusable_inputs_raise_codes() -> None:
    with pytest.raises(PrivateModelPromotionError) as error:
        _decide(candidate_digest=MARKER)
    assert error.value.code == "invalid_candidate_digest"
    assert MARKER not in str(error.value)
    with pytest.raises(PrivateModelPromotionError) as error:
        _decide(sealed_results=[{"metrics": []}])
    assert error.value.code == "invalid_sealed_results"


def test_promotion_error_is_rooted_and_keeps_its_code() -> None:
    import pickle

    from openmed.core.errors import OpenMedError

    error = PrivateModelPromotionError("invalid_policy")
    restored = pickle.loads(pickle.dumps(error))

    assert isinstance(error, OpenMedError) and isinstance(error, ValueError)
    assert restored.code == "invalid_policy"
    assert str(restored) == "private model promotion input rejected: invalid_policy"


# The candidate digest is the one canonical definition ---------------------------


@pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)
def test_one_decision_authorizes_publication_and_materialization(tmp_path) -> None:
    from openmed.core.hf_publish import (
        HfPublishError,
        private_learning_candidate_digest,
        require_private_learning_promotion,
    )
    from openmed.core.repro_hash import (
        build_private_learning_provenance,
        build_training_provenance,
        write_training_provenance,
    )
    from openmed.eval.private_model_promotion import checkpoint_lineage_evidence
    from openmed.training.federated.adapter_materializer import (
        FederatedAdapterMaterializationError,
        FederatedAdapterMaterializer,
    )
    from openmed.training.federated.candidate_digest import (
        CANDIDATE_ADAPTER_FILENAME,
        adapter_candidate_digest,
        candidate_digest,
    )
    from openmed.training.federated.local_trainer import (
        FederatedAdapterTensor,
        decode_adapter_delta,
        encode_adapter_delta,
    )
    from tests.fixtures.federated_round_manifests import (
        SYNTHETIC_MODEL_DIGEST,
        synthetic_round_manifest,
    )
    from tests.fixtures.private_model_promotion import (
        AUTHORITY_KEY,
        promote_decision,
    )

    manifest = synthetic_round_manifest()
    adapter = encode_adapter_delta(
        {
            item.name: FederatedAdapterTensor.from_values(
                item.shape, item.dtype, [0.0] * item.element_count
            )
            for item in manifest.update_policy.parameters
        }
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / CANDIDATE_ADAPTER_FILENAME).write_bytes(adapter)
    candidate = candidate_digest(checkpoint)
    assert candidate == adapter_candidate_digest(adapter)
    assert candidate == private_learning_candidate_digest(checkpoint)

    # The released adapter's lineage: its ancestry digest is both the
    # decision's lineage evidence and the provenance's round lineage.
    lineage = _lineage(candidate)
    evidence = checkpoint_lineage_evidence(lineage, candidate_digest=candidate)
    decision = promote_decision(candidate, lineage_digest=evidence.evidence_digest)
    assert verify_private_model_promotion_decision(
        decision, candidate_digest=candidate, verifier=AUTHORITY_KEY
    ).valid

    def provenance(decision_id):
        return build_training_provenance(
            rng_seeds={"python": 1},
            data_manifest_hash="sha256:" + "2" * 64,
            recipe_config_hash="sha256:" + "3" * 64,
            env_lock_digest="sha256:" + "4" * 64,
            base_model="OpenMed/example-base",
            base_model_revision="main",
            git_sha="0" * 40,
            private_learning=build_private_learning_provenance(
                round_lineage_digest=lineage.ancestry_digest(candidate),
                promotion_decision_digest=decision_id,
            ),
        )

    write_training_provenance(checkpoint, provenance(decision.decision_id))
    (checkpoint / "README.md").write_text("rendered after the decision")
    assert require_private_learning_promotion(
        checkpoint, promotion_decision=decision, promotion_authority=AUTHORITY_KEY
    )
    materializer = FederatedAdapterMaterializer(
        root=tmp_path / "site",
        base_model_digest=SYNTHETIC_MODEL_DIGEST,
        reader=decode_adapter_delta,
    )
    receipt = materializer.apply(adapter, manifest=manifest, decision=decision)
    assert receipt.candidate_digest == candidate

    # Negative control: one changed byte is another candidate everywhere.
    changed = adapter[:-1] + bytes([adapter[-1] ^ 0x01])
    (checkpoint / CANDIDATE_ADAPTER_FILENAME).write_bytes(changed)
    with pytest.raises(HfPublishError, match="private_learning_candidate_mismatch"):
        require_private_learning_promotion(
            checkpoint, promotion_decision=decision, promotion_authority=AUTHORITY_KEY
        )
    with pytest.raises(FederatedAdapterMaterializationError) as caught:
        FederatedAdapterMaterializer(
            root=tmp_path / "other-site",
            base_model_digest=SYNTHETIC_MODEL_DIGEST,
            reader=decode_adapter_delta,
        ).apply(changed, manifest=manifest, decision=decision)
    assert caught.value.code == "candidate_digest_mismatch"
    assert not verify_private_model_promotion_decision(
        decision, candidate_digest=candidate_digest(checkpoint)
    ).valid


# DP release eligibility -----------------------------------------------------------


def _account(*releases: Release, **changes: Any):
    from openmed.eval.private_model_promotion import privacy_account_from_dp_releases

    values: dict[str, Any] = {
        "report_digest": _digest("accountant-report"),
        "epsilon_spent": 3.0,
        "delta_spent": 1e-6,
        "releases": releases,
        "subject_digest": CANDIDATE_MODEL,
    }
    values.update(changes)
    return privacy_account_from_dp_releases(**values)


def test_an_account_over_eligible_releases_promotes() -> None:
    account = _account(Release("round-1"), Release("round-2"))

    assert account.eligible is True
    assert account.verify() is True
    assert account.evidence_kind == "privacy_account"
    assert _approved(privacy_account=account).outcome is PromotionOutcome.PROMOTE


@pytest.mark.parametrize(
    "releases",
    [
        (Release("round-1"), Release("seeded", False, ("test_randomness",))),
        (Release("seeded", False, ("test_randomness",)),),
        (),
    ],
    ids=["one_ineligible", "test_randomness", "no_release"],
)
def test_ineligible_or_missing_dp_releases_hold_the_candidate(releases) -> None:
    account = _account(*releases)
    decision = _approved(privacy_account=account)

    assert account.eligible is False
    assert decision.outcome is PromotionOutcome.HOLD
    assert _lanes(decision)["privacy"] == "hold"
    assert decision.reason_codes == ("privacy.privacy_account_ineligible",)


def test_the_account_digest_binds_the_report_and_every_release() -> None:
    base = _account(Release("round-1"))

    assert _account(Release("round-1")).evidence_digest == base.evidence_digest
    for other in (
        _account(Release("round-2")),
        _account(Release("round-1"), Release("round-2")),
        _account(Release("round-1"), report_digest=_digest("other-report")),
        _account(Release("round-1"), epsilon_spent=3.5),
        _account(Release("round-1"), subject_digest=OTHER_MODEL),
    ):
        assert other.evidence_digest != base.evidence_digest
    assert (
        _account(Release("a"), Release("b")).evidence_digest
        == _account(Release("b"), Release("a")).evidence_digest
    )


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"report_digest": MARKER}, "invalid_privacy_account"),
        ({"subject_digest": MARKER}, "invalid_privacy_account"),
        ({"epsilon_spent": float("nan")}, "invalid_privacy_account"),
        ({"delta_spent": -1e-6}, "invalid_privacy_account"),
        ({"releases": "round-1"}, "invalid_dp_release"),
        ({"releases": (Release(eligible=1),)}, "invalid_dp_release"),
        ({"releases": (object(),)}, "invalid_dp_release"),
    ],
)
def test_malformed_accounts_are_refused_value_free(changes, code) -> None:
    with pytest.raises(PrivateModelPromotionError) as caught:
        _account(**changes)
    assert caught.value.code == code
    assert MARKER not in str(caught.value)
    assert caught.value.__cause__ is None


def test_federated_dp_evidence_has_the_release_shape() -> None:
    from dataclasses import fields

    from openmed.training.federated.dp_mechanism import FederatedDpEvidence

    names = {item.name for item in fields(FederatedDpEvidence)}
    assert {"eligible", "ineligibility_reasons"} <= names
    assert isinstance(FederatedDpEvidence.digest, property)


# Checkpoint lineage evidence -------------------------------------------------------


def _lineage(candidate: str = CANDIDATE_MODEL):
    from openmed.training.federated.checkpoint_lineage import (
        CheckpointLineageGraph,
        CheckpointLineageNode,
    )

    base, manifest, aggregate = (_digest(label) for label in ("base", "m", "a"))
    return CheckpointLineageGraph(
        [
            CheckpointLineageNode(base, "base_model"),
            CheckpointLineageNode(manifest, "round_manifest", (base,)),
            CheckpointLineageNode(aggregate, "aggregate", (manifest,)),
            CheckpointLineageNode(candidate, "released_adapter", (aggregate,)),
        ]
    )


def test_lineage_evidence_is_the_candidates_ancestry_digest() -> None:
    from openmed.core.repro_hash import build_private_learning_provenance
    from openmed.eval.private_model_promotion import checkpoint_lineage_evidence

    graph = _lineage()
    evidence = checkpoint_lineage_evidence(graph, candidate_digest=CANDIDATE_MODEL)

    assert evidence.evidence_kind == "checkpoint_lineage"
    assert evidence.subject_digest == CANDIDATE_MODEL
    assert evidence.evidence_digest == graph.ancestry_digest(CANDIDATE_MODEL)
    assert evidence.verify() is True
    # The publication provenance records the same reference.
    block = build_private_learning_provenance(
        round_lineage_digest=evidence.evidence_digest,
        promotion_decision_digest=None,
    )
    assert block["round_lineage_digest"] == evidence.evidence_digest
    assurance = tuple(
        evidence if kind == "checkpoint_lineage" else Evidence(kind)
        for kind in DEFAULT_REQUIRED_ASSURANCE_KINDS
    )
    decision = _approved(assurance_evidence=assurance)
    assert decision.outcome is PromotionOutcome.PROMOTE
    assert evidence.evidence_digest in decision.evidence_digests


def test_lineage_of_another_candidate_holds() -> None:
    from openmed.eval.private_model_promotion import checkpoint_lineage_evidence

    evidence = checkpoint_lineage_evidence(
        _lineage(OTHER_MODEL), candidate_digest=OTHER_MODEL
    )
    assurance = tuple(
        evidence if kind == "checkpoint_lineage" else Evidence(kind)
        for kind in DEFAULT_REQUIRED_ASSURANCE_KINDS
    )
    decision = _approved(assurance_evidence=assurance)
    assert decision.outcome is PromotionOutcome.HOLD
    assert "assurance.checkpoint_lineage_subject_mismatch" in decision.reason_codes


class _BrokenGraph:
    @property
    def nodes(self):
        raise RuntimeError(MARKER)


@pytest.mark.parametrize(
    ("graph", "candidate", "code"),
    [
        (_lineage(), OTHER_MODEL, "invalid_checkpoint_lineage"),
        (_lineage(), _digest("a"), "invalid_checkpoint_lineage"),
        (_lineage(), _digest("base"), "invalid_checkpoint_lineage"),
        (_BrokenGraph(), CANDIDATE_MODEL, "invalid_checkpoint_lineage"),
        (object(), CANDIDATE_MODEL, "invalid_checkpoint_lineage"),
        (_lineage(), MARKER, "invalid_candidate_digest"),
    ],
)
def test_lineage_evidence_needs_the_released_adapter_node(graph, candidate, code):
    from openmed.eval.private_model_promotion import checkpoint_lineage_evidence

    with pytest.raises(PrivateModelPromotionError) as caught:
        checkpoint_lineage_evidence(graph, candidate_digest=candidate)
    assert caught.value.code == code
    assert MARKER not in str(caught.value)
    assert caught.value.__cause__ is None
