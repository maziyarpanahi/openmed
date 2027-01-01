"""Fail-closed promotion gate for privately improved models.

A model trained across sites must not ship because the federated objective
improved. This module combines the privacy account, direct-identifier recall,
synthetic memorization, cross-site drift, checkpoint lineage, license, signed
round evidence, environment, consent and policy evidence into one explicit,
digest-identified decision record.

Results are published in five separate lanes (privacy, utility, language,
device, assurance). Every check is non-compensable: there is no aggregate
score, so no lane can hide a failed safety check in another.

* A lane **fails** when verified evidence shows a violation. Any failed lane
  rejects the candidate.
* A lane **holds** when evidence is missing, unverifiable, bound to another
  model, suppressed, or needs review. Any held lane holds the candidate.
* A candidate is promoted only when every lane passes **and** an explicit,
  verified approval binds to the exact gate digest that was assessed.

The decision never publishes anything and grants no publication authority by
itself; publication paths check the decision record.

The candidate is named by its canonical candidate digest from
:mod:`openmed.training.federated.candidate_digest`: a tree digest of the
checkpoint without its model card, datasheet and training provenance. The
Hub publication gate and site adapter materialization recompute exactly that
digest, so one decision is about the same bytes everywhere. Every piece of
evidence must be bound to it. Sealed results come from
:mod:`openmed.eval.sealed_federated_client` and drift from
:mod:`openmed.eval.cross_site_drift`; every other input is consumed through a
small protocol so the real implementations plug in without this module
importing them. The gate is deterministic and performs no network request.
Decision records carry codes and digests only.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, Protocol, runtime_checkable

from openmed.core.errors import LegacyRootedError
from openmed.eval.cross_site_drift import (
    CrossSiteDriftReport,
    DriftAction,
    DriftDirection,
    verify_cross_site_drift_report,
)
from openmed.eval.sealed_federated_client import (
    SealedEvaluationResult,
    SealedSignature,
    SealedSignatureVerifier,
    SealedSigner,
    verify_sealed_evaluation_result,
)
from openmed.training.federated_metrics import (
    FederatedParticipantCountBand,
    FederatedUncertaintyMethod,
)

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

PRIVATE_MODEL_PROMOTION_POLICY_SCHEMA_VERSION: Final = (
    "openmed.eval.private_model_promotion.policy.v1"
)
PRIVATE_MODEL_PROMOTION_DECISION_SCHEMA_VERSION: Final = (
    "openmed.eval.private_model_promotion.decision.v1"
)
PRIVATE_MODEL_PROMOTION_VERIFICATION_SCHEMA_VERSION: Final = (
    "openmed.eval.private_model_promotion.verification.v1"
)
DEFAULT_REQUIRED_ASSURANCE_KINDS: Final = (
    "checkpoint_lineage",
    "consent",
    "environment_lock",
    "license",
    "policy_receipt",
    "round_evidence",
)

REASON_APPROVAL_REQUIRED: Final = "approval_required"
REASON_APPROVAL_INVALID: Final = "approval_invalid"
REASON_APPROVAL_MISMATCH: Final = "approval_mismatch"
REASON_VALID: Final = "valid"
REASON_INVALID_DECISION: Final = "invalid_decision"
REASON_DECISION_ID_MISMATCH: Final = "decision_id_mismatch"
REASON_CANDIDATE_MISMATCH: Final = "candidate_mismatch"
REASON_SIGNATURE_MISSING: Final = "signature_missing"
REASON_SIGNATURE_INVALID: Final = "signature_invalid"

_DECISION_SIGNING_DOMAIN: Final = b"openmed.eval.private_model_promotion.decision.v1\0"
_PRIVACY_ACCOUNT_KIND: Final = "openmed.eval.private_model_promotion.privacy_account.v1"
_SHA256_RE: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_METRIC_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_KIND_RE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_PROFILE_RE: Final = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
_REASON_RE: Final = re.compile(r"[a-z][a-z0-9_.]{0,127}\Z")
_DECISION_FIELDS: Final = frozenset(
    {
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
)
_LANE_FIELDS: Final = frozenset({"lane", "reason_codes", "status"})


class PromotionOutcome(str, Enum):
    """Closed promotion outcomes."""

    PROMOTE = "promote"
    HOLD = "hold"
    REJECT = "reject"


class PromotionLane(str, Enum):
    """Separately published result lanes, in report order."""

    PRIVACY = "privacy"
    UTILITY = "utility"
    LANGUAGE = "language"
    DEVICE = "device"
    ASSURANCE = "assurance"


class LaneStatus(str, Enum):
    """Outcome of one lane."""

    PASS = "pass"
    FAIL = "fail"
    HOLD = "hold"
    NOT_REQUIRED = "not_required"


class PrivateModelPromotionError(ValueError, LegacyRootedError):
    """Raised with a closed code when promotion inputs are unusable.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable code; the message never carries input values.
    """

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"private model promotion input rejected: {code}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code,))


@runtime_checkable
class PromotionEvidence(Protocol):
    """Digest-identified evidence bound to one candidate model."""

    @property
    def evidence_kind(self) -> str:
        """Closed evidence kind, for example ``checkpoint_lineage``."""
        ...

    @property
    def evidence_digest(self) -> str:
        """Digest of the evidence document."""
        ...

    @property
    def subject_digest(self) -> str:
        """Digest of the model the evidence is about."""
        ...

    def verify(self) -> bool:
        """Verify signatures, revocation and integrity offline."""
        ...


@runtime_checkable
class PrivacyAccountEvidence(PromotionEvidence, Protocol):
    """A verified privacy account for the candidate's training run."""

    @property
    def epsilon_spent(self) -> float:
        """Total epsilon spent by the run."""
        ...

    @property
    def delta_spent(self) -> float:
        """Total delta spent by the run."""
        ...

    @property
    def eligible(self) -> bool:
        """Whether the differential-privacy evidence behind the account counts.

        ``True`` only when every DP release the account charged was marked
        eligible by its mechanism; a release that used test randomness never
        is. Anything but ``True`` holds the candidate.
        """
        ...


@runtime_checkable
class DpReleaseEvidence(Protocol):
    """Evidence of one differentially private release.

    ``FederatedDpEvidence`` from :mod:`openmed.training.federated.dp_mechanism`
    (#3686) has this shape.
    """

    @property
    def digest(self) -> str:
        """Digest of the release evidence."""
        ...

    @property
    def eligible(self) -> bool:
        """Whether the release may be used as privacy evidence."""
        ...

    @property
    def ineligibility_reasons(self) -> tuple[str, ...]:
        """Sorted reason codes when the release is not eligible."""
        ...


@runtime_checkable
class MemorizationEvidence(PromotionEvidence, Protocol):
    """A memorization audit outcome for the candidate."""

    @property
    def blocked(self) -> bool:
        """Whether a blocking memorization signal fired."""
        ...


@runtime_checkable
class DeviceEvidence(PromotionEvidence, Protocol):
    """On-device or quantized evaluation evidence for one device profile."""

    @property
    def device_profile(self) -> str:
        """Public device-profile identifier."""
        ...

    @property
    def recall_drop(self) -> float:
        """Conservative direct-identifier recall drop against the reference."""
        ...


@runtime_checkable
class PromotionApproval(Protocol):
    """An explicit human approval bound to one assessed gate digest."""

    @property
    def approval_digest(self) -> str:
        """Digest of the approval record."""
        ...

    @property
    def subject_digest(self) -> str:
        """Candidate digest the approver reviewed."""
        ...

    @property
    def gate_digest(self) -> str:
        """Gate digest the approver reviewed."""
        ...

    def verify(self) -> bool:
        """Verify the approver's signature and authority offline."""
        ...


@dataclass(frozen=True, slots=True)
class PromotionMetricFloor:
    """A per-site floor on one sealed metric, checked on the conservative bound.

    Attributes:
        metric_id: Sealed metric identifier.
        lane: Lane the metric reports in: privacy, utility or language.
        floor: Threshold the conservative interval bound must meet.
        direction: ``higher_is_better`` checks the lower bound against the
            floor; ``lower_is_better`` checks the upper bound.
    """

    metric_id: str
    lane: PromotionLane
    floor: float
    direction: DriftDirection = DriftDirection.HIGHER_IS_BETTER

    def __post_init__(self) -> None:
        if type(self.metric_id) is not str or not _METRIC_RE.fullmatch(self.metric_id):
            raise PrivateModelPromotionError("invalid_metric_floor")
        if self.lane not in (
            PromotionLane.PRIVACY,
            PromotionLane.UTILITY,
            PromotionLane.LANGUAGE,
        ):
            raise PrivateModelPromotionError("invalid_metric_floor")
        if not isinstance(self.direction, DriftDirection):
            raise PrivateModelPromotionError("invalid_metric_floor")
        if _finite(self.floor) is None:
            raise PrivateModelPromotionError("invalid_metric_floor")
        object.__setattr__(self, "floor", float(self.floor))

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical floor mapping."""
        return {
            "direction": self.direction.value,
            "floor": self.floor,
            "lane": self.lane.value,
            "metric_id": self.metric_id,
        }


@dataclass(frozen=True, slots=True)
class PrivateModelPromotionPolicy:
    """Non-compensable promotion criteria.

    Attributes:
        metric_floors: Per-site floors on sealed metrics, unique by metric.
        epsilon_budget: Largest acceptable total epsilon.
        delta_budget: Largest acceptable total delta.
        minimum_sealed_sites: Fewest verified sealed site results required.
        required_device_profiles: Device profiles that need evidence.
        max_device_recall_drop: Largest acceptable on-device recall drop.
        required_assurance_kinds: Assurance evidence kinds that must verify.
        schema_version: Policy schema version.
    """

    metric_floors: tuple[PromotionMetricFloor, ...]
    epsilon_budget: float
    delta_budget: float
    minimum_sealed_sites: int = 2
    required_device_profiles: tuple[str, ...] = ()
    max_device_recall_drop: float = 0.0
    required_assurance_kinds: tuple[str, ...] = DEFAULT_REQUIRED_ASSURANCE_KINDS
    schema_version: str = PRIVATE_MODEL_PROMOTION_POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PRIVATE_MODEL_PROMOTION_POLICY_SCHEMA_VERSION:
            raise PrivateModelPromotionError("unsupported_policy_schema")
        floors = tuple(self.metric_floors)
        if not floors or not all(isinstance(f, PromotionMetricFloor) for f in floors):
            raise PrivateModelPromotionError("invalid_policy_floors")
        identifiers = [floor.metric_id for floor in floors]
        if len(set(identifiers)) != len(identifiers):
            raise PrivateModelPromotionError("duplicate_policy_floor")
        if not any(floor.lane is PromotionLane.PRIVACY for floor in floors):
            raise PrivateModelPromotionError("privacy_floor_required")
        epsilon = _finite(self.epsilon_budget)
        delta = _finite(self.delta_budget)
        if epsilon is None or epsilon <= 0 or delta is None or not 0 <= delta < 1:
            raise PrivateModelPromotionError("invalid_privacy_budget")
        if type(self.minimum_sealed_sites) is not int or self.minimum_sealed_sites < 1:
            raise PrivateModelPromotionError("invalid_minimum_sealed_sites")
        profiles = tuple(sorted(set(self.required_device_profiles)))
        if not all(_matches(_PROFILE_RE, item) for item in profiles):
            raise PrivateModelPromotionError("invalid_device_profile")
        drop = _finite(self.max_device_recall_drop)
        if drop is None or drop < 0:
            raise PrivateModelPromotionError("invalid_device_recall_drop")
        kinds = tuple(sorted(set(self.required_assurance_kinds)))
        if not kinds or not all(_matches(_KIND_RE, kind) for kind in kinds):
            raise PrivateModelPromotionError("invalid_assurance_kinds")
        object.__setattr__(
            self, "metric_floors", tuple(sorted(floors, key=lambda f: f.metric_id))
        )
        object.__setattr__(self, "epsilon_budget", float(epsilon))
        object.__setattr__(self, "delta_budget", float(delta))
        object.__setattr__(self, "required_device_profiles", profiles)
        object.__setattr__(self, "max_device_recall_drop", float(drop))
        object.__setattr__(self, "required_assurance_kinds", kinds)

    @property
    def policy_digest(self) -> str:
        """Digest of the canonical policy mapping."""
        return _digest_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical policy mapping."""
        return {
            "delta_budget": self.delta_budget,
            "epsilon_budget": self.epsilon_budget,
            "max_device_recall_drop": self.max_device_recall_drop,
            "metric_floors": [floor.to_dict() for floor in self.metric_floors],
            "minimum_sealed_sites": self.minimum_sealed_sites,
            "required_assurance_kinds": list(self.required_assurance_kinds),
            "required_device_profiles": list(self.required_device_profiles),
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True, slots=True)
class LaneResult:
    """The separately published outcome of one lane.

    Attributes:
        lane: Lane identifier.
        status: Lane outcome.
        reason_codes: Sorted codes explaining a non-passing lane.
    """

    lane: PromotionLane
    status: LaneStatus
    reason_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical lane mapping."""
        return {
            "lane": self.lane.value,
            "reason_codes": list(self.reason_codes),
            "status": self.status.value,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> LaneResult:
        """Parse a closed lane mapping."""
        if type(payload) is not dict or set(payload) != _LANE_FIELDS:
            raise PrivateModelPromotionError("invalid_decision_fields")
        try:
            lane = PromotionLane(payload["lane"])
            status = LaneStatus(payload["status"])
        except (TypeError, ValueError):
            raise PrivateModelPromotionError("invalid_decision_fields") from None
        return cls(lane, status, _reason_tuple(payload["reason_codes"]))


@dataclass(frozen=True, slots=True)
class PrivateModelPromotionDecision:
    """Stable, digest-identified promotion decision record.

    Downstream publication checks match ``candidate_digest`` and require
    ``outcome == "promote"``; they recompute ``decision_id`` with
    :func:`verify_private_model_promotion_decision`.

    Attributes:
        decision_id: Digest of every other field except ``signature``.
        candidate_digest: Canonical candidate digest of the checkpoint, from
            :func:`openmed.training.federated.candidate_digest.candidate_digest`.
        outcome: ``promote``, ``hold`` or ``reject``.
        reason_codes: Sorted, lane-prefixed codes plus approval codes.
        policy_digest: Digest of the promotion policy.
        gate_digest: Digest of the candidate, policy, lane results and every
            input digest; an approval must bind to it.
        lanes: Privacy, utility, language, device and assurance results.
        sealed_result_digests: Sorted digests of the sealed site results.
        drift_report_digest: Digest of the cross-site drift report, if any.
        evidence_digests: Sorted digests of every other evidence input.
        approval_digest: Digest of the bound approval, if any.
        signature: Optional decision-authority signature.
        schema_version: Decision schema version.
    """

    decision_id: str
    candidate_digest: str
    outcome: PromotionOutcome
    reason_codes: tuple[str, ...]
    policy_digest: str
    gate_digest: str
    lanes: tuple[LaneResult, ...]
    sealed_result_digests: tuple[str, ...]
    drift_report_digest: str | None
    evidence_digests: tuple[str, ...]
    approval_digest: str | None
    signature: SealedSignature | None = None
    schema_version: str = PRIVATE_MODEL_PROMOTION_DECISION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PRIVATE_MODEL_PROMOTION_DECISION_SCHEMA_VERSION:
            raise PrivateModelPromotionError("unsupported_decision_schema")
        for value in (
            self.decision_id,
            self.candidate_digest,
            self.policy_digest,
            self.gate_digest,
        ):
            if not _is_sha256(value):
                raise PrivateModelPromotionError("invalid_decision_digest")
        for value in (self.drift_report_digest, self.approval_digest):
            if value is not None and not _is_sha256(value):
                raise PrivateModelPromotionError("invalid_decision_digest")
        for values in (self.sealed_result_digests, self.evidence_digests):
            if list(values) != sorted(set(values)) or not all(
                _is_sha256(item) for item in values
            ):
                raise PrivateModelPromotionError("invalid_decision_digest")
        if not isinstance(self.outcome, PromotionOutcome):
            raise PrivateModelPromotionError("invalid_decision_outcome")
        lanes = tuple(self.lanes)
        if tuple(lane.lane for lane in lanes) != tuple(PromotionLane) or not all(
            isinstance(lane, LaneResult) for lane in lanes
        ):
            raise PrivateModelPromotionError("invalid_decision_lanes")
        if self.signature is not None and not isinstance(
            self.signature, SealedSignature
        ):
            raise PrivateModelPromotionError("invalid_decision_signature")
        object.__setattr__(self, "reason_codes", _reason_tuple(self.reason_codes))
        object.__setattr__(self, "lanes", lanes)
        object.__setattr__(
            self, "sealed_result_digests", tuple(self.sealed_result_digests)
        )
        object.__setattr__(self, "evidence_digests", tuple(self.evidence_digests))

    @property
    def promoted(self) -> bool:
        """Whether the outcome is ``promote``."""
        return self.outcome is PromotionOutcome.PROMOTE

    def lane(self, lane: PromotionLane) -> LaneResult:
        """Return the result for one lane."""
        return next(item for item in self.lanes if item.lane is lane)

    def unsigned_dict(self) -> dict[str, Any]:
        """Return the mapping covered by ``decision_id``."""
        return {
            "approval_digest": self.approval_digest,
            "candidate_digest": self.candidate_digest,
            "drift_report_digest": self.drift_report_digest,
            "evidence_digests": list(self.evidence_digests),
            "gate_digest": self.gate_digest,
            "lanes": [lane.to_dict() for lane in self.lanes],
            "outcome": self.outcome.value,
            "policy_digest": self.policy_digest,
            "reason_codes": list(self.reason_codes),
            "schema_version": self.schema_version,
            "sealed_result_digests": list(self.sealed_result_digests),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical, value-free decision record."""
        payload = self.unsigned_dict()
        payload["decision_id"] = self.decision_id
        payload["signature"] = (
            None if self.signature is None else self.signature.to_dict()
        )
        return payload

    def to_json(self) -> str:
        """Return byte-stable JSON with a trailing newline."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, payload: Any) -> PrivateModelPromotionDecision:
        """Parse a closed decision mapping and reject unknown fields."""
        if type(payload) is not dict or set(payload) != _DECISION_FIELDS:
            raise PrivateModelPromotionError("invalid_decision_fields")
        lanes = payload["lanes"]
        sealed = payload["sealed_result_digests"]
        evidence = payload["evidence_digests"]
        if not all(type(item) is list for item in (lanes, sealed, evidence)):
            raise PrivateModelPromotionError("invalid_decision_fields")
        try:
            outcome = PromotionOutcome(payload["outcome"])
            signature = (
                None
                if payload["signature"] is None
                else SealedSignature.from_dict(payload["signature"])
            )
        except (TypeError, ValueError):
            raise PrivateModelPromotionError("invalid_decision_fields") from None
        return cls(
            decision_id=payload["decision_id"],
            candidate_digest=payload["candidate_digest"],
            outcome=outcome,
            reason_codes=_reason_tuple(payload["reason_codes"]),
            policy_digest=payload["policy_digest"],
            gate_digest=payload["gate_digest"],
            lanes=tuple(LaneResult.from_dict(item) for item in lanes),
            sealed_result_digests=tuple(sealed),
            drift_report_digest=payload["drift_report_digest"],
            evidence_digests=tuple(evidence),
            approval_digest=payload["approval_digest"],
            signature=signature,
            schema_version=payload["schema_version"],
        )

    @classmethod
    def from_json(cls, text: str) -> PrivateModelPromotionDecision:
        """Parse a JSON decision document."""
        try:
            payload = json.loads(text, parse_constant=_reject_constant)
        except (TypeError, ValueError):
            raise PrivateModelPromotionError("invalid_decision_fields") from None
        return cls.from_dict(payload)


@dataclass(frozen=True, slots=True)
class PromotionDecisionVerification:
    """Value-free verification outcome for a decision record.

    Attributes:
        valid: Whether every requested check passed.
        reason_codes: ``("valid",)`` or the sorted failure codes.
        schema_version: Verification schema version.
    """

    valid: bool
    reason_codes: tuple[str, ...]
    schema_version: str = PRIVATE_MODEL_PROMOTION_VERIFICATION_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic mapping containing codes only."""
        return {
            "reason_codes": list(self.reason_codes),
            "schema_version": self.schema_version,
            "valid": self.valid,
        }


@dataclass(frozen=True, slots=True)
class _Check:
    lane: PromotionLane
    fails: set[str]
    holds: set[str]


def decide_private_model_promotion(
    *,
    candidate_digest: str,
    policy: PrivateModelPromotionPolicy,
    sealed_results: Sequence[SealedEvaluationResult],
    sealed_verifier: SealedSignatureVerifier,
    drift_report: CrossSiteDriftReport | None,
    privacy_account: PrivacyAccountEvidence | None,
    memorization: MemorizationEvidence | None,
    device_evidence: Sequence[DeviceEvidence] = (),
    assurance_evidence: Sequence[PromotionEvidence] = (),
    approval: PromotionApproval | None = None,
    trusted_evaluator_digests: Collection[str] | None = None,
    signer: SealedSigner | None = None,
) -> PrivateModelPromotionDecision:
    """Return an explicit, fail-closed promotion decision for one candidate.

    Args:
        candidate_digest: Canonical candidate digest of the checkpoint, from
            :func:`openmed.training.federated.candidate_digest.candidate_digest`
            (``adapter_candidate_digest`` for a lone adapter file).
        policy: Non-compensable promotion criteria.
        sealed_results: Sealed results from independent sites.
        sealed_verifier: Verifies evaluator signatures on sealed results.
        drift_report: Cross-site drift report for the candidate.
        privacy_account: Verified privacy account of the training run.
        memorization: Memorization audit evidence.
        device_evidence: One record per evaluated device profile.
        assurance_evidence: Lineage, license, round-evidence, environment,
            consent and policy evidence, one per kind.
        approval: Explicit approval bound to this decision's gate digest.
        trusted_evaluator_digests: Optional allow-list of evaluator digests.
        signer: Optional decision-authority signer.

    Returns:
        The decision record. ``promote`` requires every lane to pass and a
        verified approval of the same gate digest.

    Raises:
        PrivateModelPromotionError: When inputs are structurally unusable.
    """
    if not _is_sha256(candidate_digest):
        raise PrivateModelPromotionError("invalid_candidate_digest")
    if not isinstance(policy, PrivateModelPromotionPolicy):
        raise PrivateModelPromotionError("invalid_policy")
    results = tuple(sealed_results)
    if not all(isinstance(result, SealedEvaluationResult) for result in results):
        raise PrivateModelPromotionError("invalid_sealed_results")
    devices = tuple(device_evidence)
    assurance = tuple(assurance_evidence)

    checks = {lane: _Check(lane, set(), set()) for lane in PromotionLane}
    evidence_digests: set[str] = set()
    lane_of = {floor.metric_id: floor.lane for floor in policy.metric_floors}

    verified_results = _check_sealed_results(
        results,
        candidate_digest,
        policy,
        sealed_verifier,
        trusted_evaluator_digests,
        checks,
    )
    _check_metric_floors(verified_results, policy, checks)
    drift_digest = _check_drift(
        drift_report, candidate_digest, verified_results, lane_of, checks
    )
    _check_privacy_account(
        privacy_account, candidate_digest, policy, checks, evidence_digests
    )
    _check_memorization(memorization, candidate_digest, checks, evidence_digests)
    _check_devices(devices, candidate_digest, policy, checks, evidence_digests)
    _check_assurance(assurance, candidate_digest, policy, checks, evidence_digests)

    lanes = tuple(_lane_result(checks[lane], policy) for lane in PromotionLane)
    sealed_digests = sorted({result.result_digest for result in results})
    gate_digest = _digest_json(
        {
            "candidate_digest": candidate_digest,
            "drift_report_digest": drift_digest,
            "evidence_digests": sorted(evidence_digests),
            "lanes": [lane.to_dict() for lane in lanes],
            "policy_digest": policy.policy_digest,
            "sealed_result_digests": sealed_digests,
        }
    )
    reasons = {
        f"{lane.lane.value}.{code}" for lane in lanes for code in lane.reason_codes
    }
    statuses = {lane.status for lane in lanes}
    approval_digest: str | None = None
    if LaneStatus.FAIL in statuses:
        outcome = PromotionOutcome.REJECT
    elif LaneStatus.HOLD in statuses:
        outcome = PromotionOutcome.HOLD
    else:
        approval_code, approval_digest = _check_approval(
            approval, candidate_digest, gate_digest
        )
        if approval_code is None:
            outcome = PromotionOutcome.PROMOTE
        else:
            outcome = PromotionOutcome.HOLD
            reasons.add(approval_code)

    body = {
        "approval_digest": approval_digest,
        "candidate_digest": candidate_digest,
        "drift_report_digest": drift_digest,
        "evidence_digests": sorted(evidence_digests),
        "gate_digest": gate_digest,
        "lanes": [lane.to_dict() for lane in lanes],
        "outcome": outcome.value,
        "policy_digest": policy.policy_digest,
        "reason_codes": sorted(reasons),
        "schema_version": PRIVATE_MODEL_PROMOTION_DECISION_SCHEMA_VERSION,
        "sealed_result_digests": sealed_digests,
    }
    decision_id = _digest_json(body)
    signature = None
    if signer is not None:
        try:
            signature = signer.sign(promotion_decision_signing_payload(decision_id))
        except Exception:  # noqa: BLE001 - signer failures must not leak details
            raise PrivateModelPromotionError("signing_failed") from None
        if not isinstance(signature, SealedSignature):
            raise PrivateModelPromotionError("signing_failed")
    return PrivateModelPromotionDecision(
        decision_id=decision_id,
        candidate_digest=candidate_digest,
        outcome=outcome,
        reason_codes=tuple(body["reason_codes"]),
        policy_digest=policy.policy_digest,
        gate_digest=gate_digest,
        lanes=lanes,
        sealed_result_digests=tuple(body["sealed_result_digests"]),
        drift_report_digest=drift_digest,
        evidence_digests=tuple(body["evidence_digests"]),
        approval_digest=approval_digest,
        signature=signature,
    )


def promotion_decision_signing_payload(decision_id: str) -> bytes:
    """Return the domain-separated bytes a decision authority signs.

    Args:
        decision_id: The decision's ``sha256:`` identifier.
    """
    if not _is_sha256(decision_id):
        raise PrivateModelPromotionError("invalid_decision_digest")
    return _DECISION_SIGNING_DOMAIN + decision_id.encode("ascii")


def verify_private_model_promotion_decision(
    decision: PrivateModelPromotionDecision | Mapping[str, Any],
    *,
    candidate_digest: str | None = None,
    verifier: SealedSignatureVerifier | None = None,
) -> PromotionDecisionVerification:
    """Verify a decision record offline.

    Args:
        decision: A parsed decision or its JSON-compatible mapping.
        candidate_digest: When given, the decision must be about this model.
        verifier: When given, the decision must carry a valid signature.

    Returns:
        A value-free verification with sorted reason codes. A valid record is
        not a promotion; callers must also require ``outcome == "promote"``.
    """
    if not isinstance(decision, PrivateModelPromotionDecision):
        try:
            decision = PrivateModelPromotionDecision.from_dict(
                dict(decision) if isinstance(decision, Mapping) else decision
            )
        except PrivateModelPromotionError:
            return PromotionDecisionVerification(False, (REASON_INVALID_DECISION,))
    reasons: set[str] = set()
    if not hmac.compare_digest(
        _digest_json(decision.unsigned_dict()), decision.decision_id
    ):
        reasons.add(REASON_DECISION_ID_MISMATCH)
    if candidate_digest is not None and decision.candidate_digest != candidate_digest:
        reasons.add(REASON_CANDIDATE_MISMATCH)
    if verifier is not None:
        if decision.signature is None:
            reasons.add(REASON_SIGNATURE_MISSING)
        else:
            try:
                signed = verifier.verify(
                    promotion_decision_signing_payload(decision.decision_id),
                    decision.signature,
                )
            except Exception:  # noqa: BLE001 - verifier failures fail closed
                signed = False
            if signed is not True:
                reasons.add(REASON_SIGNATURE_INVALID)
    if reasons:
        return PromotionDecisionVerification(False, tuple(sorted(reasons)))
    return PromotionDecisionVerification(True, (REASON_VALID,))


@dataclass(frozen=True, slots=True)
class MemorizationEvidenceRecord:
    """:class:`MemorizationEvidence` built from a local memorization report.

    Attributes:
        evidence_digest: Digest of the report's canonical mapping.
        subject_digest: Candidate digest the audit was run for.
        blocked: Whether the report blocked release.
        evidence_kind: Always ``synthetic_memorization``.
    """

    evidence_digest: str
    subject_digest: str
    blocked: bool
    evidence_kind: str = "synthetic_memorization"

    def verify(self) -> bool:
        """Return ``True``; the record is built from a validated local report."""
        return True


def memorization_evidence_from_report(
    report: Any, *, subject_digest: str
) -> MemorizationEvidenceRecord:
    """Adapt a :class:`~openmed.eval.synthetic_memorization.SyntheticMemorizationReport`.

    Args:
        report: A synthetic memorization report produced locally.
        subject_digest: Candidate digest the audit was run for.

    Returns:
        Digest-only memorization evidence.
    """
    from openmed.eval.synthetic_memorization import SyntheticMemorizationReport

    if not isinstance(report, SyntheticMemorizationReport):
        raise PrivateModelPromotionError("invalid_memorization_report")
    if not _is_sha256(subject_digest):
        raise PrivateModelPromotionError("invalid_candidate_digest")
    return MemorizationEvidenceRecord(
        evidence_digest=_digest_json(report.to_dict()),
        subject_digest=subject_digest,
        blocked=report.blocked,
    )


@dataclass(frozen=True, slots=True)
class CheckpointLineageEvidence:
    """``checkpoint_lineage`` assurance evidence from a validated lineage graph.

    Build it with :func:`checkpoint_lineage_evidence`.

    Attributes:
        evidence_digest: The candidate's ancestry digest from the checkpoint
            lineage graph (#2835). The same value is the
            ``round_lineage_digest`` a published checkpoint's provenance
            records.
        subject_digest: Candidate digest, the released adapter's node digest.
        evidence_kind: Always ``checkpoint_lineage``.
    """

    evidence_digest: str
    subject_digest: str
    evidence_kind: str = "checkpoint_lineage"

    def verify(self) -> bool:
        """Return ``True``; the graph validated its ancestry when it was built."""
        return True


def checkpoint_lineage_evidence(
    graph: Any, *, candidate_digest: str
) -> CheckpointLineageEvidence:
    """Adapt a checkpoint lineage graph into ``checkpoint_lineage`` evidence.

    Args:
        graph: A validated
            :class:`~openmed.training.federated.checkpoint_lineage.CheckpointLineageGraph`
            whose ``released_adapter`` node digest is the candidate digest.
        candidate_digest: Canonical candidate digest of the checkpoint.

    Returns:
        Digest-only lineage evidence bound to the candidate.

    Raises:
        PrivateModelPromotionError: With ``invalid_candidate_digest``, or
            ``invalid_checkpoint_lineage`` when the graph has no released
            adapter with that digest or cannot export its ancestry.
    """
    if not _is_sha256(candidate_digest):
        raise PrivateModelPromotionError("invalid_candidate_digest")
    digest = None
    try:
        released = any(
            node.digest == candidate_digest and node.kind == "released_adapter"
            for node in graph.nodes
        )
        if released:
            digest = graph.ancestry_digest(candidate_digest)
    except Exception:  # noqa: BLE001 - graph failures must not leak details
        digest = None
    if not _is_sha256(digest):
        raise PrivateModelPromotionError("invalid_checkpoint_lineage")
    return CheckpointLineageEvidence(
        evidence_digest=digest, subject_digest=candidate_digest
    )


@dataclass(frozen=True, slots=True)
class PrivacyAccountRecord:
    """:class:`PrivacyAccountEvidence` for an accountant report and its releases.

    Build it with :func:`privacy_account_from_dp_releases`.

    Attributes:
        evidence_digest: Digest binding the report and every release digest.
        subject_digest: Candidate digest the account is about.
        epsilon_spent: Total epsilon of the accountant report.
        delta_spent: Total delta of the accountant report.
        eligible: Whether every release was eligible.
        evidence_kind: Always ``privacy_account``.
    """

    evidence_digest: str
    subject_digest: str
    epsilon_spent: float
    delta_spent: float
    eligible: bool
    evidence_kind: str = "privacy_account"

    def verify(self) -> bool:
        """Return ``True``; the record is built from validated local inputs."""
        return True


def privacy_account_from_dp_releases(
    *,
    report_digest: str,
    epsilon_spent: float,
    delta_spent: float,
    releases: Sequence[DpReleaseEvidence],
    subject_digest: str,
) -> PrivacyAccountRecord:
    """Bind a privacy accountant report to the DP releases it charged.

    The account is eligible only when at least one release is given and every
    release reports ``eligible is True``. Evidence from seeded test
    randomness is never eligible, so such a round holds at the gate.

    Args:
        report_digest: Digest of the accountant report over every charged
            round.
        epsilon_spent: Total epsilon of that report.
        delta_spent: Total delta of that report.
        releases: Release evidence of the candidate's rounds, for example
            ``FederatedDpEvidence`` records.
        subject_digest: Canonical candidate digest the account is about.

    Returns:
        Digest-only privacy account evidence.

    Raises:
        PrivateModelPromotionError: With ``invalid_privacy_account`` for a
            malformed digest or budget, or ``invalid_dp_release`` for a
            release without a digest or a boolean eligibility.
    """
    epsilon = _finite(epsilon_spent)
    delta = _finite(delta_spent)
    if (
        not _is_sha256(report_digest)
        or not _is_sha256(subject_digest)
        or epsilon is None
        or delta is None
        or epsilon < 0
        or delta < 0
    ):
        raise PrivateModelPromotionError("invalid_privacy_account")
    if isinstance(releases, (str, bytes)) or not isinstance(releases, Sequence):
        raise PrivateModelPromotionError("invalid_dp_release")
    release_digests: list[str] = []
    eligible = bool(releases)
    for release in releases:
        try:
            digest = release.digest
            release_eligible = release.eligible
        except Exception:  # noqa: BLE001 - adapter failures must not leak details
            raise PrivateModelPromotionError("invalid_dp_release") from None
        if not _is_sha256(digest) or type(release_eligible) is not bool:
            raise PrivateModelPromotionError("invalid_dp_release")
        release_digests.append(digest)
        eligible = eligible and release_eligible
    evidence_digest = _digest_json(
        {
            "delta_spent": float(delta),
            "eligible": eligible,
            "epsilon_spent": float(epsilon),
            "kind": _PRIVACY_ACCOUNT_KIND,
            "release_digests": sorted(release_digests),
            "report_digest": report_digest,
            "subject_digest": subject_digest,
        }
    )
    return PrivacyAccountRecord(
        evidence_digest=evidence_digest,
        subject_digest=subject_digest,
        epsilon_spent=float(epsilon),
        delta_spent=float(delta),
        eligible=eligible,
    )


def _check_sealed_results(
    results: tuple[SealedEvaluationResult, ...],
    candidate_digest: str,
    policy: PrivateModelPromotionPolicy,
    verifier: SealedSignatureVerifier,
    trusted: Collection[str] | None,
    checks: dict[PromotionLane, _Check],
) -> tuple[SealedEvaluationResult, ...]:
    assurance = checks[PromotionLane.ASSURANCE]
    verified: list[SealedEvaluationResult] = []
    sites: set[str] = set()
    for result in results:
        if result.model_digest != candidate_digest:
            assurance.holds.add("sealed_result_subject_mismatch")
            continue
        if result.evaluator_digest in sites:
            assurance.holds.add("duplicate_sealed_site")
            continue
        if not verify_sealed_evaluation_result(
            result, verifier=verifier, trusted_evaluator_digests=trusted
        ).valid:
            assurance.holds.add("sealed_result_unverified")
            continue
        sites.add(result.evaluator_digest)
        verified.append(result)
    if len(verified) < policy.minimum_sealed_sites:
        assurance.holds.add("insufficient_sealed_sites")
    return tuple(verified)


def _check_metric_floors(
    results: tuple[SealedEvaluationResult, ...],
    policy: PrivateModelPromotionPolicy,
    checks: dict[PromotionLane, _Check],
) -> None:
    for floor in policy.metric_floors:
        check = checks[floor.lane]
        for result in results:
            envelope = next(
                (m for m in result.metrics if m.metric_id == floor.metric_id), None
            )
            if envelope is None:
                check.holds.add("metric_missing")
                continue
            if envelope.participant_count_band is (
                FederatedParticipantCountBand.SUPPRESSED
            ):
                check.holds.add("metric_suppressed")
                continue
            if (
                envelope.uncertainty_method
                is not FederatedUncertaintyMethod.CONFIDENCE_INTERVAL
            ):
                check.holds.add("metric_uncertainty_missing")
                continue
            if floor.direction is DriftDirection.HIGHER_IS_BETTER:
                bound = envelope.uncertainty_lower_bound
                below = bound is None or bound < floor.floor
            else:
                bound = envelope.uncertainty_upper_bound
                below = bound is None or bound > floor.floor
            if below:
                check.fails.add("metric_below_floor")


def _check_drift(
    report: CrossSiteDriftReport | None,
    candidate_digest: str,
    sealed_results: tuple[SealedEvaluationResult, ...],
    lane_of: Mapping[str, PromotionLane],
    checks: dict[PromotionLane, _Check],
) -> str | None:
    assurance = checks[PromotionLane.ASSURANCE]
    if report is None:
        assurance.holds.add("drift_report_missing")
        return None
    if not isinstance(report, CrossSiteDriftReport) or not (
        verify_cross_site_drift_report(report)
    ):
        assurance.holds.add("drift_report_unverified")
        return None
    if report.candidate_digest != candidate_digest:
        assurance.holds.add("drift_report_subject_mismatch")
        return report.report_digest
    # The drift report must cover every sealed result the gate relies on;
    # a report over other results (an earlier run, fewer sites) holds.
    covered = frozenset(report.current_result_digests)
    if any(result.result_digest not in covered for result in sealed_results):
        assurance.holds.add("drift_report_results_mismatch")
    for finding in report.findings:
        check = checks[lane_of.get(finding.metric_id, PromotionLane.UTILITY)]
        if finding.action is DriftAction.ROLLBACK:
            check.fails.add("drift_rollback")
        elif finding.action is DriftAction.HOLD:
            check.holds.add("drift_hold")
        elif finding.action is DriftAction.REVIEW:
            check.holds.add("drift_review")
    if report.action is not DriftAction.PROCEED and not any(
        finding.action is not DriftAction.PROCEED for finding in report.findings
    ):
        assurance.holds.add(f"drift_{report.action.value}")
    return report.report_digest


def _evidence_ok(
    evidence: Any,
    candidate_digest: str,
    check: _Check,
    prefix: str,
    evidence_digests: set[str],
) -> bool:
    try:
        digest = evidence.evidence_digest
        subject = evidence.subject_digest
        verified = evidence.verify()
    except Exception:  # noqa: BLE001 - adapter failures fail closed
        check.holds.add(f"{prefix}_unverified")
        return False
    if not _is_sha256(digest) or verified is not True:
        check.holds.add(f"{prefix}_unverified")
        return False
    evidence_digests.add(digest)
    if subject != candidate_digest:
        check.holds.add(f"{prefix}_subject_mismatch")
        return False
    return True


def _check_privacy_account(
    account: PrivacyAccountEvidence | None,
    candidate_digest: str,
    policy: PrivateModelPromotionPolicy,
    checks: dict[PromotionLane, _Check],
    evidence_digests: set[str],
) -> None:
    check = checks[PromotionLane.PRIVACY]
    if account is None:
        check.holds.add("privacy_account_missing")
        return
    if not _evidence_ok(
        account, candidate_digest, check, "privacy_account", evidence_digests
    ):
        return
    try:
        eligible = account.eligible
    except Exception:  # noqa: BLE001 - adapter failures fail closed
        eligible = None
    if eligible is not True:
        # DP evidence from test randomness, or a release its mechanism marked
        # ineligible, cannot back a promotion.
        check.holds.add("privacy_account_ineligible")
    epsilon = _finite(getattr(account, "epsilon_spent", None))
    delta = _finite(getattr(account, "delta_spent", None))
    if epsilon is None or delta is None or epsilon < 0 or delta < 0:
        check.holds.add("privacy_account_unverified")
    elif epsilon > policy.epsilon_budget or delta > policy.delta_budget:
        check.fails.add("privacy_budget_exceeded")


def _check_memorization(
    evidence: MemorizationEvidence | None,
    candidate_digest: str,
    checks: dict[PromotionLane, _Check],
    evidence_digests: set[str],
) -> None:
    check = checks[PromotionLane.PRIVACY]
    if evidence is None:
        check.holds.add("memorization_missing")
        return
    if not _evidence_ok(
        evidence, candidate_digest, check, "memorization", evidence_digests
    ):
        return
    blocked = getattr(evidence, "blocked", None)
    if type(blocked) is not bool:
        check.holds.add("memorization_unverified")
    elif blocked:
        check.fails.add("memorization_detected")


def _check_devices(
    devices: tuple[DeviceEvidence, ...],
    candidate_digest: str,
    policy: PrivateModelPromotionPolicy,
    checks: dict[PromotionLane, _Check],
    evidence_digests: set[str],
) -> None:
    check = checks[PromotionLane.DEVICE]
    seen: set[str] = set()
    for evidence in devices:
        if not _evidence_ok(
            evidence, candidate_digest, check, "device", evidence_digests
        ):
            continue
        profile = getattr(evidence, "device_profile", None)
        drop = _finite(getattr(evidence, "recall_drop", None))
        if not _matches(_PROFILE_RE, profile) or drop is None:
            check.holds.add("device_unverified")
            continue
        seen.add(profile)
        if drop > policy.max_device_recall_drop:
            check.fails.add("device_recall_drop_exceeded")
    if not set(policy.required_device_profiles) <= seen:
        check.holds.add("device_evidence_missing")


def _check_assurance(
    evidence: tuple[PromotionEvidence, ...],
    candidate_digest: str,
    policy: PrivateModelPromotionPolicy,
    checks: dict[PromotionLane, _Check],
    evidence_digests: set[str],
) -> None:
    check = checks[PromotionLane.ASSURANCE]
    seen: set[str] = set()
    for item in evidence:
        kind = getattr(item, "evidence_kind", None)
        if not _matches(_KIND_RE, kind) or kind not in policy.required_assurance_kinds:
            check.holds.add("unexpected_assurance_evidence")
            continue
        if kind in seen:
            check.holds.add("duplicate_assurance_evidence")
            continue
        if _evidence_ok(item, candidate_digest, check, kind, evidence_digests):
            seen.add(kind)
    for kind in policy.required_assurance_kinds:
        if kind not in seen and not any(
            code.startswith(f"{kind}_") for code in check.holds
        ):
            check.holds.add(f"{kind}_missing")


def _lane_result(check: _Check, policy: PrivateModelPromotionPolicy) -> LaneResult:
    if check.fails:
        status = LaneStatus.FAIL
    elif check.holds:
        status = LaneStatus.HOLD
    elif check.lane is PromotionLane.DEVICE and not policy.required_device_profiles:
        status = LaneStatus.NOT_REQUIRED
    elif check.lane is PromotionLane.LANGUAGE and not any(
        floor.lane is PromotionLane.LANGUAGE for floor in policy.metric_floors
    ):
        status = LaneStatus.NOT_REQUIRED
    else:
        status = LaneStatus.PASS
    return LaneResult(check.lane, status, tuple(sorted(check.fails | check.holds)))


def _check_approval(
    approval: PromotionApproval | None, candidate_digest: str, gate_digest: str
) -> tuple[str | None, str | None]:
    if approval is None:
        return REASON_APPROVAL_REQUIRED, None
    try:
        digest = approval.approval_digest
        subject = approval.subject_digest
        gate = approval.gate_digest
        verified = approval.verify()
    except Exception:  # noqa: BLE001 - approval failures fail closed
        return REASON_APPROVAL_INVALID, None
    if not _is_sha256(digest) or verified is not True:
        return REASON_APPROVAL_INVALID, None
    if subject != candidate_digest or gate != gate_digest:
        return REASON_APPROVAL_MISMATCH, None
    return None, digest


def _reason_tuple(values: Any) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise PrivateModelPromotionError("invalid_decision_fields")
    codes = tuple(values)
    if not all(_matches(_REASON_RE, code) for code in codes) or list(codes) != sorted(
        set(codes)
    ):
        raise PrivateModelPromotionError("invalid_decision_fields")
    return codes


def _digest_json(payload: Mapping[str, Any]) -> str:
    text = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _finite(value: Any) -> int | float | None:
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    return None


def _is_sha256(value: Any) -> bool:
    return type(value) is str and _SHA256_RE.fullmatch(value) is not None


def _matches(pattern: re.Pattern[str], value: Any) -> bool:
    return type(value) is str and pattern.fullmatch(value) is not None


def _reject_constant(_value: str) -> None:
    raise ValueError("non-finite JSON constant")


__all__ = [
    "DEFAULT_REQUIRED_ASSURANCE_KINDS",
    "PRIVATE_MODEL_PROMOTION_DECISION_SCHEMA_VERSION",
    "PRIVATE_MODEL_PROMOTION_POLICY_SCHEMA_VERSION",
    "PRIVATE_MODEL_PROMOTION_VERIFICATION_SCHEMA_VERSION",
    "REASON_APPROVAL_INVALID",
    "REASON_APPROVAL_MISMATCH",
    "REASON_APPROVAL_REQUIRED",
    "REASON_CANDIDATE_MISMATCH",
    "REASON_DECISION_ID_MISMATCH",
    "REASON_INVALID_DECISION",
    "REASON_SIGNATURE_INVALID",
    "REASON_SIGNATURE_MISSING",
    "REASON_VALID",
    "CheckpointLineageEvidence",
    "DeviceEvidence",
    "DpReleaseEvidence",
    "LaneResult",
    "LaneStatus",
    "MemorizationEvidence",
    "MemorizationEvidenceRecord",
    "PrivacyAccountEvidence",
    "PrivacyAccountRecord",
    "PrivateModelPromotionDecision",
    "PrivateModelPromotionError",
    "PrivateModelPromotionPolicy",
    "PromotionApproval",
    "PromotionDecisionVerification",
    "PromotionEvidence",
    "PromotionLane",
    "PromotionMetricFloor",
    "PromotionOutcome",
    "checkpoint_lineage_evidence",
    "decide_private_model_promotion",
    "memorization_evidence_from_report",
    "privacy_account_from_dp_releases",
    "promotion_decision_signing_payload",
    "verify_private_model_promotion_decision",
]
