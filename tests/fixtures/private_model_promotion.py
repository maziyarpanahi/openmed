"""Real, signed private-model promotion decisions for any candidate digest.

The decisions come from the actual gate (#2880) over the synthetic sealed
sites in :mod:`tests.fixtures.sealed_evaluation_sites`, so a caller that
verifies them exercises the real decision identifier and signature checks.
Every key, digest and score is synthetic.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from openmed.eval.cross_site_drift import (
    CrossSiteDriftPolicy,
    DriftMetricRule,
    detect_cross_site_drift,
)
from openmed.eval.private_model_promotion import (
    DEFAULT_REQUIRED_ASSURANCE_KINDS,
    PrivateModelPromotionDecision,
    PrivateModelPromotionPolicy,
    PromotionLane,
    PromotionMetricFloor,
    decide_private_model_promotion,
)
from openmed.eval.sealed_federated_client import HmacSealedKey
from tests.fixtures.sealed_evaluation_sites import (
    BASELINE_MODEL,
    KEYRING,
    RECALL,
    SITES,
    UTILITY,
    sealed_result,
)

AUTHORITY_KEY = HmacSealedKey(
    key_id="promotion-authority-1", key=b"synthetic-promotion-authority"
)
"""The decision authority's synthetic signing and verification key."""

OTHER_AUTHORITY_KEY = HmacSealedKey(
    key_id="promotion-authority-2", key=b"synthetic-other-authority"
)
"""A key that is not the decision authority."""

_VALUES = {RECALL: 0.98, UTILITY: 0.85}
_POLICY = PrivateModelPromotionPolicy(
    metric_floors=(
        PromotionMetricFloor(RECALL, PromotionLane.PRIVACY, 0.9),
        PromotionMetricFloor(UTILITY, PromotionLane.UTILITY, 0.75),
    ),
    epsilon_budget=8.0,
    delta_budget=1e-6,
)
_DRIFT_POLICY = CrossSiteDriftPolicy(
    rules=(
        DriftMetricRule(RECALL, tolerance=0.01, critical=True),
        DriftMetricRule(UTILITY, tolerance=0.02),
    )
)


def _digest(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class _Evidence:
    evidence_kind: str
    subject_digest: str
    digest: str | None = None

    @property
    def evidence_digest(self) -> str:
        return self.digest or _digest(f"{self.evidence_kind}-{self.subject_digest}")

    def verify(self) -> bool:
        return True


@dataclass(frozen=True)
class _Account(_Evidence):
    epsilon_spent: float = 3.0
    delta_spent: float = 1e-6
    eligible: bool = True


@dataclass(frozen=True)
class _Memorization(_Evidence):
    blocked: bool = False


@dataclass(frozen=True)
class _Approval:
    gate_digest: str
    subject_digest: str

    @property
    def approval_digest(self) -> str:
        return _digest(f"approval-{self.gate_digest}")

    def verify(self) -> bool:
        return True


def promotion_inputs(
    candidate_digest: str, *, lineage_digest: str | None = None
) -> dict[str, Any]:
    """Return passing gate inputs, every one bound to ``candidate_digest``.

    Args:
        candidate_digest: The candidate every input is about.
        lineage_digest: Digest of the ``checkpoint_lineage`` evidence, for
            example a lineage graph's ancestry digest.
    """

    current = [
        sealed_result(site, values=_VALUES, model_digest=candidate_digest)
        for site in SITES
    ]
    baselines = [
        sealed_result(site, values=_VALUES, model_digest=BASELINE_MODEL)
        for site in SITES
    ]
    return {
        "candidate_digest": candidate_digest,
        "policy": _POLICY,
        "sealed_results": current,
        "sealed_verifier": KEYRING,
        "drift_report": detect_cross_site_drift(
            current, baselines, policy=_DRIFT_POLICY, verifier=KEYRING
        ),
        "privacy_account": _Account("privacy_account", candidate_digest),
        "memorization": _Memorization("synthetic_memorization", candidate_digest),
        "assurance_evidence": tuple(
            _Evidence(
                kind,
                candidate_digest,
                lineage_digest if kind == "checkpoint_lineage" else None,
            )
            for kind in DEFAULT_REQUIRED_ASSURANCE_KINDS
        ),
    }


def promote_decision(
    candidate_digest: str,
    *,
    signer: HmacSealedKey | None = AUTHORITY_KEY,
    lineage_digest: str | None = None,
) -> PrivateModelPromotionDecision:
    """Return a real ``promote`` decision for ``candidate_digest``.

    Args:
        candidate_digest: The candidate the decision is about.
        signer: Decision-authority key, or ``None`` for an unsigned record
            that is otherwise identical to an authority's decision.
        lineage_digest: Digest of the checkpoint-lineage evidence the
            decision consumes.
    """

    inputs = promotion_inputs(candidate_digest, lineage_digest=lineage_digest)
    assessment = decide_private_model_promotion(**inputs)
    decision = decide_private_model_promotion(
        **inputs,
        approval=_Approval(assessment.gate_digest, candidate_digest),
        signer=signer,
    )
    if not decision.promoted:
        raise AssertionError("synthetic promotion inputs no longer pass the gate")
    return decision


__all__ = [
    "AUTHORITY_KEY",
    "OTHER_AUTHORITY_KEY",
    "promote_decision",
    "promotion_inputs",
]
