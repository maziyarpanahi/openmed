"""Synthetic evaluator sites that produce signed sealed-evaluation results.

Every case, key and digest here is a placeholder: there is no institutional,
patient, or clinical data. Each synthetic site runs the real
:class:`~openmed.eval.sealed_federated_client.SealedFederatedClient` over
constant per-case scores, so a released value equals the configured value
rounded to the release precision.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from openmed.eval.sealed_federated_client import (
    HmacSealedKey,
    SealedCharterTerms,
    SealedEvaluationRequest,
    SealedEvaluationResult,
    SealedFederatedClient,
    SealedMetricSpec,
    SealedReleaseNoise,
    SealedSignature,
    sealed_model_signing_payload,
)

CHARTER = "sha256:" + "c" * 64
HOLDOUT = "sha256:" + "d" * 64
SCORER = "sha256:" + "e" * 64
ENVIRONMENT = "sha256:" + "f" * 64
CANDIDATE_MODEL = "sha256:" + "1" * 64
BASELINE_MODEL = "sha256:" + "2" * 64
MINIMUM_GROUP_SIZE = 50
CASES_PER_SITE = 200

RECALL = "direct_identifier_recall"
RECALL_DE = "direct_identifier_recall.lang-de"
LEAKAGE = "critical_leakage_rate"
UTILITY = "clinical_utility_f1"
SITE_METRICS = (LEAKAGE, RECALL, RECALL_DE, UTILITY)

COORDINATOR_KEY = HmacSealedKey(
    key_id="coordinator-key-1", key=b"synthetic-coordinator-key-material"
)


def _digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class SyntheticSite:
    """A placeholder evaluator with a pseudonymous digest and its own key."""

    index: int

    @property
    def evaluator_digest(self) -> str:
        return _digest(f"synthetic-evaluator-{self.index}")

    @property
    def key(self) -> HmacSealedKey:
        return HmacSealedKey(
            key_id=f"site-key-{self.index}",
            key=f"synthetic-site-key-material-{self.index:04d}".encode("ascii"),
        )


class Keyring:
    """Verifies signatures from any synthetic site or the coordinator."""

    def __init__(self, sites: tuple[SyntheticSite, ...]) -> None:
        self._keys = {site.key.key_id: site.key for site in sites}
        self._keys[COORDINATOR_KEY.key_id] = COORDINATOR_KEY

    def verify(self, payload: bytes, signature: SealedSignature) -> bool:
        key = self._keys.get(signature.key_id)
        return key is not None and key.verify(payload, signature)


SITES = tuple(SyntheticSite(index) for index in range(3))
KEYRING = Keyring(SITES)


@dataclass(frozen=True)
class _Case:
    position: int


@dataclass
class _Model:
    artifact_digest: str

    def predict(self, case: object) -> object:
        return case


@dataclass
class _Holdout:
    commitment_digest: str
    count: int

    def iter_cases(self) -> Iterator[object]:
        return iter(_Case(position) for position in range(self.count))


@dataclass
class _Scorer:
    values: Mapping[str, float]
    applicable: Mapping[str, int] = field(default_factory=dict)
    scorer_digest: str = SCORER

    def score(self, case: object, prediction: object) -> dict[str, float | None]:
        assert isinstance(case, _Case)
        scores: dict[str, float | None] = {}
        for metric_id, value in self.values.items():
            limit = self.applicable.get(metric_id)
            in_slice = limit is None or case.position < limit
            scores[metric_id] = value if in_slice else None
        return scores


@dataclass(frozen=True)
class _Environment:
    lock_digest: str


def sealed_result(
    site: SyntheticSite,
    *,
    values: Mapping[str, float],
    model_digest: str = CANDIDATE_MODEL,
    applicable: Mapping[str, int] | None = None,
    holdout: str = HOLDOUT,
    environment: str = ENVIRONMENT,
    noise: SealedReleaseNoise | None = None,
    minimum_group_size: int = MINIMUM_GROUP_SIZE,
) -> SealedEvaluationResult:
    """Run one synthetic site's sealed evaluation and return its signed result.

    Args:
        site: Synthetic evaluator.
        values: Constant per-case value for each rate metric.
        model_digest: Evaluated model digest.
        applicable: Number of cases a metric applies to; others score ``None``.
        holdout: Holdout-commitment digest.
        environment: Environment-lock digest.
        noise: Optional release noise.
        minimum_group_size: Minimum cell for the request.
    """
    request = SealedEvaluationRequest(
        request_nonce=_digest(f"nonce-{site.index}-{model_digest}"),
        model_digest=model_digest,
        model_signature=COORDINATOR_KEY.sign(
            sealed_model_signing_payload(model_digest)
        ),
        holdout_commitment_digest=holdout,
        charter_digest=CHARTER,
        scorer_digest=SCORER,
        metrics=tuple(SealedMetricSpec(metric_id) for metric_id in values),
        minimum_group_size=minimum_group_size,
    )
    client = SealedFederatedClient(
        model=_Model(model_digest),
        holdout=_Holdout(holdout, CASES_PER_SITE),
        scorer=_Scorer(values, applicable or {}),
        charter=SealedCharterTerms(
            charter_digest=CHARTER, allowed_metric_ids=frozenset(SITE_METRICS)
        ),
        model_verifier=COORDINATOR_KEY,
        signer=site.key,
        evaluator_digest=site.evaluator_digest,
        environment=_Environment(environment),
        noise=noise,
    )
    return client.evaluate(request)


__all__ = [
    "BASELINE_MODEL",
    "CANDIDATE_MODEL",
    "CASES_PER_SITE",
    "CHARTER",
    "COORDINATOR_KEY",
    "ENVIRONMENT",
    "HOLDOUT",
    "KEYRING",
    "LEAKAGE",
    "MINIMUM_GROUP_SIZE",
    "RECALL",
    "RECALL_DE",
    "SCORER",
    "SITES",
    "SITE_METRICS",
    "UTILITY",
    "Keyring",
    "SyntheticSite",
    "sealed_result",
]
