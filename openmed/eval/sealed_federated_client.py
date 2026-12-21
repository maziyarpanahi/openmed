"""Sealed evaluation of an immutable model at an independent clinical site.

An evaluator site runs a coordinator-signed, digest-identified model against
its own committed holdout. Cases, predictions, per-case scores, and exact case
counts stay at the site. The only artifact that leaves the site is a narrow,
signed aggregate result: one
:class:`~openmed.training.federated_metrics.FederatedMetricEnvelope` per
chartered metric, with minimum-cell suppression, a coarse participant band,
rounded values, and uncertainty whose width depends only on public
parameters, bound to digests of the request, model, holdout commitment,
charter, scorer, and environment lock.

Upstream pieces are consumed through small protocols so their real
implementations plug in without this module importing them:

* evaluation charters through :class:`SealedEvaluationCharter`,
* signed evidence and key custody through :class:`SealedSigner` and
  :class:`SealedSignatureVerifier`,
* environment locks through :class:`SealedEnvironmentLock`,
* pseudonymous site identity through the ``evaluator_digest`` string.

The module performs no network request. Model execution and scoring run under
an in-process socket guard and any egress attempt refuses the evaluation.
Errors and reports carry codes, bands, and digests only, never case content,
predictions, scores, or exact counts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import socket
import threading
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from statistics import NormalDist
from typing import Any, Final, Protocol, runtime_checkable

from openmed.core.errors import LegacyRootedError
from openmed.training.federated_metrics import (
    DEFAULT_FEDERATED_METRIC_MINIMUM_GROUP_SIZE,
    FederatedMetricEnvelope,
    FederatedMetricError,
    FederatedMetricKind,
    FederatedParticipantCountBand,
    FederatedPrivacyMechanism,
    FederatedUncertaintyMethod,
    build_federated_metric_envelope,
)

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

SEALED_EVALUATION_REQUEST_SCHEMA_VERSION: Final = (
    "openmed.eval.sealed_federated.request.v1"
)
SEALED_EVALUATION_RESULT_SCHEMA_VERSION: Final = (
    "openmed.eval.sealed_federated.result.v1"
)
SEALED_EVALUATION_VERIFICATION_SCHEMA_VERSION: Final = (
    "openmed.eval.sealed_federated.verification.v1"
)
SEALED_SIGNATURE_ALGORITHM_HMAC_SHA256: Final = "hmac-sha256"
SEALED_NOISE_MECHANISM_VERSION: Final = "v1"
DEFAULT_SEALED_CONFIDENCE_LEVEL: Final = 0.95
DEFAULT_SEALED_RELEASE_DECIMALS: Final = 3
SEALED_RELEASE_DECIMAL_CHOICES: Final = (2, 3, 4)

REASON_VALID: Final = "valid"
REASON_INVALID_RESULT: Final = "invalid_result"
REASON_RESULT_DIGEST_MISMATCH: Final = "result_digest_mismatch"
REASON_SIGNATURE_INVALID: Final = "signature_invalid"
REASON_REQUEST_MISMATCH: Final = "request_mismatch"
REASON_METRIC_SET_MISMATCH: Final = "metric_set_mismatch"
REASON_UNTRUSTED_EVALUATOR: Final = "untrusted_evaluator"

_MODEL_SIGNING_DOMAIN: Final = b"openmed.eval.sealed_federated.model.v1\0"
_RESULT_SIGNING_DOMAIN: Final = b"openmed.eval.sealed_federated.result.v1\0"
_NOISE_DOMAIN: Final = b"openmed.eval.sealed_federated.noise.v1\0"
_SHA256_RE: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_METRIC_ID_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_KEY_ID_RE: Final = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
_ALGORITHM_RE: Final = re.compile(r"[a-z0-9][a-z0-9._-]{0,31}\Z")
_SIGNATURE_VALUE_RE: Final = re.compile(r"[A-Za-z0-9_-]{16,2048}\Z")

_SIGNATURE_FIELDS: Final = frozenset({"algorithm", "key_id", "value"})
_METRIC_SPEC_FIELDS: Final = frozenset(
    {"lower_bound", "metric_id", "metric_kind", "upper_bound"}
)
_REQUEST_FIELDS: Final = frozenset(
    {
        "charter_digest",
        "confidence_level",
        "expected_environment_digest",
        "holdout_commitment_digest",
        "metrics",
        "minimum_group_size",
        "model_digest",
        "model_signature",
        "release_decimals",
        "request_nonce",
        "schema_version",
        "scorer_digest",
    }
)
_RESULT_FIELDS: Final = frozenset(
    {
        "case_count_band",
        "charter_digest",
        "environment_lock_digest",
        "evaluator_digest",
        "holdout_commitment_digest",
        "metrics",
        "model_digest",
        "request_digest",
        "result_digest",
        "schema_version",
        "scorer_digest",
        "signature",
    }
)


class SealedEvaluationRefusal(str, Enum):
    """Closed refusal codes raised by sealed evaluation."""

    INVALID_REQUEST = "invalid_request"
    HOLDOUT_READ_FAILED = "holdout_read_failed"
    CHARTER_MISMATCH = "charter_mismatch"
    METRIC_NOT_CHARTERED = "metric_not_chartered"
    MINIMUM_GROUP_BELOW_CHARTER = "minimum_group_below_charter"
    MODEL_SIGNATURE_INVALID = "model_signature_invalid"
    MODEL_DIGEST_MISMATCH = "model_digest_mismatch"
    HOLDOUT_COMMITMENT_MISMATCH = "holdout_commitment_mismatch"
    SCORER_MISMATCH = "scorer_mismatch"
    ENVIRONMENT_MISMATCH = "environment_mismatch"
    REQUEST_REPLAYED = "request_replayed"
    QUERY_BUDGET_EXHAUSTED = "query_budget_exhausted"
    NETWORK_EGRESS_ATTEMPTED = "network_egress_attempted"
    MODEL_EXECUTION_FAILED = "model_execution_failed"
    SCORER_FAILED = "scorer_failed"
    LOCAL_RETENTION_FAILED = "local_retention_failed"
    INVALID_OBSERVATION = "invalid_observation"
    EMPTY_HOLDOUT = "empty_holdout"
    SIGNING_FAILED = "signing_failed"


class SealedEvaluationError(ValueError, LegacyRootedError):
    """Raised with a closed code when a sealed evaluation cannot proceed.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable refusal code. The message is derived from the code only
            and never carries caller input, case content, or exception text.
    """

    def __init__(self, code: SealedEvaluationRefusal) -> None:
        self.code = code
        super().__init__(f"sealed evaluation refused: {code.value}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code,))


class SealedEvaluationFormatError(ValueError, LegacyRootedError):
    """Raised when a sealed request or result payload is malformed.

    It is a :class:`ValueError` rooted under ``OpenMedError``.
    """


class SealedNetworkEgressError(ConnectionRefusedError, LegacyRootedError):
    """Raised inside the sealed run when code attempts network egress.

    It is a :class:`ConnectionRefusedError` rooted under ``OpenMedError``.
    """

    def __init__(self) -> None:
        super().__init__("network egress is disabled during sealed evaluation")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), ())


@dataclass(frozen=True, slots=True)
class SealedSignature:
    """Detached signature over a domain-separated sealed payload.

    Attributes:
        algorithm: Public algorithm token, for example ``hmac-sha256``.
        key_id: Public key handle. It must not encode a site or person name.
        value: URL-safe or hex signature encoding.
    """

    algorithm: str
    key_id: str
    value: str

    def __post_init__(self) -> None:
        if not _matches(_ALGORITHM_RE, self.algorithm):
            raise SealedEvaluationFormatError("invalid sealed signature algorithm")
        if not _matches(_KEY_ID_RE, self.key_id):
            raise SealedEvaluationFormatError("invalid sealed signature key id")
        if not _matches(_SIGNATURE_VALUE_RE, self.value):
            raise SealedEvaluationFormatError("invalid sealed signature value")

    def to_dict(self) -> dict[str, str]:
        """Return the canonical signature mapping."""
        return {"algorithm": self.algorithm, "key_id": self.key_id, "value": self.value}

    @classmethod
    def from_dict(cls, payload: Any) -> SealedSignature:
        """Parse a closed signature mapping."""
        if type(payload) is not dict or set(payload) != _SIGNATURE_FIELDS:
            raise SealedEvaluationFormatError("invalid sealed signature fields")
        return cls(
            algorithm=payload["algorithm"],
            key_id=payload["key_id"],
            value=payload["value"],
        )


@runtime_checkable
class SealedSigner(Protocol):
    """Signs domain-separated sealed payloads with site-held key material."""

    def sign(self, payload: bytes) -> SealedSignature:
        """Return a detached signature over ``payload``."""
        ...


@runtime_checkable
class SealedSignatureVerifier(Protocol):
    """Verifies detached signatures against trusted, non-revoked keys."""

    def verify(self, payload: bytes, signature: SealedSignature) -> bool:
        """Return whether ``signature`` is valid for ``payload``."""
        ...


@runtime_checkable
class SealedEvaluationCharter(Protocol):
    """The evaluation terms a site agreed to before any request arrives."""

    @property
    def charter_digest(self) -> str:
        """Digest of the signed charter document."""
        ...

    @property
    def allowed_metric_ids(self) -> Collection[str]:
        """Metric identifiers a coordinator may request."""
        ...

    @property
    def minimum_group_size(self) -> int:
        """Smallest minimum-cell size a request may use."""
        ...


@runtime_checkable
class SealedEnvironmentLock(Protocol):
    """A verified, signed environment lock for the evaluator runtime."""

    @property
    def lock_digest(self) -> str:
        """Digest of the environment lock document."""
        ...


@runtime_checkable
class SealedModel(Protocol):
    """A loaded immutable model whose artifact digest the site computed."""

    @property
    def artifact_digest(self) -> str:
        """Digest of the loaded artifact bytes, computed at the site."""
        ...

    def predict(self, case: object) -> object:
        """Return the model output for one site-local case."""
        ...


@runtime_checkable
class SealedHoldout(Protocol):
    """Site-local holdout cases bound to a published holdout commitment."""

    @property
    def commitment_digest(self) -> str:
        """Digest of the published holdout commitment."""
        ...

    def iter_cases(self) -> Iterable[object]:
        """Yield site-local cases. They are never serialized by this module."""
        ...


@runtime_checkable
class SealedCaseScorer(Protocol):
    """Scores one prediction against one case at the site."""

    @property
    def scorer_digest(self) -> str:
        """Digest of the scoring harness code and configuration."""
        ...

    def score(self, case: object, prediction: object) -> Mapping[str, float | None]:
        """Return one bounded value, or ``None`` when not applicable, per metric."""
        ...


@runtime_checkable
class SealedLocalRetention(Protocol):
    """Optional site-local sink for raw outputs that never leave the site."""

    def retain(
        self,
        case: object,
        prediction: object,
        scores: Mapping[str, float | None],
    ) -> None:
        """Store raw outputs in site-controlled storage."""
        ...


@runtime_checkable
class SealedRequestLedger(Protocol):
    """Admits each request digest once and bounds the site's query budget."""

    def admit(self, request_digest: str) -> SealedEvaluationRefusal | None:
        """Record ``request_digest`` or return the refusal that applies."""
        ...


@runtime_checkable
class SealedReleaseNoise(Protocol):
    """Deterministic privacy noise applied to released aggregates."""

    @property
    def mechanism(self) -> FederatedPrivacyMechanism:
        """The privacy mechanism reported in released envelopes."""
        ...

    @property
    def mechanism_version(self) -> str:
        """Version token for the mechanism parameters."""
        ...

    def sample(
        self, *, request_digest: str, metric_id: str, sensitivity: float
    ) -> float:
        """Return the noise added to one metric for one request."""
        ...

    def margin(self, *, sensitivity: float, confidence_level: float) -> float:
        """Return the two-sided noise quantile added to the interval width."""
        ...


@dataclass(frozen=True, slots=True)
class SealedCharterTerms:
    """Plain implementation of :class:`SealedEvaluationCharter`.

    Attributes:
        charter_digest: Digest of the charter the site signed.
        allowed_metric_ids: Metric identifiers the charter permits.
        minimum_group_size: Smallest minimum-cell size the charter permits.
    """

    charter_digest: str
    allowed_metric_ids: frozenset[str]
    minimum_group_size: int = DEFAULT_FEDERATED_METRIC_MINIMUM_GROUP_SIZE

    def __post_init__(self) -> None:
        if not _is_sha256(self.charter_digest):
            raise SealedEvaluationFormatError("invalid charter digest")
        allowed = frozenset(self.allowed_metric_ids)
        if not allowed or not all(_matches(_METRIC_ID_RE, item) for item in allowed):
            raise SealedEvaluationFormatError("invalid chartered metric identifiers")
        _require_group_size(self.minimum_group_size, SealedEvaluationFormatError)
        object.__setattr__(self, "allowed_metric_ids", allowed)


@dataclass(frozen=True, slots=True)
class SealedMetricSpec:
    """One requested metric and its public clipping bounds.

    Each case contributes one value inside ``[lower_bound, upper_bound]`` or
    ``None`` when the metric does not apply to that case. The released
    aggregate is the mean over contributing cases, so a single case changes it
    by at most ``(upper_bound - lower_bound) / n``.

    Attributes:
        metric_id: Public metric identifier, for example
            ``direct_identifier_recall.lang-de``.
        metric_kind: ``rate`` (bounds within zero and one) or ``bounded_mean``.
            Count metrics are not released by sealed evaluation.
        lower_bound: Public lower clipping bound.
        upper_bound: Public upper clipping bound.
    """

    metric_id: str
    metric_kind: FederatedMetricKind = FederatedMetricKind.RATE
    lower_bound: float = 0.0
    upper_bound: float = 1.0

    def __post_init__(self) -> None:
        if not _matches(_METRIC_ID_RE, self.metric_id):
            raise SealedEvaluationFormatError("invalid sealed metric identifier")
        if self.metric_kind not in (
            FederatedMetricKind.RATE,
            FederatedMetricKind.BOUNDED_MEAN,
        ):
            raise SealedEvaluationFormatError("unsupported sealed metric kind")
        lower = _finite_number(self.lower_bound)
        upper = _finite_number(self.upper_bound)
        if lower is None or upper is None or lower >= upper:
            raise SealedEvaluationFormatError("invalid sealed metric bounds")
        if self.metric_kind is FederatedMetricKind.RATE and (lower < 0 or upper > 1):
            raise SealedEvaluationFormatError("invalid sealed metric bounds")
        object.__setattr__(self, "lower_bound", float(lower))
        object.__setattr__(self, "upper_bound", float(upper))

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical metric-spec mapping."""
        return {
            "lower_bound": self.lower_bound,
            "metric_id": self.metric_id,
            "metric_kind": self.metric_kind.value,
            "upper_bound": self.upper_bound,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> SealedMetricSpec:
        """Parse a closed metric-spec mapping."""
        if type(payload) is not dict or set(payload) != _METRIC_SPEC_FIELDS:
            raise SealedEvaluationFormatError("invalid sealed metric fields")
        try:
            kind = FederatedMetricKind(payload["metric_kind"])
        except (TypeError, ValueError):
            raise SealedEvaluationFormatError(
                "unsupported sealed metric kind"
            ) from None
        return cls(
            metric_id=payload["metric_id"],
            metric_kind=kind,
            lower_bound=payload["lower_bound"],
            upper_bound=payload["upper_bound"],
        )


@dataclass(frozen=True, slots=True)
class SealedEvaluationRequest:
    """A digest-only request from the coordinator to one evaluator site.

    Attributes:
        request_nonce: Coordinator-chosen ``sha256:`` nonce for replay control.
        model_digest: Digest of the immutable model artifact.
        model_signature: Coordinator signature over the model digest; see
            :func:`sealed_model_signing_payload`.
        holdout_commitment_digest: The site's published holdout commitment.
        charter_digest: Digest of the charter the request is made under.
        scorer_digest: Digest of the scoring harness both parties agreed on.
        metrics: Requested metrics, unique by identifier.
        minimum_group_size: Minimum contributing cases per released metric.
        confidence_level: Two-sided interval confidence, between zero and one.
        release_decimals: Rounding precision for released values.
        expected_environment_digest: Optional environment-lock digest the site
            must match.
        schema_version: Request schema version.
    """

    request_nonce: str
    model_digest: str
    model_signature: SealedSignature
    holdout_commitment_digest: str
    charter_digest: str
    scorer_digest: str
    metrics: tuple[SealedMetricSpec, ...]
    minimum_group_size: int = DEFAULT_FEDERATED_METRIC_MINIMUM_GROUP_SIZE
    confidence_level: float = DEFAULT_SEALED_CONFIDENCE_LEVEL
    release_decimals: int = DEFAULT_SEALED_RELEASE_DECIMALS
    expected_environment_digest: str | None = None
    schema_version: str = SEALED_EVALUATION_REQUEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SEALED_EVALUATION_REQUEST_SCHEMA_VERSION:
            raise SealedEvaluationFormatError("unsupported sealed request schema")
        for value in (
            self.request_nonce,
            self.model_digest,
            self.holdout_commitment_digest,
            self.charter_digest,
            self.scorer_digest,
        ):
            if not _is_sha256(value):
                raise SealedEvaluationFormatError("invalid sealed request digest")
        if self.expected_environment_digest is not None and not _is_sha256(
            self.expected_environment_digest
        ):
            raise SealedEvaluationFormatError("invalid sealed request digest")
        if not isinstance(self.model_signature, SealedSignature):
            raise SealedEvaluationFormatError("invalid sealed model signature")
        metrics = tuple(self.metrics)
        if not metrics or not all(isinstance(m, SealedMetricSpec) for m in metrics):
            raise SealedEvaluationFormatError("invalid sealed request metrics")
        identifiers = [metric.metric_id for metric in metrics]
        if len(set(identifiers)) != len(identifiers):
            raise SealedEvaluationFormatError("duplicate sealed request metric")
        _require_group_size(self.minimum_group_size, SealedEvaluationFormatError)
        confidence = _finite_number(self.confidence_level)
        if type(confidence) is not float or not 0 < confidence < 1:
            raise SealedEvaluationFormatError("invalid sealed confidence level")
        if (
            type(self.release_decimals) is not int
            or self.release_decimals not in SEALED_RELEASE_DECIMAL_CHOICES
        ):
            raise SealedEvaluationFormatError("invalid sealed release precision")
        object.__setattr__(
            self, "metrics", tuple(sorted(metrics, key=lambda m: m.metric_id))
        )

    @property
    def metric_ids(self) -> tuple[str, ...]:
        """Requested metric identifiers in canonical order."""
        return tuple(metric.metric_id for metric in self.metrics)

    @property
    def request_digest(self) -> str:
        """Digest of the canonical request mapping."""
        return _digest_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical request mapping."""
        return {
            "charter_digest": self.charter_digest,
            "confidence_level": self.confidence_level,
            "expected_environment_digest": self.expected_environment_digest,
            "holdout_commitment_digest": self.holdout_commitment_digest,
            "metrics": [metric.to_dict() for metric in self.metrics],
            "minimum_group_size": self.minimum_group_size,
            "model_digest": self.model_digest,
            "model_signature": self.model_signature.to_dict(),
            "release_decimals": self.release_decimals,
            "request_nonce": self.request_nonce,
            "schema_version": self.schema_version,
            "scorer_digest": self.scorer_digest,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with a trailing newline."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, payload: Any) -> SealedEvaluationRequest:
        """Parse a closed request mapping and reject unknown fields."""
        if type(payload) is not dict or set(payload) != _REQUEST_FIELDS:
            raise SealedEvaluationFormatError("invalid sealed request fields")
        metrics = payload["metrics"]
        if type(metrics) is not list:
            raise SealedEvaluationFormatError("invalid sealed request metrics")
        return cls(
            request_nonce=payload["request_nonce"],
            model_digest=payload["model_digest"],
            model_signature=SealedSignature.from_dict(payload["model_signature"]),
            holdout_commitment_digest=payload["holdout_commitment_digest"],
            charter_digest=payload["charter_digest"],
            scorer_digest=payload["scorer_digest"],
            metrics=tuple(SealedMetricSpec.from_dict(item) for item in metrics),
            minimum_group_size=payload["minimum_group_size"],
            confidence_level=payload["confidence_level"],
            release_decimals=payload["release_decimals"],
            expected_environment_digest=payload["expected_environment_digest"],
            schema_version=payload["schema_version"],
        )


@dataclass(frozen=True, slots=True)
class SealedEvaluationResult:
    """The only artifact a site releases after a sealed evaluation.

    Attributes:
        request_digest: Digest of the request this result answers.
        model_digest: Digest of the evaluated immutable model.
        holdout_commitment_digest: Digest of the site's holdout commitment.
        charter_digest: Digest of the charter the evaluation ran under.
        scorer_digest: Digest of the scoring harness.
        environment_lock_digest: Digest of the evaluator's environment lock.
        evaluator_digest: Pseudonymous evaluator identity digest.
        case_count_band: Coarse band of evaluated cases; no exact count.
        metrics: One envelope per requested metric, ordered by identifier.
        result_digest: Digest of every other field except ``signature``.
        signature: Evaluator signature over :func:`sealed_result_signing_payload`.
        schema_version: Result schema version.
    """

    request_digest: str
    model_digest: str
    holdout_commitment_digest: str
    charter_digest: str
    scorer_digest: str
    environment_lock_digest: str
    evaluator_digest: str
    case_count_band: FederatedParticipantCountBand
    metrics: tuple[FederatedMetricEnvelope, ...]
    result_digest: str
    signature: SealedSignature
    schema_version: str = SEALED_EVALUATION_RESULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SEALED_EVALUATION_RESULT_SCHEMA_VERSION:
            raise SealedEvaluationFormatError("unsupported sealed result schema")
        for value in (
            self.request_digest,
            self.model_digest,
            self.holdout_commitment_digest,
            self.charter_digest,
            self.scorer_digest,
            self.environment_lock_digest,
            self.evaluator_digest,
            self.result_digest,
        ):
            if not _is_sha256(value):
                raise SealedEvaluationFormatError("invalid sealed result digest")
        if not isinstance(self.case_count_band, FederatedParticipantCountBand):
            raise SealedEvaluationFormatError("invalid sealed case count band")
        metrics = tuple(self.metrics)
        if not metrics or not all(
            isinstance(m, FederatedMetricEnvelope) for m in metrics
        ):
            raise SealedEvaluationFormatError("invalid sealed result metrics")
        identifiers = [metric.metric_id for metric in metrics]
        if identifiers != sorted(set(identifiers)):
            raise SealedEvaluationFormatError("invalid sealed result metrics")
        if not isinstance(self.signature, SealedSignature):
            raise SealedEvaluationFormatError("invalid sealed result signature")
        object.__setattr__(self, "metrics", metrics)

    @property
    def metric_ids(self) -> tuple[str, ...]:
        """Released metric identifiers in canonical order."""
        return tuple(metric.metric_id for metric in self.metrics)

    def metric(self, metric_id: str) -> FederatedMetricEnvelope:
        """Return the envelope for ``metric_id``.

        Raises:
            KeyError: When the metric was not released. The key is not echoed.
        """
        for envelope in self.metrics:
            if envelope.metric_id == metric_id:
                return envelope
        raise KeyError("metric not released")

    def unsigned_dict(self) -> dict[str, Any]:
        """Return the mapping covered by ``result_digest``."""
        return _result_body(
            request_digest=self.request_digest,
            model_digest=self.model_digest,
            holdout_commitment_digest=self.holdout_commitment_digest,
            charter_digest=self.charter_digest,
            scorer_digest=self.scorer_digest,
            environment_lock_digest=self.environment_lock_digest,
            evaluator_digest=self.evaluator_digest,
            case_count_band=self.case_count_band,
            metrics=self.metrics,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical, value-free release mapping."""
        payload = self.unsigned_dict()
        payload["result_digest"] = self.result_digest
        payload["signature"] = self.signature.to_dict()
        return payload

    def to_json(self) -> str:
        """Return byte-stable JSON with a trailing newline."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, payload: Any) -> SealedEvaluationResult:
        """Parse a closed result mapping and reject unknown fields."""
        if type(payload) is not dict or set(payload) != _RESULT_FIELDS:
            raise SealedEvaluationFormatError("invalid sealed result fields")
        metrics = payload["metrics"]
        if type(metrics) is not list:
            raise SealedEvaluationFormatError("invalid sealed result metrics")
        try:
            envelopes = tuple(FederatedMetricEnvelope.from_dict(m) for m in metrics)
            band = FederatedParticipantCountBand(payload["case_count_band"])
        except (FederatedMetricError, TypeError, ValueError):
            raise SealedEvaluationFormatError("invalid sealed result metrics") from None
        return cls(
            request_digest=payload["request_digest"],
            model_digest=payload["model_digest"],
            holdout_commitment_digest=payload["holdout_commitment_digest"],
            charter_digest=payload["charter_digest"],
            scorer_digest=payload["scorer_digest"],
            environment_lock_digest=payload["environment_lock_digest"],
            evaluator_digest=payload["evaluator_digest"],
            case_count_band=band,
            metrics=envelopes,
            result_digest=payload["result_digest"],
            signature=SealedSignature.from_dict(payload["signature"]),
            schema_version=payload["schema_version"],
        )

    @classmethod
    def from_json(cls, text: str) -> SealedEvaluationResult:
        """Parse a JSON result document with strict number handling."""
        try:
            payload = json.loads(text, parse_constant=_reject_constant)
        except (TypeError, ValueError):
            raise SealedEvaluationFormatError("invalid sealed result fields") from None
        return cls.from_dict(payload)


@dataclass(frozen=True, slots=True)
class SealedResultVerification:
    """A value-free verification outcome for one sealed result.

    Attributes:
        valid: Whether every requested check passed.
        reason_codes: ``("valid",)`` or the sorted failure codes.
        schema_version: Verification schema version.
    """

    valid: bool
    reason_codes: tuple[str, ...]
    schema_version: str = SEALED_EVALUATION_VERIFICATION_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic mapping containing codes only."""
        return {
            "reason_codes": list(self.reason_codes),
            "schema_version": self.schema_version,
            "valid": self.valid,
        }


class HmacSealedKey:
    """Shared-key HMAC-SHA256 signer and verifier for air-gapped exchanges.

    Real deployments should plug asymmetric site identity keys in through
    :class:`SealedSigner` and :class:`SealedSignatureVerifier`. The key bytes
    are never rendered by ``repr`` or included in any output.
    """

    __slots__ = ("_key", "_key_id")

    def __init__(self, *, key_id: str, key: bytes) -> None:
        if not _matches(_KEY_ID_RE, key_id):
            raise SealedEvaluationFormatError("invalid sealed signature key id")
        if type(key) is not bytes or len(key) < 16:
            raise SealedEvaluationFormatError("sealed signing key is too short")
        self._key_id = key_id
        self._key = key

    def __repr__(self) -> str:
        return f"HmacSealedKey(key_id={self._key_id!r})"

    @property
    def key_id(self) -> str:
        """Public key handle."""
        return self._key_id

    def sign(self, payload: bytes) -> SealedSignature:
        """Return an HMAC-SHA256 signature over ``payload``."""
        value = hmac.new(self._key, payload, hashlib.sha256).hexdigest()
        return SealedSignature(
            algorithm=SEALED_SIGNATURE_ALGORITHM_HMAC_SHA256,
            key_id=self._key_id,
            value=value,
        )

    def verify(self, payload: bytes, signature: SealedSignature) -> bool:
        """Return whether ``signature`` was produced by this key."""
        if (
            not isinstance(signature, SealedSignature)
            or signature.algorithm != SEALED_SIGNATURE_ALGORITHM_HMAC_SHA256
            or signature.key_id != self._key_id
        ):
            return False
        return hmac.compare_digest(self.sign(payload).value, signature.value)


class InMemorySealedRequestLedger:
    """Admit each request digest once, up to a fixed query budget.

    Repeated or unbounded queries against one holdout let a coordinator
    difference released aggregates. The ledger refuses a replayed request and
    any request beyond ``max_requests``. Sites that need persistence plug a
    durable store in through :class:`SealedRequestLedger`.
    """

    def __init__(self, *, max_requests: int) -> None:
        if type(max_requests) is not int or max_requests < 1:
            raise SealedEvaluationFormatError("invalid sealed query budget")
        self._max_requests = max_requests
        self._seen: set[str] = set()
        self._lock = threading.Lock()

    @property
    def remaining(self) -> int:
        """Number of requests the ledger will still admit."""
        with self._lock:
            return self._max_requests - len(self._seen)

    def admit(self, request_digest: str) -> SealedEvaluationRefusal | None:
        """Record ``request_digest`` or return the refusal that applies."""
        with self._lock:
            if request_digest in self._seen:
                return SealedEvaluationRefusal.REQUEST_REPLAYED
            if len(self._seen) >= self._max_requests:
                return SealedEvaluationRefusal.QUERY_BUDGET_EXHAUSTED
            self._seen.add(request_digest)
            return None


class DeterministicLaplaceNoise:
    """Laplace noise derived from a site-held seed and the request digest.

    The same seed and request always produce the same noise, so repeating a
    request cannot average noise away, and a different request draws fresh
    noise. Pair it with a request ledger to bound differencing across
    requests. Privacy accounting for the spent budget belongs to the
    federation's accountant; this class only reports its mechanism.

    Args:
        seed: Site-held secret seed of at least 16 bytes.
        epsilon: Per-metric, per-request Laplace epsilon.
    """

    __slots__ = ("_epsilon", "_seed")

    def __init__(self, *, seed: bytes, epsilon: float) -> None:
        if type(seed) is not bytes or len(seed) < 16:
            raise SealedEvaluationFormatError("sealed noise seed is too short")
        value = _finite_number(epsilon)
        if value is None or value <= 0:
            raise SealedEvaluationFormatError("invalid sealed noise epsilon")
        self._seed = seed
        self._epsilon = float(value)

    def __repr__(self) -> str:
        return f"DeterministicLaplaceNoise(epsilon={self._epsilon!r})"

    @property
    def mechanism(self) -> FederatedPrivacyMechanism:
        """Always :attr:`FederatedPrivacyMechanism.LAPLACE`."""
        return FederatedPrivacyMechanism.LAPLACE

    @property
    def mechanism_version(self) -> str:
        """Mechanism parameter version."""
        return SEALED_NOISE_MECHANISM_VERSION

    @property
    def epsilon(self) -> float:
        """Per-metric, per-request epsilon."""
        return self._epsilon

    def sample(
        self, *, request_digest: str, metric_id: str, sensitivity: float
    ) -> float:
        """Return deterministic Laplace noise for one metric and request."""
        message = _NOISE_DOMAIN + request_digest.encode("ascii") + b"\0"
        message += metric_id.encode("ascii")
        digest = hmac.new(self._seed, message, hashlib.sha256).digest()
        raw = int.from_bytes(digest, "big")
        uniform = (raw + 0.5) / float(1 << 256) - 0.5
        scale = sensitivity / self._epsilon
        return -scale * math.copysign(1.0, uniform) * math.log1p(-2 * abs(uniform))

    def margin(self, *, sensitivity: float, confidence_level: float) -> float:
        """Return the two-sided Laplace quantile for ``confidence_level``."""
        return (sensitivity / self._epsilon) * math.log(1 / (1 - confidence_level))


class SealedFederatedClient:
    """Runs sealed evaluations for one evaluator site.

    Args:
        model: Loaded immutable model with a site-computed artifact digest.
        holdout: Site-local holdout bound to a published commitment.
        scorer: Site-local scorer whose digest the request pins.
        charter: Charter terms the site signed.
        model_verifier: Verifies the coordinator's model signature.
        signer: Signs the released result with the evaluator's key.
        evaluator_digest: Pseudonymous evaluator identity digest.
        environment: Verified environment lock for this runtime.
        ledger: Replay and query-budget control. Defaults to a ledger that
            admits a single request.
        noise: Optional deterministic privacy noise for released aggregates.
        local_retention: Optional site-local sink for raw outputs.
    """

    def __init__(
        self,
        *,
        model: SealedModel,
        holdout: SealedHoldout,
        scorer: SealedCaseScorer,
        charter: SealedEvaluationCharter,
        model_verifier: SealedSignatureVerifier,
        signer: SealedSigner,
        evaluator_digest: str,
        environment: SealedEnvironmentLock,
        ledger: SealedRequestLedger | None = None,
        noise: SealedReleaseNoise | None = None,
        local_retention: SealedLocalRetention | None = None,
    ) -> None:
        if not _is_sha256(evaluator_digest):
            raise SealedEvaluationFormatError("invalid evaluator digest")
        self._model = model
        self._holdout = holdout
        self._scorer = scorer
        self._charter = charter
        self._model_verifier = model_verifier
        self._signer = signer
        self._evaluator_digest = evaluator_digest
        self._environment = environment
        self._ledger = ledger or InMemorySealedRequestLedger(max_requests=1)
        self._noise = noise
        self._local_retention = local_retention

    def evaluate(self, request: SealedEvaluationRequest) -> SealedEvaluationResult:
        """Evaluate the requested model on the site holdout and sign the result.

        Pre-execution checks run in a fixed order: request shape, charter,
        model signature, model digest, holdout commitment, scorer, and
        environment. The ledger then admits the request; an admitted request
        stays spent even when execution later fails.

        Raises:
            SealedEvaluationError: With a closed refusal code.
        """
        if not isinstance(request, SealedEvaluationRequest):
            raise SealedEvaluationError(SealedEvaluationRefusal.INVALID_REQUEST)
        environment_digest = self._check_preconditions(request)
        request_digest = request.request_digest
        refusal = self._ledger.admit(request_digest)
        if refusal is not None:
            raise SealedEvaluationError(refusal)

        observations, case_count = self._run_sealed(request)
        envelopes = tuple(
            self._release_metric(request, request_digest, spec, observations[index])
            for index, spec in enumerate(request.metrics)
        )
        case_count_band = _participant_band(case_count, request.minimum_group_size)
        body = _result_body(
            request_digest=request_digest,
            model_digest=request.model_digest,
            holdout_commitment_digest=request.holdout_commitment_digest,
            charter_digest=request.charter_digest,
            scorer_digest=request.scorer_digest,
            environment_lock_digest=environment_digest,
            evaluator_digest=self._evaluator_digest,
            case_count_band=case_count_band,
            metrics=envelopes,
        )
        result_digest = _digest_json(body)
        try:
            signature = self._signer.sign(sealed_result_signing_payload(result_digest))
        except Exception:  # noqa: BLE001 - signer failures must not leak details
            raise SealedEvaluationError(
                SealedEvaluationRefusal.SIGNING_FAILED
            ) from None
        if not isinstance(signature, SealedSignature):
            raise SealedEvaluationError(SealedEvaluationRefusal.SIGNING_FAILED)
        return SealedEvaluationResult(
            request_digest=request_digest,
            model_digest=request.model_digest,
            holdout_commitment_digest=request.holdout_commitment_digest,
            charter_digest=request.charter_digest,
            scorer_digest=request.scorer_digest,
            environment_lock_digest=environment_digest,
            evaluator_digest=self._evaluator_digest,
            case_count_band=case_count_band,
            metrics=envelopes,
            result_digest=result_digest,
            signature=signature,
        )

    def _check_preconditions(self, request: SealedEvaluationRequest) -> str:
        charter = self._charter
        if not hmac.compare_digest(request.charter_digest, charter.charter_digest):
            raise SealedEvaluationError(SealedEvaluationRefusal.CHARTER_MISMATCH)
        allowed = frozenset(charter.allowed_metric_ids)
        if not set(request.metric_ids) <= allowed:
            raise SealedEvaluationError(SealedEvaluationRefusal.METRIC_NOT_CHARTERED)
        if request.minimum_group_size < charter.minimum_group_size:
            raise SealedEvaluationError(
                SealedEvaluationRefusal.MINIMUM_GROUP_BELOW_CHARTER
            )
        try:
            signed = self._model_verifier.verify(
                sealed_model_signing_payload(request.model_digest),
                request.model_signature,
            )
        except Exception:  # noqa: BLE001 - verifier failures fail closed
            signed = False
        if signed is not True:
            raise SealedEvaluationError(SealedEvaluationRefusal.MODEL_SIGNATURE_INVALID)
        if not _digest_equal(self._model.artifact_digest, request.model_digest):
            raise SealedEvaluationError(SealedEvaluationRefusal.MODEL_DIGEST_MISMATCH)
        if not _digest_equal(
            self._holdout.commitment_digest, request.holdout_commitment_digest
        ):
            raise SealedEvaluationError(
                SealedEvaluationRefusal.HOLDOUT_COMMITMENT_MISMATCH
            )
        if not _digest_equal(self._scorer.scorer_digest, request.scorer_digest):
            raise SealedEvaluationError(SealedEvaluationRefusal.SCORER_MISMATCH)
        environment_digest = self._environment.lock_digest
        if not _is_sha256(environment_digest) or (
            request.expected_environment_digest is not None
            and not hmac.compare_digest(
                environment_digest, request.expected_environment_digest
            )
        ):
            raise SealedEvaluationError(SealedEvaluationRefusal.ENVIRONMENT_MISMATCH)
        return environment_digest

    def _run_sealed(
        self, request: SealedEvaluationRequest
    ) -> tuple[list[list[float]], int]:
        specs = request.metrics
        expected_ids = frozenset(request.metric_ids)
        observations: list[list[float]] = [[] for _ in specs]
        case_count = 0
        failure = SealedEvaluationRefusal.HOLDOUT_READ_FAILED
        with _sealed_network_guard() as egress:
            try:
                for case in self._holdout.iter_cases():
                    case_count += 1
                    failure = SealedEvaluationRefusal.MODEL_EXECUTION_FAILED
                    prediction = self._model.predict(case)
                    failure = SealedEvaluationRefusal.SCORER_FAILED
                    scores = self._scorer.score(case, prediction)
                    failure = SealedEvaluationRefusal.INVALID_OBSERVATION
                    _collect_observations(specs, expected_ids, scores, observations)
                    if self._local_retention is not None:
                        failure = SealedEvaluationRefusal.LOCAL_RETENTION_FAILED
                        self._local_retention.retain(case, prediction, scores)
                    failure = SealedEvaluationRefusal.HOLDOUT_READ_FAILED
            except Exception:  # noqa: BLE001 - site exceptions never leave the site
                code = failure
                if egress.attempts:
                    code = SealedEvaluationRefusal.NETWORK_EGRESS_ATTEMPTED
                raise SealedEvaluationError(code) from None
        if egress.attempts:
            raise SealedEvaluationError(
                SealedEvaluationRefusal.NETWORK_EGRESS_ATTEMPTED
            )
        if case_count == 0:
            raise SealedEvaluationError(SealedEvaluationRefusal.EMPTY_HOLDOUT)
        return observations, case_count

    def _release_metric(
        self,
        request: SealedEvaluationRequest,
        request_digest: str,
        spec: SealedMetricSpec,
        values: list[float],
    ) -> FederatedMetricEnvelope:
        minimum = request.minimum_group_size
        noise = self._noise
        mechanism = (
            FederatedPrivacyMechanism.THRESHOLD_ONLY
            if noise is None
            else noise.mechanism
        )
        version = (
            SEALED_NOISE_MECHANISM_VERSION if noise is None else noise.mechanism_version
        )
        common: dict[str, Any] = {
            "metric_id": spec.metric_id,
            "metric_kind": spec.metric_kind,
            "clipping_lower_bound": spec.lower_bound,
            "clipping_upper_bound": spec.upper_bound,
            "privacy_mechanism": mechanism,
            "privacy_mechanism_version": version,
            "participant_count": len(values),
            "minimum_group_size": minimum,
        }
        if len(values) < minimum:
            return build_federated_metric_envelope(
                aggregate_value=spec.lower_bound, **common
            )
        released = _release_interval(
            spec=spec,
            values=values,
            effective_n=_band_floor(len(values), minimum),
            confidence_level=request.confidence_level,
            decimals=request.release_decimals,
            noise=noise,
            request_digest=request_digest,
        )
        return build_federated_metric_envelope(
            aggregate_value=released[0],
            uncertainty_method=FederatedUncertaintyMethod.CONFIDENCE_INTERVAL,
            uncertainty_lower_bound=released[1],
            uncertainty_upper_bound=released[2],
            confidence_level=request.confidence_level,
            **common,
        )


def sealed_model_signing_payload(model_digest: str) -> bytes:
    """Return the domain-separated bytes a coordinator signs for a model.

    Args:
        model_digest: Lowercase ``sha256:`` digest of the immutable artifact.

    Returns:
        Bytes to pass to :meth:`SealedSigner.sign`.
    """
    if not _is_sha256(model_digest):
        raise SealedEvaluationFormatError("invalid sealed model digest")
    return _MODEL_SIGNING_DOMAIN + model_digest.encode("ascii")


def sealed_result_signing_payload(result_digest: str) -> bytes:
    """Return the domain-separated bytes an evaluator signs for a result.

    Args:
        result_digest: Lowercase ``sha256:`` digest of the unsigned result.

    Returns:
        Bytes to pass to :meth:`SealedSigner.sign`.
    """
    if not _is_sha256(result_digest):
        raise SealedEvaluationFormatError("invalid sealed result digest")
    return _RESULT_SIGNING_DOMAIN + result_digest.encode("ascii")


def verify_sealed_evaluation_result(
    result: SealedEvaluationResult | Mapping[str, Any],
    *,
    verifier: SealedSignatureVerifier,
    request: SealedEvaluationRequest | None = None,
    trusted_evaluator_digests: Collection[str] | None = None,
) -> SealedResultVerification:
    """Verify a received sealed result offline.

    Args:
        result: A parsed result or its JSON-compatible mapping.
        verifier: Verifies the evaluator signature against trusted keys.
        request: When given, the result must answer exactly this request.
        trusted_evaluator_digests: When given, the evaluator digest must be
            one of these pseudonymous identities.

    Returns:
        A value-free verification with sorted reason codes.
    """
    if not isinstance(result, SealedEvaluationResult):
        try:
            result = SealedEvaluationResult.from_dict(
                dict(result) if isinstance(result, Mapping) else result
            )
        except SealedEvaluationFormatError:
            return SealedResultVerification(False, (REASON_INVALID_RESULT,))
    reasons: set[str] = set()
    if not hmac.compare_digest(
        _digest_json(result.unsigned_dict()), result.result_digest
    ):
        reasons.add(REASON_RESULT_DIGEST_MISMATCH)
    try:
        signed = verifier.verify(
            sealed_result_signing_payload(result.result_digest), result.signature
        )
    except Exception:  # noqa: BLE001 - verifier failures fail closed
        signed = False
    if signed is not True:
        reasons.add(REASON_SIGNATURE_INVALID)
    if request is not None:
        if (
            result.request_digest != request.request_digest
            or result.model_digest != request.model_digest
            or result.holdout_commitment_digest != request.holdout_commitment_digest
            or result.charter_digest != request.charter_digest
            or result.scorer_digest != request.scorer_digest
            or (
                request.expected_environment_digest is not None
                and result.environment_lock_digest
                != request.expected_environment_digest
            )
        ):
            reasons.add(REASON_REQUEST_MISMATCH)
        if result.metric_ids != request.metric_ids or any(
            envelope.minimum_group_size != request.minimum_group_size
            for envelope in result.metrics
        ):
            reasons.add(REASON_METRIC_SET_MISMATCH)
    if trusted_evaluator_digests is not None and (
        result.evaluator_digest not in frozenset(trusted_evaluator_digests)
    ):
        reasons.add(REASON_UNTRUSTED_EVALUATOR)
    if reasons:
        return SealedResultVerification(False, tuple(sorted(reasons)))
    return SealedResultVerification(True, (REASON_VALID,))


class _EgressCounter:
    __slots__ = ("attempts",)

    def __init__(self) -> None:
        self.attempts = 0


_GUARD_LOCK: Final = threading.Lock()


@contextmanager
def _sealed_network_guard() -> Iterator[_EgressCounter]:
    """Block and count outbound socket use for the duration of a sealed run.

    This is defense in depth inside the evaluator process. Sites should still
    run sealed evaluation in an OS-level network-isolated environment. Sealed
    runs are serialized so the patch is installed and restored exactly once.
    """
    counter = _EgressCounter()

    def blocked(*_args: Any, **_kwargs: Any) -> Any:
        counter.attempts += 1
        raise SealedNetworkEgressError()

    with _GUARD_LOCK:
        originals = (
            socket.socket.connect,
            socket.socket.connect_ex,
            socket.socket.sendto,
            socket.create_connection,
            socket.getaddrinfo,
        )
        socket.socket.connect = blocked  # type: ignore[method-assign]
        socket.socket.connect_ex = blocked  # type: ignore[method-assign]
        socket.socket.sendto = blocked  # type: ignore[method-assign]
        socket.create_connection = blocked  # type: ignore[assignment]
        socket.getaddrinfo = blocked  # type: ignore[assignment]
        try:
            yield counter
        finally:
            (
                socket.socket.connect,  # type: ignore[method-assign]
                socket.socket.connect_ex,  # type: ignore[method-assign]
                socket.socket.sendto,  # type: ignore[method-assign]
                socket.create_connection,  # type: ignore[assignment]
                socket.getaddrinfo,  # type: ignore[assignment]
            ) = originals


def _collect_observations(
    specs: tuple[SealedMetricSpec, ...],
    expected_ids: frozenset[str],
    scores: Mapping[str, float | None],
    observations: list[list[float]],
) -> None:
    if not isinstance(scores, Mapping) or frozenset(scores) != expected_ids:
        raise SealedEvaluationError(SealedEvaluationRefusal.INVALID_OBSERVATION)
    for index, spec in enumerate(specs):
        value = scores[spec.metric_id]
        if value is None:
            continue
        number = _finite_number(value)
        if number is None or not spec.lower_bound <= number <= spec.upper_bound:
            raise SealedEvaluationError(SealedEvaluationRefusal.INVALID_OBSERVATION)
        observations[index].append(float(number))


def _release_interval(
    *,
    spec: SealedMetricSpec,
    values: list[float],
    effective_n: int,
    confidence_level: float,
    decimals: int,
    noise: SealedReleaseNoise | None,
    request_digest: str,
) -> tuple[float, float, float]:
    """Return the rounded value and interval released for one metric.

    The sampling half-width uses the largest variance a bounded value can
    have and the lower edge of the disclosed participant band, so the width
    depends only on public parameters and never reveals the exact count. A
    noise mechanism adds its two-sided quantile to the half-width.
    """
    lower, upper = spec.lower_bound, spec.upper_bound
    width = upper - lower
    value = math.fsum(values) / len(values)
    z_score = NormalDist().inv_cdf(0.5 + confidence_level / 2)
    half_width = z_score * width / (2 * math.sqrt(effective_n))
    if noise is not None:
        sensitivity = width / effective_n
        value += noise.sample(
            request_digest=request_digest,
            metric_id=spec.metric_id,
            sensitivity=sensitivity,
        )
        half_width += noise.margin(
            sensitivity=sensitivity, confidence_level=confidence_level
        )
    value = min(max(value, lower), upper)
    scale = 10**decimals
    released = min(max(round(value, decimals), lower), upper)
    interval_lower = max(math.floor((value - half_width) * scale) / scale, lower)
    interval_upper = min(math.ceil((value + half_width) * scale) / scale, upper)
    interval_lower = min(round(interval_lower, decimals), released)
    interval_upper = max(round(interval_upper, decimals), released)
    return released, interval_lower, interval_upper


def _result_body(
    *,
    request_digest: str,
    model_digest: str,
    holdout_commitment_digest: str,
    charter_digest: str,
    scorer_digest: str,
    environment_lock_digest: str,
    evaluator_digest: str,
    case_count_band: FederatedParticipantCountBand,
    metrics: tuple[FederatedMetricEnvelope, ...],
) -> dict[str, Any]:
    return {
        "case_count_band": case_count_band.value,
        "charter_digest": charter_digest,
        "environment_lock_digest": environment_lock_digest,
        "evaluator_digest": evaluator_digest,
        "holdout_commitment_digest": holdout_commitment_digest,
        "metrics": [metric.to_dict() for metric in metrics],
        "model_digest": model_digest,
        "request_digest": request_digest,
        "schema_version": SEALED_EVALUATION_RESULT_SCHEMA_VERSION,
        "scorer_digest": scorer_digest,
    }


def _participant_band(count: int, minimum: int) -> FederatedParticipantCountBand:
    if count < minimum:
        return FederatedParticipantCountBand.SUPPRESSED
    if count < minimum * 2:
        return FederatedParticipantCountBand.MINIMUM_TO_UNDER_DOUBLE
    if count < minimum * 4:
        return FederatedParticipantCountBand.DOUBLE_TO_UNDER_FOURFOLD
    return FederatedParticipantCountBand.FOURFOLD_OR_MORE


def _band_floor(count: int, minimum: int) -> int:
    band = _participant_band(count, minimum)
    if band is FederatedParticipantCountBand.FOURFOLD_OR_MORE:
        return minimum * 4
    if band is FederatedParticipantCountBand.DOUBLE_TO_UNDER_FOURFOLD:
        return minimum * 2
    return minimum


def _digest_json(payload: Mapping[str, Any]) -> str:
    text = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest_equal(left: object, right: str) -> bool:
    return _is_sha256(left) and hmac.compare_digest(str(left), right)


def _is_sha256(value: object) -> bool:
    return type(value) is str and _SHA256_RE.fullmatch(value) is not None


def _matches(pattern: re.Pattern[str], value: object) -> bool:
    return type(value) is str and pattern.fullmatch(value) is not None


def _finite_number(value: object) -> int | float | None:
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    return None


def _require_group_size(value: object, error: type[Exception]) -> None:
    if type(value) is not int or value < 2:
        raise error("invalid sealed minimum group size")


def _reject_constant(_value: str) -> None:
    raise ValueError("non-finite JSON constant")


__all__ = [
    "DEFAULT_SEALED_CONFIDENCE_LEVEL",
    "DEFAULT_SEALED_RELEASE_DECIMALS",
    "REASON_INVALID_RESULT",
    "REASON_METRIC_SET_MISMATCH",
    "REASON_REQUEST_MISMATCH",
    "REASON_RESULT_DIGEST_MISMATCH",
    "REASON_SIGNATURE_INVALID",
    "REASON_UNTRUSTED_EVALUATOR",
    "REASON_VALID",
    "SEALED_EVALUATION_REQUEST_SCHEMA_VERSION",
    "SEALED_EVALUATION_RESULT_SCHEMA_VERSION",
    "SEALED_EVALUATION_VERIFICATION_SCHEMA_VERSION",
    "SEALED_NOISE_MECHANISM_VERSION",
    "SEALED_RELEASE_DECIMAL_CHOICES",
    "SEALED_SIGNATURE_ALGORITHM_HMAC_SHA256",
    "DeterministicLaplaceNoise",
    "HmacSealedKey",
    "InMemorySealedRequestLedger",
    "SealedCaseScorer",
    "SealedCharterTerms",
    "SealedEnvironmentLock",
    "SealedEvaluationCharter",
    "SealedEvaluationError",
    "SealedEvaluationFormatError",
    "SealedEvaluationRefusal",
    "SealedEvaluationRequest",
    "SealedEvaluationResult",
    "SealedFederatedClient",
    "SealedHoldout",
    "SealedLocalRetention",
    "SealedMetricSpec",
    "SealedModel",
    "SealedNetworkEgressError",
    "SealedReleaseNoise",
    "SealedRequestLedger",
    "SealedResultVerification",
    "SealedSignature",
    "SealedSignatureVerifier",
    "SealedSigner",
    "sealed_model_signing_payload",
    "sealed_result_signing_payload",
    "verify_sealed_evaluation_result",
]
