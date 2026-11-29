"""Budgeted, replay-stable disclosure of federated evaluation metrics.

Sites keep their exact metric values and contributor counts local. A
coordinator that publishes cross-site metrics must also stop an analyst from
recovering what one site, or a small group, contributed by asking many
overlapping questions. :class:`FederatedMetricDisclosureService` is that
release gate. Each query is bound to the evaluated subject, the site set and
each site's population digest, the slice, the metric, the privacy mechanism
and the minimum group size, and every fresh release is recorded in a durable,
hash-chained ledger:

* An identical query returns the stored release, so repeating it yields no
  fresh noise draw and spends no budget.
* A query whose site set, together with earlier releases of the same metric
  and slice, would leave a set of sites smaller than the minimum site count or
  minimum group size isolable by differencing is refused.
* Differential-privacy releases are charged to an injected accountant, such as
  :class:`openmed.risk.privacy_budget.PrivacyBudgetLedger`, before they are
  returned. Threshold-only releases are counted against the query budget.
* Budget exhaustion, a ledger that fails verification or does not match the
  expected head after a restart, an accountant that disagrees with the ledger,
  missing clipping evidence and mixed privacy units all fail closed with a
  value-free reason code.

Receipts distinguish a private aggregate release (calibrated noise, accounted
budget) from metadata suppression (minimum-group thresholds only) and state a
formal differential-privacy claim only for an accounted release drawn from a
cryptographic noise source. This module never emits a site's value or count,
performs no network request and makes no clinical decision.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import random
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Final, Protocol

from openmed.core.errors import LegacyRootedError
from openmed.training.federated_metrics import (
    DEFAULT_FEDERATED_METRIC_MINIMUM_GROUP_SIZE,
    FederatedMetricEnvelope,
    FederatedMetricError,
    FederatedMetricKind,
    FederatedPrivacyMechanism,
    build_federated_metric_envelope,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_METRIC_QUERY_SCHEMA_VERSION: Final = (
    "openmed.training.federated.metric_disclosure_query.v1"
)
FEDERATED_METRIC_RECEIPT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.metric_disclosure_receipt.v1"
)
FEDERATED_METRIC_LEDGER_SCHEMA_VERSION: Final = (
    "openmed.training.federated.metric_disclosure_ledger_entry.v1"
)
FEDERATED_METRIC_DECISION_SCHEMA_VERSION: Final = (
    "openmed.training.federated.metric_disclosure_decision.v1"
)
#: Head digest of a ledger with no entries.
METRIC_DISCLOSURE_GENESIS_DIGEST: Final = "sha256:" + "0" * 64
#: Privacy mechanism versions this module implements.
SUPPORTED_DISCLOSURE_MECHANISM_VERSIONS: Final = frozenset({"v1"})
MAX_DISCLOSURE_SITES: Final = 1024
MAX_DISCLOSURE_LEDGER_ENTRIES: Final = 10_000

_SHA256: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_IDENTIFIER: Final = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_CONTEXT: Final = re.compile(r"[A-Za-z][A-Za-z0-9._-]{0,63}\Z")
_DOMAIN: Final = b"openmed.training.federated.metric_disclosure.v1\0"
_FLOAT_TOLERANCE: Final = 1e-9
_DP_MECHANISMS: Final = frozenset(
    {FederatedPrivacyMechanism.LAPLACE, FederatedPrivacyMechanism.GAUSSIAN}
)
_ENTRY_FIELDS: Final = frozenset(
    {
        "accountant_context",
        "delta",
        "disclosure_control",
        "drift_report_digest",
        "entry_digest",
        "epsilon",
        "formal_privacy_claim",
        "limitations",
        "population_digest",
        "previous_digest",
        "privacy_unit",
        "query",
        "query_digest",
        "release",
        "schema_version",
        "sequence",
        "site_populations",
        "suppressed",
        "test_only",
    }
)
_QUERY_FIELDS: Final = frozenset(
    {
        "clipping_lower_bound",
        "clipping_upper_bound",
        "delta",
        "epsilon",
        "metric_id",
        "metric_kind",
        "minimum_group_size",
        "privacy_mechanism",
        "privacy_mechanism_version",
        "schema_version",
        "site_digests",
        "slice_id",
        "subject_digest",
    }
)


class MetricDisclosureStatus(str, Enum):
    """Outcome of one disclosure request."""

    RELEASED = "released"
    REPLAYED = "replayed"
    REFUSED = "refused"


class MetricDisclosureReason(str, Enum):
    """Value-free reason codes for disclosure decisions and service state."""

    RELEASED = "released"
    SUPPRESSED_SMALL_GROUP = "suppressed_small_group"
    REPLAYED = "replayed"
    LEDGER_UNVERIFIED = "ledger_unverified"
    LEDGER_HEAD_MISMATCH = "ledger_head_mismatch"
    ACCOUNTANT_STATE_MISMATCH = "accountant_state_mismatch"
    LEDGER_WRITE_FAILED = "ledger_write_failed"
    MECHANISM_NOT_ALLOWED = "mechanism_not_allowed"
    MECHANISM_EVIDENCE_MISSING = "mechanism_evidence_missing"
    ACCOUNTANT_UNAVAILABLE = "accountant_unavailable"
    PRIVACY_BUDGET_EXHAUSTED = "privacy_budget_exhausted"
    QUERY_BUDGET_EXHAUSTED = "query_budget_exhausted"
    MINIMUM_GROUP_BELOW_POLICY = "minimum_group_below_policy"
    SITE_SET_TOO_SMALL = "site_set_too_small"
    SITE_AGGREGATE_MISSING = "site_aggregate_missing"
    SITE_AGGREGATE_MISMATCH = "site_aggregate_mismatch"
    MIXED_PRIVACY_UNITS = "mixed_privacy_units"
    OVERLAPPING_SITE_SETS = "overlapping_site_sets"
    METRIC_KIND_UNSUPPORTED = "metric_kind_unsupported"
    DRIFT_NOT_CLEARED = "drift_not_cleared"


class DisclosureControl(str, Enum):
    """Which privacy control produced a release."""

    #: Calibrated noise whose budget was charged to the accountant.
    PRIVATE_AGGREGATE_RELEASE = "private_aggregate_release"
    #: Minimum-group thresholds and query limits only; no added noise.
    METADATA_SUPPRESSION = "metadata_suppression"


class DisclosurePrivacyUnit(str, Enum):
    """The unit whose contribution the minimum group and budget protect."""

    PATIENT = "patient"
    ENCOUNTER = "encounter"
    DOCUMENT = "document"
    CASE = "case"


class DisclosureLimitation(str, Enum):
    """Closed caveats attached to a receipt."""

    NO_FORMAL_PRIVACY_GUARANTEE = "no_formal_privacy_guarantee"
    TEST_ONLY_NOISE_SOURCE = "test_only_noise_source"
    GROUP_SIZE_METADATA_USES_EXACT_COUNTS = "group_size_metadata_uses_exact_counts"
    SLICE_OVERLAP_NOT_AUDITED = "slice_overlap_not_audited"
    #: Noise is drawn with floating-point samplers, which can leak through
    #: the low-order bits of a release (Mironov, CCS 2012); the formal claim
    #: holds for the real-valued mechanism.
    FLOATING_POINT_NOISE = "floating_point_noise"


class MetricDisclosureError(ValueError, LegacyRootedError):
    """Raised for malformed inputs; the message never contains input values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable code such as ``invalid_query`` or ``ledger_unverified``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


@dataclass(frozen=True)
class SiteMetricAggregate:
    """One site's exact aggregate for one subject, metric and slice.

    The value and contributor count stay inside the disclosure service. They
    are excluded from ``repr`` and no method serializes them.

    Attributes:
        site_digest: Pseudonymous ``sha256:`` site identity, such as a sealed
            evaluation ``evaluator_digest``. Never a site name.
        subject_digest: ``sha256:`` digest of the evaluated model or artifact.
        population_digest: ``sha256:`` digest that identifies the evaluated
            population, such as a holdout commitment.
        slice_id: Slice identifier, for example ``"all"`` or ``"lang.de"``.
        metric_id: Metric identifier.
        metric_kind: ``rate`` or ``bounded_mean``.
        clipping_lower_bound: Lower bound each contribution was clipped to.
        clipping_upper_bound: Upper bound each contribution was clipped to.
        privacy_unit: Unit each contributor represents.
        contributor_count: Exact number of contributing privacy units.
        aggregate_value: Exact site mean inside the clipping bounds.
        clipping_evidence_digest: ``sha256:`` digest of the evidence that
            contributions were clipped to the bounds. A differential-privacy
            release requires it from every site.
    """

    site_digest: str
    subject_digest: str
    population_digest: str
    slice_id: str
    metric_id: str
    metric_kind: FederatedMetricKind
    clipping_lower_bound: float
    clipping_upper_bound: float
    privacy_unit: DisclosurePrivacyUnit
    contributor_count: int = field(repr=False)
    aggregate_value: float = field(repr=False)
    clipping_evidence_digest: str | None = None

    def __post_init__(self) -> None:
        for name in ("site_digest", "subject_digest", "population_digest"):
            _require_digest(getattr(self, name), "invalid_site_aggregate")
        _require_identifier(self.slice_id, "invalid_site_aggregate")
        _require_identifier(self.metric_id, "invalid_site_aggregate")
        if not isinstance(self.metric_kind, FederatedMetricKind):
            raise MetricDisclosureError(
                "invalid_site_aggregate", "site aggregate metric kind is invalid"
            )
        lower, upper = _require_bounds(
            self.clipping_lower_bound,
            self.clipping_upper_bound,
            "invalid_site_aggregate",
        )
        if not isinstance(self.privacy_unit, DisclosurePrivacyUnit):
            raise MetricDisclosureError(
                "invalid_site_aggregate", "site aggregate privacy unit is invalid"
            )
        if type(self.contributor_count) is not int or self.contributor_count < 0:
            raise MetricDisclosureError(
                "invalid_site_aggregate",
                "site contributor count must be a non-negative integer",
            )
        value = _require_finite(self.aggregate_value, "invalid_site_aggregate")
        if not lower <= value <= upper:
            raise MetricDisclosureError(
                "invalid_site_aggregate",
                "site aggregate value falls outside its clipping bounds",
            )
        if self.clipping_evidence_digest is not None:
            _require_digest(self.clipping_evidence_digest, "invalid_site_aggregate")


class SiteAggregateProvider(Protocol):
    """Local source of exact site aggregates.

    Sealed site evaluation (#2876) and secure aggregation supply real
    providers. :class:`InMemorySiteAggregates` serves synthetic tests.
    """

    def site_aggregate(
        self,
        *,
        site_digest: str,
        subject_digest: str,
        metric_id: str,
        slice_id: str,
    ) -> SiteMetricAggregate | None:
        """Return the site's aggregate, or ``None`` when it has none."""


class DisclosureAccountant(Protocol):
    """Privacy accountant charged for differential-privacy releases.

    :class:`openmed.risk.privacy_budget.PrivacyBudgetLedger` implements this
    protocol. The Renyi accountant (#2826) plugs in through an adapter with
    the same three methods.
    """

    def check(self, context: str, epsilon: float, delta: float) -> Any:
        """Return a decision with a boolean ``allowed`` without mutating."""

    def record_release(self, context: str, epsilon: float, delta: float) -> Any:
        """Commit one release or raise without mutating."""

    def render_counts_only(self) -> Mapping[str, Any]:
        """Return per-context ``release_count`` and spent epsilon and delta."""


class MetricDisclosureStore(Protocol):
    """Durable, append-only storage for ledger entries."""

    def load(self) -> Sequence[Mapping[str, Any]]:
        """Return every stored entry in append order."""

    def append(self, entry: Mapping[str, Any]) -> None:
        """Durably append one entry or raise."""


class DriftClearance(Protocol):
    """A cross-site drift report (#2877) for the evaluated subject."""

    @property
    def candidate_digest(self) -> str:
        """Digest of the evaluated candidate."""

    @property
    def action(self) -> Any:
        """``proceed``, ``review``, ``hold`` or ``rollback`` (or an enum of them)."""

    @property
    def report_digest(self) -> str:
        """Digest of the drift report."""


@dataclass(frozen=True)
class MetricDisclosurePolicy:
    """Release rules shared by every query a service answers.

    Attributes:
        privacy_unit: The only privacy unit site aggregates may use.
        budget_context: Accountant context charged for differential-privacy
            releases. Dedicate it to this service: the ledger and the
            accountant are reconciled on every start.
        allowed_mechanisms: Privacy mechanisms queries may request.
            Threshold-only releases must be enabled explicitly.
        minimum_sites: Smallest number of sites a query, and every set of
            sites isolable by differencing earlier releases, may contain.
        minimum_group_size: Smallest pooled contributor count for a released
            value and for every isolable set of sites. Queries may raise it.
        max_contributions_per_unit: Most records one privacy unit contributes
            across the queried sites. It scales the noise sensitivity.
        max_releases: Durable budget of fresh releases. Replays are free.
        release_decimals: Decimal places of a released value.
        require_drift_clearance: Require a ``proceed`` drift report for the
            evaluated subject before each fresh release.
    """

    privacy_unit: DisclosurePrivacyUnit
    budget_context: str = "federated_metric_disclosure"
    allowed_mechanisms: frozenset[FederatedPrivacyMechanism] = frozenset(_DP_MECHANISMS)
    minimum_sites: int = 3
    minimum_group_size: int = DEFAULT_FEDERATED_METRIC_MINIMUM_GROUP_SIZE
    max_contributions_per_unit: int = 1
    max_releases: int = 64
    release_decimals: int = 4
    require_drift_clearance: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.privacy_unit, DisclosurePrivacyUnit):
            raise MetricDisclosureError("invalid_policy", "privacy unit is invalid")
        if (
            type(self.budget_context) is not str
            or _CONTEXT.fullmatch(self.budget_context) is None
        ):
            raise MetricDisclosureError("invalid_policy", "budget context is invalid")
        mechanisms = frozenset(self.allowed_mechanisms)
        if not mechanisms or not all(
            isinstance(item, FederatedPrivacyMechanism) for item in mechanisms
        ):
            raise MetricDisclosureError(
                "invalid_policy", "allowed mechanisms must be privacy mechanisms"
            )
        object.__setattr__(self, "allowed_mechanisms", mechanisms)
        _require_int(self.minimum_sites, 1, MAX_DISCLOSURE_SITES, "minimum sites")
        _require_int(self.minimum_group_size, 2, 1_000_000, "minimum group size")
        _require_int(
            self.max_contributions_per_unit, 1, 1_000_000, "maximum contributions"
        )
        _require_int(
            self.max_releases, 1, MAX_DISCLOSURE_LEDGER_ENTRIES, "maximum releases"
        )
        _require_int(self.release_decimals, 0, 8, "release decimals")
        if type(self.require_drift_clearance) is not bool:
            raise MetricDisclosureError(
                "invalid_policy", "drift clearance flag must be a boolean"
            )


@dataclass(frozen=True)
class MetricDisclosureQuery:
    """One cross-site metric question, bound to its population and mechanism.

    Two queries with the same fields have the same :attr:`digest`, whatever
    the order of ``site_digests``.

    Attributes:
        subject_digest: ``sha256:`` digest of the evaluated model or artifact.
        metric_id: Metric identifier.
        metric_kind: ``rate`` or ``bounded_mean``.
        clipping_lower_bound: Public lower bound of a contribution.
        clipping_upper_bound: Public upper bound of a contribution.
        slice_id: Slice identifier, for example ``"all"``.
        site_digests: Pseudonymous digests of the sites to pool.
        privacy_mechanism: ``laplace``, ``gaussian`` or ``threshold_only``.
        privacy_mechanism_version: Mechanism version, currently ``v1``.
        epsilon: Per-release epsilon; required for Laplace and Gaussian.
        delta: Per-release delta; positive for Gaussian, otherwise zero.
        minimum_group_size: Minimum pooled contributor count for this query.
    """

    subject_digest: str
    metric_id: str
    metric_kind: FederatedMetricKind
    clipping_lower_bound: float
    clipping_upper_bound: float
    slice_id: str
    site_digests: tuple[str, ...]
    privacy_mechanism: FederatedPrivacyMechanism
    privacy_mechanism_version: str = "v1"
    epsilon: float | None = None
    delta: float = 0.0
    minimum_group_size: int = DEFAULT_FEDERATED_METRIC_MINIMUM_GROUP_SIZE
    schema_version: str = FEDERATED_METRIC_QUERY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_METRIC_QUERY_SCHEMA_VERSION:
            raise MetricDisclosureError("invalid_query", "unsupported query schema")
        _require_digest(self.subject_digest, "invalid_query")
        _require_identifier(self.metric_id, "invalid_query")
        _require_identifier(self.slice_id, "invalid_query")
        if not isinstance(self.metric_kind, FederatedMetricKind):
            raise MetricDisclosureError("invalid_query", "metric kind is invalid")
        lower, upper = _require_bounds(
            self.clipping_lower_bound, self.clipping_upper_bound, "invalid_query"
        )
        # Normalise numbers so that 0 and 0.0 give the same digest.
        object.__setattr__(self, "clipping_lower_bound", lower)
        object.__setattr__(self, "clipping_upper_bound", upper)
        if isinstance(self.site_digests, (str, bytes)) or not isinstance(
            self.site_digests, Iterable
        ):
            raise MetricDisclosureError(
                "invalid_query", "site digests must be a collection"
            )
        sites = tuple(self.site_digests)
        if not sites or len(sites) > MAX_DISCLOSURE_SITES:
            raise MetricDisclosureError(
                "invalid_query", "site digest count is outside the supported range"
            )
        for site in sites:
            _require_digest(site, "invalid_query")
        if len(set(sites)) != len(sites):
            raise MetricDisclosureError("invalid_query", "site digests must be unique")
        object.__setattr__(self, "site_digests", tuple(sorted(sites)))
        if not isinstance(self.privacy_mechanism, FederatedPrivacyMechanism):
            raise MetricDisclosureError("invalid_query", "privacy mechanism is invalid")
        if type(self.privacy_mechanism_version) is not str or not re.fullmatch(
            r"v[1-9][0-9]{0,3}", self.privacy_mechanism_version
        ):
            raise MetricDisclosureError(
                "invalid_query", "privacy mechanism version is invalid"
            )
        _require_int(
            self.minimum_group_size, 2, 1_000_000, "minimum group size", "invalid_query"
        )
        delta = _require_finite(self.delta, "invalid_query")
        object.__setattr__(self, "delta", delta)
        if self.privacy_mechanism is FederatedPrivacyMechanism.THRESHOLD_ONLY:
            if self.epsilon is not None or delta != 0:
                raise MetricDisclosureError(
                    "invalid_query",
                    "threshold-only queries take no epsilon or delta",
                )
            return
        epsilon = _require_finite(self.epsilon, "invalid_query")
        object.__setattr__(self, "epsilon", epsilon)
        if not 0 < epsilon <= 100:
            raise MetricDisclosureError(
                "invalid_query", "epsilon must be positive and at most 100"
            )
        if self.privacy_mechanism is FederatedPrivacyMechanism.LAPLACE and delta:
            raise MetricDisclosureError("invalid_query", "Laplace uses delta zero")
        if self.privacy_mechanism is FederatedPrivacyMechanism.GAUSSIAN and not (
            0 < delta < 1
        ):
            raise MetricDisclosureError(
                "invalid_query", "Gaussian requires delta between zero and one"
            )

    @property
    def is_private_aggregate(self) -> bool:
        """Return whether the query asks for a noise mechanism."""

        return self.privacy_mechanism in _DP_MECHANISMS

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical, value-free query mapping."""

        return {
            "clipping_lower_bound": self.clipping_lower_bound,
            "clipping_upper_bound": self.clipping_upper_bound,
            "delta": self.delta,
            "epsilon": self.epsilon,
            "metric_id": self.metric_id,
            "metric_kind": self.metric_kind.value,
            "minimum_group_size": self.minimum_group_size,
            "privacy_mechanism": self.privacy_mechanism.value,
            "privacy_mechanism_version": self.privacy_mechanism_version,
            "schema_version": self.schema_version,
            "site_digests": list(self.site_digests),
            "slice_id": self.slice_id,
            "subject_digest": self.subject_digest,
        }

    @property
    def digest(self) -> str:
        """Return the ``sha256:`` identity of this query."""

        return _digest("query", self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> MetricDisclosureQuery:
        """Parse a closed query mapping; unknown fields are rejected."""

        if not isinstance(payload, Mapping) or set(payload) != _QUERY_FIELDS:
            raise MetricDisclosureError("invalid_query", "invalid query fields")
        try:
            metric_kind = FederatedMetricKind(payload["metric_kind"])
            mechanism = FederatedPrivacyMechanism(payload["privacy_mechanism"])
        except (TypeError, ValueError):
            raise MetricDisclosureError(
                "invalid_query", "invalid query enum value"
            ) from None
        sites = payload["site_digests"]
        if type(sites) is not list:
            raise MetricDisclosureError("invalid_query", "invalid site digest list")
        return cls(
            subject_digest=payload["subject_digest"],
            metric_id=payload["metric_id"],
            metric_kind=metric_kind,
            clipping_lower_bound=payload["clipping_lower_bound"],
            clipping_upper_bound=payload["clipping_upper_bound"],
            slice_id=payload["slice_id"],
            site_digests=tuple(sites),
            privacy_mechanism=mechanism,
            privacy_mechanism_version=payload["privacy_mechanism_version"],
            epsilon=payload["epsilon"],
            delta=payload["delta"],
            minimum_group_size=payload["minimum_group_size"],
            schema_version=payload["schema_version"],
        )


@dataclass(frozen=True)
class MetricDisclosureReceipt:
    """Value-free evidence for one approved release.

    ``formal_privacy_claim`` is ``"differential_privacy"`` only for a private
    aggregate release whose budget the accountant recorded and whose noise
    came from :class:`random.SystemRandom`. Metadata suppression never carries
    a formal claim, epsilon or delta.
    """

    query_digest: str
    population_digest: str
    ledger_sequence: int
    ledger_entry_digest: str
    metric_id: str
    slice_id: str
    site_count: int
    privacy_unit: DisclosurePrivacyUnit
    disclosure_control: DisclosureControl
    privacy_mechanism: FederatedPrivacyMechanism
    privacy_mechanism_version: str
    suppressed: bool
    formal_privacy_claim: str | None
    epsilon: float | None
    delta: float | None
    accountant_context: str | None
    test_only: bool
    limitations: tuple[DisclosureLimitation, ...]
    drift_report_digest: str | None = None
    schema_version: str = FEDERATED_METRIC_RECEIPT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic mapping with its ``receipt_digest``."""

        body = {
            "accountant_context": self.accountant_context,
            "delta": self.delta,
            "disclosure_control": self.disclosure_control.value,
            "drift_report_digest": self.drift_report_digest,
            "epsilon": self.epsilon,
            "formal_privacy_claim": self.formal_privacy_claim,
            "ledger_entry_digest": self.ledger_entry_digest,
            "ledger_sequence": self.ledger_sequence,
            "limitations": [item.value for item in self.limitations],
            "metric_id": self.metric_id,
            "population_digest": self.population_digest,
            "privacy_mechanism": self.privacy_mechanism.value,
            "privacy_mechanism_version": self.privacy_mechanism_version,
            "privacy_unit": self.privacy_unit.value,
            "query_digest": self.query_digest,
            "schema_version": self.schema_version,
            "site_count": self.site_count,
            "slice_id": self.slice_id,
            "suppressed": self.suppressed,
            "test_only": self.test_only,
        }
        return {**body, "receipt_digest": _digest("receipt", body)}

    @property
    def receipt_digest(self) -> str:
        """Return the ``sha256:`` digest over the receipt fields."""

        return str(self.to_dict()["receipt_digest"])


@dataclass(frozen=True)
class MetricDisclosureDecision:
    """Result of :meth:`FederatedMetricDisclosureService.disclose`.

    A refusal carries no release and no receipt. Released and replayed
    decisions carry the public envelope, which holds only the released value,
    the clipping bounds, the mechanism and a participant band.
    """

    status: MetricDisclosureStatus
    reason_code: MetricDisclosureReason
    query_digest: str
    release: FederatedMetricEnvelope | None = None
    receipt: MetricDisclosureReceipt | None = None
    schema_version: str = FEDERATED_METRIC_DECISION_SCHEMA_VERSION

    @property
    def approved(self) -> bool:
        """Return whether the decision carries a release."""

        return self.status is not MetricDisclosureStatus.REFUSED

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic mapping without site values or counts."""

        return {
            "query_digest": self.query_digest,
            "reason_code": self.reason_code.value,
            "receipt": None if self.receipt is None else self.receipt.to_dict(),
            "release": None if self.release is None else self.release.to_dict(),
            "schema_version": self.schema_version,
            "status": self.status.value,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


class InMemorySiteAggregates:
    """Mapping-backed :class:`SiteAggregateProvider` for synthetic use."""

    def __init__(self, aggregates: Iterable[SiteMetricAggregate]) -> None:
        self._aggregates: dict[tuple[str, str, str, str], SiteMetricAggregate] = {}
        for aggregate in aggregates:
            if type(aggregate) is not SiteMetricAggregate:
                raise MetricDisclosureError(
                    "invalid_site_aggregate", "expected SiteMetricAggregate items"
                )
            key = (
                aggregate.site_digest,
                aggregate.subject_digest,
                aggregate.metric_id,
                aggregate.slice_id,
            )
            if key in self._aggregates:
                raise MetricDisclosureError(
                    "invalid_site_aggregate", "duplicate site aggregate"
                )
            self._aggregates[key] = aggregate

    def site_aggregate(
        self,
        *,
        site_digest: str,
        subject_digest: str,
        metric_id: str,
        slice_id: str,
    ) -> SiteMetricAggregate | None:
        """Return the stored aggregate, or ``None``."""

        return self._aggregates.get((site_digest, subject_digest, metric_id, slice_id))


class InMemoryMetricDisclosureStore:
    """Process-local :class:`MetricDisclosureStore` for tests.

    Reusing one instance across service objects models a restart that keeps
    state; a new instance models a restart that lost it.
    """

    def __init__(self) -> None:
        self._lines: list[str] = []
        self._lock = threading.Lock()

    def load(self) -> tuple[dict[str, Any], ...]:
        """Return deep copies of every stored entry."""

        with self._lock:
            return tuple(json.loads(line) for line in self._lines)

    def append(self, entry: Mapping[str, Any]) -> None:
        """Append a canonical JSON copy of ``entry``."""

        line = _canonical_json(entry)
        with self._lock:
            self._lines.append(line)


class JsonLinesMetricDisclosureStore:
    """Durable :class:`MetricDisclosureStore` backed by a local JSON Lines file.

    Each append is flushed and synced before it returns. Entries hold digests,
    privacy parameters and released values only, never site values or counts.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()

    def load(self) -> tuple[dict[str, Any], ...]:
        """Return every entry; a missing file is an empty ledger."""

        with self._lock:
            if not self._path.exists():
                return ()
            text = self._path.read_text(encoding="utf-8")
        entries: list[dict[str, Any]] = []
        for line in text.splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                raise MetricDisclosureError(
                    MetricDisclosureReason.LEDGER_UNVERIFIED.value,
                    "ledger store holds an unreadable entry",
                ) from None
            entries.append(entry)
        return tuple(entries)

    def append(self, entry: Mapping[str, Any]) -> None:
        """Append one entry and sync it to disk."""

        line = _canonical_json(entry) + "\n"
        with self._lock:
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())


@dataclass(frozen=True)
class _LedgerEntry:
    sequence: int
    entry_digest: str
    query: MetricDisclosureQuery
    query_digest: str
    population_digest: str
    elements: frozenset[tuple[str, str]]
    release: FederatedMetricEnvelope
    receipt: MetricDisclosureReceipt


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class FederatedMetricDisclosureService:
    """Release gate for cross-site federated evaluation metrics.

    On construction the service loads and verifies the ledger, compares its
    head with ``expected_head_digest`` when one is given, and reconciles the
    ledger's private releases with the accountant. Any failure puts the
    service in a failed-closed state in which every request is refused with
    :attr:`failure_code`.

    Args:
        policy: Release rules.
        aggregates: Local provider of exact site aggregates.
        store: Durable ledger storage.
        accountant: Privacy accountant for Laplace and Gaussian releases.
        expected_head_digest: Ledger head recorded before the last shutdown,
            or :data:`METRIC_DISCLOSURE_GENESIS_DIGEST` for a new ledger.
            Passing it detects a lost, reset or rolled-back ledger.
        noise_source: Random source for noise. ``None`` uses
            :class:`random.SystemRandom`. Any other source marks releases
            test-only and withholds the formal privacy claim.
    """

    def __init__(
        self,
        *,
        policy: MetricDisclosurePolicy,
        aggregates: SiteAggregateProvider,
        store: MetricDisclosureStore,
        accountant: DisclosureAccountant | None = None,
        expected_head_digest: str | None = None,
        noise_source: random.Random | None = None,
    ) -> None:
        if type(policy) is not MetricDisclosurePolicy:
            raise MetricDisclosureError(
                "invalid_policy", "policy must be a MetricDisclosurePolicy"
            )
        if expected_head_digest is not None:
            _require_digest(expected_head_digest, "invalid_head_digest")
        self._policy = policy
        self._aggregates = aggregates
        self._store = store
        self._accountant = accountant
        self._noise = random.SystemRandom() if noise_source is None else noise_source
        self._test_only = not isinstance(self._noise, random.SystemRandom)
        self._lock = threading.RLock()
        self._entries: list[_LedgerEntry] = []
        self._by_identity: dict[tuple[str, str], _LedgerEntry] = {}
        self._failure: MetricDisclosureReason | None = None
        self._refused = 0
        self._replayed = 0
        self._open(expected_head_digest)

    @property
    def policy(self) -> MetricDisclosurePolicy:
        """Return the release rules."""

        return self._policy

    @property
    def failure_code(self) -> str | None:
        """Return the failed-closed reason code, or ``None`` when open."""

        with self._lock:
            return None if self._failure is None else self._failure.value

    @property
    def head_digest(self) -> str:
        """Return the digest of the newest ledger entry."""

        with self._lock:
            if not self._entries:
                return METRIC_DISCLOSURE_GENESIS_DIGEST
            return self._entries[-1].entry_digest

    def summary(self) -> dict[str, Any]:
        """Return counts-only service evidence.

        Returns:
            Ledger head, failure code, counts of fresh, suppressed, private,
            replayed and refused decisions, and the accounted epsilon and
            delta. No site value or count is included.
        """

        with self._lock:
            private = [
                entry
                for entry in self._entries
                if entry.receipt.disclosure_control
                is DisclosureControl.PRIVATE_AGGREGATE_RELEASE
            ]
            return {
                "accounted_delta": math.fsum(
                    entry.receipt.delta or 0.0 for entry in private
                ),
                "accounted_epsilon": math.fsum(
                    entry.receipt.epsilon or 0.0 for entry in private
                ),
                "failure_code": self.failure_code,
                "fresh_release_count": len(self._entries),
                "head_digest": self.head_digest,
                "private_release_count": len(private),
                "refused_count": self._refused,
                "remaining_releases": self._policy.max_releases - len(self._entries),
                "replayed_count": self._replayed,
                "suppressed_count": sum(
                    entry.receipt.suppressed for entry in self._entries
                ),
            }

    def disclose(
        self,
        query: MetricDisclosureQuery,
        *,
        drift_report: DriftClearance | None = None,
    ) -> MetricDisclosureDecision:
        """Answer one query with a fresh release, a replay or a refusal.

        Args:
            query: The metric question.
            drift_report: Cross-site drift report for ``query.subject_digest``;
                required when the policy requires drift clearance.

        Returns:
            The decision. Refusals carry a reason code and nothing else.

        Raises:
            MetricDisclosureError: If ``query`` is not a
                :class:`MetricDisclosureQuery`.
        """

        if type(query) is not MetricDisclosureQuery:
            raise MetricDisclosureError(
                "invalid_query", "query must be a MetricDisclosureQuery"
            )
        with self._lock:
            reason, aggregates = self._admit(query)
            if reason is not None:
                return self._refuse(query, reason)
            population = _population_digest(
                self._policy.privacy_unit, _elements(aggregates)
            )
            stored = self._by_identity.get((query.digest, population))
            if stored is not None:
                self._replayed += 1
                return MetricDisclosureDecision(
                    status=MetricDisclosureStatus.REPLAYED,
                    reason_code=MetricDisclosureReason.REPLAYED,
                    query_digest=query.digest,
                    release=stored.release,
                    receipt=stored.receipt,
                )
            reason = self._fresh_release_refusal(query, aggregates, drift_report)
            if reason is not None:
                return self._refuse(query, reason)
            return self._release(query, aggregates, population, drift_report)

    # -- start-up ----------------------------------------------------------

    def _open(self, expected_head_digest: str | None) -> None:
        try:
            raw_entries = tuple(self._store.load())
        except Exception:  # noqa: BLE001 - the store is a caller protocol.
            self._failure = MetricDisclosureReason.LEDGER_UNVERIFIED
            return
        try:
            self._load_entries(raw_entries)
        except Exception:  # noqa: BLE001 - stored entries are untrusted input.
            self._entries.clear()
            self._by_identity.clear()
            self._failure = MetricDisclosureReason.LEDGER_UNVERIFIED
            return
        if expected_head_digest is not None and expected_head_digest != (
            self.head_digest
        ):
            self._failure = MetricDisclosureReason.LEDGER_HEAD_MISMATCH
            return
        if not self._accountant_matches_ledger():
            self._failure = MetricDisclosureReason.ACCOUNTANT_STATE_MISMATCH

    def _load_entries(self, raw_entries: tuple[Any, ...]) -> None:
        if len(raw_entries) > MAX_DISCLOSURE_LEDGER_ENTRIES:
            raise _ledger_error()
        previous = METRIC_DISCLOSURE_GENESIS_DIGEST
        for index, payload in enumerate(raw_entries, start=1):
            entry = _parse_entry(payload, index, previous)
            if entry.receipt.privacy_unit is not self._policy.privacy_unit:
                raise _ledger_error()
            identity = (entry.query_digest, entry.population_digest)
            if identity in self._by_identity:
                raise _ledger_error()
            self._entries.append(entry)
            self._by_identity[identity] = entry
            previous = entry.entry_digest

    def _accountant_matches_ledger(self) -> bool:
        private = [
            entry.receipt
            for entry in self._entries
            if entry.receipt.disclosure_control
            is DisclosureControl.PRIVATE_AGGREGATE_RELEASE
        ]
        if any(
            receipt.accountant_context != self._policy.budget_context
            for receipt in private
        ):
            return False
        if self._accountant is None:
            return not private
        counts = self._accountant_counts()
        if counts is None:
            return not private
        release_count, spent_epsilon, spent_delta, charges_digest = counts
        if release_count != len(private):
            return False
        if charges_digest is not None:
            # A composing accountant reports its composed spend, which is not
            # the sum of per-release epsilons; compare the exact charges.
            expected = disclosure_charges_digest(
                (receipt.epsilon or 0.0, receipt.delta or 0.0) for receipt in private
            )
            return hmac.compare_digest(charges_digest, expected)
        return math.isclose(
            spent_epsilon,
            math.fsum(receipt.epsilon or 0.0 for receipt in private),
            rel_tol=_FLOAT_TOLERANCE,
            abs_tol=_FLOAT_TOLERANCE,
        ) and math.isclose(
            spent_delta,
            math.fsum(receipt.delta or 0.0 for receipt in private),
            rel_tol=_FLOAT_TOLERANCE,
            abs_tol=_FLOAT_TOLERANCE,
        )

    def _accountant_counts(self) -> tuple[int, float, float, str | None] | None:
        assert self._accountant is not None
        failed = (-1, math.nan, math.nan, None)
        try:
            rendered = self._accountant.render_counts_only()
            context = rendered["contexts"].get(self._policy.budget_context)
        except Exception:  # noqa: BLE001 - the accountant is a caller protocol.
            return failed
        if context is None:
            return None
        try:
            release_count = context["release_count"]
            spent_epsilon = float(context["spent_epsilon"])
            spent_delta = float(context["spent_delta"])
            charges_digest = context.get("charges_digest")
        except (AttributeError, KeyError, TypeError, ValueError):
            return failed
        if type(release_count) is not int:
            return failed
        if charges_digest is not None and (
            type(charges_digest) is not str or _SHA256.fullmatch(charges_digest) is None
        ):
            return failed
        return release_count, spent_epsilon, spent_delta, charges_digest

    # -- admission ---------------------------------------------------------

    def _admit(
        self, query: MetricDisclosureQuery
    ) -> tuple[MetricDisclosureReason | None, tuple[SiteMetricAggregate, ...]]:
        if self._failure is not None:
            return self._failure, ()
        policy = self._policy
        if query.metric_kind is FederatedMetricKind.COUNT:
            return MetricDisclosureReason.METRIC_KIND_UNSUPPORTED, ()
        if (
            query.privacy_mechanism not in policy.allowed_mechanisms
            or query.privacy_mechanism_version
            not in SUPPORTED_DISCLOSURE_MECHANISM_VERSIONS
        ):
            return MetricDisclosureReason.MECHANISM_NOT_ALLOWED, ()
        if query.minimum_group_size < policy.minimum_group_size:
            return MetricDisclosureReason.MINIMUM_GROUP_BELOW_POLICY, ()
        if len(query.site_digests) < policy.minimum_sites:
            return MetricDisclosureReason.SITE_SET_TOO_SMALL, ()
        aggregates: list[SiteMetricAggregate] = []
        for site in query.site_digests:
            aggregate = self._lookup(query.subject_digest, query, site)
            if aggregate is None:
                return MetricDisclosureReason.SITE_AGGREGATE_MISSING, ()
            if not _aggregate_matches(aggregate, query, site):
                return MetricDisclosureReason.SITE_AGGREGATE_MISMATCH, ()
            aggregates.append(aggregate)
        units = {aggregate.privacy_unit for aggregate in aggregates}
        if units != {policy.privacy_unit}:
            return MetricDisclosureReason.MIXED_PRIVACY_UNITS, ()
        return None, tuple(aggregates)

    def _lookup(
        self, subject_digest: str, query: MetricDisclosureQuery, site: str
    ) -> SiteMetricAggregate | None:
        try:
            aggregate = self._aggregates.site_aggregate(
                site_digest=site,
                subject_digest=subject_digest,
                metric_id=query.metric_id,
                slice_id=query.slice_id,
            )
        except Exception:  # noqa: BLE001 - the provider is a caller protocol.
            return None
        if aggregate is not None and type(aggregate) is not SiteMetricAggregate:
            return None
        return aggregate

    def _fresh_release_refusal(
        self,
        query: MetricDisclosureQuery,
        aggregates: tuple[SiteMetricAggregate, ...],
        drift_report: DriftClearance | None,
    ) -> MetricDisclosureReason | None:
        policy = self._policy
        if policy.require_drift_clearance and not _drift_cleared(
            drift_report, query.subject_digest
        ):
            return MetricDisclosureReason.DRIFT_NOT_CLEARED
        if query.is_private_aggregate:
            if any(item.clipping_evidence_digest is None for item in aggregates):
                return MetricDisclosureReason.MECHANISM_EVIDENCE_MISSING
            if self._accountant is None or self._accountant_counts() is None:
                return MetricDisclosureReason.ACCOUNTANT_UNAVAILABLE
        if len(self._entries) >= policy.max_releases:
            return MetricDisclosureReason.QUERY_BUDGET_EXHAUSTED
        if _pooled_count(aggregates) < query.minimum_group_size:
            # A suppressed release carries no value, so it cannot be
            # differenced; it still spends the query budget.
            return None
        if not self._partition_is_safe(query, aggregates):
            return MetricDisclosureReason.OVERLAPPING_SITE_SETS
        if query.is_private_aggregate:
            try:
                allowed = bool(
                    self._accountant.check(  # type: ignore[union-attr]
                        policy.budget_context, query.epsilon, query.delta
                    ).allowed
                )
            except KeyError:
                return MetricDisclosureReason.ACCOUNTANT_UNAVAILABLE
            except Exception:  # noqa: BLE001 - the accountant is a protocol.
                return MetricDisclosureReason.PRIVACY_BUDGET_EXHAUSTED
            if not allowed:
                return MetricDisclosureReason.PRIVACY_BUDGET_EXHAUSTED
        return None

    def _partition_is_safe(
        self,
        query: MetricDisclosureQuery,
        aggregates: tuple[SiteMetricAggregate, ...],
    ) -> bool:
        """Check every group of sites isolable from earlier releases.

        Releases of the same subject, metric and slice can be differenced,
        whatever their mechanism. Sums over their site sets isolate at most
        the cells of the partition those sets generate: site and population
        pairs grouped by which releases include them. A site whose population
        digest changed is a new pair, so a re-committed holdout cannot be
        differenced against its predecessor either. Every cell must reach the
        minimum site count and the minimum group size.
        """

        element_sets = [
            entry.elements
            for entry in self._entries
            if not entry.receipt.suppressed
            and entry.query.subject_digest == query.subject_digest
            and entry.query.metric_id == query.metric_id
            and entry.query.slice_id == query.slice_id
        ]
        current = {
            (aggregate.site_digest, aggregate.population_digest): aggregate
            for aggregate in aggregates
        }
        element_sets.append(frozenset(current))
        cells: dict[tuple[bool, ...], list[tuple[str, str]]] = {}
        for element in sorted(frozenset().union(*element_sets)):
            signature = tuple(element in element_set for element_set in element_sets)
            cells.setdefault(signature, []).append(element)
        for elements in cells.values():
            if len({site for site, _ in elements}) < self._policy.minimum_sites:
                return False
            count = 0
            for site, population in elements:
                aggregate = current.get((site, population))
                if aggregate is None:
                    aggregate = self._lookup(query.subject_digest, query, site)
                    if (
                        aggregate is None
                        or not _aggregate_matches(aggregate, query, site)
                        or aggregate.population_digest != population
                    ):
                        # An earlier population can no longer be counted.
                        return False
                count += aggregate.contributor_count
            if count < self._policy.minimum_group_size:
                return False
        return True

    # -- release -----------------------------------------------------------

    def _release(
        self,
        query: MetricDisclosureQuery,
        aggregates: tuple[SiteMetricAggregate, ...],
        population: str,
        drift_report: DriftClearance | None,
    ) -> MetricDisclosureDecision:
        policy = self._policy
        participant_count = _pooled_count(aggregates)
        suppressed = participant_count < query.minimum_group_size
        private = query.is_private_aggregate and not suppressed
        lower = float(query.clipping_lower_bound)
        upper = float(query.clipping_upper_bound)
        if suppressed:
            value = lower
        else:
            value = _pooled_mean(aggregates)
            if private:
                value += self._noise_draw(query)
            value = round(min(max(value, lower), upper), policy.release_decimals)
            value = min(max(value, lower), upper)
        try:
            release = build_federated_metric_envelope(
                metric_id=query.metric_id,
                metric_kind=query.metric_kind,
                aggregate_value=value,
                clipping_lower_bound=query.clipping_lower_bound,
                clipping_upper_bound=query.clipping_upper_bound,
                privacy_mechanism=query.privacy_mechanism,
                privacy_mechanism_version=query.privacy_mechanism_version,
                participant_count=participant_count,
                minimum_group_size=query.minimum_group_size,
            )
        except FederatedMetricError:
            return self._refuse(query, MetricDisclosureReason.SITE_AGGREGATE_MISMATCH)
        if private:
            try:
                self._accountant.record_release(  # type: ignore[union-attr]
                    policy.budget_context, query.epsilon, query.delta
                )
            except Exception:  # noqa: BLE001 - the accountant is a protocol.
                return self._refuse(
                    query, MetricDisclosureReason.PRIVACY_BUDGET_EXHAUSTED
                )
        payload = self._entry_payload(
            query,
            _elements(aggregates),
            population,
            release,
            suppressed,
            private,
            drift_report,
        )
        try:
            self._store.append(payload)
        except Exception:  # noqa: BLE001 - the store is a caller protocol.
            # The accountant may already be charged; refusing every later
            # request until an operator reconciles is the safe outcome.
            self._failure = MetricDisclosureReason.LEDGER_WRITE_FAILED
            return self._refuse(query, MetricDisclosureReason.LEDGER_WRITE_FAILED)
        entry = _parse_entry(payload, len(self._entries) + 1, self.head_digest)
        self._entries.append(entry)
        self._by_identity[(entry.query_digest, entry.population_digest)] = entry
        return MetricDisclosureDecision(
            status=MetricDisclosureStatus.RELEASED,
            reason_code=(
                MetricDisclosureReason.SUPPRESSED_SMALL_GROUP
                if suppressed
                else MetricDisclosureReason.RELEASED
            ),
            query_digest=entry.query_digest,
            release=entry.release,
            receipt=entry.receipt,
        )

    def _noise_draw(self, query: MetricDisclosureQuery) -> float:
        from openmed.risk.differential_privacy import gaussian_noise, laplace_noise

        # Each privacy unit moves a mean of at least ``minimum_group_size``
        # contributions by at most this much. It does not depend on the data.
        sensitivity = (
            self._policy.max_contributions_per_unit
            * (float(query.clipping_upper_bound) - float(query.clipping_lower_bound))
            / query.minimum_group_size
        )
        epsilon = float(query.epsilon)  # type: ignore[arg-type]
        if query.privacy_mechanism is FederatedPrivacyMechanism.GAUSSIAN:
            return gaussian_noise(
                sensitivity, epsilon, float(query.delta), rng=self._noise
            )
        return laplace_noise(sensitivity, epsilon, rng=self._noise)

    def _entry_payload(
        self,
        query: MetricDisclosureQuery,
        elements: frozenset[tuple[str, str]],
        population: str,
        release: FederatedMetricEnvelope,
        suppressed: bool,
        private: bool,
        drift_report: DriftClearance | None,
    ) -> dict[str, Any]:
        test_only = private and self._test_only
        body = {
            "accountant_context": self._policy.budget_context if private else None,
            "delta": query.delta if private else None,
            "disclosure_control": (
                DisclosureControl.PRIVATE_AGGREGATE_RELEASE
                if private
                else DisclosureControl.METADATA_SUPPRESSION
            ).value,
            "drift_report_digest": (
                None if drift_report is None else str(drift_report.report_digest)
            ),
            "epsilon": query.epsilon if private else None,
            "formal_privacy_claim": _expected_claim(private, test_only),
            "limitations": _expected_limitations(private, test_only),
            "population_digest": population,
            "previous_digest": self.head_digest,
            "privacy_unit": self._policy.privacy_unit.value,
            "query": query.to_dict(),
            "query_digest": query.digest,
            "release": release.to_dict(),
            "schema_version": FEDERATED_METRIC_LEDGER_SCHEMA_VERSION,
            "sequence": len(self._entries) + 1,
            "site_populations": [list(element) for element in sorted(elements)],
            "suppressed": suppressed,
            "test_only": test_only,
        }
        return {**body, "entry_digest": _digest("ledger_entry", body)}

    def _refuse(
        self, query: MetricDisclosureQuery, reason: MetricDisclosureReason
    ) -> MetricDisclosureDecision:
        self._refused += 1
        return MetricDisclosureDecision(
            status=MetricDisclosureStatus.REFUSED,
            reason_code=reason,
            query_digest=query.digest,
        )


def _parse_entry(payload: Any, sequence: int, previous: str) -> _LedgerEntry:
    if not isinstance(payload, Mapping) or set(payload) != _ENTRY_FIELDS:
        raise _ledger_error()
    body = {key: payload[key] for key in _ENTRY_FIELDS if key != "entry_digest"}
    if (
        payload["schema_version"] != FEDERATED_METRIC_LEDGER_SCHEMA_VERSION
        or payload["sequence"] != sequence
        or type(payload["sequence"]) is not int
        or payload["previous_digest"] != previous
        or payload["entry_digest"] != _digest("ledger_entry", body)
    ):
        raise _ledger_error()
    try:
        query = MetricDisclosureQuery.from_dict(payload["query"])
        release = FederatedMetricEnvelope.from_dict(dict(payload["release"]))
        control = DisclosureControl(payload["disclosure_control"])
        limitations = tuple(
            DisclosureLimitation(item) for item in payload["limitations"]
        )
        unit = DisclosurePrivacyUnit(payload["privacy_unit"])
        elements = _parse_elements(payload["site_populations"])
    except (FederatedMetricError, MetricDisclosureError, TypeError, ValueError):
        raise _ledger_error() from None
    if (
        tuple(sorted(site for site, _ in elements)) != query.site_digests
        or _population_digest(unit, elements) != payload["population_digest"]
    ):
        raise _ledger_error()
    private = control is DisclosureControl.PRIVATE_AGGREGATE_RELEASE
    suppressed = payload["suppressed"]
    test_only = payload["test_only"]
    claim = payload["formal_privacy_claim"]
    if (
        query.digest != payload["query_digest"]
        or type(suppressed) is not bool
        or type(test_only) is not bool
        or release.metric_id != query.metric_id
        or release.privacy_mechanism is not query.privacy_mechanism
        or (release.aggregate_value is None) is not suppressed
        or (private and (suppressed or not query.is_private_aggregate))
        or (test_only and not private)
        or claim != _expected_claim(private, test_only)
        or payload["limitations"] != _expected_limitations(private, test_only)
        or payload["epsilon"] != (query.epsilon if private else None)
        or payload["delta"] != (query.delta if private else None)
        or (payload["accountant_context"] is None) is private
    ):
        raise _ledger_error()
    drift_digest = payload["drift_report_digest"]
    if drift_digest is not None:
        _require_digest(drift_digest, "ledger_unverified")
    receipt = MetricDisclosureReceipt(
        query_digest=query.digest,
        population_digest=payload["population_digest"],
        ledger_sequence=sequence,
        ledger_entry_digest=payload["entry_digest"],
        metric_id=query.metric_id,
        slice_id=query.slice_id,
        site_count=len(query.site_digests),
        privacy_unit=unit,
        disclosure_control=control,
        privacy_mechanism=query.privacy_mechanism,
        privacy_mechanism_version=query.privacy_mechanism_version,
        suppressed=suppressed,
        formal_privacy_claim=claim,
        epsilon=payload["epsilon"],
        delta=payload["delta"],
        accountant_context=payload["accountant_context"],
        test_only=test_only,
        limitations=limitations,
        drift_report_digest=drift_digest,
    )
    return _LedgerEntry(
        sequence=sequence,
        entry_digest=payload["entry_digest"],
        query=query,
        query_digest=query.digest,
        population_digest=payload["population_digest"],
        elements=elements,
        release=release,
        receipt=receipt,
    )


def _expected_claim(private: bool, test_only: bool) -> str | None:
    # A formal claim needs accounted noise from a cryptographic source.
    return "differential_privacy" if private and not test_only else None


def _expected_limitations(private: bool, test_only: bool) -> list[str]:
    limitations = {DisclosureLimitation.SLICE_OVERLAP_NOT_AUDITED}
    if private:
        limitations.add(DisclosureLimitation.GROUP_SIZE_METADATA_USES_EXACT_COUNTS)
        limitations.add(DisclosureLimitation.FLOATING_POINT_NOISE)
        if test_only:
            limitations.add(DisclosureLimitation.TEST_ONLY_NOISE_SOURCE)
    else:
        limitations.add(DisclosureLimitation.NO_FORMAL_PRIVACY_GUARANTEE)
    return sorted(item.value for item in limitations)


def _parse_elements(value: Any) -> frozenset[tuple[str, str]]:
    if type(value) is not list:
        raise _ledger_error()
    elements: set[tuple[str, str]] = set()
    for item in value:
        if type(item) is not list or len(item) != 2:
            raise _ledger_error()
        site, population = item
        _require_digest(site, "ledger_unverified")
        _require_digest(population, "ledger_unverified")
        elements.add((site, population))
    if len(elements) != len(value):
        raise _ledger_error()
    return frozenset(elements)


def _elements(
    aggregates: Sequence[SiteMetricAggregate],
) -> frozenset[tuple[str, str]]:
    return frozenset(
        (aggregate.site_digest, aggregate.population_digest) for aggregate in aggregates
    )


def _population_digest(
    unit: DisclosurePrivacyUnit, elements: frozenset[tuple[str, str]]
) -> str:
    return _digest(
        "population",
        {
            "privacy_unit": unit.value,
            "site_populations": [list(element) for element in sorted(elements)],
        },
    )


def _aggregate_matches(
    aggregate: SiteMetricAggregate, query: MetricDisclosureQuery, site: str
) -> bool:
    return (
        aggregate.site_digest == site
        and aggregate.subject_digest == query.subject_digest
        and aggregate.metric_id == query.metric_id
        and aggregate.slice_id == query.slice_id
        and aggregate.metric_kind is query.metric_kind
        and float(aggregate.clipping_lower_bound) == float(query.clipping_lower_bound)
        and float(aggregate.clipping_upper_bound) == float(query.clipping_upper_bound)
    )


def _pooled_count(aggregates: Sequence[SiteMetricAggregate]) -> int:
    return sum(aggregate.contributor_count for aggregate in aggregates)


def _pooled_mean(aggregates: Sequence[SiteMetricAggregate]) -> float:
    total = _pooled_count(aggregates)
    return (
        math.fsum(
            aggregate.contributor_count * float(aggregate.aggregate_value)
            for aggregate in aggregates
        )
        / total
    )


def _drift_cleared(report: DriftClearance | None, subject_digest: str) -> bool:
    if report is None:
        return False
    try:
        action = getattr(report.action, "value", report.action)
        return (
            report.candidate_digest == subject_digest
            and action == "proceed"
            and type(report.report_digest) is str
            and _SHA256.fullmatch(report.report_digest) is not None
        )
    except Exception:  # noqa: BLE001 - the report is a caller protocol.
        return False


def disclosure_charges_digest(charges: Iterable[tuple[float, float]]) -> str:
    """Return the digest of an ordered list of private-release charges.

    An accountant that composes releases, such as a Renyi accountant, reports
    a composed epsilon rather than the sum of per-release epsilons, so the
    service cannot reconcile it by summing. Such an accountant instead reports
    this digest of the ``(epsilon, delta)`` pairs it was charged, in charge
    order, as ``charges_digest`` in its counts-only rendering, and the service
    compares it with the same digest of the ledger's private releases.

    Args:
        charges: ``(epsilon, delta)`` pairs in the order they were charged.

    Returns:
        A domain-separated ``sha256:`` digest.

    Raises:
        MetricDisclosureError: ``invalid_charge`` when a pair is malformed or
            holds a non-finite number.
    """

    pairs: list[list[float]] = []
    for charge in charges:
        if type(charge) is not tuple or len(charge) != 2:
            raise MetricDisclosureError("invalid_charge", "charges must be pairs")
        epsilon, delta = charge
        pairs.append(
            [
                _require_finite(epsilon, "invalid_charge"),
                _require_finite(delta, "invalid_charge"),
            ]
        )
    return _digest("accountant_charges", pairs)


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def _digest(kind: str, payload: Any) -> str:
    material = (
        _DOMAIN + kind.encode("ascii") + b"\0" + _canonical_json(payload).encode()
    )
    return "sha256:" + hashlib.sha256(material).hexdigest()


def _ledger_error() -> MetricDisclosureError:
    return MetricDisclosureError(
        MetricDisclosureReason.LEDGER_UNVERIFIED.value,
        "metric disclosure ledger failed verification",
    )


def _require_digest(value: object, code: str) -> None:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise MetricDisclosureError(code, "expected a sha256 digest")


def _require_identifier(value: object, code: str) -> None:
    if type(value) is not str or _IDENTIFIER.fullmatch(value) is None:
        raise MetricDisclosureError(code, "identifier is not in the required format")


def _require_finite(value: object, code: str) -> float:
    if type(value) is int:
        return float(value)
    if type(value) is float and math.isfinite(value):
        return value
    raise MetricDisclosureError(code, "expected a finite number")


def _require_bounds(lower: object, upper: object, code: str) -> tuple[float, float]:
    low = _require_finite(lower, code)
    high = _require_finite(upper, code)
    if low >= high:
        raise MetricDisclosureError(code, "clipping bounds must be increasing")
    return low, high


def _require_int(
    value: object,
    minimum: int,
    maximum: int,
    field_name: str,
    code: str = "invalid_policy",
) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise MetricDisclosureError(
            code, f"{field_name} is outside the supported range"
        )


__all__ = [
    "FEDERATED_METRIC_DECISION_SCHEMA_VERSION",
    "FEDERATED_METRIC_LEDGER_SCHEMA_VERSION",
    "FEDERATED_METRIC_QUERY_SCHEMA_VERSION",
    "FEDERATED_METRIC_RECEIPT_SCHEMA_VERSION",
    "MAX_DISCLOSURE_LEDGER_ENTRIES",
    "MAX_DISCLOSURE_SITES",
    "METRIC_DISCLOSURE_GENESIS_DIGEST",
    "SUPPORTED_DISCLOSURE_MECHANISM_VERSIONS",
    "DisclosureAccountant",
    "DisclosureControl",
    "DisclosureLimitation",
    "DisclosurePrivacyUnit",
    "DriftClearance",
    "FederatedMetricDisclosureService",
    "InMemoryMetricDisclosureStore",
    "InMemorySiteAggregates",
    "JsonLinesMetricDisclosureStore",
    "MetricDisclosureDecision",
    "MetricDisclosureError",
    "MetricDisclosurePolicy",
    "MetricDisclosureQuery",
    "MetricDisclosureReason",
    "MetricDisclosureReceipt",
    "MetricDisclosureStatus",
    "MetricDisclosureStore",
    "SiteAggregateProvider",
    "SiteMetricAggregate",
    "disclosure_charges_digest",
]
