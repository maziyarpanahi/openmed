"""Pre-registered clinical differential-privacy utility study tooling.

A pre-registration freezes the study before any private result exists:
hypotheses, epsilon/delta bands, accounting assumptions, tasks, datasets (by
synthetic or registered identifier only), seeds, endpoints, slices, the
analysis plan, run profiles, non-compensable gates, stopping rules, and
limitations. This module validates that protocol against a closed schema,
hashes it, and refuses any protocol whose content no longer matches its
registered digest. Changing a registered protocol means registering a new
version that names the digest it supersedes.

Results are checked against the registered protocol and assessed per privacy
band. Direct-identifier recall, critical leakage, clinical utility,
memorization, drift, and language results stay separate; there is no
aggregate score. A band is called usable only when every pre-registered gate
passes and no stopping rule fired.

The registered statistics are computed here, so a result producer cannot
choose them:

* Rare-event rates (critical leakage, canary exposure) use exact one-sided
  Clopper-Pearson binomial bounds [Clopper and Pearson 1934], recomputed by
  the assessment from the event and unit counts.
* Non-inferiority against the non-private reference uses a paired document
  bootstrap of the candidate-minus-reference difference with a registered
  seed. The registered margin is applied to the one-sided percentile bound of
  that difference [Efron and Tibshirani 1993, ch. 13].
* Each non-inferiority gate is a family of one-sided tests over the candidate
  bands, adjusted with the Holm step-down procedure [Holm 1979].

References:
    Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or
    fiducial limits illustrated in the case of the binomial. Biometrika
    26(4), 404-413.
    Holm, S. (1979). A simple sequentially rejective multiple test procedure.
    Scandinavian Journal of Statistics 6(2), 65-70.
    Efron, B. and Tibshirani, R. J. (1993). An Introduction to the Bootstrap.
    Chapman & Hall.

This is tooling for the study, not the study's results. It performs no
network request, bundles no data, and names no restricted corpus. Errors carry
codes and field locations only, never field values.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from openmed.core.errors import LegacyRootedError

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

PRIVATE_LEARNING_PROTOCOL_SCHEMA_VERSION: Final = (
    "openmed.eval.private_learning.protocol.v1"
)
PRIVATE_LEARNING_REGISTRATION_SCHEMA_VERSION: Final = (
    "openmed.eval.private_learning.registration.v1"
)
PRIVATE_LEARNING_RESULT_SCHEMA_VERSION: Final = (
    "openmed.eval.private_learning.result.v1"
)
PRIVATE_LEARNING_ASSESSMENT_SCHEMA_VERSION: Final = (
    "openmed.eval.private_learning.assessment.v1"
)
PRIVATE_LEARNING_COMPARISON_SCHEMA_VERSION: Final = (
    "openmed.eval.private_learning.paired_comparison.v1"
)
INTERVAL_CLOPPER_PEARSON: Final = "clopper_pearson"
"""Exact binomial bounds, recomputed from event and unit counts."""
INTERVAL_DOCUMENT_BOOTSTRAP: Final = "document_bootstrap"
"""Percentile bounds from a document bootstrap with the registered seed."""
COMPARISON_PAIRED_BOOTSTRAP: Final = "paired_document_bootstrap"
"""Paired document bootstrap of the candidate-minus-reference difference."""
MULTIPLICITY_HOLM: Final = "holm"
"""Holm (1979) step-down adjustment across the candidate bands."""
INTERVAL_METHODS: Final = (INTERVAL_CLOPPER_PEARSON, INTERVAL_DOCUMENT_BOOTSTRAP)


class StudyEndpoint(str, Enum):
    """Endpoint families that are always reported separately."""

    DIRECT_IDENTIFIER_RECALL = "direct_identifier_recall"
    CRITICAL_LEAKAGE = "critical_leakage"
    CLINICAL_UTILITY = "clinical_utility"
    MEMORIZATION = "memorization"
    DRIFT = "drift"
    LANGUAGE = "language"


class GateOutcome(str, Enum):
    """Outcome of one pre-registered gate for one privacy band."""

    PASS = "pass"
    FAIL = "fail"
    MISSING = "missing"


class BudgetStatus(str, Enum):
    """Overall status of one candidate privacy band."""

    USABLE = "usable"
    NOT_USABLE = "not_usable"
    INCOMPLETE = "incomplete"
    STOPPED = "stopped"


SAFETY_ENDPOINTS: Final = frozenset(
    {
        StudyEndpoint.DIRECT_IDENTIFIER_RECALL,
        StudyEndpoint.CRITICAL_LEAKAGE,
        StudyEndpoint.MEMORIZATION,
        StudyEndpoint.DRIFT,
        StudyEndpoint.LANGUAGE,
    }
)

_ID_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_METRIC_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_VERSION_RE: Final = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+\Z")
_DATE_RE: Final = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_SHA256_RE: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_MAX_TEXT: Final = 2000
# Restricted or credentialed corpora and terminologies a protocol must never
# name as data.
_RESTRICTED_RE: Final = re.compile(
    r"(?<![a-z0-9])(mimic|i2b2|n2c2|physionet|umls|snomed|eicu|cpt)(?![a-z])"
)

_TOP_FIELDS: Final = frozenset({"protocol", "registration"})
_REGISTRATION_FIELDS: Final = frozenset(
    {"schema_version", "protocol_digest", "registered_on", "supersedes"}
)
_PROTOCOL_FIELDS: Final = frozenset(
    {
        "schema_version",
        "protocol_id",
        "protocol_version",
        "title",
        "summary",
        "ga_target",
        "hypotheses",
        "privacy_bands",
        "accounting",
        "tasks",
        "datasets",
        "seeds",
        "endpoints",
        "slices",
        "minimum_slice_size",
        "analysis_plan",
        "profiles",
        "gates",
        "stopping_rules",
        "limitations",
        "data_policy",
    }
)
_HYPOTHESIS_FIELDS: Final = frozenset(
    {"hypothesis_id", "metric_id", "statement", "comparison", "margin", "alpha"}
)
_BAND_FIELDS: Final = frozenset({"band_id", "role", "epsilon", "delta"})
_ACCOUNTING_FIELDS: Final = frozenset(
    {
        "accountant",
        "unit_of_privacy",
        "neighbouring_relation",
        "sampling",
        "composition",
        "delta_policy",
        "assumptions",
    }
)
_TASK_FIELDS: Final = frozenset({"task_id", "description", "model_family"})
_SYNTHETIC_DATASET_FIELDS: Final = frozenset(
    {"dataset_id", "kind", "description", "generator", "records_per_seed"}
)
_SUPPLIED_DATASET_FIELDS: Final = frozenset(
    {"dataset_id", "kind", "description", "admission"}
)
_ENDPOINT_FIELDS: Final = frozenset(
    {"metric_id", "endpoint", "direction", "unit", "interval_method"}
)
_SLICE_FIELDS: Final = frozenset({"slice_id", "dimension", "description"})
_ANALYSIS_FIELDS: Final = frozenset(
    {
        "confidence_level",
        "rate_interval",
        "uncertainty_method",
        "resamples",
        "bootstrap_seed",
        "primary_comparison",
        "multiplicity",
        "multiplicity_statement",
        "missing_data",
        "decision_rule",
    }
)
_ANALYSIS_TEXT_FIELDS: Final = frozenset(
    {
        "rate_interval",
        "uncertainty_method",
        "primary_comparison",
        "multiplicity_statement",
        "missing_data",
        "decision_rule",
    }
)
_PROFILE_FIELDS: Final = frozenset(
    {"profile_id", "purpose", "tasks", "datasets", "bands", "seeds", "network"}
)
_GATE_FIELDS: Final = frozenset(
    {
        "gate_id",
        "kind",
        "metric_id",
        "slices",
        "bound",
        "comparison",
        "threshold",
        "margin",
        "hypothesis_id",
    }
)
_STOPPING_FIELDS: Final = frozenset(
    {"rule_id", "metric_id", "slices", "statistic", "comparator", "threshold", "action"}
)
_LIMITATION_FIELDS: Final = frozenset({"limitation_id", "statement"})
_DATA_POLICY: Final = MappingProxyType(
    {
        "network_required": False,
        "raw_outputs_retained_at_site": True,
        "restricted_data_committed": False,
    }
)
_RESULT_FIELDS: Final = frozenset(
    {
        "schema_version",
        "protocol_digest",
        "profile_id",
        "band_id",
        "metric_id",
        "slice_id",
        "estimate",
        "lower_bound",
        "upper_bound",
        "confidence_level",
        "slice_size",
        "seeds",
        "configuration_digest",
        "model_digest",
        "data_digest",
        "harness_digest",
        "limitation_ids",
        "interval_method",
        "events",
    }
)
_COMPARISON_FIELDS: Final = frozenset(
    {
        "schema_version",
        "protocol_digest",
        "profile_id",
        "band_id",
        "reference_band_id",
        "gate_id",
        "metric_id",
        "slice_id",
        "side",
        "difference",
        "bound",
        "p_value",
        "margin",
        "alpha",
        "method",
        "resamples",
        "bootstrap_seed",
        "slice_size",
        "seeds",
        "configuration_digest",
        "model_digest",
        "reference_model_digest",
        "data_digest",
        "harness_digest",
        "limitation_ids",
    }
)
# Supplied bounds of an exact-interval result must equal the recomputed ones.
_BOUND_TOLERANCE: Final = 1e-9
_BISECTION_STEPS: Final = 200


class PrivateLearningProtocolError(ValueError, LegacyRootedError):
    """Raised when a protocol, registration, or result is not acceptable.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable machine-readable reason.
        location: Dotted field location; never a field value.
    """

    def __init__(self, code: str, location: str = "protocol") -> None:
        self.code = code
        self.location = location
        super().__init__(f"{location}: {code}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, self.location))


def protocol_digest(protocol: Mapping[str, Any]) -> str:
    """Return the registration digest of a protocol body.

    Args:
        protocol: The ``protocol`` block of a pre-registration document.

    Returns:
        A lowercase ``sha256:`` digest over canonical JSON.
    """
    return _digest_json(_thaw(protocol))


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    """Validate a protocol body against the closed pre-registration schema.

    Raises:
        PrivateLearningProtocolError: With a code and field location.
    """
    _Validator(protocol).run()


def clopper_pearson_bounds(
    events: int, units: int, confidence_level: float
) -> tuple[float, float]:
    """Return exact one-sided Clopper-Pearson bounds for a binomial rate.

    Clopper and Pearson (1934) define the limits for ``x`` events in ``n``
    independent units by inverting the binomial tails. With
    ``alpha = (1 - confidence_level) / 2``, the upper bound ``p_U`` solves
    ``P(X <= x | n, p_U) = alpha`` and the lower bound ``p_L`` solves
    ``P(X >= x | n, p_L) = alpha``; ``p_U = 1`` when ``x = n`` and
    ``p_L = 0`` when ``x = 0``. Each bound is therefore a one-sided bound at
    level ``(1 + confidence_level) / 2``, and together they form the
    two-sided interval at ``confidence_level``. With no events the upper
    bound has the closed form ``1 - alpha ** (1 / n)``; for 0 events in 50
    units at 97.5% it is about 0.071.

    The equations are solved by bisection on the exact binomial tail, so no
    beta-quantile approximation is involved. Each bound is returned on its
    conservative side of the bisection bracket.

    Args:
        events: Units with the event, ``0 <= events <= units``.
        units: Independent units, at least one.
        confidence_level: Two-sided confidence, between zero and one.

    Returns:
        ``(lower, upper)``.

    Raises:
        PrivateLearningProtocolError: When the counts or the level are invalid.
    """
    if type(units) is not int or units < 1:
        raise PrivateLearningProtocolError("invalid_count", "units")
    if type(events) is not int or not 0 <= events <= units:
        raise PrivateLearningProtocolError("invalid_count", "events")
    confidence = _number(confidence_level)
    if type(confidence) is not float or not 0 < confidence < 1:
        raise PrivateLearningProtocolError("invalid_confidence", "confidence_level")
    alpha = (1.0 - confidence) / 2.0
    log_alpha = math.log(alpha)
    if events == units:
        upper = 1.0
    elif events == 0:
        upper = -math.expm1(log_alpha / units)
    else:
        upper = _bisect(
            lambda p: _binomial_cdf(events, units, p) > alpha, conservative="high"
        )
    if events == 0:
        lower = 0.0
    elif events == units:
        lower = math.exp(log_alpha / units)
    else:
        lower = _bisect(
            lambda p: 1.0 - _binomial_cdf(events - 1, units, p) < alpha,
            conservative="low",
        )
    return lower, upper


def document_bootstrap_interval(
    documents: Sequence[tuple[int, int]],
    *,
    confidence_level: float,
    resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    """Return a document-bootstrap percentile interval for a ratio metric.

    Every metric of the study is a ratio of document-level sums, for example
    recall ``sum(detected) / sum(gold)`` or F1
    ``sum(2 TP) / sum(2 TP + FP + FN)``, so each document contributes one
    ``(numerator, denominator)`` pair. Documents are resampled with
    replacement ``resamples`` times by ``random.Random(seed)``. With
    ``alpha = (1 - confidence_level) / 2`` and ``k = floor(alpha *
    (resamples + 1))``, the bounds are the ``k``-th smallest and ``k``-th
    largest replicate, the percentile interval of Efron and Tibshirani (1993,
    ch. 13).

    Args:
        documents: Per-document ``(numerator, denominator)`` counts.
        confidence_level: Two-sided confidence, between zero and one.
        resamples: Bootstrap replicates.
        seed: Registered bootstrap seed.

    Returns:
        ``(estimate, lower, upper)``.
    """
    counts = _document_counts(documents, "documents")
    alpha = _one_sided_alpha(confidence_level)
    k = _order_index(alpha, resamples)
    estimate = _ratio(_total(counts))
    replicates = sorted(
        _ratio(sample) for sample in _resample(counts, None, resamples, seed)
    )
    return float(estimate), float(replicates[k - 1]), float(replicates[-k])


@dataclass(frozen=True, slots=True)
class PairedBootstrapComparison:
    """One-sided paired comparison of a candidate with the reference.

    Attributes:
        difference: Candidate minus reference on the full slice.
        bound: One-sided percentile bound of the difference at ``alpha``:
            the lower bound for a ``lower`` gate, the upper bound otherwise.
        p_value: One-sided p-value against the registered margin.
    """

    difference: float
    bound: float
    p_value: float


def paired_document_bootstrap(
    candidate: Sequence[tuple[int, int]],
    reference: Sequence[tuple[int, int]],
    *,
    margin: float,
    side: str,
    alpha: float,
    resamples: int,
    seed: int,
) -> PairedBootstrapComparison:
    """Compare a candidate with the reference on the same documents.

    Both models are scored on the same documents, so the comparison is
    paired: each bootstrap replicate draws one set of documents with
    replacement (``random.Random(seed)``) and recomputes the difference
    ``D = metric(candidate) - metric(reference)`` on that set. Replicates are
    exact rationals, so ties with the margin are decided exactly.

    For a ``lower`` gate the null hypothesis is ``D <= -margin``; for an
    ``upper`` gate it is ``D >= margin``. With ``r`` the number of
    replicates on the null side of the margin, the p-value is
    ``(1 + r) / (resamples + 1)``. With ``k = floor(alpha * (resamples +
    1))``, the reported bound is the ``k``-th smallest replicate (``lower``)
    or the ``k``-th largest (``upper``), the one-sided percentile bound of
    Efron and Tibshirani (1993, ch. 13). The two agree exactly: the bound
    clears the margin if and only if ``r <= k - 1``, which holds if and only
    if ``p_value <= alpha``. The p-value is therefore the smallest level on
    the grid ``j / (resamples + 1)`` at which the percentile bound rejects,
    and it is what the Holm adjustment consumes.

    Args:
        candidate: Per-document ``(numerator, denominator)`` of the candidate.
        reference: The same documents, in the same order, for the reference.
        margin: Registered non-negative non-inferiority margin.
        side: ``lower`` (higher is better) or ``upper`` (lower is better).
        alpha: One-sided level of the reported bound.
        resamples: Bootstrap replicates.
        seed: Registered bootstrap seed.

    Returns:
        The difference, the one-sided bound and the p-value.

    Raises:
        PrivateLearningProtocolError: When the inputs are not paired counts.
    """
    paired_candidate = _document_counts(candidate, "candidate")
    paired_reference = _document_counts(reference, "reference")
    if len(paired_candidate) != len(paired_reference):
        raise PrivateLearningProtocolError("unpaired_documents", "reference")
    limit = _number(margin)
    if limit is None or limit < 0:
        raise PrivateLearningProtocolError("invalid_margin", "margin")
    if side not in {"lower", "upper"}:
        raise PrivateLearningProtocolError("invalid_bound", "side")
    k = _order_index(_level(alpha), resamples)
    exact_margin = Fraction(limit)
    difference = _ratio(_total(paired_candidate)) - _ratio(_total(paired_reference))
    replicates = sorted(
        _ratio(left) - _ratio(right)
        for left, right in _resample(
            paired_candidate, paired_reference, resamples, seed
        )
    )
    if side == "lower":
        bound = replicates[k - 1]
        on_null_side = sum(1 for value in replicates if value <= -exact_margin)
    else:
        bound = replicates[-k]
        on_null_side = sum(1 for value in replicates if value >= exact_margin)
    return PairedBootstrapComparison(
        difference=float(difference),
        bound=float(bound),
        p_value=(1 + on_null_side) / (resamples + 1),
    )


def holm_rejections(p_values: Mapping[str, float], alpha: float) -> frozenset[str]:
    """Return the hypotheses the Holm (1979) step-down procedure rejects.

    The ``m`` p-values are ordered ``p_(1) <= ... <= p_(m)``. ``H_(1)`` is
    rejected when ``p_(1) <= alpha / m``, then ``H_(j)`` while
    ``p_(j) <= alpha / (m - j + 1)``; at the first ``p_(j)`` above its
    threshold that hypothesis and every later one is retained. The procedure
    controls the family-wise error rate at ``alpha`` in the strong sense.
    Ties are ordered by key so the result is deterministic; the rejected set
    does not depend on how ties are ordered.

    Args:
        p_values: One p-value per hypothesis key.
        alpha: Family-wise level.

    Returns:
        The keys of the rejected hypotheses.
    """
    level = _level(alpha)
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    total = len(ordered)
    rejected: set[str] = set()
    for rank, (key, value) in enumerate(ordered, start=1):
        if value > level / (total - rank + 1):
            break
        rejected.add(key)
    return frozenset(rejected)


@dataclass(frozen=True, slots=True)
class RegisteredProtocol:
    """A validated protocol whose content is frozen and digest-identified.

    Attributes:
        protocol: Deep-frozen protocol body.
        protocol_digest: Registered digest of ``protocol``.
        registered_on: ISO date of registration.
        supersedes: Digest of the protocol version this one replaces, if any.
    """

    protocol: Mapping[str, Any]
    protocol_digest: str
    registered_on: str
    supersedes: str | None = None

    def __post_init__(self) -> None:
        if not _is_sha256(self.protocol_digest):
            raise PrivateLearningProtocolError("invalid_digest", "registration")
        if protocol_digest(self.protocol) != self.protocol_digest:
            raise PrivateLearningProtocolError(
                "protocol_modified_after_registration", "registration"
            )
        validate_protocol(self.protocol)
        if not _is_date(self.registered_on):
            raise PrivateLearningProtocolError("invalid_date", "registration")
        if self.supersedes is not None and (
            not _is_sha256(self.supersedes) or self.supersedes == self.protocol_digest
        ):
            raise PrivateLearningProtocolError("invalid_supersedes", "registration")
        object.__setattr__(self, "protocol", _freeze(self.protocol))

    @property
    def protocol_id(self) -> str:
        """Public protocol identifier."""
        return self.protocol["protocol_id"]

    @property
    def protocol_version(self) -> str:
        """Semantic version of this protocol."""
        return self.protocol["protocol_version"]

    @property
    def confidence_level(self) -> float:
        """Pre-registered interval confidence."""
        return self.protocol["analysis_plan"]["confidence_level"]

    @property
    def minimum_slice_size(self) -> int:
        """Smallest slice size a result may report."""
        return self.protocol["minimum_slice_size"]

    @property
    def reference_band_id(self) -> str:
        """Identifier of the non-private reference band."""
        return next(
            band["band_id"]
            for band in self.protocol["privacy_bands"]
            if band["role"] == "reference"
        )

    @property
    def candidate_band_ids(self) -> tuple[str, ...]:
        """Identifiers of the private candidate bands, in registered order."""
        return tuple(
            band["band_id"]
            for band in self.protocol["privacy_bands"]
            if band["role"] == "candidate"
        )

    @property
    def resamples(self) -> int:
        """Pre-registered number of bootstrap replicates."""
        return self.protocol["analysis_plan"]["resamples"]

    @property
    def bootstrap_seed(self) -> int:
        """Pre-registered bootstrap seed."""
        return self.protocol["analysis_plan"]["bootstrap_seed"]

    def interval_method(self, metric_id: str) -> str:
        """Return the registered interval method of an endpoint metric.

        Raises:
            PrivateLearningProtocolError: When the metric is not registered.
        """
        for endpoint in self.protocol["endpoints"]:
            if endpoint["metric_id"] == metric_id:
                return endpoint["interval_method"]
        raise PrivateLearningProtocolError("metric_not_registered", "metric_id")

    def gate(self, gate_id: str) -> Mapping[str, Any]:
        """Return one registered gate.

        Raises:
            PrivateLearningProtocolError: When the gate is not registered.
        """
        for gate in self.protocol["gates"]:
            if gate["gate_id"] == gate_id:
                return gate
        raise PrivateLearningProtocolError("gate_not_registered", "gate_id")

    def gate_alpha(self, gate_id: str) -> float:
        """Return the one-sided alpha of a paired non-inferiority gate.

        It is the alpha of the hypothesis the gate tests.

        Raises:
            PrivateLearningProtocolError: When the gate is not a paired gate.
        """
        gate = self.gate(gate_id)
        for hypothesis in self.protocol["hypotheses"]:
            if hypothesis["hypothesis_id"] == gate["hypothesis_id"]:
                return hypothesis["alpha"]
        raise PrivateLearningProtocolError("gate_not_paired", "gate_id")

    def require_digest(self, digest: str) -> None:
        """Refuse work bound to any other protocol digest.

        Raises:
            PrivateLearningProtocolError: When ``digest`` differs.
        """
        if digest != self.protocol_digest:
            raise PrivateLearningProtocolError("protocol_digest_mismatch", "result")

    def to_document(self) -> dict[str, Any]:
        """Return the JSON-compatible pre-registration document."""
        return {
            "protocol": _thaw(self.protocol),
            "registration": {
                "protocol_digest": self.protocol_digest,
                "registered_on": self.registered_on,
                "schema_version": PRIVATE_LEARNING_REGISTRATION_SCHEMA_VERSION,
                "supersedes": self.supersedes,
            },
        }

    def to_json(self) -> str:
        """Return the document as stable, indented JSON."""
        return json.dumps(self.to_document(), indent=2, sort_keys=True) + "\n"


def register_protocol(
    protocol: Mapping[str, Any],
    *,
    registered_on: str,
    supersedes: str | None = None,
) -> RegisteredProtocol:
    """Validate and register a protocol body.

    Args:
        protocol: Protocol body.
        registered_on: ISO date of registration.
        supersedes: Digest of the protocol version this one replaces.

    Returns:
        The registered, frozen protocol.
    """
    return RegisteredProtocol(
        protocol=_freeze(protocol),
        protocol_digest=protocol_digest(protocol),
        registered_on=registered_on,
        supersedes=supersedes,
    )


def supersede_protocol(
    previous: RegisteredProtocol,
    protocol: Mapping[str, Any],
    *,
    registered_on: str,
) -> RegisteredProtocol:
    """Register a new protocol version that replaces ``previous``.

    The new version keeps the protocol identifier, raises the version, and
    records the previous digest. The previous registration is not modified.

    Raises:
        PrivateLearningProtocolError: When identifiers, versions or digests
            do not form a proper supersession.
    """
    if not isinstance(previous, RegisteredProtocol):
        raise PrivateLearningProtocolError("invalid_previous", "registration")
    candidate = register_protocol(
        protocol, registered_on=registered_on, supersedes=previous.protocol_digest
    )
    if candidate.protocol_id != previous.protocol_id:
        raise PrivateLearningProtocolError("protocol_id_changed", "registration")
    if _version_key(candidate.protocol_version) <= _version_key(
        previous.protocol_version
    ):
        raise PrivateLearningProtocolError(
            "protocol_version_not_raised", "registration"
        )
    if registered_on < previous.registered_on:
        raise PrivateLearningProtocolError(
            "registration_predates_previous", "registration"
        )
    return candidate


def load_registered_protocol(
    source: str | Path | Mapping[str, Any],
) -> RegisteredProtocol:
    """Load a pre-registration document and verify its digest.

    Args:
        source: A path to the JSON document or the parsed document.

    Returns:
        The registered protocol.

    Raises:
        PrivateLearningProtocolError: When the document is malformed or its
            content no longer matches the registered digest.
    """
    if isinstance(source, Mapping):
        document: Any = _thaw(source)
    else:
        try:
            text = Path(source).read_text(encoding="utf-8")
            document = json.loads(text, parse_constant=_reject_constant)
        except (OSError, UnicodeDecodeError, ValueError):
            raise PrivateLearningProtocolError(
                "unreadable_document", "document"
            ) from None
    if type(document) is not dict or set(document) != _TOP_FIELDS:
        raise PrivateLearningProtocolError("invalid_fields", "document")
    registration = document["registration"]
    if type(registration) is not dict or set(registration) != _REGISTRATION_FIELDS:
        raise PrivateLearningProtocolError("invalid_fields", "registration")
    if registration["schema_version"] != PRIVATE_LEARNING_REGISTRATION_SCHEMA_VERSION:
        raise PrivateLearningProtocolError("unsupported_schema", "registration")
    return RegisteredProtocol(
        protocol=document["protocol"],
        protocol_digest=registration["protocol_digest"],
        registered_on=registration["registered_on"],
        supersedes=registration["supersedes"],
    )


@dataclass(frozen=True, slots=True)
class StudyRun:
    """One deterministic local run in a registered profile.

    Attributes:
        run_id: Digest of the protocol digest and every run coordinate.
        profile_id: Registered profile.
        task_id: Registered task.
        dataset_id: Registered dataset.
        band_id: Registered privacy band.
        seed: Registered seed.
    """

    run_id: str
    profile_id: str
    task_id: str
    dataset_id: str
    band_id: str
    seed: int

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical run mapping."""
        return {
            "band_id": self.band_id,
            "dataset_id": self.dataset_id,
            "profile_id": self.profile_id,
            "run_id": self.run_id,
            "seed": self.seed,
            "task_id": self.task_id,
        }


def plan_study_runs(
    registered: RegisteredProtocol, profile_id: str
) -> tuple[StudyRun, ...]:
    """Return the full, ordered run matrix of one registered local profile.

    Args:
        registered: The registered protocol.
        profile_id: A profile declared by the protocol.

    Returns:
        Runs ordered by task, dataset, band (registered order) and seed.

    Raises:
        PrivateLearningProtocolError: When the profile is not registered.
    """
    profile = _profile(registered, profile_id)
    band_order = [band["band_id"] for band in registered.protocol["privacy_bands"]]
    bands = sorted(profile["bands"], key=band_order.index)
    runs = []
    for task_id, dataset_id, band_id, seed in product(
        profile["tasks"], profile["datasets"], bands, profile["seeds"]
    ):
        run_id = _digest_json(
            {
                "band_id": band_id,
                "dataset_id": dataset_id,
                "profile_id": profile_id,
                "protocol_digest": registered.protocol_digest,
                "seed": seed,
                "task_id": task_id,
            }
        )
        runs.append(
            StudyRun(
                run_id=run_id,
                profile_id=profile_id,
                task_id=task_id,
                dataset_id=dataset_id,
                band_id=band_id,
                seed=seed,
            )
        )
    return tuple(runs)


@dataclass(frozen=True, slots=True)
class StudyResult:
    """One aggregate study result with its uncertainty and provenance.

    Attributes:
        protocol_digest: Digest of the protocol the analysis followed.
        profile_id: Registered run profile.
        band_id: Registered privacy band.
        metric_id: Registered endpoint metric.
        slice_id: Registered slice.
        estimate: Point estimate.
        lower_bound: Lower interval bound.
        upper_bound: Upper interval bound.
        confidence_level: Interval confidence; must equal the analysis plan.
        slice_size: Number of evaluated units in the slice.
        seeds: Seeds the estimate pools; must equal the profile's seeds.
        configuration_digest: Digest of the training and accounting config.
        model_digest: Digest of the evaluated model artifact.
        data_digest: Digest of the evaluation data manifest or commitment.
        harness_digest: Digest of the evaluation harness.
        limitation_ids: Registered limitations that apply to this result.
        interval_method: The endpoint's registered interval method. For
            ``clopper_pearson`` the assessment recomputes the estimate and
            both bounds from ``events`` and ``slice_size`` and refuses any
            other values; :func:`binomial_study_result` builds such a result.
        events: Units with the event, required for ``clopper_pearson`` and
            absent otherwise.
        schema_version: Result schema version.
    """

    protocol_digest: str
    profile_id: str
    band_id: str
    metric_id: str
    slice_id: str
    estimate: float
    lower_bound: float
    upper_bound: float
    confidence_level: float
    slice_size: int
    seeds: tuple[int, ...]
    configuration_digest: str
    model_digest: str
    data_digest: str
    harness_digest: str
    limitation_ids: tuple[str, ...]
    interval_method: str
    events: int | None = None
    schema_version: str = PRIVATE_LEARNING_RESULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PRIVATE_LEARNING_RESULT_SCHEMA_VERSION:
            raise PrivateLearningProtocolError("unsupported_schema", "result")
        for name in (
            "protocol_digest",
            "configuration_digest",
            "model_digest",
            "data_digest",
            "harness_digest",
        ):
            if not _is_sha256(getattr(self, name)):
                raise PrivateLearningProtocolError("invalid_digest", f"result.{name}")
        for name in ("profile_id", "band_id", "slice_id"):
            if not _is_id(getattr(self, name)):
                raise PrivateLearningProtocolError(
                    "invalid_identifier", f"result.{name}"
                )
        if not _is_metric(self.metric_id):
            raise PrivateLearningProtocolError("invalid_identifier", "result.metric_id")
        values = [
            _number(getattr(self, name))
            for name in ("estimate", "lower_bound", "upper_bound", "confidence_level")
        ]
        if any(value is None for value in values):
            raise PrivateLearningProtocolError("invalid_number", "result")
        estimate, lower, upper, confidence = (float(v) for v in values)  # type: ignore[arg-type]
        if not 0 <= lower <= estimate <= upper <= 1:
            raise PrivateLearningProtocolError("invalid_rate_interval", "result")
        if not 0 < confidence < 1:
            raise PrivateLearningProtocolError("invalid_confidence", "result")
        if type(self.slice_size) is not int or self.slice_size < 1:
            raise PrivateLearningProtocolError("invalid_slice_size", "result")
        seeds = tuple(self.seeds)
        if not seeds or not all(type(seed) is int for seed in seeds):
            raise PrivateLearningProtocolError("invalid_seeds", "result")
        limitations = tuple(self.limitation_ids)
        if not limitations or not all(_is_id(item) for item in limitations):
            raise PrivateLearningProtocolError("missing_limitations", "result")
        if self.interval_method not in INTERVAL_METHODS:
            raise PrivateLearningProtocolError(
                "invalid_interval_method", "result.interval_method"
            )
        if self.interval_method == INTERVAL_CLOPPER_PEARSON:
            if type(self.events) is not int or not 0 <= self.events <= self.slice_size:
                raise PrivateLearningProtocolError("invalid_count", "result.events")
        elif self.events is not None:
            raise PrivateLearningProtocolError("unexpected_count", "result.events")
        object.__setattr__(self, "estimate", estimate)
        object.__setattr__(self, "lower_bound", lower)
        object.__setattr__(self, "upper_bound", upper)
        object.__setattr__(self, "confidence_level", confidence)
        object.__setattr__(self, "seeds", tuple(sorted(seeds)))
        object.__setattr__(self, "limitation_ids", tuple(sorted(set(limitations))))

    @property
    def key(self) -> tuple[str, str, str]:
        """``(band_id, metric_id, slice_id)`` identity of the result."""
        return (self.band_id, self.metric_id, self.slice_id)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical result mapping."""
        return {
            "band_id": self.band_id,
            "confidence_level": self.confidence_level,
            "configuration_digest": self.configuration_digest,
            "data_digest": self.data_digest,
            "estimate": self.estimate,
            "events": self.events,
            "harness_digest": self.harness_digest,
            "interval_method": self.interval_method,
            "limitation_ids": list(self.limitation_ids),
            "lower_bound": self.lower_bound,
            "metric_id": self.metric_id,
            "model_digest": self.model_digest,
            "profile_id": self.profile_id,
            "protocol_digest": self.protocol_digest,
            "schema_version": self.schema_version,
            "seeds": list(self.seeds),
            "slice_id": self.slice_id,
            "slice_size": self.slice_size,
            "upper_bound": self.upper_bound,
        }

    @classmethod
    def from_dict(cls, payload: Any) -> StudyResult:
        """Parse a closed result mapping and reject unknown fields."""
        if type(payload) is not dict or set(payload) != _RESULT_FIELDS:
            raise PrivateLearningProtocolError("invalid_fields", "result")
        seeds = payload["seeds"]
        limitations = payload["limitation_ids"]
        if type(seeds) is not list or type(limitations) is not list:
            raise PrivateLearningProtocolError("invalid_fields", "result")
        return cls(
            protocol_digest=payload["protocol_digest"],
            profile_id=payload["profile_id"],
            band_id=payload["band_id"],
            metric_id=payload["metric_id"],
            slice_id=payload["slice_id"],
            estimate=payload["estimate"],
            lower_bound=payload["lower_bound"],
            upper_bound=payload["upper_bound"],
            confidence_level=payload["confidence_level"],
            slice_size=payload["slice_size"],
            seeds=tuple(seeds),
            configuration_digest=payload["configuration_digest"],
            model_digest=payload["model_digest"],
            data_digest=payload["data_digest"],
            harness_digest=payload["harness_digest"],
            limitation_ids=tuple(limitations),
            interval_method=payload["interval_method"],
            events=payload["events"],
            schema_version=payload["schema_version"],
        )


def binomial_study_result(
    registered: RegisteredProtocol,
    *,
    events: int,
    units: int,
    **fields: Any,
) -> StudyResult:
    """Build a ``clopper_pearson`` result with its exact bounds.

    The estimate is ``events / units`` and the bounds come from
    :func:`clopper_pearson_bounds` at the registered confidence level.

    Args:
        registered: The registered protocol.
        events: Units with the event.
        units: Evaluated units in the slice; stored as ``slice_size``.
        **fields: Every other :class:`StudyResult` field except the estimate,
            the bounds, the confidence level and the interval method.

    Returns:
        The result.
    """
    lower, upper = clopper_pearson_bounds(events, units, registered.confidence_level)
    return StudyResult(
        estimate=events / units,
        lower_bound=lower,
        upper_bound=upper,
        confidence_level=registered.confidence_level,
        slice_size=units,
        interval_method=INTERVAL_CLOPPER_PEARSON,
        events=events,
        **fields,
    )


@dataclass(frozen=True, slots=True)
class PairedComparisonResult:
    """One paired non-inferiority comparison of a candidate band.

    Attributes:
        protocol_digest: Digest of the protocol the analysis followed.
        profile_id: Registered run profile.
        band_id: Candidate privacy band.
        reference_band_id: The registered non-private reference band.
        gate_id: The paired gate this comparison serves.
        metric_id: The gate's metric.
        slice_id: One of the gate's slices.
        side: ``lower`` or ``upper``, the gate's bound.
        difference: Candidate minus reference on the slice.
        bound: One-sided percentile bound of the difference at ``alpha``.
        p_value: One-sided p-value against the margin, on the grid
            ``j / (resamples + 1)``.
        margin: The gate's registered margin.
        alpha: The alpha of the hypothesis the gate tests.
        method: Always ``paired_document_bootstrap``.
        resamples: Registered bootstrap replicates.
        bootstrap_seed: Registered bootstrap seed.
        slice_size: Documents in the slice, scored by both models.
        seeds: Seeds the comparison pools; must equal the profile's seeds.
        configuration_digest: Digest of the training and accounting config.
        model_digest: Digest of the candidate model artifact.
        reference_model_digest: Digest of the reference model artifact.
        data_digest: Digest of the evaluation data manifest or commitment.
        harness_digest: Digest of the evaluation harness.
        limitation_ids: Registered limitations that apply to this result.
        schema_version: Comparison schema version.
    """

    protocol_digest: str
    profile_id: str
    band_id: str
    reference_band_id: str
    gate_id: str
    metric_id: str
    slice_id: str
    side: str
    difference: float
    bound: float
    p_value: float
    margin: float
    alpha: float
    method: str
    resamples: int
    bootstrap_seed: int
    slice_size: int
    seeds: tuple[int, ...]
    configuration_digest: str
    model_digest: str
    reference_model_digest: str
    data_digest: str
    harness_digest: str
    limitation_ids: tuple[str, ...]
    schema_version: str = PRIVATE_LEARNING_COMPARISON_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PRIVATE_LEARNING_COMPARISON_SCHEMA_VERSION:
            raise PrivateLearningProtocolError("unsupported_schema", "comparison")
        for name in (
            "protocol_digest",
            "configuration_digest",
            "model_digest",
            "reference_model_digest",
            "data_digest",
            "harness_digest",
        ):
            if not _is_sha256(getattr(self, name)):
                raise PrivateLearningProtocolError(
                    "invalid_digest", f"comparison.{name}"
                )
        for name in ("profile_id", "band_id", "reference_band_id", "gate_id"):
            if not _is_id(getattr(self, name)):
                raise PrivateLearningProtocolError(
                    "invalid_identifier", f"comparison.{name}"
                )
        if not _is_id(self.slice_id):
            raise PrivateLearningProtocolError(
                "invalid_identifier", "comparison.slice_id"
            )
        if not _is_metric(self.metric_id):
            raise PrivateLearningProtocolError(
                "invalid_identifier", "comparison.metric_id"
            )
        if self.side not in {"lower", "upper"}:
            raise PrivateLearningProtocolError("invalid_bound", "comparison.side")
        if self.method != COMPARISON_PAIRED_BOOTSTRAP:
            raise PrivateLearningProtocolError(
                "invalid_comparison_method", "comparison.method"
            )
        values = [
            _number(getattr(self, name))
            for name in ("difference", "bound", "p_value", "margin", "alpha")
        ]
        if any(value is None for value in values):
            raise PrivateLearningProtocolError("invalid_number", "comparison")
        difference, bound, p_value, margin, alpha = (float(v) for v in values)  # type: ignore[arg-type]
        if not (-1 <= difference <= 1 and -1 <= bound <= 1):
            raise PrivateLearningProtocolError("invalid_difference", "comparison")
        if not 0 < p_value <= 1 or margin < 0 or not 0 < alpha < 0.5:
            raise PrivateLearningProtocolError("invalid_test", "comparison")
        for name in ("resamples", "bootstrap_seed", "slice_size"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "bootstrap_seed" else 1):
                raise PrivateLearningProtocolError(
                    "invalid_count", f"comparison.{name}"
                )
        seeds = tuple(self.seeds)
        if not seeds or not all(type(seed) is int for seed in seeds):
            raise PrivateLearningProtocolError("invalid_seeds", "comparison")
        limitations = tuple(self.limitation_ids)
        if not limitations or not all(_is_id(item) for item in limitations):
            raise PrivateLearningProtocolError("missing_limitations", "comparison")
        for name, value in (
            ("difference", difference),
            ("bound", bound),
            ("p_value", p_value),
            ("margin", margin),
            ("alpha", alpha),
        ):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "seeds", tuple(sorted(seeds)))
        object.__setattr__(self, "limitation_ids", tuple(sorted(set(limitations))))

    @property
    def key(self) -> tuple[str, str, str]:
        """``(band_id, gate_id, slice_id)`` identity of the comparison."""
        return (self.band_id, self.gate_id, self.slice_id)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical comparison mapping."""
        payload = {name: getattr(self, name) for name in sorted(_COMPARISON_FIELDS)}
        payload["seeds"] = list(self.seeds)
        payload["limitation_ids"] = list(self.limitation_ids)
        return payload

    @classmethod
    def from_dict(cls, payload: Any) -> PairedComparisonResult:
        """Parse a closed comparison mapping and reject unknown fields."""
        if type(payload) is not dict or set(payload) != _COMPARISON_FIELDS:
            raise PrivateLearningProtocolError("invalid_fields", "comparison")
        if (
            type(payload["seeds"]) is not list
            or type(payload["limitation_ids"]) is not list
        ):
            raise PrivateLearningProtocolError("invalid_fields", "comparison")
        values = dict(payload)
        values["seeds"] = tuple(payload["seeds"])
        values["limitation_ids"] = tuple(payload["limitation_ids"])
        return cls(**values)


def compare_paired_documents(
    registered: RegisteredProtocol,
    *,
    gate_id: str,
    band_id: str,
    slice_id: str,
    candidate_documents: Sequence[tuple[int, int]],
    reference_documents: Sequence[tuple[int, int]],
    **fields: Any,
) -> PairedComparisonResult:
    """Run the registered paired comparison for one band, gate and slice.

    The per-document counts are used in memory only; the returned result
    carries aggregates and digests.

    Args:
        registered: The registered protocol.
        gate_id: A ``paired_non_inferiority`` gate.
        band_id: Candidate band.
        slice_id: One of the gate's slices.
        candidate_documents: Per-document ``(numerator, denominator)`` of the
            candidate model.
        reference_documents: The same documents for the reference model.
        **fields: ``profile_id``, ``seeds``, ``configuration_digest``,
            ``model_digest``, ``reference_model_digest``, ``data_digest``,
            ``harness_digest`` and ``limitation_ids``.

    Returns:
        The paired comparison result.
    """
    gate = registered.gate(gate_id)
    if gate["comparison"] != "paired_non_inferiority":
        raise PrivateLearningProtocolError("gate_not_paired", "gate_id")
    alpha = registered.gate_alpha(gate_id)
    comparison = paired_document_bootstrap(
        candidate_documents,
        reference_documents,
        margin=gate["margin"],
        side=gate["bound"],
        alpha=alpha,
        resamples=registered.resamples,
        seed=registered.bootstrap_seed,
    )
    return PairedComparisonResult(
        protocol_digest=registered.protocol_digest,
        band_id=band_id,
        reference_band_id=registered.reference_band_id,
        gate_id=gate_id,
        metric_id=gate["metric_id"],
        slice_id=slice_id,
        side=gate["bound"],
        difference=comparison.difference,
        bound=comparison.bound,
        p_value=comparison.p_value,
        margin=gate["margin"],
        alpha=alpha,
        method=COMPARISON_PAIRED_BOOTSTRAP,
        resamples=registered.resamples,
        bootstrap_seed=registered.bootstrap_seed,
        slice_size=len(candidate_documents),
        **fields,
    )


@dataclass(frozen=True, slots=True)
class BudgetAssessment:
    """Gate outcomes for one candidate privacy band.

    Attributes:
        band_id: Candidate band identifier.
        status: Overall band status.
        gate_outcomes: ``(gate_id, outcome)`` pairs in registered gate order.
        stopped_by: Identifiers of stopping rules that stopped this band.
    """

    band_id: str
    status: BudgetStatus
    gate_outcomes: tuple[tuple[str, GateOutcome], ...]
    stopped_by: tuple[str, ...]

    @property
    def usable(self) -> bool:
        """Whether every gate passed and no stopping rule fired."""
        return self.status is BudgetStatus.USABLE

    @property
    def failed_gate_ids(self) -> tuple[str, ...]:
        """Gates that failed."""
        return tuple(g for g, o in self.gate_outcomes if o is GateOutcome.FAIL)

    @property
    def missing_gate_ids(self) -> tuple[str, ...]:
        """Gates without the results they need."""
        return tuple(g for g, o in self.gate_outcomes if o is GateOutcome.MISSING)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical band assessment."""
        return {
            "band_id": self.band_id,
            "gate_outcomes": {
                gate: outcome.value for gate, outcome in self.gate_outcomes
            },
            "status": self.status.value,
            "stopped_by": list(self.stopped_by),
            "usable": self.usable,
        }


@dataclass(frozen=True, slots=True)
class PrivateLearningStudyAssessment:
    """Separately reported endpoints and per-band usability decisions.

    Attributes:
        protocol_digest: Digest of the registered protocol.
        bands: One assessment per candidate band, in registered order.
        study_stopped: Whether a study-level stopping rule fired.
        stopping_rules_triggered: Identifiers of every stopping rule that fired.
        results_by_endpoint: Results grouped by endpoint family; never merged.
        comparisons_by_endpoint: Paired comparisons grouped the same way.
    """

    protocol_digest: str
    bands: tuple[BudgetAssessment, ...]
    study_stopped: bool
    stopping_rules_triggered: tuple[str, ...]
    results_by_endpoint: Mapping[str, tuple[StudyResult, ...]]
    comparisons_by_endpoint: Mapping[str, tuple[PairedComparisonResult, ...]]

    @property
    def usable_band_ids(self) -> tuple[str, ...]:
        """Candidate bands that passed every pre-registered gate."""
        return tuple(band.band_id for band in self.bands if band.usable)

    def band(self, band_id: str) -> BudgetAssessment:
        """Return the assessment for one candidate band."""
        for band in self.bands:
            if band.band_id == band_id:
                return band
        raise PrivateLearningProtocolError("unknown_band", "assessment")

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical assessment with separate endpoint sections."""
        return {
            "bands": [band.to_dict() for band in self.bands],
            "comparisons": {
                endpoint: [comparison.to_dict() for comparison in comparisons]
                for endpoint, comparisons in self.comparisons_by_endpoint.items()
            },
            "endpoints": {
                endpoint: [result.to_dict() for result in results]
                for endpoint, results in self.results_by_endpoint.items()
            },
            "protocol_digest": self.protocol_digest,
            "schema_version": PRIVATE_LEARNING_ASSESSMENT_SCHEMA_VERSION,
            "stopping_rules_triggered": list(self.stopping_rules_triggered),
            "study_stopped": self.study_stopped,
            "usable_band_ids": list(self.usable_band_ids),
        }


def assess_private_learning_study(
    registered: RegisteredProtocol,
    results: Iterable[StudyResult | PairedComparisonResult],
) -> PrivateLearningStudyAssessment:
    """Assess study results against the registered gates and stopping rules.

    Absolute gates compare a band's own one-sided bound with the registered
    threshold. For ``clopper_pearson`` endpoints that bound is the exact
    Clopper-Pearson (1934) bound, recomputed here from the counts. Paired
    non-inferiority gates take one :class:`PairedComparisonResult` per
    candidate band and slice. For each gate and slice the candidate bands
    form one family, adjusted with the Holm (1979) step-down procedure at the
    alpha of the gate's hypothesis; a missing comparison enters the family
    with p-value 1. A band passes a paired gate only when Holm rejects its
    null hypothesis in every slice of the gate.

    Args:
        registered: The registered protocol.
        results: Aggregate results and paired comparisons produced under that
            protocol.

    Returns:
        The assessment. A band is usable only when every gate passes, every
        gate has its results, and no stopping rule fired for the band or the
        study.

    Raises:
        PrivateLearningProtocolError: When a result does not conform to the
            registered protocol.
    """
    if not isinstance(registered, RegisteredProtocol):
        raise PrivateLearningProtocolError("invalid_protocol", "assessment")
    indexed, comparisons = _index_results(registered, results)
    protocol = registered.protocol
    reference = registered.reference_band_id

    stopped_bands: dict[str, list[str]] = {}
    triggered: list[str] = []
    study_stopped = False
    for rule in protocol["stopping_rules"]:
        fired_bands = [
            band_id
            for band_id in (*registered.candidate_band_ids, reference)
            if _rule_fires(rule, band_id, indexed)
        ]
        if not fired_bands:
            continue
        triggered.append(rule["rule_id"])
        if rule["action"] == "stop_study":
            study_stopped = True
        for band_id in fired_bands:
            stopped_bands.setdefault(band_id, []).append(rule["rule_id"])

    rejections = _paired_rejections(registered, comparisons)
    assessments = []
    for band_id in registered.candidate_band_ids:
        outcomes = tuple(
            (
                gate["gate_id"],
                _gate_outcome(gate, band_id, indexed, comparisons, rejections),
            )
            for gate in protocol["gates"]
        )
        stopped_by = tuple(stopped_bands.get(band_id, ()))
        if study_stopped or stopped_by:
            status = BudgetStatus.STOPPED
        elif any(outcome is GateOutcome.FAIL for _, outcome in outcomes):
            status = BudgetStatus.NOT_USABLE
        elif any(outcome is GateOutcome.MISSING for _, outcome in outcomes):
            status = BudgetStatus.INCOMPLETE
        else:
            status = BudgetStatus.USABLE
        assessments.append(BudgetAssessment(band_id, status, outcomes, stopped_by))

    families = {item["metric_id"]: item["endpoint"] for item in protocol["endpoints"]}
    grouped: dict[str, list[StudyResult]] = {
        endpoint.value: [] for endpoint in StudyEndpoint
    }
    for key in sorted(indexed):
        result = indexed[key]
        grouped[families[result.metric_id]].append(result)
    paired: dict[str, list[PairedComparisonResult]] = {
        endpoint.value: [] for endpoint in StudyEndpoint
    }
    for key in sorted(comparisons):
        comparison = comparisons[key]
        paired[families[comparison.metric_id]].append(comparison)
    return PrivateLearningStudyAssessment(
        protocol_digest=registered.protocol_digest,
        bands=tuple(assessments),
        study_stopped=study_stopped,
        stopping_rules_triggered=tuple(triggered),
        results_by_endpoint=MappingProxyType(
            {endpoint: tuple(items) for endpoint, items in grouped.items()}
        ),
        comparisons_by_endpoint=MappingProxyType(
            {endpoint: tuple(items) for endpoint, items in paired.items()}
        ),
    )


def _check_provenance(
    registered: RegisteredProtocol, result: Any, location: str
) -> Mapping[str, Any]:
    protocol = registered.protocol
    registered.require_digest(result.protocol_digest)
    profile = _profile(registered, result.profile_id)
    bands = {band["band_id"] for band in protocol["privacy_bands"]}
    if result.band_id not in bands or result.band_id not in profile["bands"]:
        raise PrivateLearningProtocolError("band_not_registered", f"{location}.band_id")
    if result.slice_id not in {item["slice_id"] for item in protocol["slices"]}:
        raise PrivateLearningProtocolError(
            "slice_not_registered", f"{location}.slice_id"
        )
    if result.slice_size < registered.minimum_slice_size:
        raise PrivateLearningProtocolError(
            "slice_below_minimum", f"{location}.slice_size"
        )
    if result.seeds != tuple(sorted(profile["seeds"])):
        raise PrivateLearningProtocolError(
            "seeds_not_preregistered", f"{location}.seeds"
        )
    limitations = {item["limitation_id"] for item in protocol["limitations"]}
    if not set(result.limitation_ids) <= limitations:
        raise PrivateLearningProtocolError(
            "limitation_not_registered", f"{location}.limitation_ids"
        )
    return profile


def _index_results(
    registered: RegisteredProtocol,
    results: Iterable[StudyResult | PairedComparisonResult],
) -> tuple[
    dict[tuple[str, str, str], StudyResult],
    dict[tuple[str, str, str], PairedComparisonResult],
]:
    metrics = {item["metric_id"] for item in registered.protocol["endpoints"]}
    indexed: dict[tuple[str, str, str], StudyResult] = {}
    comparisons: dict[tuple[str, str, str], PairedComparisonResult] = {}
    for result in results:
        if isinstance(result, PairedComparisonResult):
            _check_comparison(registered, result)
            if result.key in comparisons:
                raise PrivateLearningProtocolError("duplicate_result", "comparison")
            comparisons[result.key] = result
            continue
        if not isinstance(result, StudyResult):
            raise PrivateLearningProtocolError("invalid_result", "result")
        if result.metric_id not in metrics:
            raise PrivateLearningProtocolError(
                "metric_not_registered", "result.metric_id"
            )
        _check_provenance(registered, result, "result")
        if result.confidence_level != registered.confidence_level:
            raise PrivateLearningProtocolError(
                "confidence_not_preregistered", "result.confidence_level"
            )
        method = registered.interval_method(result.metric_id)
        if result.interval_method != method:
            raise PrivateLearningProtocolError(
                "interval_method_not_preregistered", "result.interval_method"
            )
        if method == INTERVAL_CLOPPER_PEARSON:
            assert result.events is not None
            lower, upper = clopper_pearson_bounds(
                result.events, result.slice_size, registered.confidence_level
            )
            if (
                abs(result.estimate - result.events / result.slice_size)
                > _BOUND_TOLERANCE
                or abs(result.lower_bound - lower) > _BOUND_TOLERANCE
                or abs(result.upper_bound - upper) > _BOUND_TOLERANCE
            ):
                raise PrivateLearningProtocolError(
                    "interval_not_preregistered", "result"
                )
        if result.key in indexed:
            raise PrivateLearningProtocolError("duplicate_result", "result")
        indexed[result.key] = result
    return indexed, comparisons


def _check_comparison(
    registered: RegisteredProtocol, comparison: PairedComparisonResult
) -> None:
    _check_provenance(registered, comparison, "comparison")
    if comparison.band_id not in registered.candidate_band_ids:
        raise PrivateLearningProtocolError("band_not_registered", "comparison.band_id")
    if comparison.reference_band_id != registered.reference_band_id:
        raise PrivateLearningProtocolError(
            "reference_not_registered", "comparison.reference_band_id"
        )
    gate = registered.gate(comparison.gate_id)
    if gate["comparison"] != "paired_non_inferiority":
        raise PrivateLearningProtocolError("gate_not_paired", "comparison.gate_id")
    if (
        comparison.metric_id != gate["metric_id"]
        or comparison.slice_id not in gate["slices"]
        or comparison.side != gate["bound"]
        or comparison.margin != gate["margin"]
        or comparison.alpha != registered.gate_alpha(comparison.gate_id)
    ):
        raise PrivateLearningProtocolError("comparison_not_preregistered", "comparison")
    if (
        comparison.resamples != registered.resamples
        or comparison.bootstrap_seed != registered.bootstrap_seed
    ):
        raise PrivateLearningProtocolError("bootstrap_not_preregistered", "comparison")
    # The p-value lives on the grid j / (B + 1), and it agrees with the
    # one-sided percentile bound: the bound clears the margin exactly when
    # p <= alpha. A comparison that breaks either rule was not produced by the
    # registered procedure.
    grid = comparison.p_value * (comparison.resamples + 1)
    if abs(grid - round(grid)) > 1e-6 or round(grid) < 1:
        raise PrivateLearningProtocolError("p_value_not_on_grid", "comparison")
    if comparison.side == "lower":
        distance = comparison.bound + comparison.margin
    else:
        distance = comparison.margin - comparison.bound
    if abs(distance) > _BOUND_TOLERANCE and (distance > 0) != (
        comparison.p_value <= comparison.alpha
    ):
        raise PrivateLearningProtocolError("inconsistent_comparison", "comparison")


def _paired_rejections(
    registered: RegisteredProtocol,
    comparisons: Mapping[tuple[str, str, str], PairedComparisonResult],
) -> dict[tuple[str, str], frozenset[str]]:
    """Return the Holm-rejected candidate bands per paired gate and slice."""
    rejections: dict[tuple[str, str], frozenset[str]] = {}
    for gate in registered.protocol["gates"]:
        if gate["comparison"] != "paired_non_inferiority":
            continue
        alpha = registered.gate_alpha(gate["gate_id"])
        for slice_id in gate["slices"]:
            p_values = {}
            for band_id in registered.candidate_band_ids:
                found = comparisons.get((band_id, gate["gate_id"], slice_id))
                p_values[band_id] = 1.0 if found is None else found.p_value
            rejections[(gate["gate_id"], slice_id)] = holm_rejections(p_values, alpha)
    return rejections


def _gate_outcome(
    gate: Mapping[str, Any],
    band_id: str,
    indexed: Mapping[tuple[str, str, str], StudyResult],
    comparisons: Mapping[tuple[str, str, str], PairedComparisonResult],
    rejections: Mapping[tuple[str, str], frozenset[str]],
) -> GateOutcome:
    failed = missing = False
    for slice_id in gate["slices"]:
        if gate["comparison"] == "paired_non_inferiority":
            if (band_id, gate["gate_id"], slice_id) not in comparisons:
                missing = True
                continue
            passed = band_id in rejections[(gate["gate_id"], slice_id)]
        else:
            result = indexed.get((band_id, gate["metric_id"], slice_id))
            if result is None:
                missing = True
                continue
            if gate["bound"] == "lower":
                passed = result.lower_bound >= gate["threshold"]
            else:
                passed = result.upper_bound <= gate["threshold"]
        failed = failed or not passed
    if failed:
        return GateOutcome.FAIL
    if missing:
        return GateOutcome.MISSING
    return GateOutcome.PASS


def _rule_fires(
    rule: Mapping[str, Any],
    band_id: str,
    indexed: Mapping[tuple[str, str, str], StudyResult],
) -> bool:
    statistic = {
        "estimate": "estimate",
        "lower": "lower_bound",
        "upper": "upper_bound",
    }[rule["statistic"]]
    for slice_id in rule["slices"]:
        result = indexed.get((band_id, rule["metric_id"], slice_id))
        if result is None:
            continue
        value = getattr(result, statistic)
        if rule["comparator"] == "gt" and value > rule["threshold"]:
            return True
        if rule["comparator"] == "lt" and value < rule["threshold"]:
            return True
    return False


def _profile(registered: RegisteredProtocol, profile_id: str) -> Mapping[str, Any]:
    for profile in registered.protocol["profiles"]:
        if profile["profile_id"] == profile_id:
            return profile
    raise PrivateLearningProtocolError("profile_not_registered", "profile_id")


class _Validator:
    """Closed-schema validation of one protocol body."""

    def __init__(self, protocol: Mapping[str, Any]) -> None:
        self.protocol = protocol
        self.directions: dict[str, str] = {}

    def run(self) -> None:
        protocol = self._closed(self.protocol, _PROTOCOL_FIELDS, "protocol")
        if protocol["schema_version"] != PRIVATE_LEARNING_PROTOCOL_SCHEMA_VERSION:
            raise PrivateLearningProtocolError("unsupported_schema", "protocol")
        self._id(protocol["protocol_id"], "protocol.protocol_id")
        if type(protocol["protocol_version"]) is not str or not _VERSION_RE.fullmatch(
            protocol["protocol_version"]
        ):
            raise PrivateLearningProtocolError(
                "invalid_version", "protocol.protocol_version"
            )
        self._text(protocol["title"], "protocol.title")
        self._text(protocol["summary"], "protocol.summary")
        if protocol["ga_target"] != "7.0":
            raise PrivateLearningProtocolError(
                "invalid_ga_target", "protocol.ga_target"
            )
        bands = self._bands(protocol["privacy_bands"])
        self._accounting(protocol["accounting"])
        tasks = self._ids(
            protocol["tasks"], _TASK_FIELDS, "task_id", "protocol.tasks", texts=True
        )
        datasets = self._datasets(protocol["datasets"])
        seeds = self._seeds(protocol["seeds"], "protocol.seeds")
        metrics = self._endpoints(protocol["endpoints"])
        slices = self._slices(protocol["slices"])
        minimum = protocol["minimum_slice_size"]
        if type(minimum) is not int or minimum < 2:
            raise PrivateLearningProtocolError(
                "invalid_minimum_slice_size", "protocol.minimum_slice_size"
            )
        self._analysis(protocol["analysis_plan"])
        tests = self._hypotheses(
            protocol["hypotheses"], metrics, protocol["analysis_plan"]["resamples"]
        )
        self._profiles(protocol["profiles"], tasks, datasets, bands, seeds)
        self._gates(protocol["gates"], metrics, slices, tests)
        self._stopping(protocol["stopping_rules"], metrics, slices)
        self._ids(
            protocol["limitations"],
            _LIMITATION_FIELDS,
            "limitation_id",
            "protocol.limitations",
            texts=True,
        )
        policy = protocol["data_policy"]
        if not isinstance(policy, Mapping) or dict(policy) != dict(_DATA_POLICY):
            raise PrivateLearningProtocolError(
                "data_policy_not_local", "protocol.data_policy"
            )

    def _closed(
        self, value: Any, fields: frozenset[str], location: str
    ) -> Mapping[str, Any]:
        if not isinstance(value, Mapping) or set(value) != fields:
            raise PrivateLearningProtocolError("invalid_fields", location)
        return value

    def _list(self, value: Any, location: str) -> Sequence[Any]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise PrivateLearningProtocolError("invalid_list", location)
        if not value:
            raise PrivateLearningProtocolError("empty_list", location)
        return value

    def _id(self, value: Any, location: str) -> str:
        if not _is_id(value):
            raise PrivateLearningProtocolError("invalid_identifier", location)
        if _RESTRICTED_RE.search(value.lower()):
            raise PrivateLearningProtocolError("restricted_corpus_named", location)
        return value

    def _text(self, value: Any, location: str) -> None:
        if type(value) is not str or not value.strip() or len(value) > _MAX_TEXT:
            raise PrivateLearningProtocolError("invalid_text", location)

    def _ids(
        self,
        items: Any,
        fields: frozenset[str],
        key: str,
        location: str,
        *,
        texts: bool = False,
    ) -> set[str]:
        seen: set[str] = set()
        for index, item in enumerate(self._list(items, location)):
            where = f"{location}.{index}"
            entry = self._closed(item, fields, where)
            identifier = self._id(entry[key], f"{where}.{key}")
            if identifier in seen:
                raise PrivateLearningProtocolError("duplicate_identifier", where)
            seen.add(identifier)
            if texts:
                for field in sorted(fields - {key}):
                    self._text(entry[field], f"{where}.{field}")
        return seen

    def _bands(self, items: Any) -> set[str]:
        seen: set[str] = set()
        references = 0
        for index, item in enumerate(self._list(items, "protocol.privacy_bands")):
            where = f"protocol.privacy_bands.{index}"
            band = self._closed(item, _BAND_FIELDS, where)
            identifier = self._id(band["band_id"], f"{where}.band_id")
            if identifier in seen:
                raise PrivateLearningProtocolError("duplicate_identifier", where)
            seen.add(identifier)
            if band["role"] == "reference":
                references += 1
                if band["epsilon"] is not None or band["delta"] is not None:
                    raise PrivateLearningProtocolError(
                        "reference_band_is_private", where
                    )
                continue
            if band["role"] != "candidate":
                raise PrivateLearningProtocolError("invalid_band_role", where)
            epsilon = _number(band["epsilon"])
            delta = _number(band["delta"])
            if epsilon is None or epsilon <= 0:
                raise PrivateLearningProtocolError("invalid_epsilon", where)
            if delta is None or not 0 < delta < 1:
                raise PrivateLearningProtocolError("invalid_delta", where)
        if references != 1 or len(seen) < 2:
            raise PrivateLearningProtocolError(
                "invalid_band_set", "protocol.privacy_bands"
            )
        return seen

    def _accounting(self, value: Any) -> None:
        accounting = self._closed(value, _ACCOUNTING_FIELDS, "protocol.accounting")
        for field in sorted(_ACCOUNTING_FIELDS - {"assumptions"}):
            self._text(accounting[field], f"protocol.accounting.{field}")
        for index, item in enumerate(
            self._list(accounting["assumptions"], "protocol.accounting.assumptions")
        ):
            self._text(item, f"protocol.accounting.assumptions.{index}")

    def _datasets(self, items: Any) -> dict[str, str]:
        kinds: dict[str, str] = {}
        for index, item in enumerate(self._list(items, "protocol.datasets")):
            where = f"protocol.datasets.{index}"
            kind = item.get("kind") if isinstance(item, Mapping) else None
            if kind == "synthetic":
                entry = self._closed(item, _SYNTHETIC_DATASET_FIELDS, where)
                if type(entry["generator"]) is not str or not re.fullmatch(
                    r"openmed(\.[a-z_][a-z0-9_]*)+", entry["generator"]
                ):
                    raise PrivateLearningProtocolError(
                        "generator_not_bundled", f"{where}.generator"
                    )
                size = entry["records_per_seed"]
                if type(size) is not int or size < 1:
                    raise PrivateLearningProtocolError(
                        "invalid_size", f"{where}.records_per_seed"
                    )
            elif kind == "user_supplied":
                entry = self._closed(item, _SUPPLIED_DATASET_FIELDS, where)
                if entry["admission"] != "sealed_holdout_commitment":
                    raise PrivateLearningProtocolError(
                        "invalid_admission", f"{where}.admission"
                    )
            else:
                raise PrivateLearningProtocolError("invalid_dataset_kind", where)
            identifier = self._id(entry["dataset_id"], f"{where}.dataset_id")
            self._text(entry["description"], f"{where}.description")
            if _RESTRICTED_RE.search(entry["description"].lower()):
                raise PrivateLearningProtocolError(
                    "restricted_corpus_named", f"{where}.description"
                )
            if identifier in kinds:
                raise PrivateLearningProtocolError("duplicate_identifier", where)
            kinds[identifier] = kind
        return kinds

    def _seeds(self, value: Any, location: str) -> tuple[int, ...]:
        seeds = tuple(self._list(value, location))
        if not all(type(seed) is int and seed >= 0 for seed in seeds) or len(
            set(seeds)
        ) != len(seeds):
            raise PrivateLearningProtocolError("invalid_seeds", location)
        return seeds

    def _endpoints(self, items: Any) -> dict[str, str]:
        metrics: dict[str, str] = {}
        for index, item in enumerate(self._list(items, "protocol.endpoints")):
            where = f"protocol.endpoints.{index}"
            entry = self._closed(item, _ENDPOINT_FIELDS, where)
            if not _is_metric(entry["metric_id"]):
                raise PrivateLearningProtocolError(
                    "invalid_identifier", f"{where}.metric_id"
                )
            if entry["metric_id"] in metrics:
                raise PrivateLearningProtocolError("duplicate_identifier", where)
            if entry["endpoint"] not in {e.value for e in StudyEndpoint}:
                raise PrivateLearningProtocolError(
                    "invalid_endpoint", f"{where}.endpoint"
                )
            if entry["direction"] not in {"higher_is_better", "lower_is_better"}:
                raise PrivateLearningProtocolError(
                    "invalid_direction", f"{where}.direction"
                )
            if entry["unit"] != "rate":
                raise PrivateLearningProtocolError("invalid_unit", f"{where}.unit")
            if entry["interval_method"] not in INTERVAL_METHODS:
                raise PrivateLearningProtocolError(
                    "invalid_interval_method", f"{where}.interval_method"
                )
            metrics[entry["metric_id"]] = entry["endpoint"]
            self.directions[entry["metric_id"]] = entry["direction"]
        if set(metrics.values()) != {e.value for e in StudyEndpoint}:
            raise PrivateLearningProtocolError(
                "endpoint_family_missing", "protocol.endpoints"
            )
        return metrics

    def _slices(self, items: Any) -> dict[str, str]:
        slices: dict[str, str] = {}
        for index, item in enumerate(self._list(items, "protocol.slices")):
            where = f"protocol.slices.{index}"
            entry = self._closed(item, _SLICE_FIELDS, where)
            identifier = self._id(entry["slice_id"], f"{where}.slice_id")
            if identifier in slices:
                raise PrivateLearningProtocolError("duplicate_identifier", where)
            if entry["dimension"] not in {"all", "language", "fairness"}:
                raise PrivateLearningProtocolError(
                    "invalid_dimension", f"{where}.dimension"
                )
            self._text(entry["description"], f"{where}.description")
            slices[identifier] = entry["dimension"]
        if "all" not in slices.values() or "language" not in slices.values():
            raise PrivateLearningProtocolError(
                "slice_dimension_missing", "protocol.slices"
            )
        return slices

    def _analysis(self, value: Any) -> None:
        plan = self._closed(value, _ANALYSIS_FIELDS, "protocol.analysis_plan")
        confidence = _number(plan["confidence_level"])
        if type(confidence) is not float or not 0 < confidence < 1:
            raise PrivateLearningProtocolError(
                "invalid_confidence", "protocol.analysis_plan.confidence_level"
            )
        if type(plan["resamples"]) is not int or plan["resamples"] < 100:
            raise PrivateLearningProtocolError(
                "invalid_resamples", "protocol.analysis_plan.resamples"
            )
        try:
            _order_index((1.0 - confidence) / 2.0, plan["resamples"])
        except PrivateLearningProtocolError:
            raise PrivateLearningProtocolError(
                "too_few_resamples", "protocol.analysis_plan.resamples"
            ) from None
        seed = plan["bootstrap_seed"]
        if type(seed) is not int or seed < 0:
            raise PrivateLearningProtocolError(
                "invalid_seed", "protocol.analysis_plan.bootstrap_seed"
            )
        if plan["multiplicity"] != MULTIPLICITY_HOLM:
            raise PrivateLearningProtocolError(
                "unsupported_multiplicity", "protocol.analysis_plan.multiplicity"
            )
        for field in sorted(_ANALYSIS_TEXT_FIELDS):
            self._text(plan[field], f"protocol.analysis_plan.{field}")

    def _hypotheses(
        self, items: Any, metrics: Mapping[str, str], resamples: int
    ) -> dict[str, tuple[str, float]]:
        """Validate hypotheses; return ``{id: (metric, margin)}`` for tests."""
        tests: dict[str, tuple[str, float]] = {}
        seen: set[str] = set()
        for index, item in enumerate(self._list(items, "protocol.hypotheses")):
            where = f"protocol.hypotheses.{index}"
            entry = self._closed(item, _HYPOTHESIS_FIELDS, where)
            identifier = self._id(entry["hypothesis_id"], f"{where}.hypothesis_id")
            if identifier in seen:
                raise PrivateLearningProtocolError("duplicate_identifier", where)
            seen.add(identifier)
            if entry["metric_id"] not in metrics:
                raise PrivateLearningProtocolError(
                    "metric_not_registered", f"{where}.metric_id"
                )
            self._text(entry["statement"], f"{where}.statement")
            comparison = entry["comparison"]
            if comparison not in {"non_inferiority", "superiority", "descriptive"}:
                raise PrivateLearningProtocolError(
                    "invalid_comparison", f"{where}.comparison"
                )
            if comparison == "descriptive":
                if entry["margin"] is not None or entry["alpha"] is not None:
                    raise PrivateLearningProtocolError("unexpected_test", where)
                continue
            margin = _number(entry["margin"])
            alpha = _number(entry["alpha"])
            if margin is None or margin < 0 or alpha is None or not 0 < alpha < 0.5:
                raise PrivateLearningProtocolError("invalid_test", where)
            if comparison != "non_inferiority":
                raise PrivateLearningProtocolError(
                    "unsupported_comparison", f"{where}.comparison"
                )
            try:
                _order_index(float(alpha), resamples)
            except PrivateLearningProtocolError:
                raise PrivateLearningProtocolError(
                    "too_few_resamples", f"{where}.alpha"
                ) from None
            tests[identifier] = (entry["metric_id"], margin)
        return tests

    def _profiles(
        self,
        items: Any,
        tasks: set[str],
        datasets: Mapping[str, str],
        bands: set[str],
        seeds: tuple[int, ...],
    ) -> None:
        seen: set[str] = set()
        for index, item in enumerate(self._list(items, "protocol.profiles")):
            where = f"protocol.profiles.{index}"
            entry = self._closed(item, _PROFILE_FIELDS, where)
            identifier = self._id(entry["profile_id"], f"{where}.profile_id")
            if identifier in seen:
                raise PrivateLearningProtocolError("duplicate_identifier", where)
            seen.add(identifier)
            self._text(entry["purpose"], f"{where}.purpose")
            if entry["network"] != "none":
                raise PrivateLearningProtocolError(
                    "profile_requires_network", f"{where}.network"
                )
            for field, allowed in (
                ("tasks", tasks),
                ("datasets", set(datasets)),
                ("bands", bands),
            ):
                values = self._list(entry[field], f"{where}.{field}")
                if not set(values) <= allowed or len(set(values)) != len(values):
                    raise PrivateLearningProtocolError(
                        "unregistered_reference", f"{where}.{field}"
                    )
            if not set(self._seeds(entry["seeds"], f"{where}.seeds")) <= set(seeds):
                raise PrivateLearningProtocolError(
                    "unregistered_reference", f"{where}.seeds"
                )

    def _gates(
        self,
        items: Any,
        metrics: Mapping[str, str],
        slices: Mapping[str, str],
        tests: Mapping[str, tuple[str, float]],
    ) -> None:
        covered: set[str] = set()
        seen: set[str] = set()
        tested: set[str] = set()
        for index, item in enumerate(self._list(items, "protocol.gates")):
            where = f"protocol.gates.{index}"
            entry = self._closed(item, _GATE_FIELDS, where)
            identifier = self._id(entry["gate_id"], f"{where}.gate_id")
            if identifier in seen:
                raise PrivateLearningProtocolError("duplicate_identifier", where)
            seen.add(identifier)
            family = self._metric_reference(entry, metrics, slices, where)
            expected_kind = (
                "safety" if StudyEndpoint(family) in SAFETY_ENDPOINTS else "utility"
            )
            if entry["kind"] != expected_kind:
                raise PrivateLearningProtocolError("invalid_gate_kind", f"{where}.kind")
            if entry["bound"] not in {"lower", "upper"}:
                raise PrivateLearningProtocolError("invalid_bound", f"{where}.bound")
            if entry["comparison"] == "absolute":
                if (
                    _number(entry["threshold"]) is None
                    or entry["margin"] is not None
                    or entry["hypothesis_id"] is not None
                ):
                    raise PrivateLearningProtocolError("invalid_threshold", where)
            elif entry["comparison"] == "paired_non_inferiority":
                margin = _number(entry["margin"])
                if margin is None or margin < 0 or entry["threshold"] is not None:
                    raise PrivateLearningProtocolError("invalid_margin", where)
                expected_bound = (
                    "lower"
                    if self.directions[entry["metric_id"]] == "higher_is_better"
                    else "upper"
                )
                if entry["bound"] != expected_bound:
                    raise PrivateLearningProtocolError(
                        "invalid_bound", f"{where}.bound"
                    )
                hypothesis = entry["hypothesis_id"]
                if hypothesis not in tests:
                    raise PrivateLearningProtocolError(
                        "hypothesis_not_registered", f"{where}.hypothesis_id"
                    )
                if hypothesis in tested:
                    raise PrivateLearningProtocolError(
                        "duplicate_hypothesis_gate", f"{where}.hypothesis_id"
                    )
                if tests[hypothesis] != (entry["metric_id"], margin):
                    raise PrivateLearningProtocolError(
                        "hypothesis_mismatch", f"{where}.hypothesis_id"
                    )
                tested.add(hypothesis)
            else:
                raise PrivateLearningProtocolError(
                    "invalid_comparison", f"{where}.comparison"
                )
            covered.add(family)
        if covered != {e.value for e in StudyEndpoint}:
            raise PrivateLearningProtocolError("gate_family_missing", "protocol.gates")
        if tested != set(tests):
            raise PrivateLearningProtocolError(
                "hypothesis_without_gate", "protocol.hypotheses"
            )

    def _stopping(
        self, items: Any, metrics: Mapping[str, str], slices: Mapping[str, str]
    ) -> None:
        seen: set[str] = set()
        for index, item in enumerate(self._list(items, "protocol.stopping_rules")):
            where = f"protocol.stopping_rules.{index}"
            entry = self._closed(item, _STOPPING_FIELDS, where)
            identifier = self._id(entry["rule_id"], f"{where}.rule_id")
            if identifier in seen:
                raise PrivateLearningProtocolError("duplicate_identifier", where)
            seen.add(identifier)
            self._metric_reference(entry, metrics, slices, where)
            if entry["statistic"] not in {"estimate", "lower", "upper"}:
                raise PrivateLearningProtocolError(
                    "invalid_statistic", f"{where}.statistic"
                )
            if entry["comparator"] not in {"gt", "lt"}:
                raise PrivateLearningProtocolError(
                    "invalid_comparator", f"{where}.comparator"
                )
            if _number(entry["threshold"]) is None:
                raise PrivateLearningProtocolError(
                    "invalid_threshold", f"{where}.threshold"
                )
            if entry["action"] not in {"stop_band", "stop_study"}:
                raise PrivateLearningProtocolError("invalid_action", f"{where}.action")

    def _metric_reference(
        self,
        entry: Mapping[str, Any],
        metrics: Mapping[str, str],
        slices: Mapping[str, str],
        where: str,
    ) -> str:
        if entry["metric_id"] not in metrics:
            raise PrivateLearningProtocolError(
                "metric_not_registered", f"{where}.metric_id"
            )
        referenced = self._list(entry["slices"], f"{where}.slices")
        if not set(referenced) <= set(slices) or len(set(referenced)) != len(
            referenced
        ):
            raise PrivateLearningProtocolError(
                "unregistered_reference", f"{where}.slices"
            )
        return metrics[entry["metric_id"]]


def _binomial_cdf(events: int, units: int, rate: float) -> float:
    """Return ``P(X <= events)`` for ``X ~ Binomial(units, rate)``, 0 < rate < 1."""
    if events < 0:
        return 0.0
    if events >= units:
        return 1.0
    log_rate = math.log(rate)
    log_rest = math.log1p(-rate)
    log_units = math.lgamma(units + 1)

    def term(count: int) -> float:
        return math.exp(
            log_units
            - math.lgamma(count + 1)
            - math.lgamma(units - count + 1)
            + count * log_rate
            + (units - count) * log_rest
        )

    if events + 1 <= units - events:
        return min(1.0, math.fsum(term(count) for count in range(events + 1)))
    upper_tail = math.fsum(term(count) for count in range(events + 1, units + 1))
    return max(0.0, 1.0 - upper_tail)


def _bisect(below_root: Any, *, conservative: str) -> float:
    """Bisect a monotone predicate on (0, 1) and return one side of the root."""
    low, high = 0.0, 1.0
    for _ in range(_BISECTION_STEPS):
        middle = (low + high) / 2.0
        if middle <= low or middle >= high:
            break
        if below_root(middle):
            low = middle
        else:
            high = middle
    return high if conservative == "high" else low


def _document_counts(documents: Any, location: str) -> tuple[tuple[int, int], ...]:
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise PrivateLearningProtocolError("invalid_documents", location)
    counts = []
    for item in documents:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise PrivateLearningProtocolError("invalid_documents", location)
        numerator, denominator = item
        if (
            type(numerator) is not int
            or type(denominator) is not int
            or denominator < 1
            or not 0 <= numerator <= denominator
        ):
            raise PrivateLearningProtocolError("invalid_documents", location)
        counts.append((numerator, denominator))
    if not counts:
        raise PrivateLearningProtocolError("invalid_documents", location)
    return tuple(counts)


def _total(counts: Sequence[tuple[int, int]]) -> tuple[int, int]:
    return sum(item[0] for item in counts), sum(item[1] for item in counts)


def _ratio(pair: tuple[int, int]) -> Fraction:
    return Fraction(pair[0], pair[1])


def _resample(
    first: tuple[tuple[int, int], ...],
    second: tuple[tuple[int, int], ...] | None,
    resamples: int,
    seed: int,
) -> Iterable[Any]:
    """Yield summed counts of each bootstrap replicate, paired when asked."""
    if type(seed) is not int or seed < 0:
        raise PrivateLearningProtocolError("invalid_seed", "seed")
    population = range(len(first))
    generator = random.Random(seed)
    for _ in range(resamples):
        indices = generator.choices(population, k=len(first))
        left = _summed(first, indices)
        if second is None:
            yield left
        else:
            yield left, _summed(second, indices)


def _summed(
    counts: tuple[tuple[int, int], ...], indices: Sequence[int]
) -> tuple[int, int]:
    numerator = denominator = 0
    for index in indices:
        numerator += counts[index][0]
        denominator += counts[index][1]
    return numerator, denominator


def _one_sided_alpha(confidence_level: Any) -> float:
    confidence = _number(confidence_level)
    if type(confidence) is not float or not 0 < confidence < 1:
        raise PrivateLearningProtocolError("invalid_confidence", "confidence_level")
    return (1.0 - confidence) / 2.0


def _level(alpha: Any) -> float:
    value = _number(alpha)
    if type(value) is not float or not 0 < value < 0.5:
        raise PrivateLearningProtocolError("invalid_alpha", "alpha")
    return value


def _order_index(alpha: float, resamples: Any) -> int:
    """Return ``floor(alpha * (resamples + 1))``, the percentile order statistic."""
    if type(resamples) is not int or resamples < 1:
        raise PrivateLearningProtocolError("invalid_resamples", "resamples")
    index = math.floor(Fraction(alpha) * (resamples + 1))
    if index < 1:
        raise PrivateLearningProtocolError("too_few_resamples", "resamples")
    return index


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


def _digest_json(payload: Any) -> str:
    try:
        text = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError):
        raise PrivateLearningProtocolError("not_canonical_json") from None
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _number(value: Any) -> int | float | None:
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    return None


def _is_id(value: Any) -> bool:
    return type(value) is str and _ID_RE.fullmatch(value) is not None


def _is_metric(value: Any) -> bool:
    return type(value) is str and _METRIC_RE.fullmatch(value) is not None


def _is_sha256(value: Any) -> bool:
    return type(value) is str and _SHA256_RE.fullmatch(value) is not None


def _is_date(value: Any) -> bool:
    return type(value) is str and _DATE_RE.fullmatch(value) is not None


def _reject_constant(_value: str) -> None:
    raise ValueError("non-finite JSON constant")


__all__ = [
    "PRIVATE_LEARNING_ASSESSMENT_SCHEMA_VERSION",
    "PRIVATE_LEARNING_PROTOCOL_SCHEMA_VERSION",
    "PRIVATE_LEARNING_REGISTRATION_SCHEMA_VERSION",
    "PRIVATE_LEARNING_RESULT_SCHEMA_VERSION",
    "PRIVATE_LEARNING_COMPARISON_SCHEMA_VERSION",
    "COMPARISON_PAIRED_BOOTSTRAP",
    "INTERVAL_CLOPPER_PEARSON",
    "INTERVAL_DOCUMENT_BOOTSTRAP",
    "INTERVAL_METHODS",
    "MULTIPLICITY_HOLM",
    "SAFETY_ENDPOINTS",
    "BudgetAssessment",
    "BudgetStatus",
    "GateOutcome",
    "PairedBootstrapComparison",
    "PairedComparisonResult",
    "PrivateLearningProtocolError",
    "PrivateLearningStudyAssessment",
    "RegisteredProtocol",
    "StudyEndpoint",
    "StudyResult",
    "StudyRun",
    "assess_private_learning_study",
    "binomial_study_result",
    "clopper_pearson_bounds",
    "compare_paired_documents",
    "document_bootstrap_interval",
    "holm_rejections",
    "load_registered_protocol",
    "paired_document_bootstrap",
    "plan_study_runs",
    "protocol_digest",
    "register_protocol",
    "supersede_protocol",
    "validate_protocol",
]
