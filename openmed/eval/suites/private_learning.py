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
passes on the conservative interval bound and no stopping rule fired.

This is tooling for the study, not the study's results. It performs no
network request, bundles no data, and names no restricted corpus. Errors carry
codes and field locations only, never field values.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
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
_ENDPOINT_FIELDS: Final = frozenset({"metric_id", "endpoint", "direction", "unit"})
_SLICE_FIELDS: Final = frozenset({"slice_id", "dimension", "description"})
_ANALYSIS_FIELDS: Final = frozenset(
    {
        "uncertainty_method",
        "confidence_level",
        "resamples",
        "multiplicity",
        "primary_comparison",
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
    }
)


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
            "harness_digest": self.harness_digest,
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
            schema_version=payload["schema_version"],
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
    """

    protocol_digest: str
    bands: tuple[BudgetAssessment, ...]
    study_stopped: bool
    stopping_rules_triggered: tuple[str, ...]
    results_by_endpoint: Mapping[str, tuple[StudyResult, ...]]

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
    results: Iterable[StudyResult],
) -> PrivateLearningStudyAssessment:
    """Assess study results against the registered gates and stopping rules.

    Args:
        registered: The registered protocol.
        results: Aggregate results produced under that protocol.

    Returns:
        The assessment. A band is usable only when every gate passes on the
        conservative interval bound, every gate has its results, and no
        stopping rule fired for the band or the study.

    Raises:
        PrivateLearningProtocolError: When a result does not conform to the
            registered protocol.
    """
    if not isinstance(registered, RegisteredProtocol):
        raise PrivateLearningProtocolError("invalid_protocol", "assessment")
    indexed = _index_results(registered, results)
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

    assessments = []
    for band_id in registered.candidate_band_ids:
        outcomes = tuple(
            (gate["gate_id"], _gate_outcome(gate, band_id, reference, indexed))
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
    return PrivateLearningStudyAssessment(
        protocol_digest=registered.protocol_digest,
        bands=tuple(assessments),
        study_stopped=study_stopped,
        stopping_rules_triggered=tuple(triggered),
        results_by_endpoint=MappingProxyType(
            {endpoint: tuple(items) for endpoint, items in grouped.items()}
        ),
    )


def _index_results(
    registered: RegisteredProtocol, results: Iterable[StudyResult]
) -> dict[tuple[str, str, str], StudyResult]:
    protocol = registered.protocol
    bands = {band["band_id"] for band in protocol["privacy_bands"]}
    metrics = {item["metric_id"] for item in protocol["endpoints"]}
    slices = {item["slice_id"] for item in protocol["slices"]}
    limitations = {item["limitation_id"] for item in protocol["limitations"]}
    indexed: dict[tuple[str, str, str], StudyResult] = {}
    for result in results:
        if not isinstance(result, StudyResult):
            raise PrivateLearningProtocolError("invalid_result", "result")
        registered.require_digest(result.protocol_digest)
        profile = _profile(registered, result.profile_id)
        if result.band_id not in bands or result.band_id not in profile["bands"]:
            raise PrivateLearningProtocolError("band_not_registered", "result.band_id")
        if result.metric_id not in metrics:
            raise PrivateLearningProtocolError(
                "metric_not_registered", "result.metric_id"
            )
        if result.slice_id not in slices:
            raise PrivateLearningProtocolError(
                "slice_not_registered", "result.slice_id"
            )
        if result.confidence_level != registered.confidence_level:
            raise PrivateLearningProtocolError(
                "confidence_not_preregistered", "result.confidence_level"
            )
        if result.slice_size < registered.minimum_slice_size:
            raise PrivateLearningProtocolError(
                "slice_below_minimum", "result.slice_size"
            )
        if result.seeds != tuple(sorted(profile["seeds"])):
            raise PrivateLearningProtocolError(
                "seeds_not_preregistered", "result.seeds"
            )
        if not set(result.limitation_ids) <= limitations:
            raise PrivateLearningProtocolError(
                "limitation_not_registered", "result.limitation_ids"
            )
        if result.key in indexed:
            raise PrivateLearningProtocolError("duplicate_result", "result")
        indexed[result.key] = result
    return indexed


def _gate_outcome(
    gate: Mapping[str, Any],
    band_id: str,
    reference_band_id: str,
    indexed: Mapping[tuple[str, str, str], StudyResult],
) -> GateOutcome:
    failed = missing = False
    for slice_id in gate["slices"]:
        result = indexed.get((band_id, gate["metric_id"], slice_id))
        if result is None:
            missing = True
            continue
        if gate["comparison"] == "absolute":
            limit = gate["threshold"]
        else:
            reference = indexed.get((reference_band_id, gate["metric_id"], slice_id))
            if reference is None:
                missing = True
                continue
            if gate["bound"] == "lower":
                limit = reference.estimate - gate["margin"]
            else:
                limit = reference.estimate + gate["margin"]
        if gate["bound"] == "lower":
            passed = result.lower_bound >= limit
        else:
            passed = result.upper_bound <= limit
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
        self._hypotheses(protocol["hypotheses"], metrics)
        self._profiles(protocol["profiles"], tasks, datasets, bands, seeds)
        self._gates(protocol["gates"], metrics, slices)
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
            metrics[entry["metric_id"]] = entry["endpoint"]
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
        for field in sorted(_ANALYSIS_FIELDS - {"confidence_level", "resamples"}):
            self._text(plan[field], f"protocol.analysis_plan.{field}")

    def _hypotheses(self, items: Any, metrics: Mapping[str, str]) -> None:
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
        self, items: Any, metrics: Mapping[str, str], slices: Mapping[str, str]
    ) -> None:
        covered: set[str] = set()
        seen: set[str] = set()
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
                if _number(entry["threshold"]) is None or entry["margin"] is not None:
                    raise PrivateLearningProtocolError("invalid_threshold", where)
            elif entry["comparison"] == "relative_to_reference":
                margin = _number(entry["margin"])
                if margin is None or margin < 0 or entry["threshold"] is not None:
                    raise PrivateLearningProtocolError("invalid_margin", where)
            else:
                raise PrivateLearningProtocolError(
                    "invalid_comparison", f"{where}.comparison"
                )
            covered.add(family)
        if covered != {e.value for e in StudyEndpoint}:
            raise PrivateLearningProtocolError("gate_family_missing", "protocol.gates")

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
    "SAFETY_ENDPOINTS",
    "BudgetAssessment",
    "BudgetStatus",
    "GateOutcome",
    "PrivateLearningProtocolError",
    "PrivateLearningStudyAssessment",
    "RegisteredProtocol",
    "StudyEndpoint",
    "StudyResult",
    "StudyRun",
    "assess_private_learning_study",
    "load_registered_protocol",
    "plan_study_runs",
    "protocol_digest",
    "register_protocol",
    "supersede_protocol",
    "validate_protocol",
]
