"""Score federated contributions without inspecting examples.

A coordinator has to reject empty, corrupted or counterproductive updates
without asking a site for its data or for per-example evidence. This module
scores each contribution from three sources only:

* the site's declared update metadata and optional clipping evidence;
* the tensors the site sent, after they pass the round's parameter allowlist;
* aggregate-level signals: update norms against the round's clipping bound,
  cosine alignment with the leave-one-out aggregate of the other sites,
  leave-one-out influence on the aggregate, and leave-one-out performance
  deltas on coordinator-owned synthetic challenge slices.

Under secure aggregation the coordinator never sees a single site's update.
:meth:`FederatedContributionVerifier.score_secure_aggregate` then scores each
site from its declared metadata and clipping evidence alone and checks the
unmasked cohort aggregate as a whole. Leave-one-out never runs under secure
aggregation: the full sum minus the sum of everyone else is the site's update.
When the aggregate carries the round's declared differential-privacy noise,
its clipping-bound check allows a high-probability bound on the noise norm.

Clipping (#2825) and robust aggregation (#2832) plug in through the small
:class:`FederatedClippingEvidence` and :class:`FederatedAggregationFunction`
protocols. Challenge slices are scored through
:class:`FederatedChallengeEvaluator`, which the coordinator owns.

Outputs are value-free. A report carries round-scoped site pseudonyms, closed
score bands, closed reason codes, counts and digests. It never contains tensor
values, norms, cosines, per-slice scores, or the site references the caller
supplied. The coarse ``accept``, ``review`` or
``quarantine`` decision follows from the reason codes through the fixed
:data:`FEDERATED_CONTRIBUTION_REASON_DECISIONS` table.
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, NoReturn, Protocol, runtime_checkable

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated.update_allowlist import (
    FederatedDenseTensor,
    FederatedTensor,
    FederatedUpdateAllowlist,
)
from openmed.training.federated_update_metadata import (
    FederatedParameterMetadata,
    FederatedUpdateMetadata,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_CONTRIBUTION_REPORT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.contribution_report.v1"
)
FEDERATED_CONTRIBUTION_POLICY_SCHEMA_VERSION: Final = (
    "openmed.training.federated.contribution_policy.v1"
)
FEDERATED_CONTRIBUTION_NOTICE_SCHEMA_VERSION: Final = (
    "openmed.training.federated.contribution_notice.v1"
)
MAX_SCORED_CONTRIBUTIONS: Final = 1024
MIN_SCORING_COHORT: Final = 3
MIN_CHALLENGE_SLICES: Final = 3
MAX_CHALLENGE_SLICES: Final = 256
MAX_CHALLENGE_EVALUATIONS: Final = 4096
NOISE_MARGIN_TAIL_EXPONENT: Final = 50
"""Tail exponent ``t`` of the aggregate noise margin.

Declared noise alone exceeds the margin with probability at most ``exp(-t)``.
"""

FEDERATED_CONTRIBUTION_ERROR_CODES: Final = frozenset(
    {
        "invalid_site_ref",
        "invalid_contribution",
        "invalid_contributions",
        "too_many_contributions",
        "cohort_exceeds_manifest",
        "duplicate_site",
        "missing_update",
        "tensors_under_secure_aggregation",
        "invalid_policy",
        "invalid_aggregation_rule",
        "aggregation_failed",
        "invalid_noise",
        "undeclared_noise",
        "invalid_challenge_evaluator",
        "unsealed_challenge_set",
        "challenge_set_mismatch",
        "challenge_evaluation_failed",
        "unknown_site",
    }
)
"""Closed set of stable error codes."""

_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_RULE_ID: Final = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_SITE_DOMAIN: Final = b"openmed.training.federated.contribution_site.v1\0"
_POLICY_DOMAIN: Final = b"openmed.training.federated.contribution_policy.v1\0"
_REPORT_DOMAIN: Final = b"openmed.training.federated.contribution_report.v1\0"
_CONTENT_DOMAIN: Final = b"openmed.training.federated.contribution_content.v1\0"

# Relative slack on the clipping bound, by the widest-rounding dtype in the
# allowlist: a site clips in higher precision and then casts to the wire dtype.
_CLIPPING_SLACK: Final[Mapping[str, float]] = MappingProxyType(
    {"float64": 1e-9, "float32": 1e-6, "float16": 1e-3, "bfloat16": 8e-3}
)
_EMPTY_ABSOLUTE_NORM: Final = 1e-12
_ZERO_RATIO: Final = 1e-6
_SMALL_RATIO: Final = 0.1
_TYPICAL_RATIO: Final = 1.5
_LARGE_RATIO: Final = 4.0
_ALIGNED: Final = 0.5
_WEAKLY_ALIGNED: Final = 0.1
_MISALIGNED: Final = -0.1
_OPPOSED: Final = -0.5
_MODERATE_INFLUENCE: Final = 0.25
_DOMINANT_INFLUENCE: Final = 1.0


class FederatedContributionError(ValueError, LegacyRootedError):
    """Raised for invalid verifier input without echoing submitted values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable code from :data:`FEDERATED_CONTRIBUTION_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


class FederatedContributionDecision(str, Enum):
    """Coarse outcome for one contribution or for the cohort aggregate."""

    ACCEPT = "accept"
    REVIEW = "review"
    QUARANTINE = "quarantine"

    def __str__(self) -> str:
        return self.value


class FederatedContributionReason(str, Enum):
    """Closed reason codes; each maps to one decision."""

    METADATA_MISMATCH = "metadata_mismatch"
    SCREENING_QUARANTINED = "screening_quarantined"
    UNREADABLE_UPDATE = "unreadable_update"
    EMPTY_UPDATE = "empty_update"
    NORM_EXCEEDS_CLIPPING_BOUND = "norm_exceeds_clipping_bound"
    DUPLICATE_UPDATE = "duplicate_update"
    CLIPPING_EVIDENCE_MISSING = "clipping_evidence_missing"
    CLIPPING_EVIDENCE_INVALID = "clipping_evidence_invalid"
    INSUFFICIENT_COHORT = "insufficient_cohort"
    NORM_OUTLIER = "norm_outlier"
    NORM_EXTREME = "norm_extreme"
    MISALIGNED_WITH_AGGREGATE = "misaligned_with_aggregate"
    OPPOSES_AGGREGATE = "opposes_aggregate"
    DOMINANT_INFLUENCE = "dominant_influence"
    DEGRADES_CHALLENGE_SLICES = "degrades_challenge_slices"
    SEVERELY_DEGRADES_CHALLENGE_SLICES = "severely_degrades_challenge_slices"
    AGGREGATE_INSUFFICIENT_COHORT = "aggregate_insufficient_cohort"
    AGGREGATE_INCLUDES_QUARANTINED = "aggregate_includes_quarantined"
    AGGREGATE_SCREENING_FAILED = "aggregate_screening_failed"
    AGGREGATE_EMPTY = "aggregate_empty"
    AGGREGATE_EXCEEDS_CLIPPING_BOUND = "aggregate_exceeds_clipping_bound"
    AGGREGATE_DEGRADES_CHALLENGE_SLICES = "aggregate_degrades_challenge_slices"
    AGGREGATE_SEVERELY_DEGRADES_CHALLENGE_SLICES = (
        "aggregate_severely_degrades_challenge_slices"
    )

    def __str__(self) -> str:
        return self.value


_R = FederatedContributionReason
_D = FederatedContributionDecision
FEDERATED_CONTRIBUTION_REASON_DECISIONS: Final[
    Mapping[FederatedContributionReason, FederatedContributionDecision]
] = MappingProxyType(
    {
        _R.METADATA_MISMATCH: _D.QUARANTINE,
        _R.SCREENING_QUARANTINED: _D.QUARANTINE,
        _R.UNREADABLE_UPDATE: _D.QUARANTINE,
        _R.EMPTY_UPDATE: _D.QUARANTINE,
        _R.NORM_EXCEEDS_CLIPPING_BOUND: _D.QUARANTINE,
        _R.DUPLICATE_UPDATE: _D.QUARANTINE,
        _R.CLIPPING_EVIDENCE_MISSING: _D.REVIEW,
        _R.CLIPPING_EVIDENCE_INVALID: _D.QUARANTINE,
        _R.INSUFFICIENT_COHORT: _D.REVIEW,
        _R.NORM_OUTLIER: _D.REVIEW,
        _R.NORM_EXTREME: _D.QUARANTINE,
        _R.MISALIGNED_WITH_AGGREGATE: _D.REVIEW,
        _R.OPPOSES_AGGREGATE: _D.QUARANTINE,
        _R.DOMINANT_INFLUENCE: _D.REVIEW,
        _R.DEGRADES_CHALLENGE_SLICES: _D.REVIEW,
        _R.SEVERELY_DEGRADES_CHALLENGE_SLICES: _D.QUARANTINE,
        _R.AGGREGATE_INSUFFICIENT_COHORT: _D.REVIEW,
        _R.AGGREGATE_INCLUDES_QUARANTINED: _D.QUARANTINE,
        _R.AGGREGATE_SCREENING_FAILED: _D.QUARANTINE,
        _R.AGGREGATE_EMPTY: _D.REVIEW,
        _R.AGGREGATE_EXCEEDS_CLIPPING_BOUND: _D.QUARANTINE,
        _R.AGGREGATE_DEGRADES_CHALLENGE_SLICES: _D.REVIEW,
        _R.AGGREGATE_SEVERELY_DEGRADES_CHALLENGE_SLICES: _D.QUARANTINE,
    }
)
"""The decision each reason forces; the strictest reason wins."""

_SEVERITY: Final = {_D.ACCEPT: 0, _D.REVIEW: 1, _D.QUARANTINE: 2}


class FederatedUpdateVisibility(str, Enum):
    """What the coordinator could see when it scored the round."""

    SCREENED_PLAINTEXT = "screened_plaintext"
    SECURE_AGGREGATE = "secure_aggregate"

    def __str__(self) -> str:
        return self.value


class FederatedScoringLimitation(str, Enum):
    """Signals the verifier could not compute, or checked less strictly."""

    PER_SITE_STATISTICS_UNAVAILABLE = "per_site_statistics_unavailable"
    LEAVE_ONE_OUT_UNAVAILABLE = "leave_one_out_unavailable"
    COHORT_BELOW_SCORING_MINIMUM = "cohort_below_scoring_minimum"
    CHALLENGE_SLICES_NOT_CONFIGURED = "challenge_slices_not_configured"
    CHALLENGE_BUDGET_EXHAUSTED = "challenge_budget_exhausted"
    DIRECTION_UNDEFINED = "direction_undefined"
    NORM_REFERENCE_UNAVAILABLE = "norm_reference_unavailable"
    CLIPPING_BOUND_NOISE_MARGIN = "clipping_bound_noise_margin"
    """The aggregate's clipping bound allowed for declared noise."""

    def __str__(self) -> str:
        return self.value


class FederatedNormReference(str, Enum):
    """The norm that norm bands are measured against."""

    CLIPPING_BOUND = "clipping_bound"
    COHORT_MEDIAN = "cohort_median"

    def __str__(self) -> str:
        return self.value


class FederatedNormBand(str, Enum):
    """Update norm divided by the norm reference."""

    ZERO = "zero"
    SMALL = "small"
    TYPICAL = "typical"
    LARGE = "large"
    EXTREME = "extreme"

    def __str__(self) -> str:
        return self.value


class FederatedAlignmentBand(str, Enum):
    """Cosine between an update and the aggregate of the other sites."""

    ALIGNED = "aligned"
    WEAKLY_ALIGNED = "weakly_aligned"
    ORTHOGONAL = "orthogonal"
    MISALIGNED = "misaligned"
    OPPOSED = "opposed"

    def __str__(self) -> str:
        return self.value


class FederatedInfluenceBand(str, Enum):
    """How far removing one site moves the aggregate, relative to its norm."""

    LOW = "low"
    MODERATE = "moderate"
    DOMINANT = "dominant"

    def __str__(self) -> str:
        return self.value


class FederatedChallengeBand(str, Enum):
    """Performance change on the synthetic challenge slices."""

    IMPROVES = "improves"
    NEUTRAL = "neutral"
    DEGRADES = "degrades"
    SEVERELY_DEGRADES = "severely_degrades"

    def __str__(self) -> str:
        return self.value


@runtime_checkable
class FederatedValueTensor(FederatedTensor, Protocol):
    """A screened tensor whose row-major values the verifier may read.

    :class:`~openmed.training.federated.update_allowlist.FederatedDenseTensor`
    implements it. Adapters for array libraries implement it outside this
    module.
    """

    @property
    def values(self) -> Sequence[float]:
        """Row-major element values."""


@runtime_checkable
class FederatedClippingEvidence(Protocol):
    """Value-free clipping record for one update.

    The clipping report from #2825 has these attributes. The verifier reads
    nothing else from it.
    """

    @property
    def policy_digest(self) -> str:
        """``sha256:`` digest of the clipping policy that was applied."""

    @property
    def layer_count(self) -> int:
        """Number of parameters the clipping covered."""

    @property
    def clipped_layer_count(self) -> int:
        """Number of parameters whose values were scaled down."""


@runtime_checkable
class FederatedAggregationFunction(Protocol):
    """Aggregation function the verifier scores contributions against.

    Robust rules from #2832, such as a trimmed or norm-clipped mean, plug in
    through this protocol with
    :class:`~openmed.training.federated.robust_aggregate.RobustAggregationFunction`.
    :class:`FederatedMeanAggregation` is the default.
    ``rule_id`` should be the rule's ``FederatedAggregationRule`` token from
    :mod:`openmed.training.federated.mechanism_compatibility`.
    """

    @property
    def rule_id(self) -> str:
        """Lower-case identifier recorded in the report, such as ``mean``."""

    def aggregate(self, updates: Sequence[tuple[float, ...]]) -> Sequence[float]:
        """Return the aggregate of equal-length flat updates.

        Updates are flattened in the manifest's parameter order, row-major.
        """


@runtime_checkable
class FederatedChallengeEvaluator(Protocol):
    """Coordinator-owned scorer for sealed synthetic challenge slices.

    The verifier only ever passes cohort aggregates (or the zero update) as
    candidates, never one site's update. Each call returns one score in
    ``[0, 1]`` per slice, higher is better, for the global model with the
    candidate applied. Scores never leave the verifier.
    """

    @property
    def challenge_set_digest(self) -> str:
        """``sha256:`` digest of the sealed challenge set."""

    def evaluate(
        self, candidate: Mapping[str, FederatedDenseTensor]
    ) -> Sequence[float]:
        """Return one bounded score per challenge slice."""


@dataclass(frozen=True, slots=True)
class FederatedMeanAggregation:
    """The plain coordinate-wise mean, computed with exact summation."""

    @property
    def rule_id(self) -> str:
        """Return ``mean``."""

        return "mean"

    def aggregate(self, updates: Sequence[tuple[float, ...]]) -> tuple[float, ...]:
        """Return the coordinate-wise mean of the updates."""

        count = len(updates)
        return tuple(math.fsum(column) / count for column in zip(*updates))


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedContributionPolicy:
    """Coordinator settings for contribution scoring.

    Args:
        minimum_scoring_cohort: Fewest non-quarantined contributions needed
            for cohort statistics, at least 3. The verifier also never uses
            fewer than the round's minimum group size.
        challenge_tolerance: Mean score change, in ``(0, 0.5]``, below which
            a challenge delta counts as neutral.
        challenge_severe_drop: Mean or single-slice drop, greater than the
            tolerance and at most 1, that counts as severe.
        max_challenge_evaluations: Evaluator calls allowed per round, from 2
            to 4,096. Per-site challenge bands need two plus one per scored
            site; otherwise only the aggregate is evaluated.
        challenge_set_digest: Digest of the sealed challenge set. Required
            when an evaluator is configured; the evaluator must match it.
        clipping_policy_digest: When set, clipping evidence must name this
            clipping policy.
        require_clipping_evidence: Review contributions without clipping
            evidence.
        schema_version: Exact supported policy schema identifier.

    Raises:
        FederatedContributionError: With ``invalid_policy`` for any invalid
            setting.
    """

    minimum_scoring_cohort: int = MIN_SCORING_COHORT
    challenge_tolerance: float = 0.01
    challenge_severe_drop: float = 0.05
    max_challenge_evaluations: int = 258
    challenge_set_digest: str | None = None
    clipping_policy_digest: str | None = None
    require_clipping_evidence: bool = False
    schema_version: str = FEDERATED_CONTRIBUTION_POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_CONTRIBUTION_POLICY_SCHEMA_VERSION:
            _fail("invalid_policy", "unsupported contribution policy schema")
        _policy_integer(
            self.minimum_scoring_cohort, MIN_SCORING_COHORT, MAX_SCORED_CONTRIBUTIONS
        )
        _policy_integer(self.max_challenge_evaluations, 2, MAX_CHALLENGE_EVALUATIONS)
        tolerance = _policy_number(self.challenge_tolerance, 0.5)
        severe = _policy_number(self.challenge_severe_drop, 1.0)
        if severe <= tolerance:
            _fail("invalid_policy", "severe drop must exceed the tolerance")
        object.__setattr__(self, "challenge_tolerance", tolerance)
        object.__setattr__(self, "challenge_severe_drop", severe)
        for name in ("challenge_set_digest", "clipping_policy_digest"):
            value = getattr(self, name)
            if value is not None and not _is_digest(value):
                _fail("invalid_policy", "invalid policy digest reference")
        if type(self.require_clipping_evidence) is not bool:
            _fail("invalid_policy", "invalid clipping evidence setting")

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the policy."""

        return _digest(_POLICY_DOMAIN, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping of the settings."""

        return {
            "schema_version": self.schema_version,
            "minimum_scoring_cohort": self.minimum_scoring_cohort,
            "challenge_tolerance": self.challenge_tolerance,
            "challenge_severe_drop": self.challenge_severe_drop,
            "max_challenge_evaluations": self.max_challenge_evaluations,
            "challenge_set_digest": self.challenge_set_digest,
            "clipping_policy_digest": self.clipping_policy_digest,
            "require_clipping_evidence": self.require_clipping_evidence,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedSiteContribution:
    """One site's contribution as the coordinator received it.

    It adds the received tensors and clipping evidence to what the round
    coordinator's transport record
    (:class:`openmed.training.federated.coordinator.FederatedContribution`)
    carries.

    Args:
        site_ref: Caller-owned opaque ``sha256:`` reference of the site, for
            example the digest of its enrollment key. Reports never contain
            it; they carry a round-scoped pseudonym derived from it.
        metadata: The site's declared update metadata.
        update: Received ``{name: tensor}`` mapping for plaintext scoring, or
            ``None`` under secure aggregation. It is screened against the
            round's allowlist before any value is read.
        clipping: Optional clipping evidence, for example the #2825 report.

    Raises:
        FederatedContributionError: With ``invalid_site_ref`` or
            ``invalid_contribution``.
    """

    site_ref: str = field(repr=False)
    metadata: FederatedUpdateMetadata
    update: object = field(default=None, repr=False)
    clipping: object = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not _is_digest(self.site_ref):
            _fail("invalid_site_ref", "site reference must be a sha256 reference")
        if type(self.metadata) is not FederatedUpdateMetadata:
            _fail("invalid_contribution", "metadata must be FederatedUpdateMetadata")


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedContributionScore:
    """Value-free score of one contribution.

    Attributes:
        site_pseudonym: Round-scoped site pseudonym.
        decision: Strictest decision among ``reasons``; ``accept`` if none.
        reasons: Sorted, unique reason codes.
        norm_band: Update norm band, when a norm reference exists.
        alignment_band: Alignment with the other sites' aggregate.
        influence_band: Leave-one-out influence on the aggregate.
        challenge_band: Leave-one-out challenge-slice change.
    """

    site_pseudonym: str
    decision: FederatedContributionDecision
    reasons: tuple[FederatedContributionReason, ...]
    norm_band: FederatedNormBand | None = None
    alignment_band: FederatedAlignmentBand | None = None
    influence_band: FederatedInfluenceBand | None = None
    challenge_band: FederatedChallengeBand | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, value-free mapping."""

        return {
            "site_pseudonym": self.site_pseudonym,
            "decision": self.decision.value,
            "reasons": [reason.value for reason in self.reasons],
            "norm_band": _value(self.norm_band),
            "alignment_band": _value(self.alignment_band),
            "influence_band": _value(self.influence_band),
            "challenge_band": _value(self.challenge_band),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedAggregateScore:
    """Value-free score of the cohort aggregate.

    Attributes:
        decision: Strictest decision among ``reasons``; ``accept`` if none.
        reasons: Sorted, unique aggregate reason codes.
        norm_band: Aggregate norm band, when a norm reference exists.
        challenge_band: Challenge-slice change against the zero update.
    """

    decision: FederatedContributionDecision
    reasons: tuple[FederatedContributionReason, ...]
    norm_band: FederatedNormBand | None = None
    challenge_band: FederatedChallengeBand | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, value-free mapping."""

        return {
            "decision": self.decision.value,
            "reasons": [reason.value for reason in self.reasons],
            "norm_band": _value(self.norm_band),
            "challenge_band": _value(self.challenge_band),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedContributionReport:
    """Value-free, deterministic scoring record for one round.

    Attributes:
        manifest_digest: Digest of the round manifest.
        policy_digest: Digest of the contribution policy.
        visibility: Plaintext screened updates or secure aggregate only.
        aggregation_rule: Rule identifier, or ``None`` under secure
            aggregation.
        challenge_set_digest: Sealed challenge set, or ``None``.
        norm_reference: What norm bands are measured against, or ``None``.
        minimum_scoring_cohort: Effective cohort minimum.
        scored_count: Contributions in the scored cohort.
        aggregate: Score of the cohort aggregate.
        limitations: Sorted, unique signals that could not be computed.
        scores: Per-contribution scores, sorted by ``site_pseudonym``.
        schema_version: Report schema identifier.
    """

    manifest_digest: str
    policy_digest: str
    visibility: FederatedUpdateVisibility
    aggregation_rule: str | None
    challenge_set_digest: str | None
    norm_reference: FederatedNormReference | None
    minimum_scoring_cohort: int
    scored_count: int
    aggregate: FederatedAggregateScore
    limitations: tuple[FederatedScoringLimitation, ...]
    scores: tuple[FederatedContributionScore, ...]
    schema_version: str = FEDERATED_CONTRIBUTION_REPORT_SCHEMA_VERSION

    def count(self, decision: FederatedContributionDecision) -> int:
        """Return how many contributions received ``decision``."""

        return sum(1 for score in self.scores if score.decision is decision)

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the report."""

        return _digest(_REPORT_DOMAIN, self.to_dict())

    def score_for(self, site_ref: str) -> FederatedContributionScore:
        """Return the score of the site with this caller-owned reference.

        Raises:
            FederatedContributionError: With ``invalid_site_ref`` or
                ``unknown_site``.
        """

        site_pseudonym = contribution_site_pseudonym(self.manifest_digest, site_ref)
        for score in self.scores:
            if score.site_pseudonym == site_pseudonym:
                return score
        _fail("unknown_site", "site is not part of this report")

    def site_notice(self, site_ref: str) -> dict[str, Any]:
        """Return the minimal record a site may receive about itself.

        It holds the decision only. Bands and reasons stay with the
        coordinator, so a site cannot probe the challenge slices.
        """

        score = self.score_for(site_ref)
        return {
            "schema_version": FEDERATED_CONTRIBUTION_NOTICE_SCHEMA_VERSION,
            "manifest_digest": self.manifest_digest,
            "site_pseudonym": score.site_pseudonym,
            "decision": score.decision.value,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned, value-free mapping."""

        return {
            "schema_version": self.schema_version,
            "manifest_digest": self.manifest_digest,
            "policy_digest": self.policy_digest,
            "visibility": self.visibility.value,
            "aggregation_rule": self.aggregation_rule,
            "challenge_set_digest": self.challenge_set_digest,
            "norm_reference": _value(self.norm_reference),
            "minimum_scoring_cohort": self.minimum_scoring_cohort,
            "contribution_count": len(self.scores),
            "scored_count": self.scored_count,
            "decision_counts": {
                decision.value: self.count(decision)
                for decision in FederatedContributionDecision
            },
            "aggregate": self.aggregate.to_dict(),
            "limitations": [item.value for item in self.limitations],
            "contributions": [score.to_dict() for score in self.scores],
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def contribution_site_pseudonym(manifest_digest: str, site_ref: str) -> str:
    """Return the round-scoped pseudonym of a site.

    The pseudonym binds the site reference to one round manifest, so reports
    from different rounds cannot be joined on it. A coordinator that knows
    the reference can recompute it. It is a hash, not a secret: derive the
    site reference from high-entropy material such as an enrollment key, not
    from a guessable name.

    Raises:
        FederatedContributionError: With ``invalid_site_ref`` if either
            argument is not a ``sha256:`` reference.
    """

    if not _is_digest(manifest_digest) or not _is_digest(site_ref):
        _fail("invalid_site_ref", "site reference must be a sha256 reference")
    material = b"\0".join(
        (_SITE_DOMAIN, manifest_digest.encode("ascii"), site_ref.encode("ascii"))
    )
    return "fsite_" + hashlib.sha256(material).hexdigest()[:32]


@dataclass(slots=True)
class _Entry:
    site_pseudonym: str
    contribution: FederatedSiteContribution
    reasons: set[FederatedContributionReason] = field(default_factory=set)
    vector: tuple[float, ...] | None = None
    norm: float | None = None
    norm_band: FederatedNormBand | None = None
    alignment_band: FederatedAlignmentBand | None = None
    influence_band: FederatedInfluenceBand | None = None
    challenge_band: FederatedChallengeBand | None = None

    @property
    def quarantined(self) -> bool:
        return _decision(self.reasons) is _D.QUARANTINE


class FederatedContributionVerifier:
    """Scores the contributions of one verified round.

    Args:
        manifest: Round manifest already verified against its trusted digest.
        policy: Scoring settings; the defaults when ``None``.
        aggregation: Aggregation rule; :class:`FederatedMeanAggregation` when
            ``None``.
        challenge: Optional coordinator-owned challenge evaluator. The policy
            must name its sealed challenge set.

    Raises:
        TypeError: If ``manifest`` or ``policy`` has the wrong type.
        FederatedContributionError: With ``invalid_aggregation_rule``,
            ``invalid_challenge_evaluator``, ``unsealed_challenge_set`` or
            ``challenge_set_mismatch``.
    """

    def __init__(
        self,
        manifest: FederatedRoundManifest,
        *,
        policy: FederatedContributionPolicy | None = None,
        aggregation: FederatedAggregationFunction | None = None,
        challenge: FederatedChallengeEvaluator | None = None,
    ) -> None:
        if type(manifest) is not FederatedRoundManifest:
            raise TypeError("manifest must be FederatedRoundManifest")
        if policy is None:
            policy = FederatedContributionPolicy()
        if type(policy) is not FederatedContributionPolicy:
            raise TypeError("policy must be FederatedContributionPolicy")
        if aggregation is None:
            aggregation = FederatedMeanAggregation()
        rule_id = _read_attribute(aggregation, "rule_id", "aggregate")
        if type(rule_id) is not str or _RULE_ID.fullmatch(rule_id) is None:
            _fail("invalid_aggregation_rule", "invalid aggregation rule")
        challenge_digest = None
        if challenge is not None:
            challenge_digest = _read_attribute(
                challenge, "challenge_set_digest", "evaluate"
            )
            if not _is_digest(challenge_digest):
                _fail("invalid_challenge_evaluator", "invalid challenge evaluator")
            if policy.challenge_set_digest is None:
                _fail("unsealed_challenge_set", "policy must name the challenge set")
            if not hmac.compare_digest(challenge_digest, policy.challenge_set_digest):
                _fail("challenge_set_mismatch", "challenge set does not match policy")
        self._manifest = manifest
        self._manifest_digest = manifest.digest
        self._policy = policy
        self._aggregation = aggregation
        self._rule_id: str = rule_id
        self._challenge = challenge
        self._challenge_digest = challenge_digest
        self._allowlist = FederatedUpdateAllowlist.from_manifest(manifest)
        self._parameters: tuple[FederatedParameterMetadata, ...] = (
            manifest.update_policy.parameters
        )
        self._clipping_norm = manifest.privacy.clipping_norm
        self._slack = max(_CLIPPING_SLACK[item.dtype] for item in self._parameters)
        self._minimum_cohort = max(
            policy.minimum_scoring_cohort, manifest.privacy.minimum_group_size
        )

    @property
    def manifest_digest(self) -> str:
        """Return the digest of the round manifest."""

        return self._manifest_digest

    @property
    def minimum_scoring_cohort(self) -> int:
        """Return the effective cohort minimum for cohort statistics."""

        return self._minimum_cohort

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def score(
        self, contributions: Sequence[FederatedSiteContribution]
    ) -> FederatedContributionReport:
        """Score plaintext contributions from their screened tensors.

        Each update is screened against the round allowlist first. Updates
        that pass are read as flat vectors and scored by norm, alignment with
        the other sites' aggregate, leave-one-out influence and, with an
        evaluator, leave-one-out challenge-slice deltas. No example, label or
        per-example statistic is requested or read.

        Args:
            contributions: One contribution per site, each with an update.

        Returns:
            A deterministic, value-free report; input order does not matter.

        Raises:
            FederatedContributionError: For invalid input, a failing
                aggregation rule or a failing challenge evaluator.
        """

        entries = self._entries(contributions)
        if any(entry.contribution.update is None for entry in entries):
            _fail("missing_update", "plaintext scoring needs every update")
        for entry in entries:
            self._check_declared(entry)
            self._read_update(entry)
        _mark_duplicates(entries, content=True)

        limitations: set[FederatedScoringLimitation] = set()
        if self._challenge is None:
            limitations.add(FederatedScoringLimitation.CHALLENGE_SLICES_NOT_CONFIGURED)
        reference_kind, reference = self._clipping_reference()
        survivors = [entry for entry in entries if not entry.quarantined]
        if reference is None and len(survivors) >= self._minimum_cohort:
            median = _median(
                [entry.norm for entry in survivors if entry.norm is not None]
            )
            if median > _EMPTY_ABSOLUTE_NORM:
                reference_kind = FederatedNormReference.COHORT_MEDIAN
                reference = median
        if reference is None:
            reference_kind = None
            limitations.add(FederatedScoringLimitation.NORM_REFERENCE_UNAVAILABLE)
        else:
            for entry in entries:
                if entry.norm is not None:
                    entry.norm_band = _norm_band(entry.norm / reference)
                    entry.reasons.update(_norm_reasons(entry.norm_band, reference_kind))

        cohort = [entry for entry in entries if not entry.quarantined]
        aggregate_reasons: set[FederatedContributionReason] = set()
        aggregate_norm_band = None
        aggregate_challenge_band = None
        if len(cohort) < self._minimum_cohort:
            limitations.add(FederatedScoringLimitation.COHORT_BELOW_SCORING_MINIMUM)
            aggregate_reasons.add(_R.AGGREGATE_INSUFFICIENT_COHORT)
            for entry in cohort:
                entry.reasons.add(_R.INSUFFICIENT_COHORT)
        else:
            vectors = [entry.vector for entry in cohort if entry.vector is not None]
            aggregate = self._aggregate(vectors)
            leave_one_out = self._leave_one_out(vectors)
            aggregate_norm = _norm(aggregate)
            for entry, vector, others in zip(
                cohort, vectors, leave_one_out, strict=True
            ):
                entry.alignment_band = _alignment_band(vector, others)
                entry.influence_band = _influence_band(
                    aggregate, others, aggregate_norm
                )
                if entry.alignment_band is None or entry.influence_band is None:
                    limitations.add(FederatedScoringLimitation.DIRECTION_UNDEFINED)
                entry.reasons.update(_cohort_reasons(entry))
            aggregate_norm_band = self._aggregate_norm(
                aggregate_norm, reference, aggregate_reasons, noise_margin=0.0
            )
            if self._challenge is not None:
                aggregate_challenge_band = self._challenge_bands(
                    aggregate, cohort, leave_one_out, limitations
                )
                aggregate_reasons.update(
                    _challenge_reasons(aggregate_challenge_band, aggregate=True)
                )
        return self._report(
            FederatedUpdateVisibility.SCREENED_PLAINTEXT,
            entries,
            len(cohort),
            reference_kind,
            aggregate_reasons,
            aggregate_norm_band,
            aggregate_challenge_band,
            limitations,
        )

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def score_secure_aggregate(
        self,
        contributions: Sequence[FederatedSiteContribution],
        *,
        aggregate: Mapping[object, object],
        noise_stddev: float | None = None,
    ) -> FederatedContributionReport:
        """Score contributions whose updates only exist inside an aggregate.

        Each site is scored from its declared metadata and clipping evidence.
        The unmasked cohort aggregate is screened against the allowlist and
        checked against the clipping bound and, with an evaluator, against
        the challenge slices. Leave-one-out is never computed.

        The mean of clipped updates cannot exceed the clipping bound ``C``,
        but differential-privacy noise in the aggregate can. With
        ``noise_stddev`` the bound becomes ``C + (sigma / n) * sqrt(d +
        2 * sqrt(d * t) + 2 * t)`` for ``n`` contributions, ``d`` update
        coordinates and ``t = NOISE_MARGIN_TAIL_EXPONENT``. Noise whose
        coordinates are independent and ``sigma``-subgaussian, such as
        Gaussian noise or a sum of discrete Gaussian shares (Canonne, Kamath
        and Steinke 2020, arXiv:2004.00010v5, Lemma 16), exceeds that margin
        with probability at most ``exp(-t)`` (Hsu, Kakade and Zhang 2012,
        arXiv:1110.2842, Theorem 1 with ``A`` the identity). The report then
        lists ``clipping_bound_noise_margin``.

        Args:
            contributions: One contribution per site, each without an update.
            aggregate: The cohort mean update (unmasked sum divided by the
                contributor count), as ``{name: tensor}``.
            noise_stddev: Per-coordinate standard deviation, in update units,
                of the differential-privacy noise in the unmasked sum, when
                ``aggregate`` carries it. For central noise this is the
                mechanism's ``noise_stddev``. Every survivor adds a
                distributed share, so for distributed noise it is the
                mechanism's ``noise_stddev`` times ``sqrt(survivors /
                minimum_noise_contributors)``. Only a manifest that declares
                noise admits it; ``None`` keeps the plain bound.

        Returns:
            A deterministic, value-free report. If any contribution is
            quarantined, the aggregate is quarantined too, because it already
            includes that update; exclude the site and aggregate again.

        Raises:
            FederatedContributionError: For invalid input, with
                ``invalid_noise`` or ``undeclared_noise`` for an unusable
                noise declaration, or for a failing challenge evaluator.
        """

        entries = self._entries(contributions)
        if any(entry.contribution.update is not None for entry in entries):
            _fail(
                "tensors_under_secure_aggregation",
                "secure aggregation scoring must not receive site updates",
            )
        noise_margin = self._noise_margin(noise_stddev, len(entries))
        for entry in entries:
            self._check_declared(entry)
        _mark_duplicates(entries, content=False)

        cohort = [entry for entry in entries if not entry.quarantined]
        limitations = {
            FederatedScoringLimitation.PER_SITE_STATISTICS_UNAVAILABLE,
            FederatedScoringLimitation.LEAVE_ONE_OUT_UNAVAILABLE,
        }
        if self._challenge is None:
            limitations.add(FederatedScoringLimitation.CHALLENGE_SLICES_NOT_CONFIGURED)
        aggregate_reasons: set[FederatedContributionReason] = set()
        norm_band = None
        challenge_band = None
        reference_kind, reference = self._clipping_reference()
        if len(cohort) < len(entries):
            aggregate_reasons.add(_R.AGGREGATE_INCLUDES_QUARANTINED)
        if len(cohort) < self._minimum_cohort:
            limitations.add(FederatedScoringLimitation.COHORT_BELOW_SCORING_MINIMUM)
            aggregate_reasons.add(_R.AGGREGATE_INSUFFICIENT_COHORT)
        else:
            vector = None
            if self._allowlist.screen(aggregate).accepted:
                vector = _read_vector(aggregate, self._parameters)
            if vector is None:
                aggregate_reasons.add(_R.AGGREGATE_SCREENING_FAILED)
            else:
                norm_band = self._aggregate_norm(
                    _norm(vector),
                    reference,
                    aggregate_reasons,
                    noise_margin=noise_margin,
                )
                if noise_margin > 0.0:
                    limitations.add(
                        FederatedScoringLimitation.CLIPPING_BOUND_NOISE_MARGIN
                    )
                if self._challenge is not None:
                    baseline = self._evaluate(tuple(0.0 for _ in vector))
                    challenge_band = self._challenge_band(
                        self._evaluate(vector), baseline
                    )
                    aggregate_reasons.update(
                        _challenge_reasons(challenge_band, aggregate=True)
                    )
        if reference is None:
            limitations.add(FederatedScoringLimitation.NORM_REFERENCE_UNAVAILABLE)
        return self._report(
            FederatedUpdateVisibility.SECURE_AGGREGATE,
            entries,
            len(cohort),
            reference_kind,
            aggregate_reasons,
            norm_band,
            challenge_band,
            limitations,
        )

    def _entries(self, contributions: object) -> list[_Entry]:
        if type(contributions) not in (list, tuple):
            _fail("invalid_contributions", "contributions must be a list or tuple")
        items: Sequence[object] = contributions  # type: ignore[assignment]
        if not items:
            _fail("invalid_contributions", "no contributions to score")
        if len(items) > MAX_SCORED_CONTRIBUTIONS:
            _fail("too_many_contributions", "too many contributions to score")
        if len(items) > self._manifest.cohort.maximum_participants:
            _fail("cohort_exceeds_manifest", "more contributions than the cohort")
        entries: dict[str, _Entry] = {}
        for contribution in items:
            if type(contribution) is not FederatedSiteContribution:
                _fail("invalid_contribution", "invalid contribution")
            site_pseudonym = contribution_site_pseudonym(
                self._manifest_digest, contribution.site_ref
            )
            if site_pseudonym in entries:
                _fail("duplicate_site", "a site contributed more than once")
            entries[site_pseudonym] = _Entry(site_pseudonym, contribution)
        return [entries[site_pseudonym] for site_pseudonym in sorted(entries)]

    def _read_update(self, entry: _Entry) -> None:
        screening = self._allowlist.screen(entry.contribution.update)  # type: ignore[arg-type]
        if not screening.accepted:
            entry.reasons.add(_R.SCREENING_QUARANTINED)
            return
        vector = _read_vector(entry.contribution.update, self._parameters)
        if vector is None:
            entry.reasons.add(_R.UNREADABLE_UPDATE)
            return
        entry.vector = vector
        entry.norm = _norm(vector)
        if entry.norm <= _EMPTY_ABSOLUTE_NORM:
            entry.reasons.add(_R.EMPTY_UPDATE)
        elif self._clipping_norm is not None and entry.norm > self._clipping_norm * (
            1.0 + self._slack
        ):
            entry.reasons.add(_R.NORM_EXCEEDS_CLIPPING_BOUND)

    def _check_declared(self, entry: _Entry) -> None:
        metadata = entry.contribution.metadata
        policy = self._manifest.update_policy
        if (
            metadata.model_digest != policy.model_digest
            or metadata.adapter_format != policy.adapter_format
            or metadata.parameters != policy.parameters
            or (policy.require_clipped and not metadata.clipped)
        ):
            entry.reasons.add(_R.METADATA_MISMATCH)
        reason = _clipping_reason(
            entry.contribution.clipping, self._policy, len(self._parameters)
        )
        if reason is not None:
            entry.reasons.add(reason)

    def _clipping_reference(
        self,
    ) -> tuple[FederatedNormReference | None, float | None]:
        if self._clipping_norm is None:
            return None, None
        return FederatedNormReference.CLIPPING_BOUND, self._clipping_norm

    def _aggregate(self, vectors: list[tuple[float, ...]]) -> tuple[float, ...]:
        # A failing caller rule must not chain its exception, which may carry
        # values, onto the value-free error.
        result: tuple[float, ...] | None = None
        try:
            result = _require_vector(
                self._aggregation.aggregate(tuple(vectors)), len(vectors[0])
            )
        except Exception:
            result = None
        if result is None:
            _fail("aggregation_failed", "aggregation rule failed")
        return result

    def _leave_one_out(
        self, vectors: list[tuple[float, ...]]
    ) -> list[tuple[float, ...]]:
        count = len(vectors)
        if type(self._aggregation) is FederatedMeanAggregation:
            totals = [math.fsum(column) for column in zip(*vectors)]
            return [
                tuple(
                    (total - value) / (count - 1)
                    for total, value in zip(totals, vector, strict=True)
                )
                for vector in vectors
            ]
        return [
            self._aggregate(vectors[:index] + vectors[index + 1 :])
            for index in range(count)
        ]

    def _noise_margin(self, noise_stddev: object, contributors: int) -> float:
        if noise_stddev is None:
            return 0.0
        stddev = math.nan
        if type(noise_stddev) in (int, float):
            try:
                stddev = float(noise_stddev)  # type: ignore[arg-type]
            except OverflowError:
                stddev = math.nan
        if not math.isfinite(stddev) or stddev <= 0.0:
            _fail("invalid_noise", "noise standard deviation is invalid")
        if self._manifest.privacy.noise_multiplier is None:
            _fail("undeclared_noise", "the round manifest declares no noise")
        # Hsu, Kakade and Zhang (2012), Theorem 1 with A = I: a sigma-
        # subgaussian vector in R^d has squared norm above
        # sigma^2 (d + 2 sqrt(d t) + 2 t) with probability at most exp(-t).
        sigma = stddev / contributors
        dimension = float(sum(item.element_count for item in self._parameters))
        tail = float(NOISE_MARGIN_TAIL_EXPONENT)
        margin = sigma * math.sqrt(
            dimension + 2.0 * math.sqrt(dimension * tail) + 2.0 * tail
        )
        if not math.isfinite(margin):
            _fail("invalid_noise", "noise standard deviation is invalid")
        return margin

    def _aggregate_norm(
        self,
        aggregate_norm: float,
        reference: float | None,
        reasons: set[FederatedContributionReason],
        *,
        noise_margin: float,
    ) -> FederatedNormBand | None:
        if aggregate_norm <= _EMPTY_ABSOLUTE_NORM:
            reasons.add(_R.AGGREGATE_EMPTY)
        if self._clipping_norm is not None and aggregate_norm > (
            self._clipping_norm * (1.0 + self._slack) + noise_margin
        ):
            reasons.add(_R.AGGREGATE_EXCEEDS_CLIPPING_BOUND)
        if reference is None:
            return None
        band = _norm_band(aggregate_norm / reference)
        if band is FederatedNormBand.ZERO:
            reasons.add(_R.AGGREGATE_EMPTY)
        return band

    def _challenge_bands(
        self,
        aggregate: tuple[float, ...],
        cohort: list[_Entry],
        leave_one_out: list[tuple[float, ...]],
        limitations: set[FederatedScoringLimitation],
    ) -> FederatedChallengeBand:
        with_all = self._evaluate(aggregate)
        baseline = self._evaluate(tuple(0.0 for _ in aggregate))
        if 2 + len(cohort) > self._policy.max_challenge_evaluations:
            limitations.add(FederatedScoringLimitation.CHALLENGE_BUDGET_EXHAUSTED)
        else:
            for entry, others in zip(cohort, leave_one_out, strict=True):
                entry.challenge_band = self._challenge_band(
                    with_all, self._evaluate(others)
                )
                entry.reasons.update(
                    _challenge_reasons(entry.challenge_band, aggregate=False)
                )
        return self._challenge_band(with_all, baseline)

    def _evaluate(self, vector: tuple[float, ...]) -> tuple[float, ...]:
        candidate: dict[str, FederatedDenseTensor] = {}
        offset = 0
        for parameter in self._parameters:
            count = parameter.element_count
            candidate[parameter.name] = FederatedDenseTensor(
                parameter.shape, parameter.dtype, vector[offset : offset + count]
            )
            offset += count
        try:
            scores = tuple(self._challenge.evaluate(MappingProxyType(candidate)))  # type: ignore[union-attr]
        except Exception:
            scores = ()
        if not MIN_CHALLENGE_SLICES <= len(scores) <= MAX_CHALLENGE_SLICES or any(
            type(item) not in (int, float) or not 0.0 <= item <= 1.0 for item in scores
        ):
            _fail("challenge_evaluation_failed", "challenge evaluation failed")
        return tuple(float(item) for item in scores)

    def _challenge_band(
        self, with_scores: tuple[float, ...], without_scores: tuple[float, ...]
    ) -> FederatedChallengeBand:
        if len(with_scores) != len(without_scores):
            _fail("challenge_evaluation_failed", "challenge slice count changed")
        deltas = [a - b for a, b in zip(with_scores, without_scores, strict=True)]
        mean = math.fsum(deltas) / len(deltas)
        tolerance = self._policy.challenge_tolerance
        severe = self._policy.challenge_severe_drop
        if mean <= -severe:
            return FederatedChallengeBand.SEVERELY_DEGRADES
        if mean <= -tolerance or min(deltas) <= -severe:
            return FederatedChallengeBand.DEGRADES
        if mean >= tolerance:
            return FederatedChallengeBand.IMPROVES
        return FederatedChallengeBand.NEUTRAL

    def _report(
        self,
        visibility: FederatedUpdateVisibility,
        entries: list[_Entry],
        scored_count: int,
        norm_reference: FederatedNormReference | None,
        aggregate_reasons: set[FederatedContributionReason],
        aggregate_norm_band: FederatedNormBand | None,
        aggregate_challenge_band: FederatedChallengeBand | None,
        limitations: set[FederatedScoringLimitation],
    ) -> FederatedContributionReport:
        plaintext = visibility is FederatedUpdateVisibility.SCREENED_PLAINTEXT
        return FederatedContributionReport(
            manifest_digest=self._manifest_digest,
            policy_digest=self._policy.digest,
            visibility=visibility,
            aggregation_rule=self._rule_id if plaintext else None,
            challenge_set_digest=self._challenge_digest,
            norm_reference=norm_reference,
            minimum_scoring_cohort=self._minimum_cohort,
            scored_count=scored_count,
            aggregate=FederatedAggregateScore(
                decision=_decision(aggregate_reasons),
                reasons=_sorted(aggregate_reasons),
                norm_band=aggregate_norm_band,
                challenge_band=aggregate_challenge_band,
            ),
            limitations=tuple(sorted(limitations, key=lambda item: item.value)),
            scores=tuple(
                FederatedContributionScore(
                    site_pseudonym=entry.site_pseudonym,
                    decision=_decision(entry.reasons),
                    reasons=_sorted(entry.reasons),
                    norm_band=entry.norm_band,
                    alignment_band=entry.alignment_band,
                    influence_band=entry.influence_band,
                    challenge_band=entry.challenge_band,
                )
                for entry in entries
            ),
        )


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedContributionError(code, message)


def _is_digest(value: object) -> bool:
    return type(value) is str and _DIGEST.fullmatch(value) is not None


def _policy_integer(value: object, minimum: int, maximum: int) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        _fail("invalid_policy", "integer setting is out of range")


def _policy_number(value: object, maximum: float) -> float:
    if type(value) not in (int, float):
        _fail("invalid_policy", "numeric setting is invalid")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number) or not 0.0 < number <= maximum:
        _fail("invalid_policy", "numeric setting is out of range")
    return number


def _digest(domain: bytes, payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")
    return "sha256:" + hashlib.sha256(domain + canonical).hexdigest()


def _value(member: Enum | None) -> str | None:
    return None if member is None else member.value


def _decision(
    reasons: set[FederatedContributionReason],
) -> FederatedContributionDecision:
    decision = _D.ACCEPT
    for reason in reasons:
        candidate = FEDERATED_CONTRIBUTION_REASON_DECISIONS[reason]
        if _SEVERITY[candidate] > _SEVERITY[decision]:
            decision = candidate
    return decision


def _sorted(
    reasons: set[FederatedContributionReason],
) -> tuple[FederatedContributionReason, ...]:
    return tuple(sorted(reasons, key=lambda reason: reason.value))


def _has_static(value: object, *names: str) -> bool:
    # Static lookup, as in the allowlist: an untrusted getter must not run
    # while the verifier is only checking that an attribute exists.
    sentinel = object()
    try:
        return all(
            inspect.getattr_static(value, name, sentinel) is not sentinel
            for name in names
        )
    except Exception:
        return False


def _read_attribute(value: object, name: str, method: str) -> object:
    code = (
        "invalid_aggregation_rule"
        if method == "aggregate"
        else "invalid_challenge_evaluator"
    )
    if not _has_static(value, name, method):
        _fail(code, "component does not implement its protocol")
    try:
        result = getattr(value, name)
    except Exception:
        _fail(code, "component does not implement its protocol")
    if not callable(getattr(value, method, None)):
        _fail(code, "component does not implement its protocol")
    return result


def _clipping_reason(
    evidence: object, policy: FederatedContributionPolicy, parameter_count: int
) -> FederatedContributionReason | None:
    if evidence is None:
        return (
            _R.CLIPPING_EVIDENCE_MISSING if policy.require_clipping_evidence else None
        )
    if not _has_static(evidence, "policy_digest", "layer_count", "clipped_layer_count"):
        return _R.CLIPPING_EVIDENCE_INVALID
    try:
        digest = evidence.policy_digest  # type: ignore[attr-defined]
        layers = evidence.layer_count  # type: ignore[attr-defined]
        clipped_layers = evidence.clipped_layer_count  # type: ignore[attr-defined]
    except Exception:
        return _R.CLIPPING_EVIDENCE_INVALID
    if (
        not _is_digest(digest)
        or (
            policy.clipping_policy_digest is not None
            and not hmac.compare_digest(digest, policy.clipping_policy_digest)
        )
        or type(layers) is not int
        or layers != parameter_count
        or type(clipped_layers) is not int
        or not 0 <= clipped_layers <= layers
    ):
        return _R.CLIPPING_EVIDENCE_INVALID
    return None


def _read_vector(
    update: object, parameters: tuple[FederatedParameterMetadata, ...]
) -> tuple[float, ...] | None:
    values: list[float] = []
    try:
        for parameter in parameters:
            tensor = update[parameter.name]  # type: ignore[index]
            if not _has_static(tensor, "values"):
                return None
            raw = tensor.values
            if type(raw) not in (tuple, list) or len(raw) != parameter.element_count:
                return None
            for item in raw:
                if type(item) not in (int, float) or not math.isfinite(item):
                    return None
                values.append(float(item))
    except Exception:
        return None
    return tuple(values)


def _require_vector(value: object, length: int) -> tuple[float, ...] | None:
    if type(value) not in (tuple, list):
        return None
    items: Sequence[object] = value  # type: ignore[assignment]
    if len(items) != length or any(
        type(item) not in (int, float) or not math.isfinite(item)  # type: ignore[arg-type]
        for item in items
    ):
        return None
    return tuple(float(item) for item in items)  # type: ignore[arg-type]


def _mark_duplicates(entries: list[_Entry], *, content: bool) -> None:
    groups: dict[tuple[str, str], list[_Entry]] = {}
    for entry in entries:
        keys = [("declared", entry.contribution.metadata.update_digest)]
        if content and entry.vector is not None:
            packed = struct.pack(f">{len(entry.vector)}d", *entry.vector)
            keys.append(
                ("content", hashlib.sha256(_CONTENT_DOMAIN + packed).hexdigest())
            )
        for key in keys:
            groups.setdefault(key, []).append(entry)
    for members in groups.values():
        if len(members) > 1:
            for entry in members:
                entry.reasons.add(_R.DUPLICATE_UPDATE)


def _norm(vector: Sequence[float]) -> float:
    return math.sqrt(math.fsum(item * item for item in vector))


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _norm_band(ratio: float) -> FederatedNormBand:
    if ratio < _ZERO_RATIO:
        return FederatedNormBand.ZERO
    if ratio < _SMALL_RATIO:
        return FederatedNormBand.SMALL
    if ratio <= _TYPICAL_RATIO:
        return FederatedNormBand.TYPICAL
    if ratio <= _LARGE_RATIO:
        return FederatedNormBand.LARGE
    return FederatedNormBand.EXTREME


def _alignment_band(
    vector: tuple[float, ...], others: tuple[float, ...]
) -> FederatedAlignmentBand | None:
    left = _norm(vector)
    right = _norm(others)
    if left <= _EMPTY_ABSOLUTE_NORM or right <= _EMPTY_ABSOLUTE_NORM:
        return None
    dot = math.fsum(a * b for a, b in zip(vector, others, strict=True))
    cosine = max(-1.0, min(1.0, dot / (left * right)))
    if cosine >= _ALIGNED:
        return FederatedAlignmentBand.ALIGNED
    if cosine >= _WEAKLY_ALIGNED:
        return FederatedAlignmentBand.WEAKLY_ALIGNED
    if cosine > _MISALIGNED:
        return FederatedAlignmentBand.ORTHOGONAL
    if cosine > _OPPOSED:
        return FederatedAlignmentBand.MISALIGNED
    return FederatedAlignmentBand.OPPOSED


def _influence_band(
    aggregate: tuple[float, ...], others: tuple[float, ...], aggregate_norm: float
) -> FederatedInfluenceBand | None:
    if aggregate_norm <= _EMPTY_ABSOLUTE_NORM:
        return None
    shift = _norm([a - b for a, b in zip(aggregate, others, strict=True)])
    ratio = shift / aggregate_norm
    if ratio < _MODERATE_INFLUENCE:
        return FederatedInfluenceBand.LOW
    if ratio < _DOMINANT_INFLUENCE:
        return FederatedInfluenceBand.MODERATE
    return FederatedInfluenceBand.DOMINANT


def _cohort_reasons(entry: _Entry) -> set[FederatedContributionReason]:
    reasons: set[FederatedContributionReason] = set()
    if entry.alignment_band is FederatedAlignmentBand.MISALIGNED:
        reasons.add(_R.MISALIGNED_WITH_AGGREGATE)
    elif entry.alignment_band is FederatedAlignmentBand.OPPOSED:
        reasons.add(_R.OPPOSES_AGGREGATE)
    if entry.influence_band is FederatedInfluenceBand.DOMINANT:
        reasons.add(_R.DOMINANT_INFLUENCE)
    return reasons


def _norm_reasons(
    band: FederatedNormBand, reference: FederatedNormReference | None
) -> set[FederatedContributionReason]:
    if band is FederatedNormBand.ZERO:
        return {_R.EMPTY_UPDATE}
    if reference is not FederatedNormReference.COHORT_MEDIAN:
        # Against the clipping bound, an update above it is already
        # quarantined by the bound check.
        return set()
    if band is FederatedNormBand.LARGE:
        return {_R.NORM_OUTLIER}
    if band is FederatedNormBand.EXTREME:
        return {_R.NORM_EXTREME}
    return set()


def _challenge_reasons(
    band: FederatedChallengeBand | None, *, aggregate: bool
) -> set[FederatedContributionReason]:
    if band is FederatedChallengeBand.DEGRADES:
        return {
            _R.AGGREGATE_DEGRADES_CHALLENGE_SLICES
            if aggregate
            else _R.DEGRADES_CHALLENGE_SLICES
        }
    if band is FederatedChallengeBand.SEVERELY_DEGRADES:
        return {
            _R.AGGREGATE_SEVERELY_DEGRADES_CHALLENGE_SLICES
            if aggregate
            else _R.SEVERELY_DEGRADES_CHALLENGE_SLICES
        }
    return set()


__all__ = [
    "FEDERATED_CONTRIBUTION_ERROR_CODES",
    "FEDERATED_CONTRIBUTION_NOTICE_SCHEMA_VERSION",
    "FEDERATED_CONTRIBUTION_POLICY_SCHEMA_VERSION",
    "FEDERATED_CONTRIBUTION_REASON_DECISIONS",
    "FEDERATED_CONTRIBUTION_REPORT_SCHEMA_VERSION",
    "MAX_CHALLENGE_EVALUATIONS",
    "MAX_CHALLENGE_SLICES",
    "MAX_SCORED_CONTRIBUTIONS",
    "MIN_CHALLENGE_SLICES",
    "MIN_SCORING_COHORT",
    "NOISE_MARGIN_TAIL_EXPONENT",
    "FederatedAggregateScore",
    "FederatedAggregationFunction",
    "FederatedAlignmentBand",
    "FederatedChallengeBand",
    "FederatedChallengeEvaluator",
    "FederatedClippingEvidence",
    "FederatedContributionDecision",
    "FederatedContributionError",
    "FederatedContributionPolicy",
    "FederatedContributionReason",
    "FederatedContributionReport",
    "FederatedContributionScore",
    "FederatedContributionVerifier",
    "FederatedInfluenceBand",
    "FederatedMeanAggregation",
    "FederatedNormBand",
    "FederatedNormReference",
    "FederatedScoringLimitation",
    "FederatedSiteContribution",
    "FederatedUpdateVisibility",
    "FederatedValueTensor",
    "contribution_site_pseudonym",
]
