"""Private cross-site model drift detection over signed sealed results.

A global model can pass aggregate gates while one site's language, specialty,
or critical-identifier performance deteriorates. This module compares each
site's signed, coarse sealed-evaluation result for a candidate model against
the same site's signed baseline result, metric by metric, and turns the
comparison into a fail-closed action: proceed, review, hold, or rollback.

Comparison only uses what a site already released through
:mod:`openmed.eval.sealed_federated_client`: rounded values, conservative
intervals that already include any privacy-noise margin, participant bands,
and suppression. Minimum-cell rules are honoured, so a suppressed slice is
never compared. Reports carry status codes, metric identifiers, pseudonymous
evaluator digests, and digests only; no value, delta, interval, or count from
any site appears in a report, so other participants cannot recover a site's
slice values from it.

The module is deterministic and performs no network request.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

from openmed.core.errors import LegacyRootedError
from openmed.eval.sealed_federated_client import (
    SealedEvaluationResult,
    SealedSignatureVerifier,
    verify_sealed_evaluation_result,
)
from openmed.training.federated_metrics import (
    FederatedMetricEnvelope,
    FederatedParticipantCountBand,
    FederatedPrivacyMechanism,
    FederatedUncertaintyMethod,
)

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

CROSS_SITE_DRIFT_POLICY_SCHEMA_VERSION: Final = (
    "openmed.eval.cross_site_drift.policy.v1"
)
CROSS_SITE_DRIFT_REPORT_SCHEMA_VERSION: Final = (
    "openmed.eval.cross_site_drift.report.v1"
)
CROSS_SITE_DRIFT_SUMMARY_SCHEMA_VERSION: Final = (
    "openmed.eval.cross_site_drift.participant_summary.v1"
)
REASON_INSUFFICIENT_SITES: Final = "insufficient_sites"
REASON_ENVIRONMENT_CHANGED: Final = "environment_changed"

_METRIC_ID_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_NOISY_MECHANISMS: Final = frozenset(
    {FederatedPrivacyMechanism.LAPLACE, FederatedPrivacyMechanism.GAUSSIAN}
)


class DriftAction(str, Enum):
    """Ordered actions; a report takes the most severe action of its findings."""

    PROCEED = "proceed"
    REVIEW = "review"
    HOLD = "hold"
    ROLLBACK = "rollback"

    @property
    def severity(self) -> int:
        """Return the ordinal severity of the action."""
        return _ACTION_ORDER.index(self)


_ACTION_ORDER: Final = (
    DriftAction.PROCEED,
    DriftAction.REVIEW,
    DriftAction.HOLD,
    DriftAction.ROLLBACK,
)


class DriftDirection(str, Enum):
    """Which direction of change is a degradation for a metric."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


class DriftStatus(str, Enum):
    """Closed per-site, per-metric comparison outcomes."""

    STABLE = "stable"
    POSSIBLE_DEGRADATION = "possible_degradation"
    CONFIRMED_DEGRADATION = "confirmed_degradation"
    SUPPRESSED = "suppressed"
    METRIC_MISSING = "metric_missing"
    BASELINE_MISSING = "baseline_missing"
    CURRENT_MISSING = "current_missing"
    INCOMPARABLE = "incomparable"
    NO_UNCERTAINTY = "no_uncertainty"
    UNVERIFIED = "unverified"


# (critical action, non-critical action) for every status.
_STATUS_ACTIONS: Final[Mapping[DriftStatus, tuple[DriftAction, DriftAction]]] = {
    DriftStatus.STABLE: (DriftAction.PROCEED, DriftAction.PROCEED),
    DriftStatus.POSSIBLE_DEGRADATION: (DriftAction.HOLD, DriftAction.REVIEW),
    DriftStatus.CONFIRMED_DEGRADATION: (DriftAction.ROLLBACK, DriftAction.HOLD),
    DriftStatus.SUPPRESSED: (DriftAction.REVIEW, DriftAction.REVIEW),
    DriftStatus.METRIC_MISSING: (DriftAction.REVIEW, DriftAction.REVIEW),
    DriftStatus.BASELINE_MISSING: (DriftAction.REVIEW, DriftAction.REVIEW),
    DriftStatus.CURRENT_MISSING: (DriftAction.HOLD, DriftAction.REVIEW),
    DriftStatus.INCOMPARABLE: (DriftAction.REVIEW, DriftAction.REVIEW),
    DriftStatus.NO_UNCERTAINTY: (DriftAction.REVIEW, DriftAction.REVIEW),
    DriftStatus.UNVERIFIED: (DriftAction.HOLD, DriftAction.HOLD),
}


class CrossSiteDriftError(ValueError, LegacyRootedError):
    """Raised with a closed code when drift inputs are unusable.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable error code; the message never carries input values.
    """

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"cross-site drift input rejected: {code}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code,))


@dataclass(frozen=True, slots=True)
class DriftMetricRule:
    """How one released metric is compared against a site's baseline.

    Attributes:
        metric_id: Metric identifier from the sealed request.
        direction: Which direction of change is a degradation.
        tolerance: Largest released point change in the bad direction that
            still counts as stable. Must be finite and non-negative.
        critical: Whether degradation of this metric is safety-critical, for
            example direct-identifier recall or critical leakage.
    """

    metric_id: str
    direction: DriftDirection = DriftDirection.HIGHER_IS_BETTER
    tolerance: float = 0.0
    critical: bool = False

    def __post_init__(self) -> None:
        if type(self.metric_id) is not str or not _METRIC_ID_RE.fullmatch(
            self.metric_id
        ):
            raise CrossSiteDriftError("invalid_metric_rule")
        if not isinstance(self.direction, DriftDirection):
            raise CrossSiteDriftError("invalid_metric_rule")
        if type(self.tolerance) not in (int, float) or not (
            math.isfinite(self.tolerance) and self.tolerance >= 0
        ):
            raise CrossSiteDriftError("invalid_metric_rule")
        if type(self.critical) is not bool:
            raise CrossSiteDriftError("invalid_metric_rule")
        object.__setattr__(self, "tolerance", float(self.tolerance))

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical rule mapping."""
        return {
            "critical": self.critical,
            "direction": self.direction.value,
            "metric_id": self.metric_id,
            "tolerance": self.tolerance,
        }


@dataclass(frozen=True, slots=True)
class CrossSiteDriftPolicy:
    """Rules for comparing candidate results with local baselines.

    Attributes:
        rules: One rule per compared metric, unique by identifier.
        minimum_reporting_sites: Fewest verified current site results needed
            before the candidate can proceed.
        require_same_environment: Treat a changed environment-lock digest as
            incomparable instead of recording it as a reason code.
        schema_version: Policy schema version.
    """

    rules: tuple[DriftMetricRule, ...]
    minimum_reporting_sites: int = 2
    require_same_environment: bool = False
    schema_version: str = CROSS_SITE_DRIFT_POLICY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CROSS_SITE_DRIFT_POLICY_SCHEMA_VERSION:
            raise CrossSiteDriftError("unsupported_policy_schema")
        rules = tuple(self.rules)
        if not rules or not all(isinstance(rule, DriftMetricRule) for rule in rules):
            raise CrossSiteDriftError("invalid_policy_rules")
        identifiers = [rule.metric_id for rule in rules]
        if len(set(identifiers)) != len(identifiers):
            raise CrossSiteDriftError("duplicate_policy_rule")
        if (
            type(self.minimum_reporting_sites) is not int
            or self.minimum_reporting_sites < 1
        ):
            raise CrossSiteDriftError("invalid_minimum_reporting_sites")
        if type(self.require_same_environment) is not bool:
            raise CrossSiteDriftError("invalid_policy_flag")
        object.__setattr__(
            self, "rules", tuple(sorted(rules, key=lambda rule: rule.metric_id))
        )

    @property
    def policy_digest(self) -> str:
        """Digest of the canonical policy mapping."""
        return _digest_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical policy mapping."""
        return {
            "minimum_reporting_sites": self.minimum_reporting_sites,
            "require_same_environment": self.require_same_environment,
            "rules": [rule.to_dict() for rule in self.rules],
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True, slots=True)
class SiteDriftFinding:
    """A value-free comparison outcome for one site and one metric.

    Attributes:
        evaluator_digest: Pseudonymous evaluator identity digest.
        metric_id: Compared metric identifier.
        status: Comparison outcome.
        critical: Whether the rule marks the metric safety-critical.
        action: Action this finding requires on its own.
    """

    evaluator_digest: str
    metric_id: str
    status: DriftStatus
    critical: bool
    action: DriftAction

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical finding mapping."""
        return {
            "action": self.action.value,
            "critical": self.critical,
            "evaluator_digest": self.evaluator_digest,
            "metric_id": self.metric_id,
            "status": self.status.value,
        }


@dataclass(frozen=True, slots=True)
class CrossSiteDriftReport:
    """Deterministic, value-free cross-site drift report.

    Attributes:
        candidate_digest: Model digest shared by every current result.
        policy_digest: Digest of the policy used.
        action: Most severe action across findings and coverage checks.
        reason_codes: Sorted non-stable status codes and report-level codes.
        findings: Findings ordered by evaluator digest and metric identifier.
        reporting_site_count: Number of verified current site results.
        current_result_digests: Sorted digests of the current results.
        baseline_result_digests: Sorted digests of the baseline results.
        report_digest: Digest of every other field.
        schema_version: Report schema version.
    """

    candidate_digest: str
    policy_digest: str
    action: DriftAction
    reason_codes: tuple[str, ...]
    findings: tuple[SiteDriftFinding, ...]
    reporting_site_count: int
    current_result_digests: tuple[str, ...]
    baseline_result_digests: tuple[str, ...]
    report_digest: str
    schema_version: str = CROSS_SITE_DRIFT_REPORT_SCHEMA_VERSION

    @property
    def proceed(self) -> bool:
        """Whether the candidate may proceed without hold, review or rollback."""
        return self.action is DriftAction.PROCEED

    def unsigned_dict(self) -> dict[str, Any]:
        """Return the mapping covered by ``report_digest``."""
        return _report_body(
            candidate_digest=self.candidate_digest,
            policy_digest=self.policy_digest,
            action=self.action,
            reason_codes=self.reason_codes,
            findings=self.findings,
            reporting_site_count=self.reporting_site_count,
            current_result_digests=self.current_result_digests,
            baseline_result_digests=self.baseline_result_digests,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the governance view: findings per site, no values."""
        payload = self.unsigned_dict()
        payload["report_digest"] = self.report_digest
        return payload

    def to_json(self) -> str:
        """Return byte-stable JSON with a trailing newline."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    def participant_summary(self) -> dict[str, Any]:
        """Return the view shared with every participant.

        It names the action, the reason codes, and the metrics that drove the
        action, without attributing any finding to a site.
        """
        triggering = sorted(
            {
                finding.metric_id
                for finding in self.findings
                if finding.action is not DriftAction.PROCEED
            }
        )
        return {
            "action": self.action.value,
            "candidate_digest": self.candidate_digest,
            "reason_codes": list(self.reason_codes),
            "report_digest": self.report_digest,
            "reporting_site_count": self.reporting_site_count,
            "schema_version": CROSS_SITE_DRIFT_SUMMARY_SCHEMA_VERSION,
            "triggering_metric_ids": triggering,
        }

    def site_view(self, evaluator_digest: str) -> tuple[SiteDriftFinding, ...]:
        """Return only the findings for one site, for delivery to that site."""
        return tuple(
            finding
            for finding in self.findings
            if finding.evaluator_digest == evaluator_digest
        )


def detect_cross_site_drift(
    current: Sequence[SealedEvaluationResult],
    baselines: Sequence[SealedEvaluationResult],
    *,
    policy: CrossSiteDriftPolicy,
    verifier: SealedSignatureVerifier,
    trusted_evaluator_digests: Collection[str] | None = None,
) -> CrossSiteDriftReport:
    """Compare candidate site results with each site's signed baseline.

    Args:
        current: Sealed results for the candidate model, at most one per site.
        baselines: Each site's accepted baseline result, at most one per site.
        policy: Comparison rules.
        verifier: Verifies evaluator signatures on every result.
        trusted_evaluator_digests: Optional allow-list of evaluator digests.

    Returns:
        A value-free report whose action is the most severe of its findings.

    Raises:
        CrossSiteDriftError: When there is no current result, current results
            name different models, or a site appears twice in one input.
    """
    current_results = _as_results(current)
    baseline_results = _as_results(baselines)
    if not current_results:
        raise CrossSiteDriftError("no_current_results")
    candidates = {result.model_digest for result in current_results}
    if len(candidates) != 1:
        raise CrossSiteDriftError("mixed_candidate_models")
    candidate_digest = next(iter(candidates))
    current_by_site = _index_by_site(current_results)
    baseline_by_site = _index_by_site(baseline_results)

    def verified(result: SealedEvaluationResult) -> bool:
        return verify_sealed_evaluation_result(
            result,
            verifier=verifier,
            trusted_evaluator_digests=trusted_evaluator_digests,
        ).valid

    findings: list[SiteDriftFinding] = []
    reasons: set[str] = set()
    reporting = 0
    for site in sorted(set(current_by_site) | set(baseline_by_site)):
        candidate = current_by_site.get(site)
        baseline = baseline_by_site.get(site)
        candidate_ok = candidate is not None and verified(candidate)
        baseline_ok = baseline is not None and verified(baseline)
        if candidate_ok:
            reporting += 1
        site_status = _site_status(candidate, baseline, candidate_ok, baseline_ok)
        if site_status is None and candidate is not None and baseline is not None:
            if candidate.environment_lock_digest != baseline.environment_lock_digest:
                if policy.require_same_environment:
                    site_status = DriftStatus.INCOMPARABLE
                else:
                    reasons.add(REASON_ENVIRONMENT_CHANGED)
        for rule in policy.rules:
            if site_status is not None:
                status = site_status
            else:
                assert candidate is not None and baseline is not None
                status = _compare_metric(rule, candidate, baseline)
            findings.append(_finding(site, rule, status))

    if reporting < policy.minimum_reporting_sites:
        reasons.add(REASON_INSUFFICIENT_SITES)
    action = max(
        (finding.action for finding in findings),
        key=lambda item: item.severity,
        default=DriftAction.PROCEED,
    )
    if (
        REASON_INSUFFICIENT_SITES in reasons
        and action.severity < DriftAction.HOLD.severity
    ):
        action = DriftAction.HOLD
    reasons.update(
        finding.status.value
        for finding in findings
        if finding.status is not DriftStatus.STABLE
    )
    body = _report_body(
        candidate_digest=candidate_digest,
        policy_digest=policy.policy_digest,
        action=action,
        reason_codes=tuple(sorted(reasons)),
        findings=tuple(findings),
        reporting_site_count=reporting,
        current_result_digests=_sorted_digests(current_results),
        baseline_result_digests=_sorted_digests(baseline_results),
    )
    return CrossSiteDriftReport(
        candidate_digest=candidate_digest,
        policy_digest=policy.policy_digest,
        action=action,
        reason_codes=tuple(sorted(reasons)),
        findings=tuple(findings),
        reporting_site_count=reporting,
        current_result_digests=_sorted_digests(current_results),
        baseline_result_digests=_sorted_digests(baseline_results),
        report_digest=_digest_json(body),
    )


def verify_cross_site_drift_report(report: CrossSiteDriftReport) -> bool:
    """Return whether ``report_digest`` matches the report's content.

    Args:
        report: A report produced by :func:`detect_cross_site_drift`.

    Returns:
        ``True`` when the digest recomputes, otherwise ``False``.
    """
    if not isinstance(report, CrossSiteDriftReport):
        return False
    try:
        return _digest_json(report.unsigned_dict()) == report.report_digest
    except (AttributeError, TypeError, ValueError):
        return False


def _as_results(
    values: Iterable[SealedEvaluationResult],
) -> tuple[SealedEvaluationResult, ...]:
    results = tuple(values)
    if not all(isinstance(result, SealedEvaluationResult) for result in results):
        raise CrossSiteDriftError("invalid_result_input")
    return results


def _index_by_site(
    results: tuple[SealedEvaluationResult, ...],
) -> dict[str, SealedEvaluationResult]:
    indexed: dict[str, SealedEvaluationResult] = {}
    for result in results:
        if result.evaluator_digest in indexed:
            raise CrossSiteDriftError("duplicate_site_result")
        indexed[result.evaluator_digest] = result
    return indexed


def _site_status(
    candidate: SealedEvaluationResult | None,
    baseline: SealedEvaluationResult | None,
    candidate_ok: bool,
    baseline_ok: bool,
) -> DriftStatus | None:
    if candidate is not None and not candidate_ok:
        return DriftStatus.UNVERIFIED
    if baseline is not None and not baseline_ok:
        return DriftStatus.UNVERIFIED
    if candidate is None:
        return DriftStatus.CURRENT_MISSING
    if baseline is None:
        return DriftStatus.BASELINE_MISSING
    if (
        candidate.holdout_commitment_digest != baseline.holdout_commitment_digest
        or candidate.scorer_digest != baseline.scorer_digest
    ):
        return DriftStatus.INCOMPARABLE
    return None


def _compare_metric(
    rule: DriftMetricRule,
    candidate: SealedEvaluationResult,
    baseline: SealedEvaluationResult,
) -> DriftStatus:
    current = _envelope(candidate, rule.metric_id)
    reference = _envelope(baseline, rule.metric_id)
    if current is None or reference is None:
        return DriftStatus.METRIC_MISSING
    suppressed = FederatedParticipantCountBand.SUPPRESSED
    if (
        current.participant_count_band is suppressed
        or reference.participant_count_band is suppressed
    ):
        return DriftStatus.SUPPRESSED
    has_interval = all(
        envelope.uncertainty_method is FederatedUncertaintyMethod.CONFIDENCE_INTERVAL
        for envelope in (current, reference)
    )
    if (
        current.metric_kind is not reference.metric_kind
        or current.clipping_lower_bound != reference.clipping_lower_bound
        or current.clipping_upper_bound != reference.clipping_upper_bound
        or current.minimum_group_size != reference.minimum_group_size
        or (has_interval and current.confidence_level != reference.confidence_level)
    ):
        return DriftStatus.INCOMPARABLE
    if not has_interval and (
        current.privacy_mechanism in _NOISY_MECHANISMS
        or reference.privacy_mechanism in _NOISY_MECHANISMS
    ):
        return DriftStatus.NO_UNCERTAINTY
    assert current.aggregate_value is not None
    assert reference.aggregate_value is not None
    if rule.direction is DriftDirection.HIGHER_IS_BETTER:
        drop = reference.aggregate_value - current.aggregate_value
    else:
        drop = current.aggregate_value - reference.aggregate_value
    if drop <= rule.tolerance:
        return DriftStatus.STABLE
    if not has_interval:
        return DriftStatus.POSSIBLE_DEGRADATION
    assert current.uncertainty_lower_bound is not None
    assert current.uncertainty_upper_bound is not None
    assert reference.uncertainty_lower_bound is not None
    assert reference.uncertainty_upper_bound is not None
    if rule.direction is DriftDirection.HIGHER_IS_BETTER:
        separated = current.uncertainty_upper_bound < reference.uncertainty_lower_bound
    else:
        separated = current.uncertainty_lower_bound > reference.uncertainty_upper_bound
    if separated:
        return DriftStatus.CONFIRMED_DEGRADATION
    return DriftStatus.POSSIBLE_DEGRADATION


def _envelope(
    result: SealedEvaluationResult, metric_id: str
) -> FederatedMetricEnvelope | None:
    for envelope in result.metrics:
        if envelope.metric_id == metric_id:
            return envelope
    return None


def _finding(site: str, rule: DriftMetricRule, status: DriftStatus) -> SiteDriftFinding:
    critical_action, regular_action = _STATUS_ACTIONS[status]
    return SiteDriftFinding(
        evaluator_digest=site,
        metric_id=rule.metric_id,
        status=status,
        critical=rule.critical,
        action=critical_action if rule.critical else regular_action,
    )


def _sorted_digests(results: tuple[SealedEvaluationResult, ...]) -> tuple[str, ...]:
    return tuple(sorted(result.result_digest for result in results))


def _report_body(
    *,
    candidate_digest: str,
    policy_digest: str,
    action: DriftAction,
    reason_codes: tuple[str, ...],
    findings: tuple[SiteDriftFinding, ...],
    reporting_site_count: int,
    current_result_digests: tuple[str, ...],
    baseline_result_digests: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "action": action.value,
        "baseline_result_digests": list(baseline_result_digests),
        "candidate_digest": candidate_digest,
        "current_result_digests": list(current_result_digests),
        "findings": [finding.to_dict() for finding in findings],
        "policy_digest": policy_digest,
        "reason_codes": list(reason_codes),
        "reporting_site_count": reporting_site_count,
        "schema_version": CROSS_SITE_DRIFT_REPORT_SCHEMA_VERSION,
    }


def _digest_json(payload: Mapping[str, Any]) -> str:
    text = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


__all__ = [
    "CROSS_SITE_DRIFT_POLICY_SCHEMA_VERSION",
    "CROSS_SITE_DRIFT_REPORT_SCHEMA_VERSION",
    "CROSS_SITE_DRIFT_SUMMARY_SCHEMA_VERSION",
    "REASON_ENVIRONMENT_CHANGED",
    "REASON_INSUFFICIENT_SITES",
    "CrossSiteDriftError",
    "CrossSiteDriftPolicy",
    "CrossSiteDriftReport",
    "DriftAction",
    "DriftDirection",
    "DriftMetricRule",
    "DriftStatus",
    "SiteDriftFinding",
    "detect_cross_site_drift",
    "verify_cross_site_drift_report",
]
