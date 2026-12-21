"""Cross-site drift compares signed coarse site results with local baselines."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any

import pytest

from openmed.eval.cross_site_drift import (
    REASON_ENVIRONMENT_CHANGED,
    REASON_INSUFFICIENT_SITES,
    CrossSiteDriftError,
    CrossSiteDriftPolicy,
    DriftAction,
    DriftDirection,
    DriftMetricRule,
    DriftStatus,
    detect_cross_site_drift,
    verify_cross_site_drift_report,
)
from openmed.eval.sealed_federated_client import (
    DeterministicLaplaceNoise,
    SealedEvaluationResult,
    sealed_result_signing_payload,
)
from openmed.training.federated_metrics import (
    FederatedMetricKind,
    FederatedPrivacyMechanism,
    build_federated_metric_envelope,
)
from tests.fixtures.sealed_evaluation_sites import (
    BASELINE_MODEL,
    KEYRING,
    LEAKAGE,
    RECALL,
    RECALL_DE,
    SITES,
    UTILITY,
    sealed_result,
)

BASELINE_VALUES = {LEAKAGE: 0.01, RECALL: 0.95, RECALL_DE: 0.95, UTILITY: 0.8}
POLICY = CrossSiteDriftPolicy(
    rules=(
        DriftMetricRule(RECALL, tolerance=0.01, critical=True),
        DriftMetricRule(RECALL_DE, tolerance=0.01, critical=True),
        DriftMetricRule(
            LEAKAGE,
            direction=DriftDirection.LOWER_IS_BETTER,
            tolerance=0.0,
            critical=True,
        ),
        DriftMetricRule(UTILITY, tolerance=0.02),
    )
)


def _baselines(**values: Any) -> list[SealedEvaluationResult]:
    merged = {**BASELINE_VALUES, **values}
    return [
        sealed_result(site, values=merged, model_digest=BASELINE_MODEL)
        for site in SITES
    ]


def _candidates(
    overrides: dict[int, dict[str, float]] | None = None, **kwargs: Any
) -> list[SealedEvaluationResult]:
    overrides = overrides or {}
    return [
        sealed_result(
            site, values={**BASELINE_VALUES, **overrides.get(site.index, {})}, **kwargs
        )
        for site in SITES
    ]


def _detect(current, baselines, policy=POLICY, **kwargs: Any):
    return detect_cross_site_drift(
        current, baselines, policy=policy, verifier=KEYRING, **kwargs
    )


def _statuses(report) -> dict[tuple[int, str], DriftStatus]:
    by_digest = {site.evaluator_digest: site.index for site in SITES}
    return {
        (by_digest[finding.evaluator_digest], finding.metric_id): finding.status
        for finding in report.findings
    }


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
    text = json.dumps(payload, sort_keys=True)
    for forbidden in ("aggregate_value", "uncertainty", "participant_count_band"):
        assert forbidden not in text


def test_unchanged_sites_proceed_with_a_value_free_report() -> None:
    report = _detect(_candidates(overrides={0: {RECALL: 0.945}}), _baselines())

    assert report.action is DriftAction.PROCEED
    assert report.proceed is True
    assert report.reporting_site_count == 3
    assert set(_statuses(report).values()) == {DriftStatus.STABLE}
    assert verify_cross_site_drift_report(report) is True
    _assert_value_free(report.to_dict())
    _assert_value_free(report.participant_summary())


def test_confirmed_critical_drop_at_one_site_triggers_rollback() -> None:
    report = _detect(_candidates(overrides={1: {RECALL: 0.7}}), _baselines())

    assert report.action is DriftAction.ROLLBACK
    assert _statuses(report)[(1, RECALL)] is DriftStatus.CONFIRMED_DEGRADATION
    assert _statuses(report)[(0, RECALL)] is DriftStatus.STABLE
    assert "confirmed_degradation" in report.reason_codes

    summary = report.participant_summary()
    assert summary["triggering_metric_ids"] == [RECALL]
    assert summary["action"] == "rollback"
    rendered = json.dumps(summary)
    assert all(site.evaluator_digest not in rendered for site in SITES)
    _assert_value_free(summary)

    own = report.site_view(SITES[1].evaluator_digest)
    assert {finding.evaluator_digest for finding in own} == {SITES[1].evaluator_digest}
    assert report.site_view(SITES[0].evaluator_digest) != own


def test_overlapping_intervals_hold_on_a_critical_metric() -> None:
    report = _detect(_candidates(overrides={2: {RECALL: 0.9}}), _baselines())

    assert _statuses(report)[(2, RECALL)] is DriftStatus.POSSIBLE_DEGRADATION
    assert report.action is DriftAction.HOLD


@pytest.mark.parametrize(
    ("candidate_value", "status", "action"),
    [
        (0.5, DriftStatus.CONFIRMED_DEGRADATION, DriftAction.HOLD),
        (0.75, DriftStatus.POSSIBLE_DEGRADATION, DriftAction.REVIEW),
        (0.79, DriftStatus.STABLE, DriftAction.PROCEED),
    ],
)
def test_non_critical_utility_drift_is_reviewed_or_held(
    candidate_value: float, status: DriftStatus, action: DriftAction
) -> None:
    report = _detect(
        _candidates(overrides={0: {UTILITY: candidate_value}}), _baselines()
    )

    assert _statuses(report)[(0, UTILITY)] is status
    assert report.action is action


def test_lower_is_better_leakage_increase_is_confirmed() -> None:
    report = _detect(_candidates(overrides={0: {LEAKAGE: 0.2}}), _baselines())

    assert _statuses(report)[(0, LEAKAGE)] is DriftStatus.CONFIRMED_DEGRADATION
    assert report.action is DriftAction.ROLLBACK


def test_minimum_cell_suppression_prevents_comparison() -> None:
    current = _candidates(applicable={RECALL_DE: 30})

    report = _detect(current, _baselines())

    assert {
        status
        for (_, metric), status in _statuses(report).items()
        if metric == RECALL_DE
    } == {DriftStatus.SUPPRESSED}
    assert report.action is DriftAction.REVIEW


def test_missing_baseline_reviews_and_missing_site_holds() -> None:
    baselines = _baselines()
    new_site = _detect(_candidates(), baselines[:2])
    assert _statuses(new_site)[(2, RECALL)] is DriftStatus.BASELINE_MISSING
    assert new_site.action is DriftAction.REVIEW

    dropped = _detect(_candidates()[:2], baselines)
    assert _statuses(dropped)[(2, RECALL)] is DriftStatus.CURRENT_MISSING
    assert _statuses(dropped)[(2, UTILITY)] is DriftStatus.CURRENT_MISSING
    assert dropped.action is DriftAction.HOLD


def _resign(result: SealedEvaluationResult, **changes: Any) -> SealedEvaluationResult:
    draft = replace(result, **changes)
    text = json.dumps(
        draft.unsigned_dict(),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    digest = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
    site = next(s for s in SITES if s.evaluator_digest == result.evaluator_digest)
    signature = site.key.sign(sealed_result_signing_payload(digest))
    return replace(draft, result_digest=digest, signature=signature)


def test_tampered_or_untrusted_results_hold() -> None:
    current = _candidates()
    tampered = replace(current[0], result_digest="sha256:" + "0" * 64)

    report = _detect([tampered, *current[1:]], _baselines())
    assert _statuses(report)[(0, RECALL)] is DriftStatus.UNVERIFIED
    assert report.action is DriftAction.HOLD
    assert report.reporting_site_count == 2

    trusted = {site.evaluator_digest for site in SITES[1:]}
    untrusted = _detect(current, _baselines(), trusted_evaluator_digests=trusted)
    assert _statuses(untrusted)[(0, UTILITY)] is DriftStatus.UNVERIFIED


def test_changed_holdout_or_bounds_are_incomparable() -> None:
    other_holdout = "sha256:" + "a" * 64
    baselines = _baselines()
    baselines[0] = sealed_result(
        SITES[0],
        values=BASELINE_VALUES,
        model_digest=BASELINE_MODEL,
        holdout=other_holdout,
    )
    current = _candidates()
    current[0] = sealed_result(SITES[0], values=BASELINE_VALUES, holdout=other_holdout)
    current[1] = sealed_result(SITES[1], values=BASELINE_VALUES, minimum_group_size=60)

    report = _detect(current, baselines)

    assert _statuses(report)[(0, RECALL)] is DriftStatus.STABLE
    assert _statuses(report)[(1, RECALL)] is DriftStatus.INCOMPARABLE
    assert report.action is DriftAction.REVIEW

    mismatched = _detect(_candidates(holdout=other_holdout), _baselines())
    assert _statuses(mismatched)[(2, LEAKAGE)] is DriftStatus.INCOMPARABLE


def test_environment_change_is_recorded_or_made_incomparable() -> None:
    other_environment = "sha256:" + "b" * 64
    current = _candidates(environment=other_environment)

    recorded = _detect(current, _baselines())
    assert REASON_ENVIRONMENT_CHANGED in recorded.reason_codes
    assert recorded.action is DriftAction.PROCEED

    strict = replace(POLICY, require_same_environment=True)
    refused = _detect(current, _baselines(), policy=strict)
    assert set(_statuses(refused).values()) == {DriftStatus.INCOMPARABLE}


def test_noisy_releases_compare_through_their_widened_intervals() -> None:
    noise = DeterministicLaplaceNoise(seed=b"synthetic-noise-seed-01", epsilon=5.0)
    noisy_baselines = [
        sealed_result(
            site, values=BASELINE_VALUES, model_digest=BASELINE_MODEL, noise=noise
        )
        for site in SITES
    ]
    current = _candidates(overrides={0: {RECALL: 0.5}}, noise=noise)

    report = _detect(current, noisy_baselines)

    assert _statuses(report)[(0, RECALL)] is DriftStatus.CONFIRMED_DEGRADATION
    assert report.action is DriftAction.ROLLBACK


def test_noisy_metric_without_interval_is_not_compared() -> None:
    current = _candidates()
    envelope = build_federated_metric_envelope(
        metric_id=RECALL,
        metric_kind=FederatedMetricKind.RATE,
        aggregate_value=0.9,
        clipping_lower_bound=0.0,
        clipping_upper_bound=1.0,
        privacy_mechanism=FederatedPrivacyMechanism.LAPLACE,
        privacy_mechanism_version="v1",
        participant_count=400,
        minimum_group_size=50,
    )
    metrics = tuple(
        envelope if metric.metric_id == RECALL else metric
        for metric in current[0].metrics
    )
    current[0] = _resign(current[0], metrics=metrics)

    report = _detect(current, _baselines())

    assert _statuses(report)[(0, RECALL)] is DriftStatus.NO_UNCERTAINTY
    assert report.action is DriftAction.REVIEW


def test_too_few_reporting_sites_hold() -> None:
    policy = replace(POLICY, minimum_reporting_sites=3)
    report = _detect(_candidates()[:2], _baselines()[:2], policy=policy)

    assert REASON_INSUFFICIENT_SITES in report.reason_codes
    assert report.action is DriftAction.HOLD


def test_metric_absent_from_a_result_is_missing() -> None:
    values = {RECALL: 0.95, LEAKAGE: 0.01, UTILITY: 0.8}
    current = _candidates()
    current[2] = sealed_result(SITES[2], values=values)

    report = _detect(current, _baselines())

    assert _statuses(report)[(2, RECALL_DE)] is DriftStatus.METRIC_MISSING
    assert report.action is DriftAction.REVIEW


def test_report_is_deterministic_and_order_independent() -> None:
    current = _candidates(overrides={1: {RECALL: 0.7}})
    baselines = _baselines()

    first = _detect(current, baselines)
    second = _detect(list(reversed(current)), list(reversed(baselines)))

    assert first.to_json() == second.to_json()
    assert first.report_digest == second.report_digest
    forged = replace(first, action=DriftAction.PROCEED)
    assert verify_cross_site_drift_report(forged) is False


@pytest.mark.parametrize(
    ("current_factory", "code"),
    [
        (lambda: [], "no_current_results"),
        (
            lambda: [
                sealed_result(SITES[0], values=BASELINE_VALUES),
                sealed_result(
                    SITES[1], values=BASELINE_VALUES, model_digest=BASELINE_MODEL
                ),
            ],
            "mixed_candidate_models",
        ),
        (
            lambda: [sealed_result(SITES[0], values=BASELINE_VALUES)] * 2,
            "duplicate_site_result",
        ),
        (lambda: [{"metrics": []}], "invalid_result_input"),
    ],
)
def test_unusable_inputs_are_rejected_with_codes(current_factory, code: str) -> None:
    with pytest.raises(CrossSiteDriftError) as error:
        _detect(current_factory(), _baselines())

    assert error.value.code == code
    assert str(error.value) == f"cross-site drift input rejected: {code}"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rules": ()},
        {"rules": (DriftMetricRule(RECALL), DriftMetricRule(RECALL))},
        {"rules": (DriftMetricRule(RECALL),), "minimum_reporting_sites": 0},
    ],
)
def test_malformed_policies_are_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(CrossSiteDriftError):
        CrossSiteDriftPolicy(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"metric_id": "Bad Metric"},
        {"metric_id": RECALL, "tolerance": -0.1},
        {"metric_id": RECALL, "tolerance": float("nan")},
        {"metric_id": RECALL, "critical": "yes"},
    ],
)
def test_malformed_rules_are_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(CrossSiteDriftError) as error:
        DriftMetricRule(**kwargs)
    assert "Bad Metric" not in str(error.value)


def test_policy_digest_is_order_independent() -> None:
    reordered = CrossSiteDriftPolicy(rules=tuple(reversed(POLICY.rules)))
    assert reordered.policy_digest == POLICY.policy_digest


def test_drift_error_is_rooted_and_keeps_its_code() -> None:
    import pickle

    from openmed.core.errors import OpenMedError

    error = CrossSiteDriftError("no_current_results")
    restored = pickle.loads(pickle.dumps(error))

    assert isinstance(error, OpenMedError) and isinstance(error, ValueError)
    assert restored.code == "no_current_results"
    assert str(restored) == "cross-site drift input rejected: no_current_results"
