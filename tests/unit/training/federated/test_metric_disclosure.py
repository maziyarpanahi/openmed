"""Repeated and overlapping federated metric queries stay budgeted and value-free."""

from __future__ import annotations

import hashlib
import importlib
import json
import pickle
import random
import sys
import warnings
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

import pytest

from openmed.risk.privacy_budget import PrivacyBudgetLedger
from openmed.training.federated import metric_disclosure as md
from openmed.training.federated_metrics import (
    FederatedMetricKind,
    FederatedPrivacyMechanism,
)
from openmed.utils.stability import (
    OpenMedExperimentalWarning,
    _reset_experimental_warnings,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

LAPLACE = FederatedPrivacyMechanism.LAPLACE
GAUSSIAN = FederatedPrivacyMechanism.GAUSSIAN
THRESHOLD = FederatedPrivacyMechanism.THRESHOLD_ONLY
PATIENT = md.DisclosurePrivacyUnit.PATIENT
CONTEXT = "federated_metric_disclosure"
# Distinctive exact site values and counts; none may appear in any output.
SENTINEL_VALUES = (0.7182818, 0.3141592, 0.5772156, 0.6931471, 0.4142135, 0.2718281)
SENTINEL_COUNTS = (7919, 104729, 1299709, 15485863, 179424673, 32452843)


def _digest(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode()).hexdigest()


SUBJECT = _digest("synthetic-subject-a")
OTHER_SUBJECT = _digest("synthetic-subject-b")
SITES = tuple(_digest(f"synthetic-site-{index}") for index in range(8))
EVIDENCE = _digest("synthetic-clipping-evidence")


def _aggregate(
    site: str,
    *,
    count: int = 40,
    value: float = 0.5,
    unit: md.DisclosurePrivacyUnit = PATIENT,
    evidence: str | None = EVIDENCE,
    population: str | None = None,
    subject: str = SUBJECT,
    metric_id: str = "direct_identifier_recall",
    slice_id: str = "all",
    upper: float = 1.0,
) -> md.SiteMetricAggregate:
    return md.SiteMetricAggregate(
        site_digest=site,
        subject_digest=subject,
        population_digest=population or _digest(f"population-{site}"),
        slice_id=slice_id,
        metric_id=metric_id,
        metric_kind=FederatedMetricKind.RATE,
        clipping_lower_bound=0.0,
        clipping_upper_bound=upper,
        privacy_unit=unit,
        contributor_count=count,
        aggregate_value=value,
        clipping_evidence_digest=evidence,
    )


SLICES = ("all", "lang.de", "lang.fr")


def _provider(*aggregates: md.SiteMetricAggregate, sites=SITES):
    explicit = {(aggregate.site_digest, aggregate.slice_id) for aggregate in aggregates}
    defaults = [
        _aggregate(site, slice_id=slice_id)
        for site in sites
        for slice_id in SLICES
        if (site, slice_id) not in explicit
    ]
    return md.InMemorySiteAggregates([*aggregates, *defaults])


def _policy(**overrides: Any) -> md.MetricDisclosurePolicy:
    values: dict[str, Any] = {
        "privacy_unit": PATIENT,
        "allowed_mechanisms": frozenset({LAPLACE, GAUSSIAN, THRESHOLD}),
    }
    values.update(overrides)
    return md.MetricDisclosurePolicy(**values)


def _accountant(epsilon: float = 4.0, delta: float = 1e-5) -> PrivacyBudgetLedger:
    return PrivacyBudgetLedger({CONTEXT: {"epsilon": epsilon, "delta": delta}})


def _query(
    sites=SITES[:3],
    *,
    mechanism: FederatedPrivacyMechanism = LAPLACE,
    epsilon: float | None = 0.5,
    delta: float = 0.0,
    **overrides: Any,
) -> md.MetricDisclosureQuery:
    if mechanism is THRESHOLD:
        epsilon = None
    values: dict[str, Any] = {
        "subject_digest": SUBJECT,
        "metric_id": "direct_identifier_recall",
        "metric_kind": FederatedMetricKind.RATE,
        "clipping_lower_bound": 0.0,
        "clipping_upper_bound": 1.0,
        "slice_id": "all",
        "site_digests": tuple(sites),
        "privacy_mechanism": mechanism,
        "epsilon": epsilon,
        "delta": delta,
    }
    values.update(overrides)
    return md.MetricDisclosureQuery(**values)


def _service(
    *,
    policy: md.MetricDisclosurePolicy | None = None,
    aggregates=None,
    store=None,
    accountant: Any = "default",
    seed: int | None = 7,
    **kwargs: Any,
) -> md.FederatedMetricDisclosureService:
    return md.FederatedMetricDisclosureService(
        policy=policy or _policy(),
        aggregates=aggregates or _provider(),
        store=store if store is not None else md.InMemoryMetricDisclosureStore(),
        accountant=_accountant() if accountant == "default" else accountant,
        noise_source=None if seed is None else random.Random(seed),
        **kwargs,
    )


def _spent(accountant: PrivacyBudgetLedger) -> dict[str, Any]:
    return accountant.render_counts_only()["contexts"][CONTEXT]


def _codes(decisions) -> list[str]:
    return [decision.reason_code.value for decision in decisions]


# --- Repeated queries --------------------------------------------------------


def test_identical_query_replays_the_stable_release_without_new_spend():
    accountant = _accountant()
    service = _service(accountant=accountant)
    query = _query()
    decisions = [service.disclose(query) for _ in range(10)]
    reordered = service.disclose(_query(tuple(reversed(SITES[:3]))))

    assert decisions[0].status is md.MetricDisclosureStatus.RELEASED
    assert {decision.status for decision in decisions[1:]} == {
        md.MetricDisclosureStatus.REPLAYED
    }
    assert reordered.status is md.MetricDisclosureStatus.REPLAYED
    first = decisions[0].to_dict()
    for decision in (*decisions[1:], reordered):
        assert decision.release.to_dict() == first["release"]
        assert decision.receipt.receipt_digest == decisions[0].receipt.receipt_digest
    assert _spent(accountant)["release_count"] == 1
    assert _spent(accountant)["spent_epsilon"] == 0.5
    summary = service.summary()
    assert summary["fresh_release_count"] == 1
    assert summary["replayed_count"] == 10


def test_restart_with_durable_state_replays_and_keeps_spent_budget():
    accountant = _accountant(epsilon=1.0)
    store = md.InMemoryMetricDisclosureStore()
    first = _service(accountant=accountant, store=store)
    released = first.disclose(_query())
    head = first.head_digest

    restarted = _service(
        accountant=accountant, store=store, expected_head_digest=head, seed=99
    )
    assert restarted.failure_code is None
    replay = restarted.disclose(_query())
    assert replay.status is md.MetricDisclosureStatus.REPLAYED
    assert replay.release.to_dict() == released.release.to_dict()
    fresh = restarted.disclose(_query(slice_id="lang.de", epsilon=0.5))
    assert fresh.status is md.MetricDisclosureStatus.RELEASED
    over_budget = restarted.disclose(_query(slice_id="lang.fr", epsilon=0.5))
    assert over_budget.reason_code is md.MetricDisclosureReason.PRIVACY_BUDGET_EXHAUSTED
    assert _spent(accountant)["release_count"] == 2


def test_json_lines_store_survives_restart_and_stays_value_free(tmp_path):
    path = tmp_path / "disclosure-ledger.jsonl"
    accountant = _accountant()
    aggregates = _sentinel_provider()
    first = _service(
        accountant=accountant,
        store=md.JsonLinesMetricDisclosureStore(path),
        aggregates=aggregates,
    )
    released = first.disclose(_query(SITES[:6], mechanism=THRESHOLD))
    assert released.approved

    restarted = _service(
        accountant=accountant,
        store=md.JsonLinesMetricDisclosureStore(path),
        aggregates=aggregates,
        expected_head_digest=first.head_digest,
    )
    replay = restarted.disclose(_query(SITES[:6], mechanism=THRESHOLD))
    assert replay.status is md.MetricDisclosureStatus.REPLAYED
    assert replay.to_dict()["release"] == released.to_dict()["release"]
    _assert_value_free(path.read_text(encoding="utf-8"))


# --- Overlapping queries -----------------------------------------------------


def test_overlapping_site_sets_cannot_isolate_a_small_group_of_sites():
    accountant = _accountant(epsilon=10.0)
    store = md.InMemoryMetricDisclosureStore()
    service = _service(accountant=accountant, store=store)
    outcomes = [
        service.disclose(_query(SITES[:3])),
        # Adding one site would let {site 3} be differenced out.
        service.disclose(_query(SITES[:4])),
        # Dropping one site isolates it just the same.
        service.disclose(_query(SITES[:2] + SITES[3:5])),
        # Three new sites form a cell large enough to release.
        service.disclose(_query(SITES[:6])),
        # Five sites split {3, 4, 5} into {3, 4} and {5}.
        service.disclose(_query(SITES[:5])),
        # The same split holds whatever the mechanism.
        service.disclose(_query(SITES[:5], mechanism=THRESHOLD)),
        # Other subjects, metrics and slices are separate quantities.
        service.disclose(_query(SITES[:4], slice_id="lang.de")),
    ]
    assert _codes(outcomes) == [
        "released",
        "overlapping_site_sets",
        "overlapping_site_sets",
        "released",
        "overlapping_site_sets",
        "overlapping_site_sets",
        "released",
    ]
    assert _spent(accountant)["release_count"] == 3
    assert len(store.load()) == 3
    assert all(
        outcome.release is None and outcome.receipt is None
        for outcome in outcomes
        if not outcome.approved
    )


def test_overlap_cells_must_reach_the_minimum_group_size():
    small = _aggregate(SITES[3], count=2)
    service = _service(
        policy=_policy(minimum_sites=1),
        aggregates=_provider(small),
        accountant=_accountant(epsilon=10.0),
    )
    assert service.disclose(_query(SITES[:3])).approved
    # Site 3 alone has fewer contributors than the minimum group.
    refused = service.disclose(_query(SITES[:4]))
    assert refused.reason_code is md.MetricDisclosureReason.OVERLAPPING_SITE_SETS
    # A large site may join, because its cell is a releasable group itself.
    assert service.disclose(_query((*SITES[:3], SITES[4]))).approved


def test_changed_population_is_a_new_element_and_cannot_be_differenced():
    store = md.InMemoryMetricDisclosureStore()
    accountant = _accountant(epsilon=10.0)
    first = _service(store=store, accountant=accountant)
    assert first.disclose(_query()).approved

    recommitted = _aggregate(SITES[0], population=_digest("recommitted-holdout"))
    second = _service(
        store=store,
        accountant=accountant,
        aggregates=_provider(recommitted),
        expected_head_digest=first.head_digest,
    )
    decision = second.disclose(_query())
    # Not a replay: the population changed, and the change would be isolable.
    assert decision.reason_code is md.MetricDisclosureReason.OVERLAPPING_SITE_SETS


def test_new_parameters_on_the_same_sites_are_fresh_accounted_releases():
    accountant = _accountant()
    service = _service(accountant=accountant)
    decisions = [
        service.disclose(_query(epsilon=0.5)),
        service.disclose(_query(epsilon=0.25)),
        service.disclose(_query(mechanism=GAUSSIAN, epsilon=0.5, delta=1e-6)),
        service.disclose(_query(mechanism=THRESHOLD)),
    ]
    assert _codes(decisions) == ["released"] * 4
    assert len({decision.query_digest for decision in decisions}) == 4
    spent = _spent(accountant)
    assert spent["release_count"] == 3
    assert spent["spent_epsilon"] == pytest.approx(1.25)
    assert spent["spent_delta"] == pytest.approx(1e-6)
    assert service.summary()["accounted_epsilon"] == pytest.approx(1.25)


# --- Small-cell suppression --------------------------------------------------


def test_small_pooled_group_is_suppressed_without_spending_privacy_budget():
    tiny = [_aggregate(site, count=1) for site in SITES[:3]]
    accountant = _accountant()
    service = _service(aggregates=_provider(*tiny), accountant=accountant)
    decision = service.disclose(_query())

    assert decision.status is md.MetricDisclosureStatus.RELEASED
    assert decision.reason_code is md.MetricDisclosureReason.SUPPRESSED_SMALL_GROUP
    release = decision.release.to_dict()
    assert release["aggregate_value"] is None
    assert release["participant_count_band"] == "suppressed"
    receipt = decision.receipt.to_dict()
    assert receipt["disclosure_control"] == "metadata_suppression"
    assert receipt["formal_privacy_claim"] is None
    assert receipt["epsilon"] is None and receipt["delta"] is None
    assert receipt["suppressed"] is True
    assert CONTEXT not in accountant.render_counts_only()["contexts"] or (
        _spent(accountant)["release_count"] == 0
    )
    assert service.disclose(_query()).status is md.MetricDisclosureStatus.REPLAYED


def test_query_cannot_lower_the_minimum_group_below_policy():
    service = _service(policy=_policy(minimum_group_size=10))
    decision = service.disclose(_query(minimum_group_size=5))
    assert decision.reason_code is md.MetricDisclosureReason.MINIMUM_GROUP_BELOW_POLICY


# --- Fail-closed paths -------------------------------------------------------


def test_budget_exhaustion_fails_closed_while_replays_continue():
    accountant = _accountant(epsilon=1.0)
    service = _service(accountant=accountant)
    first = service.disclose(_query(epsilon=0.5))
    second = service.disclose(_query(slice_id="lang.de", epsilon=0.5))
    third = service.disclose(_query(slice_id="lang.fr", epsilon=0.5))
    assert _codes([first, second, third]) == [
        "released",
        "released",
        "privacy_budget_exhausted",
    ]
    assert service.disclose(_query(epsilon=0.5)).release.to_dict() == (
        first.release.to_dict()
    )

    limited = _service(policy=_policy(max_releases=2))
    codes = _codes(
        limited.disclose(_query(mechanism=THRESHOLD, slice_id=slice_id))
        for slice_id in ("all", "lang.de", "lang.fr")
    )
    assert codes == ["released", "released", "query_budget_exhausted"]
    assert limited.summary()["remaining_releases"] == 0


def test_restart_with_a_fresh_accountant_fails_closed():
    store = md.InMemoryMetricDisclosureStore()
    first = _service(store=store)
    assert first.disclose(_query()).approved

    restarted = _service(store=store, accountant=_accountant())
    assert restarted.failure_code == "accountant_state_mismatch"
    for query in (_query(), _query(slice_id="lang.de"), _query(mechanism=THRESHOLD)):
        decision = restarted.disclose(query)
        assert decision.reason_code is (
            md.MetricDisclosureReason.ACCOUNTANT_STATE_MISMATCH
        )
        assert decision.release is None
    assert restarted.summary()["failure_code"] == "accountant_state_mismatch"
    # Missing the accountant entirely is the same mismatch.
    assert _service(store=store, accountant=None).failure_code == (
        "accountant_state_mismatch"
    )


def test_restart_with_a_lost_or_rolled_back_ledger_fails_closed(subtests):
    accountant = _accountant(epsilon=10.0)
    store = md.InMemoryMetricDisclosureStore()
    service = _service(store=store, accountant=accountant)
    service.disclose(_query(mechanism=THRESHOLD))
    service.disclose(_query(mechanism=THRESHOLD, slice_id="lang.de"))
    head = service.head_digest
    truncated = md.InMemoryMetricDisclosureStore()
    truncated.append(store.load()[0])

    for name, candidate_store, expected_head in [
        ("lost", md.InMemoryMetricDisclosureStore(), head),
        ("rolled_back", truncated, head),
        ("unexpected", store, md.METRIC_DISCLOSURE_GENESIS_DIGEST),
    ]:
        with subtests.test(case=name):
            restarted = _service(
                store=candidate_store,
                accountant=accountant,
                expected_head_digest=expected_head,
            )
            assert restarted.failure_code == "ledger_head_mismatch"
            assert (
                restarted.disclose(_query(mechanism=THRESHOLD)).reason_code
                is md.MetricDisclosureReason.LEDGER_HEAD_MISMATCH
            )


def test_tampered_or_extended_ledger_entries_fail_closed(subtests, tmp_path):
    store = md.InMemoryMetricDisclosureStore()
    service = _service(store=store, accountant=None)
    service.disclose(_query(mechanism=THRESHOLD))
    entry = store.load()[0]

    def restart_with(payload: dict[str, Any]):
        tampered = md.InMemoryMetricDisclosureStore()
        tampered.append(payload)
        return _service(store=tampered, accountant=None)

    altered_value = json.loads(json.dumps(entry))
    altered_value["release"]["aggregate_value"] = 0.1
    with subtests.test(case="altered_value"):
        assert restart_with(altered_value).failure_code == "ledger_unverified"
    claimed = json.loads(json.dumps(entry))
    claimed["formal_privacy_claim"] = "differential_privacy"
    # Re-seal the digest so only the claim rule can reject the entry.
    claimed["entry_digest"] = md._digest(
        "ledger_entry", {k: v for k, v in claimed.items() if k != "entry_digest"}
    )
    with subtests.test(case="unsupported_claim"):
        assert restart_with(claimed).failure_code == "ledger_unverified"
    for case in FORBIDDEN_FIELD_CASES:
        with subtests.test(field=case.field):
            injected = {**json.loads(json.dumps(entry)), case.field: case.value}
            restarted = restart_with(injected)
            assert restarted.failure_code == "ledger_unverified"
            if case.marker is not None:
                assert case.marker not in json.dumps(restarted.summary())

    path = tmp_path / "ledger.jsonl"
    path.write_text("{not json\n", encoding="utf-8")
    with subtests.test(case="unreadable_file"):
        restarted = _service(
            store=md.JsonLinesMetricDisclosureStore(path), accountant=None
        )
        assert restarted.failure_code == "ledger_unverified"


def test_missing_mechanism_evidence_fails_closed():
    unclipped = _aggregate(SITES[1], evidence=None)
    accountant = _accountant()
    service = _service(aggregates=_provider(unclipped), accountant=accountant)
    for mechanism, epsilon, delta in ((LAPLACE, 0.5, 0.0), (GAUSSIAN, 0.5, 1e-6)):
        decision = service.disclose(
            _query(mechanism=mechanism, epsilon=epsilon, delta=delta)
        )
        assert decision.reason_code is (
            md.MetricDisclosureReason.MECHANISM_EVIDENCE_MISSING
        )
    assert CONTEXT not in accountant.render_counts_only()["contexts"] or (
        _spent(accountant)["release_count"] == 0
    )
    # Metadata suppression adds no noise, so it needs no clipping evidence.
    assert service.disclose(_query(mechanism=THRESHOLD)).approved


def test_mixed_privacy_units_fail_closed():
    encounter = _aggregate(SITES[2], unit=md.DisclosurePrivacyUnit.ENCOUNTER)
    service = _service(aggregates=_provider(encounter))
    for mechanism in (LAPLACE, THRESHOLD):
        assert (
            service.disclose(_query(mechanism=mechanism)).reason_code
            is md.MetricDisclosureReason.MIXED_PRIVACY_UNITS
        )

    store = md.InMemoryMetricDisclosureStore()
    _service(store=store, accountant=None).disclose(_query(mechanism=THRESHOLD))
    changed_unit = _service(
        store=store,
        accountant=None,
        policy=_policy(privacy_unit=md.DisclosurePrivacyUnit.ENCOUNTER),
    )
    assert changed_unit.failure_code == "ledger_unverified"


def test_ledger_write_failure_fails_closed():
    class FailingStore(md.InMemoryMetricDisclosureStore):
        def append(self, entry):
            raise OSError("synthetic disk failure")

    store = FailingStore()
    accountant = _accountant()
    service = _service(store=store, accountant=accountant)
    decision = service.disclose(_query())
    assert decision.reason_code is md.MetricDisclosureReason.LEDGER_WRITE_FAILED
    assert decision.release is None
    assert service.failure_code == "ledger_write_failed"
    assert service.disclose(_query(slice_id="lang.de")).reason_code is (
        md.MetricDisclosureReason.LEDGER_WRITE_FAILED
    )
    # The accountant was charged but nothing was recorded, so a restart
    # refuses until an operator reconciles the two.
    assert _service(store=store, accountant=accountant).failure_code == (
        "accountant_state_mismatch"
    )


def test_admission_refusals_are_deterministic_reason_codes(subtests):
    absent = md.InMemorySiteAggregates([_aggregate(site) for site in SITES[:2]])
    wide = _aggregate(SITES[1], upper=0.9)
    cases = [
        ("count_metric", {}, {"metric_kind": FederatedMetricKind.COUNT}),
        ("mechanism_off", {"policy": _policy(allowed_mechanisms={LAPLACE})}, None),
        ("mechanism_version", {}, {"privacy_mechanism_version": "v2"}),
        ("too_few_sites", {}, {"site_digests": SITES[:2]}),
        ("missing_site", {"aggregates": absent}, {}),
        ("mismatched_bounds", {"aggregates": _provider(wide)}, {}),
        ("no_accountant", {"accountant": None}, {}),
        ("unknown_context", {"accountant": PrivacyBudgetLedger({})}, {}),
    ]
    expected = {
        "count_metric": "metric_kind_unsupported",
        "mechanism_off": "mechanism_not_allowed",
        "mechanism_version": "mechanism_not_allowed",
        "too_few_sites": "site_set_too_small",
        "missing_site": "site_aggregate_missing",
        "mismatched_bounds": "site_aggregate_mismatch",
        "no_accountant": "accountant_unavailable",
        "unknown_context": "accountant_unavailable",
    }
    for name, service_kwargs, query_overrides in cases:
        with subtests.test(case=name):
            service = _service(**service_kwargs)
            if query_overrides is None:
                query = _query(mechanism=THRESHOLD)
            else:
                query = replace(_query(), **query_overrides)
            first = service.disclose(query)
            again = service.disclose(query)
            assert first.reason_code.value == expected[name]
            assert again.to_dict() == first.to_dict()
            assert service.summary()["fresh_release_count"] == 0


# --- Receipts and claims -----------------------------------------------------


def test_receipts_distinguish_private_release_from_metadata_suppression():
    production = _service(seed=None).disclose(_query())
    receipt = production.receipt.to_dict()
    assert receipt["disclosure_control"] == "private_aggregate_release"
    assert receipt["formal_privacy_claim"] == "differential_privacy"
    assert receipt["epsilon"] == 0.5 and receipt["delta"] == 0.0
    assert receipt["accountant_context"] == CONTEXT
    assert receipt["test_only"] is False
    assert "group_size_metadata_uses_exact_counts" in receipt["limitations"]
    assert "floating_point_noise" in receipt["limitations"]

    seeded = _service(seed=3).disclose(_query()).receipt.to_dict()
    assert seeded["disclosure_control"] == "private_aggregate_release"
    assert seeded["formal_privacy_claim"] is None
    assert seeded["test_only"] is True
    assert "test_only_noise_source" in seeded["limitations"]

    gaussian = (
        _service(seed=None)
        .disclose(_query(mechanism=GAUSSIAN, epsilon=1.0, delta=1e-6))
        .receipt.to_dict()
    )
    assert gaussian["formal_privacy_claim"] == "differential_privacy"
    assert gaussian["delta"] == 1e-6

    threshold = _service().disclose(_query(mechanism=THRESHOLD)).receipt.to_dict()
    assert threshold["disclosure_control"] == "metadata_suppression"
    assert threshold["formal_privacy_claim"] is None
    assert threshold["epsilon"] is None and threshold["delta"] is None
    assert threshold["accountant_context"] is None
    assert "no_formal_privacy_guarantee" in threshold["limitations"]
    assert "floating_point_noise" not in threshold["limitations"]
    for payload in (receipt, seeded, gaussian, threshold):
        assert "slice_overlap_not_audited" in payload["limitations"]
        assert payload["receipt_digest"].startswith("sha256:")


def test_threshold_release_is_the_rounded_pooled_mean():
    weighted = [
        _aggregate(SITES[0], count=10, value=0.2),
        _aggregate(SITES[1], count=30, value=0.6),
        _aggregate(SITES[2], count=60, value=0.9),
    ]
    decision = _service(aggregates=_provider(*weighted)).disclose(
        _query(mechanism=THRESHOLD)
    )
    release = decision.release.to_dict()
    assert release["aggregate_value"] == round((2 + 18 + 54) / 100, 4)
    assert release["participant_count_band"] == "fourfold_or_more"
    assert release["privacy_mechanism"] == "threshold_only"


def test_seeded_noise_is_reproducible_and_clamped():
    extreme = [_aggregate(site, value=1.0) for site in SITES[:3]]
    values = {
        _service(aggregates=_provider(*extreme), seed=11)
        .disclose(_query(epsilon=0.1))
        .release.aggregate_value
        for _ in range(3)
    }
    assert len(values) == 1
    assert 0.0 <= next(iter(values)) <= 1.0


def test_drift_clearance_is_required_when_configured():
    class Action(str, Enum):
        PROCEED = "proceed"
        HOLD = "hold"

    @dataclass(frozen=True)
    class Report:
        candidate_digest: str
        action: Action
        report_digest: str = _digest("synthetic-drift-report")

    service = _service(policy=_policy(require_drift_clearance=True))
    refusals = [
        service.disclose(_query()),
        service.disclose(_query(), drift_report=Report(SUBJECT, Action.HOLD)),
        service.disclose(_query(), drift_report=Report(OTHER_SUBJECT, Action.PROCEED)),
    ]
    assert set(_codes(refusals)) == {"drift_not_cleared"}
    cleared = service.disclose(_query(), drift_report=Report(SUBJECT, Action.PROCEED))
    assert cleared.status is md.MetricDisclosureStatus.RELEASED
    assert cleared.receipt.drift_report_digest == Report.report_digest


# --- Value-free outputs --------------------------------------------------------


def _sentinel_provider() -> md.InMemorySiteAggregates:
    return md.InMemorySiteAggregates(
        _aggregate(site, count=count, value=value)
        for site, count, value in zip(SITES, SENTINEL_COUNTS, SENTINEL_VALUES)
    )


def _lookup_key(site: str) -> dict[str, str]:
    return {
        "site_digest": site,
        "subject_digest": SUBJECT,
        "metric_id": "direct_identifier_recall",
        "slice_id": "all",
    }


def _assert_value_free(text: str) -> None:
    for value in SENTINEL_VALUES:
        assert str(value) not in text
        assert str(value)[:6] not in text
    for count in SENTINEL_COUNTS:
        assert str(count) not in text


def test_exact_site_values_and_counts_never_leave_the_service():
    store = md.InMemoryMetricDisclosureStore()
    aggregates = _sentinel_provider()
    service = _service(store=store, aggregates=aggregates)
    outputs = [
        service.disclose(_query(SITES[:6], mechanism=THRESHOLD)),
        service.disclose(_query(SITES[:6], epsilon=1.0)),
        service.disclose(_query(SITES[:4])),
        service.disclose(_query(SITES[:6], mechanism=THRESHOLD)),
    ]
    assert _codes(outputs) == [
        "released",
        "released",
        "overlapping_site_sets",
        "replayed",
    ]
    texts = [decision.to_json() for decision in outputs]
    texts.append(json.dumps(store.load()))
    texts.append(json.dumps(service.summary()))
    texts.extend(
        repr(aggregates.site_aggregate(**_lookup_key(site))) for site in SITES[:6]
    )
    with pytest.raises(md.MetricDisclosureError) as raised:
        _aggregate(
            SITES[0], value=SENTINEL_VALUES[0], count=SENTINEL_COUNTS[0], upper=0.5
        )
    texts.append(str(raised.value))
    for text in texts:
        _assert_value_free(text)


def test_value_free_scan_detects_a_planted_site_value():
    # Negative control: the scan above must be able to fail.
    for planted in (str(SENTINEL_VALUES[2]), str(SENTINEL_COUNTS[3])):
        with pytest.raises(AssertionError):
            _assert_value_free(json.dumps({"aggregate_value": planted}))


def test_invalid_inputs_raise_value_free_errors(subtests):
    secret = "sha256:not-a-real-digest-with-placeholder-site-id"
    cases = [
        ("query_digest", lambda: _query(subject_digest=secret), "invalid_query"),
        ("query_sites", lambda: _query((secret, *SITES[:2])), "invalid_query"),
        (
            "threshold_epsilon",
            lambda: replace(_query(mechanism=THRESHOLD), epsilon=0.5),
            "invalid_query",
        ),
        ("laplace_delta", lambda: _query(delta=0.1), "invalid_query"),
        ("gaussian_delta", lambda: _query(mechanism=GAUSSIAN), "invalid_query"),
        ("policy_sites", lambda: _policy(minimum_sites=0), "invalid_policy"),
        ("policy_context", lambda: _policy(budget_context=secret), "invalid_policy"),
        (
            "aggregate_digest",
            lambda: _aggregate(secret),
            "invalid_site_aggregate",
        ),
        ("head_digest", lambda: _service(expected_head_digest=secret), None),
    ]
    for name, build, code in cases:
        with subtests.test(case=name):
            with pytest.raises(md.MetricDisclosureError) as raised:
                build()
            if code is not None:
                assert raised.value.code == code
            assert "placeholder" not in str(raised.value)
    with pytest.raises(md.MetricDisclosureError):
        _service().disclose(_query().to_dict())  # type: ignore[arg-type]


def test_disclosure_error_is_rooted_and_keeps_its_code():
    from openmed.core.errors import OpenMedError

    error = md.MetricDisclosureError("invalid_query", "invalid query fields")
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.code == "invalid_query"
    assert error.to_dict()["code"] == "invalid_query"
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is md.MetricDisclosureError
    assert (restored.code, str(restored)) == (error.code, str(error))


def test_query_round_trips_through_its_closed_mapping():
    query = _query(mechanism=GAUSSIAN, epsilon=1, delta=1e-6)
    restored = md.MetricDisclosureQuery.from_dict(query.to_dict())
    assert restored == query
    assert restored.digest == query.digest
    assert _query(epsilon=1).digest == _query(epsilon=1.0).digest
    with pytest.raises(md.MetricDisclosureError):
        md.MetricDisclosureQuery.from_dict({**query.to_dict(), "site_id": "x"})


# --- Stability marker ------------------------------------------------------------


def test_import_is_silent_and_first_construction_warns_once():
    name = "openmed.training.federated.metric_disclosure"
    original = sys.modules.pop(name)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            module = importlib.import_module(name)
    finally:
        sys.modules[name] = original
    assert not [item for item in caught if item.category is OpenMedExperimentalWarning]
    assert module.__openmed_stability__["level"] == "experimental"
    _reset_experimental_warnings()
    try:
        with pytest.warns(OpenMedExperimentalWarning, match="private_learning"):
            _service()
        with warnings.catch_warnings(record=True) as again:
            warnings.simplefilter("always")
            _service()
        assert not again
    finally:
        _reset_experimental_warnings()


class _ComposingAccountant:
    """Accountant double whose spend is not the sum of its charges."""

    def __init__(self, charges=(), *, digest_override: Any = "computed") -> None:
        self.charges = list(charges)
        self.digest_override = digest_override

    def check(self, context: str, epsilon: float, delta: float) -> Any:
        return type("Decision", (), {"allowed": True})()

    def record_release(self, context: str, epsilon: float, delta: float) -> None:
        self.charges.append((float(epsilon), float(delta)))

    def render_counts_only(self) -> dict[str, Any]:
        digest = (
            md.disclosure_charges_digest(self.charges)
            if self.digest_override == "computed"
            else self.digest_override
        )
        context = {
            "release_count": len(self.charges),
            # Composed spend: deliberately not the per-release sum.
            "spent_epsilon": 0.1 * len(self.charges),
            "spent_delta": 1e-6 if self.charges else 0.0,
        }
        if digest is not None:
            context["charges_digest"] = digest
        return {"contexts": {CONTEXT: context}}


def test_composing_accountant_is_reconciled_by_charges_not_sums():
    store = md.InMemoryMetricDisclosureStore()
    accountant = _ComposingAccountant()
    first = _service(store=store, accountant=accountant)
    assert first.disclose(_query(epsilon=0.5)).approved
    assert first.disclose(_query(slice_id="lang.de", epsilon=0.25)).approved
    head = first.head_digest

    restarted = _service(
        store=store,
        accountant=_ComposingAccountant(accountant.charges),
        expected_head_digest=head,
    )
    assert restarted.failure_code is None
    assert restarted.disclose(_query(slice_id="lang.fr", epsilon=0.5)).approved


@pytest.mark.parametrize(
    "charges, digest",
    [
        ("dropped", "computed"),
        ("altered", "computed"),
        ("same", "sha256:" + "0" * 64),
        ("same", "not-a-digest"),
        ("same", None),
    ],
)
def test_composing_accountant_that_disagrees_fails_closed(charges, digest):
    store = md.InMemoryMetricDisclosureStore()
    accountant = _ComposingAccountant()
    first = _service(store=store, accountant=accountant)
    assert first.disclose(_query(epsilon=0.5)).approved
    assert first.disclose(_query(slice_id="lang.de", epsilon=0.25)).approved
    recorded = list(accountant.charges)
    if charges == "dropped":
        # Lose the second charge and record another one instead: the count
        # still matches, the charges do not.
        recorded = [recorded[0], (0.75, 0.0)]
    elif charges == "altered":
        recorded = [recorded[0], (recorded[1][0] * 2, recorded[1][1])]

    restarted = _service(
        store=store, accountant=_ComposingAccountant(recorded, digest_override=digest)
    )

    # Without a charges digest the summed check applies, and the composed
    # spend does not match the per-release sum either.
    assert restarted.failure_code == "accountant_state_mismatch"


def test_charges_digest_is_order_sensitive_and_validates_pairs():
    first = md.disclosure_charges_digest([(0.5, 0.0), (0.25, 1e-6)])
    assert first == md.disclosure_charges_digest([(0.5, 0), (0.25, 1e-6)])
    assert first != md.disclosure_charges_digest([(0.25, 1e-6), (0.5, 0.0)])
    assert md.disclosure_charges_digest([]).startswith("sha256:")
    for bad in ([(float("nan"), 0.0)], [(0.5,)], [[0.5, 0.0]], [(True, 0.0)]):
        with pytest.raises(md.MetricDisclosureError) as caught:
            md.disclosure_charges_digest(bad)
        assert caught.value.code == "invalid_charge"
