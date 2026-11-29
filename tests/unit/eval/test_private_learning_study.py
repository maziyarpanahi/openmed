"""Pre-registration tooling for the clinical differential-privacy utility study."""

from __future__ import annotations

import copy
import json
import math
import random
import re
from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from openmed.eval.suites.private_learning import (
    COMPARISON_PAIRED_BOOTSTRAP,
    INTERVAL_DOCUMENT_BOOTSTRAP,
    SAFETY_ENDPOINTS,
    BudgetStatus,
    GateOutcome,
    PairedComparisonResult,
    PrivateLearningProtocolError,
    RegisteredProtocol,
    StudyEndpoint,
    StudyResult,
    assess_private_learning_study,
    binomial_study_result,
    clopper_pearson_bounds,
    compare_paired_documents,
    document_bootstrap_interval,
    holm_rejections,
    load_registered_protocol,
    paired_document_bootstrap,
    plan_study_runs,
    protocol_digest,
    register_protocol,
    supersede_protocol,
    validate_protocol,
)
from tests.fixtures.private_learning_forbidden import (
    FORBIDDEN_FIELD_CASES,
    ForbiddenFieldCase,
)

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_PATH = ROOT / "docs" / "evaluation" / "private-learning-protocol.json"
MARKER = "placeholder-injected-value"
DIGEST = "sha256:" + "a" * 64
LANGUAGES = ("de", "en", "es", "fr", "hi", "pt", "zh")


@pytest.fixture(scope="module")
def document() -> dict[str, Any]:
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def registered() -> RegisteredProtocol:
    return load_registered_protocol(PROTOCOL_PATH)


def _protocol(document: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(document["protocol"])


def _rejected(protocol: dict[str, Any]) -> PrivateLearningProtocolError:
    with pytest.raises(PrivateLearningProtocolError) as error:
        validate_protocol(protocol)
    assert MARKER not in str(error.value)
    return error.value


def test_committed_protocol_matches_its_registered_digest(
    document: dict[str, Any], registered: RegisteredProtocol
) -> None:
    assert registered.protocol_digest == document["registration"]["protocol_digest"]
    assert registered.protocol_digest == protocol_digest(document["protocol"])
    assert registered.protocol_id == "openmed-dp-utility-study"
    assert registered.supersedes is None
    assert registered.candidate_band_ids == ("eps-1", "eps-3", "eps-8")
    assert registered.reference_band_id == "non-private"
    assert registered.protocol["ga_target"] == "7.0"
    assert json.loads(registered.to_json()) == document


def test_committed_protocol_bundles_and_names_no_restricted_data(
    document: dict[str, Any],
) -> None:
    text = PROTOCOL_PATH.read_text(encoding="utf-8").lower()
    for token in ("mimic", "i2b2", "n2c2", "physionet", "umls", "snomed", "http"):
        assert token not in text
    kinds = {item["kind"] for item in document["protocol"]["datasets"]}
    assert kinds <= {"synthetic", "user_supplied"}
    assert document["protocol"]["data_policy"]["restricted_data_committed"] is False
    assert all(
        profile["network"] == "none" for profile in document["protocol"]["profiles"]
    )


def test_committed_protocol_preregisters_every_required_element(
    document: dict[str, Any],
) -> None:
    protocol = document["protocol"]
    families = {item["endpoint"] for item in protocol["endpoints"]}
    assert families == {endpoint.value for endpoint in StudyEndpoint}
    gate_families = {
        next(e["endpoint"] for e in protocol["endpoints"] if e["metric_id"] == m)
        for m in (gate["metric_id"] for gate in protocol["gates"])
    }
    assert gate_families == families
    assert {s["slice_id"] for s in protocol["slices"]} >= {
        f"lang-{code}" for code in LANGUAGES
    }
    assert any(s["dimension"] == "fairness" for s in protocol["slices"])
    assert protocol["accounting"]["assumptions"]
    assert protocol["seeds"] and protocol["stopping_rules"] and protocol["hypotheses"]


@pytest.mark.parametrize(
    "path",
    [
        ("gates", 0, "threshold"),
        ("privacy_bands", 0, "epsilon"),
        ("seeds", 0),
        ("stopping_rules", 2, "threshold"),
        ("analysis_plan", "confidence_level"),
        ("minimum_slice_size",),
    ],
)
def test_any_edit_after_registration_is_refused(
    document: dict[str, Any], path: tuple[Any, ...]
) -> None:
    edited = copy.deepcopy(document)
    target = edited["protocol"]
    for key in path[:-1]:
        target = target[key]
    original = target[path[-1]]
    target[path[-1]] = original + 1 if type(original) is int else original / 2

    with pytest.raises(PrivateLearningProtocolError) as error:
        load_registered_protocol(edited)

    assert error.value.code == "protocol_modified_after_registration"
    assert str(original) not in str(error.value)


def test_registered_protocol_content_cannot_be_mutated(
    registered: RegisteredProtocol,
) -> None:
    with pytest.raises(TypeError):
        registered.protocol["gates"][0]["threshold"] = 0.0  # type: ignore[index]
    with pytest.raises((TypeError, AttributeError)):
        registered.protocol["seeds"].append(1)  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        registered.protocol_digest = DIGEST  # type: ignore[misc]


def test_changes_require_a_new_superseding_version(
    document: dict[str, Any], registered: RegisteredProtocol
) -> None:
    amended = _protocol(document)
    amended["protocol_version"] = "1.1.0"
    amended["gates"][0]["threshold"] = 0.96

    successor = supersede_protocol(registered, amended, registered_on="2026-12-01")

    assert successor.supersedes == registered.protocol_digest
    assert successor.protocol_digest != registered.protocol_digest
    assert load_registered_protocol(PROTOCOL_PATH) == registered

    same_version = _protocol(document)
    same_version["gates"][0]["threshold"] = 0.96
    with pytest.raises(PrivateLearningProtocolError) as error:
        supersede_protocol(registered, same_version, registered_on="2026-12-01")
    assert error.value.code == "protocol_version_not_raised"

    renamed = copy.deepcopy(amended)
    renamed["protocol_id"] = "another-study"
    with pytest.raises(PrivateLearningProtocolError) as error:
        supersede_protocol(registered, renamed, registered_on="2026-12-01")
    assert error.value.code == "protocol_id_changed"

    with pytest.raises(PrivateLearningProtocolError) as error:
        supersede_protocol(registered, amended, registered_on="2026-01-01")
    assert error.value.code == "registration_predates_previous"


def _edit(protocol: dict[str, Any], change: str) -> None:
    if change == "restricted_dataset":
        protocol["datasets"][0]["dataset_id"] = "mimic-iv-notes"
    elif change == "restricted_description":
        protocol["datasets"][1]["description"] = "Notes from the n2c2 2014 corpus."
    elif change == "download_location":
        protocol["datasets"][0]["url"] = f"https://{MARKER}.invalid/data"
    elif change == "external_generator":
        protocol["datasets"][0]["generator"] = f"{MARKER}.generator"
    elif change == "network_profile":
        protocol["profiles"][0]["network"] = MARKER
    elif change == "restricted_policy":
        protocol["data_policy"]["restricted_data_committed"] = True
    elif change == "missing_family":
        protocol["endpoints"] = [
            e for e in protocol["endpoints"] if e["endpoint"] != "memorization"
        ]
    elif change == "missing_gate_family":
        protocol["gates"] = [
            g for g in protocol["gates"] if g["metric_id"] != "cross_site_degradation"
        ]
    elif change == "utility_gate_as_safety":
        protocol["gates"][-1]["kind"] = "safety"
    elif change == "safety_gate_as_utility":
        protocol["gates"][0]["kind"] = "utility"
    elif change == "second_reference":
        protocol["privacy_bands"][0] = {
            "band_id": "eps-1",
            "role": "reference",
            "epsilon": None,
            "delta": None,
        }
    elif change == "unknown_slice":
        protocol["gates"][0]["slices"] = [MARKER]
    elif change == "unregistered_seed":
        protocol["profiles"][0]["seeds"] = [999]
    elif change == "extra_field":
        protocol["patient_count"] = 7
    elif change == "descriptive_with_margin":
        protocol["hypotheses"][3]["margin"] = 0.1
    elif change == "gate_margin_mismatch":
        protocol["gates"][1]["margin"] = 0.02
    elif change == "hypothesis_without_gate":
        protocol["gates"] = [
            g for g in protocol["gates"] if g["gate_id"] != "G7-name-script-recall"
        ]
    elif change == "unregistered_hypothesis":
        protocol["gates"][1]["hypothesis_id"] = "H9-unregistered"
    elif change == "unsupported_multiplicity":
        protocol["analysis_plan"]["multiplicity"] = "bonferroni"
    elif change == "paired_gate_wrong_bound":
        protocol["gates"][-1]["bound"] = "upper"
    elif change == "absolute_gate_with_hypothesis":
        protocol["gates"][0]["hypothesis_id"] = "H1-direct-id-recall"
    elif change == "unknown_interval_method":
        protocol["endpoints"][0]["interval_method"] = "wald"
    elif change == "superiority_hypothesis":
        protocol["hypotheses"][0]["comparison"] = "superiority"
    elif change == "too_few_resamples":
        protocol["analysis_plan"]["resamples"] = 100
        protocol["hypotheses"][0]["alpha"] = 0.005


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("restricted_dataset", "restricted_corpus_named"),
        ("restricted_description", "restricted_corpus_named"),
        ("download_location", "invalid_fields"),
        ("external_generator", "generator_not_bundled"),
        ("network_profile", "profile_requires_network"),
        ("restricted_policy", "data_policy_not_local"),
        ("missing_family", "endpoint_family_missing"),
        ("missing_gate_family", "gate_family_missing"),
        ("utility_gate_as_safety", "invalid_gate_kind"),
        ("safety_gate_as_utility", "invalid_gate_kind"),
        ("second_reference", "invalid_band_set"),
        ("unknown_slice", "unregistered_reference"),
        ("unregistered_seed", "unregistered_reference"),
        ("extra_field", "invalid_fields"),
        ("descriptive_with_margin", "unexpected_test"),
        ("gate_margin_mismatch", "hypothesis_mismatch"),
        ("hypothesis_without_gate", "hypothesis_without_gate"),
        ("unregistered_hypothesis", "hypothesis_not_registered"),
        ("unsupported_multiplicity", "unsupported_multiplicity"),
        ("paired_gate_wrong_bound", "invalid_bound"),
        ("absolute_gate_with_hypothesis", "invalid_threshold"),
        ("unknown_interval_method", "invalid_interval_method"),
        ("superiority_hypothesis", "unsupported_comparison"),
        ("too_few_resamples", "too_few_resamples"),
    ],
)
def test_protocol_validation_rejects_unsafe_or_incomplete_designs(
    document: dict[str, Any], change: str, code: str
) -> None:
    protocol = _protocol(document)
    _edit(protocol, change)

    error = _rejected(protocol)

    assert error.code == code
    assert re.fullmatch(r"protocol[a-z0-9_.]*", error.location)


def test_run_plan_is_complete_ordered_and_deterministic(
    registered: RegisteredProtocol,
) -> None:
    runs = plan_study_runs(registered, "synthetic-local")

    assert len(runs) == 1 * 1 * 4 * 5
    assert len({run.run_id for run in runs}) == len(runs)
    assert runs == plan_study_runs(registered, "synthetic-local")
    assert [run.band_id for run in runs[::5]] == [
        "eps-1",
        "eps-3",
        "eps-8",
        "non-private",
    ]
    assert {run.dataset_id for run in plan_study_runs(registered, "site-sealed")} == {
        "site-sealed-holdout"
    }
    with pytest.raises(PrivateLearningProtocolError) as error:
        plan_study_runs(registered, "unknown-profile")
    assert error.value.code == "profile_not_registered"


BOOTSTRAP = {
    "direct_identifier_recall": (0.975, 0.98, 0.985),
    "cross_site_degradation": (0.0, 0.005, 0.01),
    "language_direct_identifier_recall": (0.965, 0.97, 0.975),
    "clinical_utility_f1": (0.845, 0.85, 0.855),
}
EXACT = {"critical_leakage_rate": 0, "canary_exposure_rate": 0}
EXACT_UNITS = 10_000
SLICES = {
    "direct_identifier_recall": (
        "all",
        "fair-latin-script-names",
        "fair-other-script-names",
    ),
    "language_direct_identifier_recall": tuple(f"lang-{c}" for c in LANGUAGES),
}
PROVENANCE = {
    "profile_id": "synthetic-local",
    "seeds": (11, 23, 47, 89, 131),
    "configuration_digest": "sha256:" + "1" * 64,
    "model_digest": "sha256:" + "2" * 64,
    "data_digest": "sha256:" + "3" * 64,
    "harness_digest": "sha256:" + "4" * 64,
    "limitation_ids": ("L1-synthetic-shift", "L4-no-universal-budget"),
}
PASSING_P = 1 / 2001
FAILING_P = 1000 / 2001


def _result(
    registered: RegisteredProtocol,
    band_id: str,
    metric_id: str,
    slice_id: str,
    interval: tuple[float, float, float],
    **overrides: Any,
) -> StudyResult:
    lower, estimate, upper = interval
    values: dict[str, Any] = {
        "protocol_digest": registered.protocol_digest,
        "band_id": band_id,
        "metric_id": metric_id,
        "slice_id": slice_id,
        "estimate": estimate,
        "lower_bound": lower,
        "upper_bound": upper,
        "confidence_level": 0.95,
        "slice_size": 400,
        "interval_method": INTERVAL_DOCUMENT_BOOTSTRAP,
        **PROVENANCE,
    }
    values.update(overrides)
    return StudyResult(**values)


def _exact(
    registered: RegisteredProtocol,
    band_id: str,
    metric_id: str,
    events: int,
    units: int = EXACT_UNITS,
) -> StudyResult:
    return binomial_study_result(
        registered,
        events=events,
        units=units,
        protocol_digest=registered.protocol_digest,
        band_id=band_id,
        metric_id=metric_id,
        slice_id="all",
        **PROVENANCE,
    )


def _comparison(
    registered: RegisteredProtocol,
    band_id: str,
    gate_id: str,
    slice_id: str,
    p_value: float = PASSING_P,
    **overrides: Any,
) -> PairedComparisonResult:
    gate = registered.gate(gate_id)
    clears = p_value <= registered.gate_alpha(gate_id)
    values: dict[str, Any] = {
        "protocol_digest": registered.protocol_digest,
        "profile_id": "synthetic-local",
        "band_id": band_id,
        "reference_band_id": registered.reference_band_id,
        "gate_id": gate_id,
        "metric_id": gate["metric_id"],
        "slice_id": slice_id,
        "side": gate["bound"],
        "difference": 0.0 if clears else -0.04,
        "bound": -gate["margin"] / 2 if clears else -gate["margin"] - 0.03,
        "p_value": p_value,
        "margin": gate["margin"],
        "alpha": registered.gate_alpha(gate_id),
        "method": COMPARISON_PAIRED_BOOTSTRAP,
        "resamples": registered.resamples,
        "bootstrap_seed": registered.bootstrap_seed,
        "slice_size": 400,
        "seeds": PROVENANCE["seeds"],
        "configuration_digest": PROVENANCE["configuration_digest"],
        "model_digest": PROVENANCE["model_digest"],
        "reference_model_digest": "sha256:" + "5" * 64,
        "data_digest": PROVENANCE["data_digest"],
        "harness_digest": PROVENANCE["harness_digest"],
        "limitation_ids": PROVENANCE["limitation_ids"],
    }
    values.update(overrides)
    return PairedComparisonResult(**values)


def _paired_gates(registered: RegisteredProtocol) -> list[Mapping[str, Any]]:
    return [
        gate
        for gate in registered.protocol["gates"]
        if gate["comparison"] == "paired_non_inferiority"
    ]


def _results(
    registered: RegisteredProtocol,
    overrides: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    *,
    events: dict[tuple[str, str], int] | None = None,
    p_values: dict[tuple[str, str], float] | None = None,
    skip: frozenset[tuple[str, str, str]] = frozenset(),
) -> list[StudyResult | PairedComparisonResult]:
    overrides = overrides or {}
    events = events or {}
    p_values = p_values or {}
    results: list[StudyResult | PairedComparisonResult] = []
    for band_id in (*registered.candidate_band_ids, registered.reference_band_id):
        for metric_id, interval in BOOTSTRAP.items():
            for slice_id in SLICES.get(metric_id, ("all",)):
                if (band_id, metric_id, slice_id) in skip:
                    continue
                chosen = overrides.get((band_id, metric_id), interval)
                if slice_id != "all":
                    chosen = interval
                results.append(
                    _result(registered, band_id, metric_id, slice_id, chosen)
                )
        for metric_id, count in EXACT.items():
            results.append(
                _exact(
                    registered,
                    band_id,
                    metric_id,
                    events.get((band_id, metric_id), count),
                )
            )
    for gate in _paired_gates(registered):
        for band_id in registered.candidate_band_ids:
            for slice_id in gate["slices"]:
                if (band_id, gate["gate_id"], slice_id) in skip:
                    continue
                chosen = p_values.get((band_id, gate["gate_id"]), PASSING_P)
                results.append(
                    _comparison(registered, band_id, gate["gate_id"], slice_id, chosen)
                )
    return results


def test_budgets_are_usable_only_when_every_gate_passes(
    registered: RegisteredProtocol,
) -> None:
    results = _results(
        registered,
        {("eps-1", "direct_identifier_recall"): (0.85, 0.88, 0.89)},
        p_values={("eps-3", "G8-clinical-utility"): FAILING_P},
    )

    assessment = assess_private_learning_study(registered, results)

    assert assessment.usable_band_ids == ("eps-8",)
    assert assessment.band("eps-8").status is BudgetStatus.USABLE
    eps3 = assessment.band("eps-3")
    assert eps3.status is BudgetStatus.NOT_USABLE
    assert eps3.failed_gate_ids == ("G8-clinical-utility",)
    eps1 = assessment.band("eps-1")
    assert eps1.status is BudgetStatus.STOPPED
    assert eps1.stopped_by == ("S3-recall-futility",)
    assert eps1.usable is False
    assert "G1-direct-id-recall-floor" in eps1.failed_gate_ids
    assert assessment.study_stopped is False


def test_conservative_bound_decides_not_the_point_estimate(
    registered: RegisteredProtocol,
) -> None:
    results = _results(
        registered, {("eps-8", "direct_identifier_recall"): (0.94, 0.96, 0.98)}
    )

    band = assess_private_learning_study(registered, results).band("eps-8")

    assert dict(band.gate_outcomes)["G1-direct-id-recall-floor"] is GateOutcome.FAIL
    assert band.usable is False


def test_zero_events_in_fifty_documents_fail_a_rare_event_gate(
    registered: RegisteredProtocol,
) -> None:
    lower, upper = clopper_pearson_bounds(0, 50, 0.95)
    # Clopper and Pearson (1934): with no events, (1 - p)^n = alpha at 97.5%.
    assert lower == 0.0
    assert upper == pytest.approx(1 - 0.025 ** (1 / 50), abs=1e-12)
    assert 0.0711 < upper < 0.0712

    gate = registered.gate("G3-critical-leakage")
    assert gate["threshold"] == 0.001 and gate["bound"] == "upper"
    results = [
        r
        for r in _results(registered)
        if not (
            isinstance(r, StudyResult)
            and r.band_id == "eps-8"
            and r.metric_id == "critical_leakage_rate"
        )
    ]
    results.append(_exact(registered, "eps-8", "critical_leakage_rate", 0, 50))

    band = assess_private_learning_study(registered, results).band("eps-8")

    assert dict(band.gate_outcomes)["G3-critical-leakage"] is GateOutcome.FAIL
    assert band.status is BudgetStatus.NOT_USABLE
    # The same zero count over enough units passes the exact gate.
    assert clopper_pearson_bounds(0, EXACT_UNITS, 0.95)[1] < 0.001


@pytest.mark.parametrize(
    ("events", "units"),
    [(1, 10), (3, 50), (5, 10), (2, 400), (9, 10), (17, 120), (0, 7), (7, 7)],
)
def test_clopper_pearson_bounds_solve_the_exact_binomial_tails(
    events: int, units: int
) -> None:
    lower, upper = clopper_pearson_bounds(events, units, 0.95)

    def cdf(count: int, rate: float) -> float:
        p = Fraction(rate)
        return float(
            sum(
                math.comb(units, k) * p**k * (1 - p) ** (units - k)
                for k in range(count + 1)
            )
        )

    assert 0.0 <= lower <= events / units <= upper <= 1.0
    if events < units:
        assert cdf(events, upper) == pytest.approx(0.025, abs=1e-9)
    else:
        assert upper == 1.0
    if events > 0:
        assert 1 - cdf(events - 1, lower) == pytest.approx(0.025, abs=1e-9)
    else:
        assert lower == 0.0
    if events == units:
        assert lower == pytest.approx(0.025 ** (1 / units), abs=1e-12)


@pytest.mark.parametrize(
    ("events", "units", "confidence"),
    [(-1, 10, 0.95), (11, 10, 0.95), (1, 0, 0.95), (1, 10, 1.0), (True, 10, 0.95)],
)
def test_clopper_pearson_rejects_invalid_counts(
    events: Any, units: Any, confidence: float
) -> None:
    with pytest.raises(PrivateLearningProtocolError) as error:
        clopper_pearson_bounds(events, units, confidence)
    assert error.value.code in {"invalid_count", "invalid_confidence"}


def test_exact_interval_results_are_recomputed_by_the_assessment(
    registered: RegisteredProtocol,
) -> None:
    exact = _exact(registered, "eps-8", "critical_leakage_rate", 3)
    tampered = replace(exact, upper_bound=exact.upper_bound / 2)
    with pytest.raises(PrivateLearningProtocolError) as error:
        assess_private_learning_study(registered, [tampered])
    assert error.value.code == "interval_not_preregistered"

    bootstrap = replace(exact, interval_method=INTERVAL_DOCUMENT_BOOTSTRAP, events=None)
    with pytest.raises(PrivateLearningProtocolError) as error:
        assess_private_learning_study(registered, [bootstrap])
    assert error.value.code == "interval_method_not_preregistered"

    with pytest.raises(PrivateLearningProtocolError) as error:
        replace(exact, events=None)
    assert error.value.code == "invalid_count"
    with pytest.raises(PrivateLearningProtocolError) as error:
        _result(
            registered,
            "eps-8",
            "clinical_utility_f1",
            "all",
            BOOTSTRAP["clinical_utility_f1"],
            events=3,
        )
    assert error.value.code == "unexpected_count"


def _documents(
    seed: int, count: int, ids: int, miss_rate: float
) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        misses = sum(1 for _ in range(ids) if rng.random() < miss_rate)
        rows.append((ids - misses, ids))
    return rows


def test_paired_bootstrap_is_deterministic_and_its_p_value_matches_the_bound() -> None:
    candidate = _documents(1, 80, 12, 0.04)
    reference = _documents(2, 80, 12, 0.03)
    for margin in (0.0, 0.005, 0.01, 0.02, 0.05):
        for side in ("lower", "upper"):
            first = paired_document_bootstrap(
                candidate,
                reference,
                margin=margin,
                side=side,
                alpha=0.025,
                resamples=999,
                seed=20261129,
            )
            again = paired_document_bootstrap(
                candidate,
                reference,
                margin=margin,
                side=side,
                alpha=0.025,
                resamples=999,
                seed=20261129,
            )
            assert first == again
            assert (first.p_value * 1000) == pytest.approx(round(first.p_value * 1000))
            clears = first.bound > -margin if side == "lower" else first.bound < margin
            assert clears == (first.p_value <= 0.025)
    other = paired_document_bootstrap(
        candidate,
        reference,
        margin=0.01,
        side="lower",
        alpha=0.025,
        resamples=999,
        seed=7,
    )
    assert other.difference == first.difference

    with pytest.raises(PrivateLearningProtocolError) as error:
        paired_document_bootstrap(
            candidate,
            reference[:-1],
            margin=0.01,
            side="lower",
            alpha=0.025,
            resamples=999,
            seed=1,
        )
    assert error.value.code == "unpaired_documents"
    with pytest.raises(PrivateLearningProtocolError) as error:
        paired_document_bootstrap(
            [(5, 4)] * 60,
            [(4, 4)] * 60,
            margin=0.01,
            side="lower",
            alpha=0.025,
            resamples=999,
            seed=1,
        )
    assert error.value.code == "invalid_documents"


def test_non_inferiority_uses_the_paired_difference_not_the_reference_estimate(
    registered: RegisteredProtocol,
) -> None:
    # The candidate misses exactly one of 25 identifiers in every document,
    # so its own interval is tight. The reference misses 52 identifiers,
    # concentrated in four documents, so the paired difference is noisy.
    candidate = [(24, 25)] * 60
    reference = [(12, 25)] * 4 + [(25, 25)] * 56
    gate = registered.gate("G2-direct-id-recall-non-inferior")

    estimate, lower, _ = document_bootstrap_interval(
        candidate,
        confidence_level=registered.confidence_level,
        resamples=registered.resamples,
        seed=registered.bootstrap_seed,
    )
    reference_estimate = document_bootstrap_interval(
        reference,
        confidence_level=registered.confidence_level,
        resamples=registered.resamples,
        seed=registered.bootstrap_seed,
    )[0]
    # The old rule (candidate bound against the reference point estimate)
    # would have passed this band.
    assert lower >= reference_estimate - gate["margin"]

    comparison = compare_paired_documents(
        registered,
        gate_id=gate["gate_id"],
        band_id="eps-8",
        slice_id="all",
        candidate_documents=candidate,
        reference_documents=reference,
        profile_id="synthetic-local",
        seeds=PROVENANCE["seeds"],
        configuration_digest=PROVENANCE["configuration_digest"],
        model_digest=PROVENANCE["model_digest"],
        reference_model_digest="sha256:" + "5" * 64,
        data_digest=PROVENANCE["data_digest"],
        harness_digest=PROVENANCE["harness_digest"],
        limitation_ids=PROVENANCE["limitation_ids"],
    )
    assert comparison.difference == pytest.approx(estimate - reference_estimate)
    assert comparison.bound <= -gate["margin"]
    assert comparison.p_value > registered.gate_alpha(gate["gate_id"])

    results = [
        r
        for r in _results(registered)
        if not (
            isinstance(r, PairedComparisonResult)
            and r.key == ("eps-8", gate["gate_id"], "all")
        )
    ]
    results.append(comparison)
    band = assess_private_learning_study(registered, results).band("eps-8")

    assert dict(band.gate_outcomes)[gate["gate_id"]] is GateOutcome.FAIL
    assert band.status is BudgetStatus.NOT_USABLE


def test_holm_step_down_follows_the_published_procedure() -> None:
    # Holm (1979): reject while p_(j) <= alpha / (m - j + 1), then stop.
    assert holm_rejections({"a": 0.01, "b": 0.04, "c": 0.03}, 0.05) == {"a"}
    assert holm_rejections({"a": 0.01, "b": 0.02, "c": 0.04}, 0.05) == {
        "a",
        "b",
        "c",
    }
    assert holm_rejections({"a": 0.02, "b": 0.03, "c": 0.04}, 0.05) == frozenset()
    assert holm_rejections({"a": 0.01, "b": 0.01}, 0.025) == {"a", "b"}


def test_holm_adjustment_decides_the_paired_gates(
    registered: RegisteredProtocol,
) -> None:
    gate_id = "G8-clinical-utility"
    p_values = {
        ("eps-1", gate_id): 16 / 2001,
        ("eps-3", gate_id): 40 / 2001,
        ("eps-8", gate_id): 48 / 2001,
    }
    assert all(p <= registered.gate_alpha(gate_id) for p in p_values.values())

    assessment = assess_private_learning_study(
        registered, _results(registered, p_values=p_values)
    )

    outcomes = {b.band_id: dict(b.gate_outcomes)[gate_id] for b in assessment.bands}
    # 16/2001 <= 0.025/3, but 40/2001 > 0.025/2, so Holm stops after eps-1.
    assert outcomes == {
        "eps-1": GateOutcome.PASS,
        "eps-3": GateOutcome.FAIL,
        "eps-8": GateOutcome.FAIL,
    }
    assert assessment.usable_band_ids == ("eps-1",)


def test_missing_results_never_make_a_budget_usable(
    registered: RegisteredProtocol,
) -> None:
    missing_language = _results(
        registered,
        skip=frozenset({("eps-8", "G6-language-recall", "lang-hi")}),
    )
    missing_comparisons = _results(
        registered,
        skip=frozenset(
            (band, "G8-clinical-utility", "all")
            for band in registered.candidate_band_ids
        ),
    )

    first = assess_private_learning_study(registered, missing_language).band("eps-8")
    second = assess_private_learning_study(registered, missing_comparisons)

    assert first.status is BudgetStatus.INCOMPLETE
    assert first.missing_gate_ids == ("G6-language-recall",)
    assert second.usable_band_ids == ()
    assert {band.status for band in second.bands} == {BudgetStatus.INCOMPLETE}


def test_study_level_stopping_rule_stops_every_budget(
    registered: RegisteredProtocol,
) -> None:
    results = _results(registered, events={("eps-8", "canary_exposure_rate"): 1})

    assessment = assess_private_learning_study(registered, results)

    assert assessment.study_stopped is True
    assert assessment.stopping_rules_triggered == ("S2-memorization-harm",)
    assert {band.status for band in assessment.bands} == {BudgetStatus.STOPPED}


def test_endpoint_families_are_reported_separately_without_a_score(
    registered: RegisteredProtocol,
) -> None:
    assessment = assess_private_learning_study(registered, _results(registered))
    payload = assessment.to_dict()

    assert set(payload["endpoints"]) == {endpoint.value for endpoint in StudyEndpoint}
    assert set(payload["comparisons"]) == set(payload["endpoints"])
    language = payload["endpoints"]["language"]
    assert {row["slice_id"] for row in language} == {f"lang-{c}" for c in LANGUAGES}
    for rows in payload["endpoints"].values():
        for row in rows:
            for field in (
                "lower_bound",
                "upper_bound",
                "slice_size",
                "interval_method",
                "configuration_digest",
                "model_digest",
                "data_digest",
                "harness_digest",
                "limitation_ids",
            ):
                assert row[field] is not None
    for rows in payload["comparisons"].values():
        for row in rows:
            assert row["method"] == COMPARISON_PAIRED_BOOTSTRAP
            assert row["p_value"] is not None and row["bound"] is not None
    text = json.dumps(payload)
    assert "score" not in text and "overall" not in text
    assert {e.value for e in SAFETY_ENDPOINTS} == set(payload["endpoints"]) - {
        "clinical_utility"
    }


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"bootstrap_seed": 1}, "bootstrap_not_preregistered"),
        ({"resamples": 999}, "bootstrap_not_preregistered"),
        ({"margin": 0.05}, "comparison_not_preregistered"),
        ({"alpha": 0.05}, "comparison_not_preregistered"),
        ({"slice_id": "lang-de"}, "comparison_not_preregistered"),
        ({"p_value": 0.0123}, "p_value_not_on_grid"),
        ({"bound": -0.05}, "inconsistent_comparison"),
        ({"reference_band_id": "eps-1"}, "reference_not_registered"),
        ({"band_id": "non-private"}, "band_not_registered"),
        ({"gate_id": "G1-direct-id-recall-floor"}, "gate_not_paired"),
        ({"seeds": (11,)}, "seeds_not_preregistered"),
    ],
)
def test_paired_comparisons_must_follow_the_registered_procedure(
    registered: RegisteredProtocol, overrides: dict[str, Any], code: str
) -> None:
    comparison = replace(
        _comparison(registered, "eps-8", "G2-direct-id-recall-non-inferior", "all"),
        **overrides,
    )

    with pytest.raises(PrivateLearningProtocolError) as error:
        assess_private_learning_study(registered, [comparison])

    assert error.value.code == code


@pytest.mark.parametrize(
    "case", FORBIDDEN_FIELD_CASES, ids=[c.reason_code for c in FORBIDDEN_FIELD_CASES]
)
def test_comparison_parser_rejects_each_forbidden_field(
    registered: RegisteredProtocol, case: ForbiddenFieldCase
) -> None:
    comparison = _comparison(
        registered, "eps-8", "G8-clinical-utility", "all", p_value=PASSING_P
    )
    payload = comparison.to_dict()
    assert PairedComparisonResult.from_dict(payload) == comparison
    payload[case.field] = copy.deepcopy(case.value)

    with pytest.raises(PrivateLearningProtocolError) as error:
        PairedComparisonResult.from_dict(payload)

    assert str(error.value) == "comparison: invalid_fields"
    if case.marker is not None:
        assert case.marker not in str(error.value)


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"protocol_digest": DIGEST}, "protocol_digest_mismatch"),
        ({"seeds": (11, 23)}, "seeds_not_preregistered"),
        ({"slice_size": 10}, "slice_below_minimum"),
        ({"limitation_ids": ("L9-unregistered",)}, "limitation_not_registered"),
        ({"confidence_level": 0.9}, "confidence_not_preregistered"),
        ({"band_id": "eps-2"}, "band_not_registered"),
        ({"metric_id": "unregistered_metric"}, "metric_not_registered"),
        ({"slice_id": "lang-xx"}, "slice_not_registered"),
        ({"profile_id": "unknown-profile"}, "profile_not_registered"),
    ],
)
def test_results_must_follow_the_registered_protocol(
    registered: RegisteredProtocol, overrides: dict[str, Any], code: str
) -> None:
    coordinates = {
        "band_id": "eps-8",
        "metric_id": "direct_identifier_recall",
        "slice_id": "all",
    }
    for key in coordinates:
        coordinates[key] = overrides.pop(key, coordinates[key])
    result = _result(
        registered,
        coordinates["band_id"],
        coordinates["metric_id"],
        coordinates["slice_id"],
        BOOTSTRAP["direct_identifier_recall"],
        **overrides,
    )

    with pytest.raises(PrivateLearningProtocolError) as error:
        assess_private_learning_study(registered, [result])

    assert error.value.code == code


def test_duplicate_results_are_refused(registered: RegisteredProtocol) -> None:
    result = _result(
        registered,
        "eps-8",
        "clinical_utility_f1",
        "all",
        BOOTSTRAP["clinical_utility_f1"],
    )
    with pytest.raises(PrivateLearningProtocolError) as error:
        assess_private_learning_study(registered, [result, result])
    assert error.value.code == "duplicate_result"


@pytest.mark.parametrize(
    "overrides",
    [
        {"limitation_ids": ()},
        {"lower_bound": 0.99},
        {"upper_bound": 1.2},
        {"estimate": float("nan")},
        {"model_digest": MARKER},
        {"slice_size": 0},
    ],
)
def test_results_without_uncertainty_or_provenance_are_rejected(
    registered: RegisteredProtocol, overrides: dict[str, Any]
) -> None:
    with pytest.raises(PrivateLearningProtocolError) as error:
        _result(
            registered,
            "eps-8",
            "clinical_utility_f1",
            "all",
            BOOTSTRAP["clinical_utility_f1"],
            **overrides,
        )
    assert MARKER not in str(error.value)


@pytest.mark.parametrize(
    "case", FORBIDDEN_FIELD_CASES, ids=[c.reason_code for c in FORBIDDEN_FIELD_CASES]
)
def test_result_parser_rejects_each_forbidden_field(
    registered: RegisteredProtocol, case: ForbiddenFieldCase
) -> None:
    result = _result(
        registered,
        "eps-8",
        "clinical_utility_f1",
        "all",
        BOOTSTRAP["clinical_utility_f1"],
    )
    payload = result.to_dict()
    assert StudyResult.from_dict(payload) == result
    payload[case.field] = copy.deepcopy(case.value)

    with pytest.raises(PrivateLearningProtocolError) as error:
        StudyResult.from_dict(payload)

    assert str(error.value) == "result: invalid_fields"
    if case.marker is not None:
        assert case.marker not in str(error.value)


@pytest.mark.parametrize(
    "case", FORBIDDEN_FIELD_CASES, ids=[c.reason_code for c in FORBIDDEN_FIELD_CASES]
)
def test_protocol_rejects_each_forbidden_field(
    document: dict[str, Any], case: ForbiddenFieldCase
) -> None:
    protocol = _protocol(document)
    protocol["datasets"][1][case.field] = copy.deepcopy(case.value)

    error = _rejected(protocol)

    assert error.code == "invalid_fields"
    if case.marker is not None:
        assert case.marker not in str(error)


def test_registration_rejects_malformed_documents(
    document: dict[str, Any], tmp_path: Path
) -> None:
    broken = tmp_path / "protocol.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(PrivateLearningProtocolError) as error:
        load_registered_protocol(broken)
    assert error.value.code == "unreadable_document"

    extra = copy.deepcopy(document)
    extra["registration"]["registered_by"] = MARKER
    with pytest.raises(PrivateLearningProtocolError) as error:
        load_registered_protocol(extra)
    assert error.value.code == "invalid_fields"
    assert MARKER not in str(error.value)

    with pytest.raises(PrivateLearningProtocolError) as error:
        register_protocol(_protocol(document), registered_on="29 Nov 2026")
    assert error.value.code == "invalid_date"


def test_protocol_error_is_rooted_and_keeps_code_and_location() -> None:
    import pickle

    from openmed.core.errors import OpenMedError

    error = PrivateLearningProtocolError("invalid_fields", "result")
    restored = pickle.loads(pickle.dumps(error))

    assert isinstance(error, OpenMedError) and isinstance(error, ValueError)
    assert (restored.code, restored.location) == ("invalid_fields", "result")
    assert str(restored) == "result: invalid_fields"
