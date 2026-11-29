"""Pre-registration tooling for the clinical differential-privacy utility study."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from openmed.eval.suites.private_learning import (
    SAFETY_ENDPOINTS,
    BudgetStatus,
    GateOutcome,
    PrivateLearningProtocolError,
    RegisteredProtocol,
    StudyEndpoint,
    StudyResult,
    assess_private_learning_study,
    load_registered_protocol,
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


GOOD = {
    "direct_identifier_recall": (0.975, 0.98, 0.985),
    "critical_leakage_rate": (0.0, 0.0, 0.0005),
    "canary_exposure_rate": (0.0, 0.0, 0.0),
    "cross_site_degradation": (0.0, 0.005, 0.01),
    "language_direct_identifier_recall": (0.965, 0.97, 0.975),
    "clinical_utility_f1": (0.845, 0.85, 0.855),
}
SLICES = {
    "direct_identifier_recall": (
        "all",
        "fair-latin-script-names",
        "fair-other-script-names",
    ),
    "language_direct_identifier_recall": tuple(f"lang-{c}" for c in LANGUAGES),
}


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
        "profile_id": "synthetic-local",
        "band_id": band_id,
        "metric_id": metric_id,
        "slice_id": slice_id,
        "estimate": estimate,
        "lower_bound": lower,
        "upper_bound": upper,
        "confidence_level": 0.95,
        "slice_size": 400,
        "seeds": (11, 23, 47, 89, 131),
        "configuration_digest": "sha256:" + "1" * 64,
        "model_digest": "sha256:" + "2" * 64,
        "data_digest": "sha256:" + "3" * 64,
        "harness_digest": "sha256:" + "4" * 64,
        "limitation_ids": ("L1-synthetic-shift", "L4-no-universal-budget"),
    }
    values.update(overrides)
    return StudyResult(**values)


def _results(
    registered: RegisteredProtocol,
    overrides: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    *,
    skip: frozenset[tuple[str, str, str]] = frozenset(),
) -> list[StudyResult]:
    overrides = overrides or {}
    results = []
    for band_id in (*registered.candidate_band_ids, registered.reference_band_id):
        for metric_id, interval in GOOD.items():
            for slice_id in SLICES.get(metric_id, ("all",)):
                if (band_id, metric_id, slice_id) in skip:
                    continue
                chosen = overrides.get((band_id, metric_id), interval)
                if slice_id != "all":
                    chosen = interval
                results.append(
                    _result(registered, band_id, metric_id, slice_id, chosen)
                )
    return results


def test_budgets_are_usable_only_when_every_gate_passes(
    registered: RegisteredProtocol,
) -> None:
    results = _results(
        registered,
        {
            ("eps-3", "clinical_utility_f1"): (0.795, 0.8, 0.805),
            ("eps-1", "direct_identifier_recall"): (0.85, 0.88, 0.89),
        },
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


def test_missing_results_never_make_a_budget_usable(
    registered: RegisteredProtocol,
) -> None:
    missing_language = _results(
        registered,
        skip=frozenset({("eps-8", "language_direct_identifier_recall", "lang-hi")}),
    )
    missing_reference = _results(
        registered,
        skip=frozenset({("non-private", "clinical_utility_f1", "all")}),
    )

    first = assess_private_learning_study(registered, missing_language).band("eps-8")
    second = assess_private_learning_study(registered, missing_reference)

    assert first.status is BudgetStatus.INCOMPLETE
    assert first.missing_gate_ids == ("G6-language-recall",)
    assert second.usable_band_ids == ()
    assert {band.status for band in second.bands} == {BudgetStatus.INCOMPLETE}


def test_study_level_stopping_rule_stops_every_budget(
    registered: RegisteredProtocol,
) -> None:
    results = _results(
        registered, {("eps-8", "canary_exposure_rate"): (0.01, 0.02, 0.03)}
    )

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
    language = payload["endpoints"]["language"]
    assert {row["slice_id"] for row in language} == {f"lang-{c}" for c in LANGUAGES}
    for rows in payload["endpoints"].values():
        for row in rows:
            for field in (
                "lower_bound",
                "upper_bound",
                "slice_size",
                "configuration_digest",
                "model_digest",
                "data_digest",
                "harness_digest",
                "limitation_ids",
            ):
                assert row[field] is not None
    text = json.dumps(payload)
    assert "score" not in text and "overall" not in text
    assert {e.value for e in SAFETY_ENDPOINTS} == set(payload["endpoints"]) - {
        "clinical_utility"
    }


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
        GOOD["direct_identifier_recall"],
        **overrides,
    )

    with pytest.raises(PrivateLearningProtocolError) as error:
        assess_private_learning_study(registered, [result])

    assert error.value.code == code


def test_duplicate_results_are_refused(registered: RegisteredProtocol) -> None:
    result = _result(
        registered, "eps-8", "clinical_utility_f1", "all", GOOD["clinical_utility_f1"]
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
            GOOD["clinical_utility_f1"],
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
        registered, "eps-8", "clinical_utility_f1", "all", GOOD["clinical_utility_f1"]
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
