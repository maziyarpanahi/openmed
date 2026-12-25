"""Tests for comparator benchmark matrix reporting."""

from __future__ import annotations

import json

import pytest

from openmed.eval import (
    STATUS_NOT_AVAILABLE,
    STATUS_SCORED,
    ComparatorAdapter,
    ComparatorMatrixReport,
    ComparatorMatrixRow,
    ComparatorUnavailable,
    run_comparator_matrix,
)
from openmed.eval.harness import BenchmarkFixture


def test_comparator_matrix_scores_available_systems_and_skips_missing() -> None:
    fixtures = [_fixture()]

    report = run_comparator_matrix(
        fixtures,
        adapters=[
            ComparatorAdapter(name="weak-comparator", runner=_weak_runner),
            ComparatorAdapter(name="missing-extra", runner=_missing_dependency_runner),
        ],
        suite_name="synthetic-comparator",
        openmed_runner=_exact_openmed_runner,
        generated_at="2026-07-01T00:00:00Z",
    )

    rows = {row.system: row for row in report.rows}

    assert isinstance(report, ComparatorMatrixReport)
    assert [row.system for row in report.rows] == [
        "OpenMed",
        "weak-comparator",
        "missing-extra",
    ]
    assert rows["OpenMed"].status == STATUS_SCORED
    assert rows["weak-comparator"].status == STATUS_SCORED
    assert rows["missing-extra"].status == STATUS_NOT_AVAILABLE
    assert rows["missing-extra"].reason == "weak comparator dependency missing"
    assert rows["OpenMed"].leakage_rate == 0.0
    assert rows["weak-comparator"].leakage_rate > rows["OpenMed"].leakage_rate
    assert rows["weak-comparator"].character_recall < rows["OpenMed"].character_recall
    assert len(report.scored_rows) == 2
    assert len(report.skipped_rows) == 1


def test_comparator_matrix_json_and_markdown_are_deterministic() -> None:
    report = run_comparator_matrix(
        [_fixture()],
        adapters=[
            ComparatorAdapter(name="weak-comparator", runner=_weak_runner),
            ComparatorAdapter(name="missing-extra", runner=_missing_dependency_runner),
        ],
        suite_name="synthetic-comparator",
        openmed_runner=_exact_openmed_runner,
        generated_at="2026-07-01T00:00:00Z",
        metadata={"z": 1, "a": {"b": True}},
    )

    first_json = report.to_json()
    second_json = report.to_json()
    markdown = report.to_markdown()

    assert first_json == second_json
    assert markdown == report.to_markdown()
    payload = json.loads(first_json)
    assert payload["rows"][0]["system"] == "OpenMed"
    assert payload["rows"][0]["leakage_rate"] == 0.0
    assert payload["rows"][2]["status"] == STATUS_NOT_AVAILABLE
    assert (
        "| `OpenMed` | scored | 0.00% | 100.00% | 100.00% | 100.00% | 1 | n/a |"
        in markdown
    )
    assert (
        "| `weak-comparator` | scored | 73.33% | 26.67% | 66.67% | 66.67% | 1 | n/a |"
        in markdown
    )
    assert "| `a.b` | true |" in markdown
    assert "| `z` | 1 |" in markdown


def test_comparator_matrix_accepts_fixture_mappings() -> None:
    report = run_comparator_matrix(
        [_fixture_mapping()],
        adapters=[],
        suite_name="mapping-suite",
        openmed_runner=_exact_openmed_runner,
    )

    assert report.fixture_count == 1
    assert report.rows[0].system == "OpenMed"
    assert report.rows[0].leakage_rate == 0.0


def test_silent_comparator_scores_zero_recall_and_full_leakage() -> None:
    report = run_comparator_matrix(
        _control_fixtures(),
        adapters=[ComparatorAdapter(name="silent", runner=_silent_runner)],
        suite_name="control-suite",
        openmed_runner=_gold_runner,
    )

    row = _row(report, "silent")

    assert row.status == STATUS_SCORED
    assert row.fixture_count == 2
    assert row.character_recall == 0.0
    assert row.leakage_rate == 1.0
    assert row.exact_span_f1 == 0.0
    assert row.relaxed_span_f1 == 0.0


def test_oracle_comparator_scores_full_recall_and_no_leakage() -> None:
    report = run_comparator_matrix(
        _control_fixtures(),
        adapters=[ComparatorAdapter(name="oracle", runner=_gold_runner)],
        suite_name="control-suite",
        openmed_runner=_gold_runner,
    )

    row = _row(report, "oracle")

    assert row.status == STATUS_SCORED
    assert row.fixture_count == 2
    assert row.character_recall == 1.0
    assert row.leakage_rate == 0.0
    assert row.exact_span_f1 == 1.0
    assert row.relaxed_span_f1 == 1.0


def test_runner_runtime_error_stops_the_matrix_run() -> None:
    with pytest.raises(RuntimeError, match="^comparator crashed$"):
        run_comparator_matrix(
            _control_fixtures(),
            adapters=[ComparatorAdapter(name="broken", runner=_crashing_runner)],
            suite_name="control-suite",
            openmed_runner=_gold_runner,
        )


def test_runner_import_error_becomes_not_available_row() -> None:
    report = run_comparator_matrix(
        _control_fixtures(),
        adapters=[
            ComparatorAdapter(name="missing-extra", runner=_missing_dependency_runner)
        ],
        suite_name="control-suite",
        openmed_runner=_gold_runner,
    )

    row = _row(report, "missing-extra")

    assert row.status == STATUS_NOT_AVAILABLE
    assert row.reason == "weak comparator dependency missing"
    assert row.fixture_count == 2
    assert row.leakage_rate is None
    assert row.character_recall is None
    assert row.benchmark_report is None


def test_runner_comparator_unavailable_becomes_not_available_row() -> None:
    report = run_comparator_matrix(
        _control_fixtures(),
        adapters=[ComparatorAdapter(name="no-backend", runner=_unavailable_runner)],
        suite_name="control-suite",
        openmed_runner=_gold_runner,
    )

    row = _row(report, "no-backend")

    assert row.status == STATUS_NOT_AVAILABLE
    assert row.reason == "comparator backend not configured"
    assert row.fixture_count == 2
    assert row.leakage_rate is None
    assert row.character_recall is None
    assert row.benchmark_report is None


@pytest.mark.parametrize("name", ["philter", "pydeid"])
def test_named_adapters_without_runner_are_not_available(name: str) -> None:
    report = run_comparator_matrix(
        _control_fixtures(),
        adapters=[name],
        suite_name="control-suite",
        openmed_runner=_gold_runner,
    )

    row = _row(report, name)

    assert row.status == STATUS_NOT_AVAILABLE
    assert row.reason is not None
    assert row.reason.startswith(f"{name} exposes conversion helpers")
    assert row.leakage_rate is None
    assert row.character_recall is None


def test_unknown_adapter_name_is_rejected() -> None:
    with pytest.raises(KeyError, match="unknown interop adapter 'no_such_comparator'"):
        run_comparator_matrix(
            _control_fixtures(),
            adapters=["no-such-comparator"],
            suite_name="control-suite",
            openmed_runner=_gold_runner,
        )


def test_control_rows_serialize_without_fixture_text() -> None:
    fixtures = _control_fixtures()
    report = run_comparator_matrix(
        fixtures,
        adapters=[
            ComparatorAdapter(name="silent", runner=_silent_runner),
            ComparatorAdapter(name="oracle", runner=_gold_runner),
            ComparatorAdapter(name="missing-extra", runner=_missing_dependency_runner),
            ComparatorAdapter(name="no-backend", runner=_unavailable_runner),
            "philter",
            "pydeid",
        ],
        suite_name="control-suite",
        openmed_runner=_gold_runner,
        generated_at="2026-07-01T00:00:00Z",
    )

    assert [row.system for row in report.rows] == [
        "OpenMed",
        "silent",
        "oracle",
        "missing-extra",
        "no-backend",
        "philter",
        "pydeid",
    ]
    forbidden = [fixture.text for fixture in fixtures]
    forbidden += [
        fixture.text[span.start : span.end]
        for fixture in fixtures
        for span in fixture.gold_spans
    ]
    for row in report.rows:
        serialized = json.dumps(row.to_dict(), sort_keys=True)
        for value in forbidden:
            assert value not in serialized


def _fixture() -> BenchmarkFixture:
    return BenchmarkFixture.from_mapping(_fixture_mapping())


def _fixture_mapping() -> dict[str, object]:
    return {
        "id": "synthetic-note-1",
        "text": "Patient John has SSN 123-45-6789.",
        "language": "en",
        "gold_spans": [
            {"start": 8, "end": 12, "label": "PERSON"},
            {"start": 21, "end": 32, "label": "SSN"},
        ],
    }


def _exact_openmed_runner(
    fixture: BenchmarkFixture,
    model_name: str,
    device: str,
) -> tuple[object, ...]:
    assert model_name == "OpenMed"
    assert device == "cpu"
    return fixture.gold_spans


def _weak_runner(
    fixture: BenchmarkFixture,
    model_name: str,
    device: str,
) -> tuple[dict[str, object], ...]:
    assert model_name == "weak-comparator"
    assert device == "cpu"
    return ({"start": 8, "end": 12, "label": "PERSON"},)


def _missing_dependency_runner(
    fixture: BenchmarkFixture,
    model_name: str,
    device: str,
) -> tuple[object, ...]:
    del fixture, model_name, device
    raise ImportError("weak comparator dependency missing")


def _control_fixtures() -> list[BenchmarkFixture]:
    return [
        BenchmarkFixture.from_mapping(
            {
                "id": "control-note-1",
                "text": "Seen by Dr Imara Quell in ward Zeta-9.",
                "language": "en",
                "gold_spans": [
                    {"start": 11, "end": 22, "label": "PERSON"},
                    {"start": 31, "end": 37, "label": "LOCATION"},
                ],
            }
        ),
        BenchmarkFixture.from_mapping(
            {
                "id": "control-note-2",
                "text": "Record QX-40417 belongs to Tobin Vasker.",
                "language": "en",
                "gold_spans": [
                    {"start": 7, "end": 15, "label": "ID"},
                    {"start": 27, "end": 39, "label": "PERSON"},
                ],
            }
        ),
    ]


def _row(report: ComparatorMatrixReport, system: str) -> ComparatorMatrixRow:
    return next(row for row in report.rows if row.system == system)


def _gold_runner(
    fixture: BenchmarkFixture,
    model_name: str,
    device: str,
) -> tuple[object, ...]:
    del model_name, device
    return fixture.gold_spans


def _silent_runner(
    fixture: BenchmarkFixture,
    model_name: str,
    device: str,
) -> tuple[object, ...]:
    del fixture, model_name, device
    return ()


def _crashing_runner(
    fixture: BenchmarkFixture,
    model_name: str,
    device: str,
) -> tuple[object, ...]:
    del fixture, model_name, device
    raise RuntimeError("comparator crashed")


def _unavailable_runner(
    fixture: BenchmarkFixture,
    model_name: str,
    device: str,
) -> tuple[object, ...]:
    del fixture, model_name, device
    raise ComparatorUnavailable("comparator backend not configured")
