"""Per-language direct-identifier recall and critical leakage suite."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from openmed.core.pii_i18n import SUPPORTED_LANGUAGES
from openmed.eval.quant_delta import G1_G2_LABELS
from openmed.eval.report import BenchmarkReport
from openmed.eval.suites import (
    REGISTERED_EVAL_SUITES,
    load_suite_fixtures,
    suite_metadata,
)
from openmed.eval.suites.multilingual_phi import (
    CRITICAL_LEAKAGE_LABELS,
    DIRECT_IDENTIFIER_LABELS,
    INSUFFICIENT_FIXTURES,
    MULTILINGUAL_PHI,
    MULTILINGUAL_PHI_FIXTURE_FLOOR,
    SCORED,
    load_multilingual_phi_fixtures,
    multilingual_phi_suite_metadata,
    run_multilingual_phi_benchmark,
    score_multilingual_phi,
)


def _gold_echo(fixture, _model_name, _device):
    return fixture.gold_spans


@pytest.fixture(scope="module")
def fixtures():
    return load_multilingual_phi_fixtures()


@pytest.fixture(scope="module")
def gold_report(fixtures) -> BenchmarkReport:
    return run_multilingual_phi_benchmark(
        model_name="gold-echo", runner=_gold_echo, fixtures=fixtures
    )


def _scored(report: BenchmarkReport) -> dict[str, dict]:
    return {
        language: entry
        for language, entry in report.metrics["per_language"].items()
        if entry["status"] == SCORED
    }


def test_suite_is_registered_and_loads_i18n_and_synth_rows(fixtures) -> None:
    assert MULTILINGUAL_PHI in REGISTERED_EVAL_SUITES
    ids = {fixture.fixture_id for fixture in fixtures}
    assert any(fixture_id.startswith("golden-i18n-") for fixture_id in ids)
    assert {fixture.language for fixture in fixtures} >= {"en", "zh", "de"}
    assert len(ids) == len(fixtures)
    assert [f.fixture_id for f in load_suite_fixtures(MULTILINGUAL_PHI)] == [
        f.fixture_id for f in fixtures
    ]
    metadata = suite_metadata(MULTILINGUAL_PHI)
    assert metadata["suite"] == MULTILINGUAL_PHI
    assert metadata["task"] == "clinical_deidentification"


def test_direct_identifier_definition_matches_the_release_gates() -> None:
    assert DIRECT_IDENTIFIER_LABELS == G1_G2_LABELS
    assert {"SSN", "ID_NUM", "CREDIT_CARD", "IBAN"} <= CRITICAL_LEAKAGE_LABELS


def test_gold_echo_runner_has_full_recall_and_no_leakage(gold_report) -> None:
    scored = _scored(gold_report)

    assert gold_report.suite == MULTILINGUAL_PHI
    assert len(scored) >= 20
    for language, entry in scored.items():
        assert entry["fixture_count"] >= MULTILINGUAL_PHI_FIXTURE_FLOOR, language
        assert entry["direct_identifier_recall"]["rate"] == 1.0, language
        assert entry["direct_identifier_recall"]["denominator"] > 0, language
        assert entry["character_recall"]["rate"] == 1.0, language
        assert entry["critical_leakage"]["rate"] == 0.0, language
        assert entry["critical_leakage"]["leaked_chars"] == 0, language
        assert entry["exact_span_f1"]["f1"] == 1.0, language


def test_dropping_one_languages_ids_lowers_only_that_language(
    fixtures, gold_report
) -> None:
    def drop_german_ids(fixture, _model_name, _device):
        if fixture.language != "de":
            return fixture.gold_spans
        return [span for span in fixture.gold_spans if span.label != "ID_NUM"]

    report = run_multilingual_phi_benchmark(
        model_name="drops-de-ids", runner=drop_german_ids, fixtures=fixtures
    )
    baseline = _scored(gold_report)
    dropped = _scored(report)

    german = dropped["de"]
    assert german["direct_identifier_recall"]["rate"] < 1.0
    assert german["critical_leakage"]["rate"] > 0.0
    assert german["critical_leakage"]["leaked_chars"] > 0
    assert german["exact_span_f1"]["recall"] < 1.0
    for language, entry in dropped.items():
        if language != "de":
            assert entry == baseline[language], language


def test_languages_under_the_floor_are_not_scored(fixtures, gold_report) -> None:
    per_language = gold_report.metrics["per_language"]
    counts: dict[str, int] = {}
    for fixture in fixtures:
        counts[fixture.language] = counts.get(fixture.language, 0) + 1

    assert set(per_language) == set(SUPPORTED_LANGUAGES) | set(counts)
    for language, entry in per_language.items():
        count = counts.get(language, 0)
        assert entry["fixture_count"] == count, language
        if count < MULTILINGUAL_PHI_FIXTURE_FLOOR:
            assert entry == {
                "status": INSUFFICIENT_FIXTURES,
                "fixture_count": count,
            }, language
        else:
            assert entry["status"] == SCORED, language


def test_supported_language_without_fixtures_reports_zero(fixtures) -> None:
    german = [fixture for fixture in fixtures if fixture.language == "de"]

    per_language = score_multilingual_phi(
        german, {fixture.fixture_id: fixture.gold_spans for fixture in german}
    )

    assert per_language["de"]["status"] == SCORED
    assert per_language["sw"] == {"status": INSUFFICIENT_FIXTURES, "fixture_count": 0}
    assert set(per_language) == set(SUPPORTED_LANGUAGES)


def test_language_without_critical_identifiers_reports_zero_leakage(
    fixtures,
) -> None:
    german = [fixture for fixture in fixtures if fixture.language == "de"]
    no_critical = [
        replace(
            fixture,
            gold_spans=tuple(
                span
                for span in fixture.gold_spans
                if span.label not in CRITICAL_LEAKAGE_LABELS
            ),
        )
        for fixture in german
    ]

    entry = score_multilingual_phi(
        no_critical, {fixture.fixture_id: () for fixture in no_critical}
    )["de"]

    assert entry["critical_leakage"] == {
        "rate": 0.0,
        "leaked_chars": 0,
        "critical_chars": 0,
    }
    assert entry["direct_identifier_recall"]["rate"] == 0.0


def test_missing_predictions_are_rejected(fixtures) -> None:
    german = [fixture for fixture in fixtures if fixture.language == "de"]

    with pytest.raises(ValueError, match="predictions"):
        score_multilingual_phi(german, {})


def test_report_contains_no_fixture_text(fixtures, gold_report) -> None:
    serialized = json.dumps(gold_report.to_dict(), ensure_ascii=False)
    surfaces = {
        fixture.text[span.start : span.end]
        for fixture in fixtures
        for span in fixture.gold_spans
    }

    # Short surfaces such as four-digit postcodes also occur inside fixture ids
    # and floats, so only surfaces long enough to be distinctive are checked.
    leaked = sorted(s for s in surfaces if len(s) >= 6 and s in serialized)
    assert leaked == []
    for fixture in fixtures:
        assert fixture.text not in serialized


def test_report_metadata_is_value_free_and_round_trips(gold_report) -> None:
    metadata = gold_report.metadata

    assert metadata["fixture_floor"] == MULTILINGUAL_PHI_FIXTURE_FLOOR
    assert metadata["direct_identifier_labels"] == sorted(G1_G2_LABELS)
    assert metadata["synthetic"] is True
    assert metadata["contains_real_phi"] is False
    assert sum(metadata["fixture_counts_by_language"].values()) == (
        gold_report.fixture_count
    )
    assert BenchmarkReport.from_dict(gold_report.to_dict()) == gold_report
    assert multilingual_phi_suite_metadata()["suite"] == MULTILINGUAL_PHI
