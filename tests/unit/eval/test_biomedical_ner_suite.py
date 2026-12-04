"""Unit tests for the public biomedical NER benchmark suite."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import pytest

from openmed.cli import main_module
from openmed.core.labels import CONDITION, MEDICATION, MICROORGANISM, OTHER
from openmed.eval.datasets import (
    BC2GM,
    BC5CDR,
    BIOMEDICAL_NER,
    BIOMEDICAL_NER_CORPORA,
    JNLPBA,
    NCBI_DISEASE,
    SPECIES_800,
    biomedical_ner_suite_metadata,
    license_for,
    load_biomedical_ner_corpus,
    load_biomedical_ner_fixtures,
    map_biomedical_ner_label,
    run_biomedical_ner_benchmark,
)
from openmed.eval.metrics import compute_exact_span_f1
from openmed.eval.suites import load_suite_fixtures, suite_metadata


def test_biomedical_ner_label_mapping_is_canonical() -> None:
    assert map_biomedical_ner_label(BC5CDR, "Chemical") == MEDICATION
    assert map_biomedical_ner_label(BC5CDR, "Disease") == CONDITION
    assert map_biomedical_ner_label(NCBI_DISEASE, "SpecificDisease") == CONDITION
    assert map_biomedical_ner_label(JNLPBA, "protein") == OTHER
    assert map_biomedical_ner_label(SPECIES_800, "Species") == MICROORGANISM
    assert map_biomedical_ner_label(BC2GM, "GENE") == OTHER


def test_biomedical_ner_loader_builds_fixtures_from_synthetic_sources(
    tmp_path: Path,
) -> None:
    _write_synthetic_suite(tmp_path)

    fixtures = load_biomedical_ner_fixtures(tmp_path)

    labels_by_dataset: dict[str, list[str]] = defaultdict(list)
    text_by_dataset: dict[str, str] = {}
    for fixture in fixtures:
        dataset = str(fixture.metadata["dataset"])
        labels_by_dataset[dataset].extend(span.label for span in fixture.gold_spans)
        text_by_dataset[dataset] = fixture.text
        assert fixture.metadata["suite"] == BIOMEDICAL_NER
        assert fixture.metadata["license"] == license_for(dataset).to_dict()

    assert set(labels_by_dataset) == set(BIOMEDICAL_NER_CORPORA)
    assert labels_by_dataset[BC5CDR] == [MEDICATION, CONDITION]
    assert labels_by_dataset[NCBI_DISEASE] == [CONDITION]
    assert labels_by_dataset[JNLPBA] == [OTHER]
    assert labels_by_dataset[SPECIES_800] == [MICROORGANISM]
    assert labels_by_dataset[BC2GM] == [OTHER, OTHER]
    assert text_by_dataset[SPECIES_800] == "Escherichia coli grows"
    assert text_by_dataset[BC2GM] == "TP53 regulates EGFR"


def test_biomedical_ner_loader_uses_rows_loader_and_cache_dir(tmp_path: Path) -> None:
    calls = []

    def rows_loader(source, split, cache_dir):
        calls.append((source.corpus, split, cache_dir))
        return [_bigbio_row("bc5-rows", "Aspirin treats melanoma.", "Chemical", 0, 7)]

    corpus = load_biomedical_ner_corpus(
        BC5CDR,
        cache_dir=tmp_path,
        rows_loader=rows_loader,
        split="validation",
    )

    assert calls == [(BC5CDR, "validation", tmp_path)]
    assert len(corpus.records) == 1
    assert corpus.records[0].spans[0].canonical_label == MEDICATION


def test_biomedical_ner_report_contains_per_corpus_exact_and_relaxed_f1(
    tmp_path: Path,
) -> None:
    _write_synthetic_suite(tmp_path)
    fixtures = load_biomedical_ner_fixtures(tmp_path)

    def runner(fixture, model_name, device):
        assert model_name == "fixture-model"
        assert device == "cpu"
        return list(fixture.gold_spans)

    report = run_biomedical_ner_benchmark(
        fixtures,
        model_name="fixture-model",
        runner=runner,
        metadata=biomedical_ner_suite_metadata(),
    )

    data = report.to_dict()
    assert data["suite"] == BIOMEDICAL_NER
    assert data["fixture_count"] == 5
    assert data["metrics"]["exact_span_f1"]["f1"] == 1.0
    assert set(data["metrics"]["per_corpus"]) == set(BIOMEDICAL_NER_CORPORA)
    for corpus in BIOMEDICAL_NER_CORPORA:
        corpus_metrics = data["metrics"]["per_corpus"][corpus]
        assert corpus_metrics["fixture_count"] == 1
        assert corpus_metrics["exact_span_f1"]["f1"] == 1.0
        assert corpus_metrics["relaxed_span_f1"]["f1"] == 1.0


def test_biomedical_ner_runs_the_model_once_per_fixture(tmp_path: Path) -> None:
    _write_synthetic_suite(tmp_path)
    fixtures = load_biomedical_ner_fixtures(tmp_path)
    calls: dict[str, int] = defaultdict(int)

    def runner(fixture, model_name, device):
        calls[fixture.fixture_id] += 1
        return list(fixture.gold_spans)

    report = run_biomedical_ner_benchmark(
        fixtures,
        model_name="fixture-model",
        runner=runner,
    )

    assert dict(calls) == {fixture.fixture_id: 1 for fixture in fixtures}
    metrics = report.to_dict()["metrics"]
    assert set(metrics["per_corpus"]) == set(BIOMEDICAL_NER_CORPORA)


def test_biomedical_ner_default_runner_runs_once_per_fixture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from openmed.eval import harness

    _write_synthetic_suite(tmp_path)
    fixtures = load_biomedical_ner_fixtures(tmp_path)
    calls: dict[str, int] = defaultdict(int)

    def runner(fixture, model_name, device):
        calls[fixture.fixture_id] += 1
        return list(fixture.gold_spans)

    monkeypatch.setattr(harness, "default_model_runner", runner)

    report = run_biomedical_ner_benchmark(fixtures, model_name="fixture-model")

    assert dict(calls) == {fixture.fixture_id: 1 for fixture in fixtures}
    metrics = report.to_dict()["metrics"]
    assert metrics["per_corpus"][BC5CDR]["exact_span_f1"]["f1"] == 1.0


def test_biomedical_ner_per_corpus_slices_use_the_overall_predictions(
    tmp_path: Path,
) -> None:
    _write_synthetic_suite(tmp_path)
    fixtures = load_biomedical_ner_fixtures(tmp_path)
    calls: dict[str, int] = defaultdict(int)

    def runner(fixture, model_name, device):
        # Gold spans on the first call, nothing after: a second pass over the
        # same fixture would score differently from the first.
        calls[fixture.fixture_id] += 1
        return list(fixture.gold_spans) if calls[fixture.fixture_id] == 1 else []

    report = run_biomedical_ner_benchmark(
        fixtures,
        model_name="fixture-model",
        runner=runner,
    )

    metrics = report.to_dict()["metrics"]
    assert metrics["exact_span_f1"]["f1"] == 1.0
    for corpus in BIOMEDICAL_NER_CORPORA:
        corpus_metrics = metrics["per_corpus"][corpus]
        assert corpus_metrics["exact_span_f1"]["f1"] == 1.0
        assert corpus_metrics["relaxed_span_f1"]["f1"] == 1.0


def test_biomedical_ner_slices_score_the_first_pass_when_it_is_imperfect(
    tmp_path: Path,
) -> None:
    _write_synthetic_suite(tmp_path)
    fixtures = load_biomedical_ner_fixtures(tmp_path)
    calls: dict[str, int] = defaultdict(int)

    def shifted(fixture):
        span = fixture.gold_spans[0]
        return [replace(span, end=span.end + 1)]

    def runner(fixture, model_name, device):
        # An off-by-one span on the first call and gold spans after: a second
        # pass would turn an imperfect slice score into a perfect one.
        calls[fixture.fixture_id] += 1
        if calls[fixture.fixture_id] == 1:
            return shifted(fixture)
        return list(fixture.gold_spans)

    report = run_biomedical_ner_benchmark(
        fixtures,
        model_name="fixture-model",
        runner=runner,
    )

    per_corpus = report.to_dict()["metrics"]["per_corpus"]
    for fixture in fixtures:
        corpus = str(fixture.metadata["dataset"])
        expected = compute_exact_span_f1(list(fixture.gold_spans), shifted(fixture))
        assert expected.f1 < 1.0
        assert per_corpus[corpus]["exact_span_f1"] == expected.to_dict()


def test_biomedical_ner_suite_registry_and_metadata(tmp_path: Path) -> None:
    _write_synthetic_suite(tmp_path)

    fixtures = load_suite_fixtures(BIOMEDICAL_NER, path=tmp_path, task="ner")
    metadata = suite_metadata(BIOMEDICAL_NER)

    assert len(fixtures) == 5
    assert metadata["suite"] == BIOMEDICAL_NER
    assert metadata["licenses"][BC5CDR] == license_for(BC5CDR).to_dict()
    assert metadata["sources"][BC2GM]["repository"] == "bigbio/blurb"


def test_biomedical_ner_rejects_relation_task(tmp_path: Path) -> None:
    _write_synthetic_suite(tmp_path)

    with pytest.raises(ValueError, match="only supports task='ner'"):
        load_biomedical_ner_fixtures(tmp_path, task="relation")


def test_cli_benchmark_clinical_biomedical_ner_emits_benchmark_report(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from openmed.eval import harness

    _write_synthetic_suite(tmp_path)

    def runner(fixture, model_name, device):
        return list(fixture.gold_spans)

    monkeypatch.setattr(harness, "default_model_runner", runner)

    result = main_module.main(
        [
            "benchmark",
            "clinical",
            "--suite",
            BIOMEDICAL_NER,
            "--task",
            "ner",
            "--input",
            str(tmp_path),
        ]
    )

    assert result == 0
    output = json.loads(capsys.readouterr().out)
    assert output["suite"] == BIOMEDICAL_NER
    assert output["model_name"] == "disease_detection_superclinical"
    assert output["metadata"]["licenses"][SPECIES_800]["license_id"]
    assert output["metrics"]["per_corpus"][BC5CDR]["exact_span_f1"]["f1"] == 1.0
    assert output["metrics"]["per_corpus"][SPECIES_800]["relaxed_span_f1"]["f1"] == 1.0


def test_biomedical_ner_licenses_are_registered() -> None:
    for corpus in BIOMEDICAL_NER_CORPORA:
        dataset_license = license_for(corpus)
        assert dataset_license.dataset == corpus
        assert dataset_license.redistribution == "download-on-demand"
        assert dataset_license.source_url


def _write_synthetic_suite(root: Path) -> None:
    _write_json(
        root / f"{BC5CDR}.json",
        [
            _bigbio_row("bc5-1", "Aspirin treats melanoma.", "Chemical", 0, 7),
            _bigbio_entity_row("Disease", 15, 23, "melanoma"),
        ],
    )
    _write_json(
        root / f"{NCBI_DISEASE}.json",
        [_bigbio_row("ncbi-1", "Breast cancer progresses.", "Disease", 0, 13)],
    )
    _write_json(
        root / f"{JNLPBA}.json",
        [_bigbio_row("jnlpba-1", "BRCA1 protein activates T cells.", "protein", 0, 13)],
    )
    (root / f"{SPECIES_800}.conll").write_text(
        "Escherichia B-Species\ncoli I-Species\ngrows O\n",
        encoding="utf-8",
    )
    (root / f"{BC2GM}.conll").write_text(
        "TP53 B-GENE\nregulates O\nEGFR B-GENE\n",
        encoding="utf-8",
    )


def _write_json(path: Path, rows: list[dict[str, object]]) -> None:
    if len(rows) == 2 and "entities" in rows[0] and "type" in rows[1]:
        rows[0]["entities"].append(rows[1])
        rows = [rows[0]]
    path.write_text(json.dumps({"documents": rows}), encoding="utf-8")


def _bigbio_row(
    record_id: str,
    text: str,
    label: str,
    start: int,
    end: int,
) -> dict[str, object]:
    return {
        "entities": [_bigbio_entity_row(label, start, end, text[start:end])],
        "id": record_id,
        "passages": [{"offsets": [[0, len(text)]], "text": text}],
    }


def _bigbio_entity_row(
    label: str,
    start: int,
    end: int,
    text: str,
) -> dict[str, object]:
    return {
        "id": f"T{start}-{end}",
        "offsets": [[start, end]],
        "text": [text],
        "type": label,
    }
