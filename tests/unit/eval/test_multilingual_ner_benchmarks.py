"""Tests for multilingual clinical NER benchmark loaders and scorecards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from openmed.core.labels import CONDITION, DATE, MEDICATION, OTHER, PERSON, PROCEDURE
from openmed.eval.datasets import (
    CANTEMIST,
    CMEEE,
    DEFT,
    MULTILINGUAL_NER,
    PHARMACONER,
    MultilingualNerCorpusRequired,
    assert_no_gated_content_committed,
    load_multilingual_ner_fixtures,
)
from openmed.eval.datasets.cantemist import load_cantemist
from openmed.eval.datasets.cmeee import CMEEE_PATH_ENV, load_cmeee
from openmed.eval.datasets.deft import load_deft
from openmed.eval.datasets.licenses import license_for
from openmed.eval.datasets.pharmaconer import load_pharmaconer
from openmed.eval.harness import (
    BenchmarkFixture,
    check_training_manifest_overlap,
    run_multilingual_ner_scorecard,
)
from openmed.eval.suites import load_suite_fixtures, suite_metadata

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "multilingual_ner"


def test_loaders_parse_synthetic_smoke_fixtures() -> None:
    assert_no_gated_content_committed(FIXTURE_ROOT)
    expected = {
        PHARMACONER: [MEDICATION],
        CANTEMIST: [CONDITION],
        DEFT: [CONDITION, PROCEDURE],
        CMEEE: [CONDITION, MEDICATION],
    }

    for benchmark, loader in _loaders().items():
        result = loader(_path(benchmark), allow_repo_path=True)
        fixtures = result.to_benchmark_fixtures()

        assert result.unmapped_labels == ()
        assert len(fixtures) == 1
        fixture = fixtures[0]
        assert fixture.metadata["benchmark"] == benchmark
        assert fixture.metadata["suite"] == MULTILINGUAL_NER
        assert fixture.metadata["text_hash"].startswith("sha256:")
        assert [span.label for span in fixture.gold_spans] == expected[benchmark]
        for span in fixture.gold_spans:
            assert fixture.text[span.start : span.end] == span.text
            assert span.metadata["source_label"]
            assert span.metadata["unmapped_label"] is False


@pytest.fixture
def block_meddocan_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject_network(*args: object, **kwargs: object) -> None:
        pytest.fail("MEDDOCAN loader attempted to open a socket")

    monkeypatch.setattr("socket.socket", reject_network)


@pytest.mark.usefixtures("block_meddocan_network")
@pytest.mark.parametrize("unknown_label", ["ETIQUETA_SINTETICA", "例FECHAS"])
def test_meddocan_loads_synthetic_brat_pairs(
    tmp_path: Path, unknown_label: str
) -> None:
    from openmed.eval.datasets.meddocan import load_meddocan

    text = "Revisión de Ágata de Prueba.\r\nFecha: 8 de abril. Código: ZETA."
    spans = [
        ("NOMBRE_SUJETO_ASISTENCIA", "Ágata de Prueba", PERSON),
        ("FECHAS", "8 de abril", DATE),
        (unknown_label, "ZETA", OTHER),
    ]
    annotations = []
    for index, (source_label, mention, _) in enumerate(spans, start=1):
        start = text.index(mention)
        end = start + len(mention)
        annotations.append(f"T{index}\t{source_label} {start} {end}\t{mention}\n")
    (tmp_path / "01-annotated.txt").write_bytes(text.encode("utf-8"))
    (tmp_path / "01-annotated.ann").write_text("".join(annotations), encoding="utf-8")
    (tmp_path / "02-empty.txt").write_text(
        "Consulta de seguimiento sin identificadores.", encoding="utf-8"
    )
    (tmp_path / "02-empty.ann").write_text("", encoding="utf-8")

    result = load_meddocan(tmp_path, split="validation")

    assert result.benchmark == "meddocan"
    assert result.split == "validation"
    assert result.fixture_count == 2
    assert result.unmapped_labels == (unknown_label,)
    annotated, empty = result.to_benchmark_fixtures()
    assert annotated.text == text
    assert annotated.language == "es"
    assert annotated.metadata["split"] == "validation"
    assert annotated.metadata["suite"] == MULTILINGUAL_NER
    assert annotated.metadata["task"] == "deidentification"
    assert [
        (span.source_label, span.text, span.canonical_label)
        for span in result.records[0].spans
    ] == spans
    assert [(span.text, span.label) for span in annotated.gold_spans] == [
        (mention, label) for _, mention, label in spans
    ]
    assert [span.metadata["unmapped_label"] for span in annotated.gold_spans] == [
        False,
        False,
        True,
    ]
    for span in annotated.gold_spans:
        assert annotated.text[span.start : span.end] == span.text
    report = run_multilingual_ner_scorecard(
        [annotated, empty], model_name="synthetic", runner=_identity_runner
    )
    (unknown_ref,) = report.metrics["unmapped_labels"]["meddocan"]
    assert unknown_ref.startswith("sha256:")
    assert annotated.gold_spans[-1].metadata["source_label"] == unknown_ref
    assert unknown_label not in repr(report)
    assert not empty.gold_spans
    assert load_multilingual_ner_fixtures(
        tmp_path, benchmarks=("meddocan",), split="validation"
    ) == [annotated, empty]
    assert license_for("meddocan").dataset.casefold() == "meddocan"


def test_meddocan_scores_once_per_canonical_span(tmp_path: Path) -> None:
    from openmed.eval.datasets.meddocan import load_meddocan

    (tmp_path / "document.txt").write_text("Persona Ámbar", encoding="utf-8")
    (tmp_path / "document.ann").write_text(
        "T1\tNOMBRE_SUJETO_ASISTENCIA 0 13\tPersona Ámbar\n"
        "T2\tNOMBRE_PERSONAL_SANITARIO 0 13\tPersona Ámbar\n",
        encoding="utf-8",
    )

    result = load_meddocan(tmp_path)
    assert len(result.records[0].spans) == 2
    (fixture,) = result.to_benchmark_fixtures()
    assert [(span.start, span.end, span.label) for span in fixture.gold_spans] == [
        (0, 13, PERSON)
    ]
    report = run_multilingual_ner_scorecard(
        [fixture], model_name="synthetic", runner=_identity_runner
    )
    (row,) = report.metrics["per_benchmark_language"]
    assert row["exact_span_f1"]["f1"] == 1.0


def test_meddocan_uses_requested_native_split(tmp_path: Path) -> None:
    from openmed.eval.datasets.meddocan import load_meddocan

    for native_split in ("dev", "test"):
        brat = tmp_path / "meddocan" / native_split / "brat"
        brat.mkdir(parents=True)
        (brat / "document.txt").write_text(
            f"Ejemplo sintético para {native_split}.", encoding="utf-8"
        )
        (brat / "document.ann").write_text("", encoding="utf-8")

    result = load_meddocan(tmp_path, split="validation")

    assert result.fixture_count == 1
    assert result.records[0].text == "Ejemplo sintético para dev."


@pytest.mark.usefixtures("block_meddocan_network")
def test_meddocan_requires_explicit_local_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openmed.eval.datasets.meddocan import load_meddocan

    with pytest.raises(MultilingualNerCorpusRequired, match="explicit local"):
        load_meddocan()

    with pytest.raises(MultilingualNerCorpusRequired) as error:
        load_meddocan(tmp_path / "missing")

    assert str(tmp_path) not in str(error.value)
    (tmp_path / "document.txt").write_text("Nota de prueba.", encoding="utf-8")
    (tmp_path / "document.ann").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(MultilingualNerCorpusRequired, match="explicit local"):
        load_meddocan("")
    with pytest.raises(MultilingualNerCorpusRequired, match="explicit local"):
        load_multilingual_ner_fixtures("", benchmarks=("meddocan",))
    assert load_meddocan(Path(".")).fixture_count == 1


def test_meddocan_rejects_split_directories_below_an_unknown_wrapper(
    tmp_path: Path,
) -> None:
    from openmed.eval.datasets.meddocan import load_meddocan

    for split in ("train", "test"):
        directory = tmp_path / "wrapper" / split / "brat"
        directory.mkdir(parents=True)
        (directory / f"synthetic-{split}.txt").write_text(
            "Nota de prueba.", encoding="utf-8"
        )
        (directory / f"synthetic-{split}.ann").write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="split"):
        load_meddocan(tmp_path)


@pytest.mark.parametrize("orphan_extension", [".ann", ".txt"])
def test_meddocan_rejects_missing_brat_pair(
    tmp_path: Path, orphan_extension: str
) -> None:
    from openmed.eval.datasets.meddocan import load_meddocan

    (tmp_path / f"orphan{orphan_extension}").write_text("", encoding="utf-8")

    with pytest.raises(ValueError) as error:
        load_meddocan(tmp_path)

    assert str(tmp_path) not in str(error.value)


@pytest.mark.parametrize("offset_range", ["1 9", "0 999"])
def test_meddocan_rejects_invalid_offsets_without_raw_text(
    tmp_path: Path, offset_range: str
) -> None:
    from openmed.eval.datasets.meddocan import load_meddocan

    text = "Ágata ficticia en consulta de prueba."
    mention = "Ágata ficticia"
    (tmp_path / "offsets.txt").write_text(text, encoding="utf-8")
    (tmp_path / "offsets.ann").write_text(
        f"T1\tNOMBRE_SUJETO_ASISTENCIA {offset_range}\t{mention}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as error:
        load_meddocan(tmp_path)

    assert str(tmp_path) not in str(error.value)
    assert text not in str(error.value)
    assert mention not in str(error.value)


def test_cmeee_parses_native_inclusive_offsets() -> None:
    result = load_cmeee(_path(CMEEE), allow_repo_path=True)
    record = result.records[0]

    assert [(span.start, span.end) for span in record.spans] == [(6, 8), (10, 14)]
    assert [span.source_label for span in record.spans] == ["dis", "dru"]
    assert [span.text for span in record.spans] == ["肺炎", "阿莫西林"]


def test_cmeee_rejects_native_entity_offset_mismatch(tmp_path: Path) -> None:
    payload = {
        "id": "cmeee-mismatch",
        "text": "肺炎与胃炎",
        "entities": [{"start_idx": 3, "end_idx": 4, "type": "dis", "entity": "肺炎"}],
    }
    path = tmp_path / "cmeee.json"
    path.write_text(json.dumps([payload]), encoding="utf-8")

    with pytest.raises(ValueError, match="span text mismatch"):
        load_cmeee(path)


def test_cmeee_rejects_incomplete_native_offsets(tmp_path: Path) -> None:
    payload = {
        "id": "cmeee-incomplete",
        "text": "肺炎",
        "entities": [{"start_idx": 0, "type": "dis", "entity": "肺炎"}],
    }
    path = tmp_path / "cmeee.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="integer start_idx and end_idx"):
        load_cmeee(path)


def test_generic_loader_rejects_mismatched_duplicate_mention(tmp_path: Path) -> None:
    payload = {
        "id": "pharmaconer-ambiguous",
        "text": "aspirin then aspirin",
        "spans": [
            {
                "start": 1,
                "end": 8,
                "label": "medication",
                "text": "aspirin",
            }
        ],
    }
    path = tmp_path / "pharmaconer.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="span text mismatch"):
        load_pharmaconer(path)


def test_loaders_require_explicit_external_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(CMEEE_PATH_ENV, raising=False)
    for loader in _loaders().values():
        with pytest.raises(MultilingualNerCorpusRequired, match="explicit local"):
            loader()

        with pytest.raises(MultilingualNerCorpusRequired, match="repository tree"):
            loader(_path(PHARMACONER))


def test_suite_registry_loads_multilingual_ner_smoke_fixtures() -> None:
    fixtures = load_suite_fixtures(
        MULTILINGUAL_NER,
        paths=_paths(),
        allow_repo_path=True,
    )
    metadata = suite_metadata(MULTILINGUAL_NER)

    assert len(fixtures) == 4
    assert {fixture.metadata["benchmark"] for fixture in fixtures} == set(_paths())
    assert metadata["suite"] == MULTILINGUAL_NER
    assert metadata["redistribution"] == "no licensed benchmark corpus text is bundled"
    assert metadata["languages"][CMEEE] == "zh"


def test_multilingual_scorecard_gates_per_language_benchmark_f1() -> None:
    fixtures = load_multilingual_ner_fixtures(_paths(), allow_repo_path=True)

    report = run_multilingual_ner_scorecard(
        fixtures,
        model_name="synthetic-perfect",
        runner=_identity_runner,
        min_exact_span_f1=0.85,
    )

    assert report.metrics["gate"]["passed"] is True
    assert report.metrics["gate"]["failures"] == []
    assert len(report.metrics["per_benchmark_language"]) == 4
    assert {
        (row["benchmark"], row["language"])
        for row in report.metrics["per_benchmark_language"]
    } == {
        (PHARMACONER, "es"),
        (CANTEMIST, "es"),
        (DEFT, "fr"),
        (CMEEE, "zh"),
    }
    for row in report.metrics["scorecard"]:
        assert row["exact_span_f1"]["f1"] == pytest.approx(1.0)
        assert row["precision"] == pytest.approx(1.0)
        assert row["recall"] == pytest.approx(1.0)
    per_language = {row["language"]: row for row in report.metrics["per_language"]}
    assert set(per_language) == {"es", "fr", "zh"}
    assert per_language["es"]["exact_span_f1"]["f1"] == pytest.approx(1.0)


def test_unmapped_labels_are_reported_not_dropped(tmp_path: Path) -> None:
    text = "Synthetic record mentions SAMPLE."
    start = text.index("SAMPLE")
    payload = {
        "id": "pharmaconer-unmapped",
        "language": "es",
        "spans": [
            {
                "end": start + len("SAMPLE"),
                "label": "UNEXPECTED_TYPE",
                "start": start,
                "text": "SAMPLE",
            }
        ],
        "text": text,
    }
    path = tmp_path / "pharmaconer.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    result = load_pharmaconer(path)
    fixture = result.to_benchmark_fixtures()[0]
    report = run_multilingual_ner_scorecard(
        [fixture],
        model_name="synthetic-perfect",
        runner=_identity_runner,
    )

    assert result.unmapped_labels == ("UNEXPECTED_TYPE",)
    assert fixture.gold_spans[0].label == OTHER
    assert fixture.gold_spans[0].metadata["unmapped_label"] is True
    assert report.metrics["unmapped_labels"] == {PHARMACONER: ["UNEXPECTED_TYPE"]}


def test_training_manifest_overlap_flags_eval_leakage(tmp_path: Path) -> None:
    fixture = load_pharmaconer(
        _path(PHARMACONER),
        allow_repo_path=True,
    ).to_benchmark_fixtures()[0]
    manifest = tmp_path / "train_manifest.jsonl"
    manifest.write_text(
        json.dumps({"record_id": "train-1", "text_hash": fixture.metadata["text_hash"]})
        + "\n",
        encoding="utf-8",
    )

    findings = check_training_manifest_overlap([fixture], manifest)
    report = run_multilingual_ner_scorecard(
        [fixture],
        model_name="synthetic-perfect",
        runner=_identity_runner,
        training_manifest_path=manifest,
    )

    assert len(findings) == 1
    assert findings[0].fixture_id == fixture.fixture_id
    assert findings[0].overlap_key == fixture.metadata["text_hash"]
    assert report.metrics["train_eval_overlap"]["finding_count"] == 1
    assert report.metrics["train_eval_overlap"]["passed"] is False
    assert report.metrics["gate"]["passed"] is False
    assert report.metrics["gate"]["failures"] == [
        {"finding_count": 1, "reason": "train_eval_overlap"}
    ]


def _identity_runner(
    fixture: BenchmarkFixture,
    model_name: str,
    device: str,
) -> tuple[Any, ...]:
    _ = (model_name, device)
    return tuple(fixture.gold_spans)


def _path(benchmark: str) -> Path:
    return FIXTURE_ROOT / f"{benchmark}.jsonl"


def _paths() -> dict[str, Path]:
    return {benchmark: _path(benchmark) for benchmark in _loaders()}


def _loaders() -> dict[str, Any]:
    return {
        PHARMACONER: load_pharmaconer,
        CANTEMIST: load_cantemist,
        DEFT: load_deft,
        CMEEE: load_cmeee,
    }
