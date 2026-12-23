"""Offline tests for the bundled PII model qualification harness."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "release" / "qualify_bundled_pii_model.py"
TINY_MODEL = ROOT / "tests" / "fixtures" / "onnx" / "tiny_pii"
spec = importlib.util.spec_from_file_location("qualify_bundled_pii_model", SCRIPT)
assert spec and spec.loader
qualify = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = qualify
spec.loader.exec_module(qualify)

REPO_ID = "OpenMed/Tiny-Synthetic-PII-onnx"
REVISION = "0" * 40
FIXTURE_ROWS = (
    {
        "id": "tiny-01",
        "language": "en",
        "text": "Patient Avery Quill called from 555-0100 on 2031-04-12 .",
        "gold_spans": [
            {"label": "PERSON", "start": 8, "end": 19},
            {"label": "PHONE", "start": 32, "end": 40},
            {"label": "DATE", "start": 44, "end": 54},
        ],
    },
    {
        "id": "tiny-02",
        "language": "en",
        "text": "Rowan Vance email r.vance@example.net was reviewed .",
        "gold_spans": [
            {"label": "PERSON", "start": 0, "end": 11},
            {"label": "EMAIL", "start": 18, "end": 37},
        ],
    },
)
SENTINELS = ("Avery", "Quill", "555-0100", "Rowan", "Vance", "r.vance@example.net")


@pytest.fixture(autouse=True)
def _restore_offline_env(monkeypatch):
    # The harness sets Hugging Face offline flags process-wide; restore them.
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")


def _suite(tmp_path: Path) -> Path:
    path = tmp_path / "suite.jsonl"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in FIXTURE_ROWS), encoding="utf-8"
    )
    return path


def _artifact(tmp_path: Path, *, card_license: str = "apache-2.0") -> Path:
    directory = tmp_path / "artifact"
    directory.mkdir()
    (directory / "model.onnx").write_bytes(b"fp32-graph" * 40)
    (directory / "model_int8.onnx").write_bytes(b"int8-graph" * 10)
    (directory / "tokenizer.json").write_text('{"model": {}}', encoding="utf-8")
    (directory / "config.json").write_text('{"id2label": {}}', encoding="utf-8")
    (directory / "README.md").write_text(
        f"---\nlicense: {card_license}\nbase_model: example/base\n---\n# Tiny\n",
        encoding="utf-8",
    )
    return directory


def _spec(**overrides) -> qualify.CandidateSpec:
    data = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "license": "apache-2.0",
        "source_model": {"repo_id": "example/source", "license": "apache-2.0"},
        "base_model": {"repo_id": "example/base", "license": "mit"},
        "training_data": [
            {"id": "example/synthetic-pii", "license": "cc-by-4.0", "synthetic": True}
        ],
    }
    data.update(overrides)
    return qualify.CandidateSpec.from_mapping(data)


def _fixtures(tmp_path: Path):
    fixtures, _ = qualify.load_suites([_suite(tmp_path)], "en")
    return fixtures


def _gold_predictor(*, int8_drop: tuple[int, int] | None = None):
    """Return gold spans; optionally drop one character range for INT8."""
    by_text = {row["text"]: row["gold_spans"] for row in FIXTURE_ROWS}

    def predict(view: str, variant: str, text: str):
        spans = [dict(span) for span in by_text[text]]
        if int8_drop and variant == "int8":
            start, end = int8_drop
            spans = [
                span
                for span in spans
                if not (span["start"], span["end"]) == (start, end)
            ]
        return spans

    return predict


def test_committed_candidate_file_pins_revisions_and_clean_provenance():
    specs = qualify.load_candidate_specs(qualify.DEFAULT_CANDIDATES_FILE)
    assert specs
    for candidate in specs.values():
        assert len(candidate.revision) == 40
        assert set(candidate.graph_sha256) == {"fp32", "int8"}
        evidence, reasons = qualify.provenance_findings(candidate, None)
        assert reasons == []
        assert all(not row["restricted"] for row in evidence["training_data"])


def test_qualified_candidate_is_chosen_for_a_companion_wheel(tmp_path):
    artifact = _artifact(tmp_path)
    criteria = qualify.Criteria()
    record = qualify.qualify_candidate(
        _spec(),
        criteria,
        artifact_dir=artifact,
        fixtures=_fixtures(tmp_path),
        predictor=_gold_predictor(),
    )
    assert record["qualified"] is True
    assert record["reasons"] == []
    int8 = record["sizes"]["variants"]["int8"]
    assert int8["graph_bytes"] == 100
    assert int8["bundle_bytes"] == 100 + record["sizes"]["runtime_bytes"]
    assert record["sizes"]["runtime_files"] == ["config.json", "tokenizer.json"]
    pipeline = record["recall"]["views"]["pipeline"]["int8"]
    assert pipeline["critical_leaks"] == 0
    assert pipeline["direct_identifier_recall"]["min_label"] == 1.0
    assert record["recall"]["direct_identifier_labels"] == ["EMAIL", "PERSON", "PHONE"]
    assert record["recall"]["int8_recall_delta"]["max_delta"] == 0.0

    decision = qualify.decide([record], criteria)
    assert decision["chosen"] == REPO_ID
    assert decision["distribution"] == "companion_wheel"


def test_int8_recall_loss_is_reported_per_label_and_blocks(tmp_path):
    record = qualify.qualify_candidate(
        _spec(),
        qualify.Criteria(),
        artifact_dir=_artifact(tmp_path),
        fixtures=_fixtures(tmp_path),
        predictor=_gold_predictor(int8_drop=(32, 40)),
    )
    delta = record["recall"]["int8_recall_delta"]
    assert delta["per_label"]["PHONE"] == 1.0
    assert delta["per_label"]["PERSON"] == 0.0
    assert delta["passed"] is False
    assert record["recall"]["views"]["pipeline"]["int8"]["critical_leaks"] == 1
    assert record["recall"]["views"]["pipeline"]["fp32"]["critical_leaks"] == 0
    assert {
        "critical_leak",
        "direct_identifier_recall_below_floor",
        "int8_recall_delta_exceeded",
    } <= set(record["reasons"])
    assert qualify.decide([record], qualify.Criteria())["chosen"] is None


def test_label_agnostic_coverage_counts_split_name_predictions(tmp_path):
    fixtures = _fixtures(tmp_path)
    spans = {
        "tiny-01": [
            {"label": "FIRST_NAME", "start": 8, "end": 13},
            {"label": "LAST_NAME", "start": 14, "end": 19},
        ],
        "tiny-02": [{"label": "FIRST_NAME", "start": 0, "end": 5}],
    }
    coverage = qualify.coverage_by_label(fixtures, spans)
    # The space between first and last name is not an identifier character.
    assert coverage["PERSON"]["gold_chars"] == 20
    assert coverage["PERSON"]["covered_chars"] == 15
    assert coverage["PHONE"]["recall"] == 0.0


@pytest.mark.parametrize(
    ("overrides", "card_license", "reason"),
    [
        ({"license": "gpl-3.0"}, "gpl-3.0", "license_not_allowed"),
        ({}, "mit", "card_license_mismatch"),
        (
            {"base_model": {"repo_id": "example/base", "license": "cc-by-nc-4.0"}},
            "apache-2.0",
            "base_model_license_not_allowed",
        ),
        (
            {"training_data": [{"id": "example/i2b2-2014-deid", "license": "mit"}]},
            "apache-2.0",
            "training_data_restricted",
        ),
        (
            {"training_data": [{"id": "example/notes", "license": "other"}]},
            "apache-2.0",
            "training_data_license_not_allowed",
        ),
        (
            {
                "training_data": [
                    {"id": "example/notes", "license": "mit", "gated": True}
                ]
            },
            "apache-2.0",
            "training_data_gated",
        ),
    ],
    ids=[
        "model-license",
        "card-mismatch",
        "base-license",
        "dua-data",
        "data-license",
        "gated-data",
    ],
)
def test_provenance_rejections(tmp_path, overrides, card_license, reason):
    record = qualify.qualify_candidate(
        _spec(**overrides),
        qualify.Criteria(),
        artifact_dir=_artifact(tmp_path, card_license=card_license),
        fixtures=_fixtures(tmp_path),
        predictor=_gold_predictor(),
    )
    assert reason in record["reasons"]
    assert record["qualified"] is False


def test_pinned_graph_digest_mismatch_is_rejected(tmp_path):
    artifact = _artifact(tmp_path)
    record = qualify.qualify_candidate(
        _spec(graph_sha256={"int8": "f" * 64}),
        qualify.Criteria(),
        artifact_dir=artifact,
        fixtures=_fixtures(tmp_path),
        predictor=_gold_predictor(),
    )
    assert "artifact_digest_mismatch" in record["reasons"]
    expected = hashlib.sha256((artifact / "model_int8.onnx").read_bytes()).hexdigest()
    assert record["digests"]["model_int8.onnx"] == expected


def test_size_budget_and_pypi_limit_drive_the_distribution(tmp_path):
    artifact = _artifact(tmp_path)
    tight = qualify.Criteria(max_bundle_bytes=50)
    record = qualify.qualify_candidate(
        _spec(),
        tight,
        artifact_dir=artifact,
        fixtures=_fixtures(tmp_path),
        predictor=_gold_predictor(),
    )
    assert "bundle_over_size_budget" in record["reasons"]

    # A candidate inside the budget but above PyPI's per-file limit would need a
    # first-run download rather than a companion wheel.
    lenient = qualify.Criteria(pypi_file_limit_bytes=50, max_bundle_bytes=10_000)
    record = qualify.qualify_candidate(
        _spec(),
        lenient,
        artifact_dir=artifact,
        fixtures=_fixtures(tmp_path),
        predictor=_gold_predictor(),
    )
    assert record["sizes"]["variants"]["int8"]["fits_pypi_default_limit"] is False
    assert qualify.decide([record], lenient)["distribution"] == "first_run_download"


def test_size_only_candidate_reports_recall_not_measured():
    listing = {
        "sha": REVISION,
        "siblings": [
            {"rfilename": "model.onnx", "size": 500},
            {"rfilename": "model_int8.onnx", "size": 200},
            {"rfilename": "tokenizer.json", "size": 30},
            {"rfilename": "model.ort", "size": 999},
        ],
    }
    record = qualify.qualify_candidate(
        _spec(), qualify.Criteria(), size_metadata=listing
    )
    assert record["measurement_source"] == "hub_listing"
    assert record["recall"] is None
    assert record["recall_status"] == "not_measured"
    assert record["reasons"] == ["recall_not_measured"]
    assert record["sizes"]["variants"]["int8"]["bundle_bytes"] == 230

    stale = dict(listing, sha="1" * 40)
    record = qualify.qualify_candidate(_spec(), qualify.Criteria(), size_metadata=stale)
    assert "size_metadata_revision_mismatch" in record["reasons"]


def test_candidate_file_validation_is_value_free(tmp_path):
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps({"schema_version": 1, "candidates": [{}]}))
    with pytest.raises(qualify.QualificationError) as error:
        qualify.load_candidate_specs(path)
    assert "repo_id" in str(error.value)


def _write_candidates(tmp_path: Path, artifact: Path) -> Path:
    path = tmp_path / "candidates.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "candidates": [
                    {
                        "repo_id": REPO_ID,
                        "revision": REVISION,
                        "license": "apache-2.0",
                        "graph_sha256": {
                            variant: hashlib.sha256(
                                (artifact / name).read_bytes()
                            ).hexdigest()
                            for variant, name in qualify.VARIANT_FILES.items()
                        },
                        "source_model": {"repo_id": "a/b", "license": "apache-2.0"},
                        "base_model": {"repo_id": "c/d", "license": "mit"},
                        "training_data": [
                            {"id": "e/f", "license": "cc-by-4.0", "synthetic": True}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_cli_writes_a_value_free_report(tmp_path, monkeypatch, capsys):
    artifact = _artifact(tmp_path)
    monkeypatch.setattr(
        qualify, "onnx_predictor", lambda directory, threshold: _gold_predictor()
    )
    output = tmp_path / "report.json"
    exit_code = qualify.main(
        [
            "--candidate",
            f"{REPO_ID}={artifact}",
            "--candidates-file",
            str(_write_candidates(tmp_path, artifact)),
            "--suite",
            str(_suite(tmp_path)),
            "--output",
            str(output),
        ]
    )
    assert exit_code == 0
    rendered = output.read_text(encoding="utf-8")
    assert rendered == capsys.readouterr().out
    report = json.loads(rendered)
    assert report["schema_version"] == qualify.REPORT_SCHEMA_VERSION
    assert report["decision"]["chosen"] == REPO_ID
    assert report["suite"]["fixtures"] == 2
    for sentinel in SENTINELS:
        assert sentinel not in rendered
    assert str(tmp_path) not in rendered


def test_cli_rejects_unknown_candidates(tmp_path, capsys):
    artifact = _artifact(tmp_path)
    exit_code = qualify.main(
        [
            "--candidate",
            f"Other/Repo={artifact}",
            "--candidates-file",
            str(_write_candidates(tmp_path, artifact)),
        ]
    )
    assert exit_code == 2
    assert "committed candidate file" in capsys.readouterr().err


def test_tiny_onnx_model_runs_end_to_end_without_network(tmp_path, monkeypatch):
    """Measure the committed tiny synthetic ONNX model through both views."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    for module in ("torch", "transformers"):
        monkeypatch.setitem(sys.modules, module, None)
    artifact = tmp_path / "artifact"
    shutil.copytree(TINY_MODEL, artifact)
    (artifact / "README.md").write_text("---\nlicense: apache-2.0\n---\n")
    output = tmp_path / "report.json"
    exit_code = qualify.main(
        [
            "--candidate",
            f"{REPO_ID}={artifact}",
            "--candidates-file",
            str(_write_candidates(tmp_path, artifact)),
            "--suite",
            str(_suite(tmp_path)),
            "--output",
            str(output),
        ]
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    record = report["candidates"][0]
    assert record["recall_status"] == "measured"
    for view in qualify.VIEWS:
        for variant in qualify.VARIANTS:
            scores = record["recall"]["views"][view][variant]
            assert scores["critical_leaks"] == 0
            assert scores["span_integrity"]["violations"] == 0
    assert record["recall"]["int8_recall_delta"]["passed"] is True
    assert exit_code == 0
    assert report["decision"]["distribution"] == "companion_wheel"
