"""CLI validation and publication before any model is loaded."""

import pytest

from examples import evaluate_spacy_ner as evaluation


def test_external_without_grid(monkeypatch, capsys, tmp_path):
    from examples import _spacy_ncbi

    path = tmp_path / "test.jsonl"
    path.write_text("{}")
    monkeypatch.setattr(_spacy_ncbi, "load_test", lambda p: [dict(split="test")])

    def run(args, rows, digest):
        assert args.thresholds is args.fixture is None
        assert args.ncbi_test == path and args.reference_threshold == 0.60
        return {"aggregate": True}

    monkeypatch.setattr(evaluation, "run_evaluation", run)
    assert (
        evaluation.main(
            [
                "--model-dir",
                str(tmp_path),
                "--reference-threshold",
                "0.60",
                "--ncbi-test",
                str(path),
            ]
        )
        == 0
    )
    assert "aggregate" in capsys.readouterr().out


def test_fixture_separation():
    docs = evaluation.load_fixture()
    dev = [row for row in docs if row["split"] == "dev"]
    assert len(dev) == sum(len(row["mentions"]) for row in dev) == 30
    assert {row["split"] for row in docs} == {"dev", "heldout", "stress"}


def test_invalid_arguments(capsys, subtests):
    for args in [
        ["--thresholds"],
        ["--thresholds", "nan"],
        ["--thresholds", "2"],
        ["--ncbi-test", "none", "--thresholds", "0.6"],
        ["--ncbi-test", "none", "--fixture", "none"],
    ]:
        with subtests.test(args=args):
            assert (
                evaluation.main(
                    ["--model-name", "PRIVATE", "--reference-threshold", "0.6", *args]
                )
                == 2
            )
            captured = capsys.readouterr()
            assert not captured.out and "PRIVATE" not in captured.err


def test_atomic_publish_and_cli(tmp_path, monkeypatch):
    import json

    output = tmp_path / "out.json"
    seen = []

    def fake_run(args, rows, digest):
        seen.append((args.model_name, args.thresholds))
        return {"schema_version": 1}

    monkeypatch.setattr(evaluation, "run_evaluation", fake_run)
    assert (
        evaluation.main(
            ["--model-name", "disease_detection_superclinical", "--output", str(output)]
        )
        == 0
    )
    assert (
        evaluation.main(
            [
                "--model-name",
                "pharma_detection_superclinical",
                "--thresholds",
                "0.25",
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert json.loads(output.read_text()) == {"schema_version": 1}
    assert seen == [
        ("disease_detection_superclinical", evaluation.GRID),
        ("pharma_detection_superclinical", [0.25]),
    ]


def test_unknown_model_rejected_before_input_read(monkeypatch, tmp_path):
    from pathlib import Path

    def forbidden(*args):
        pytest.fail("Input read before validating the model")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    assert (
        evaluation.main(
            ["--model-name", "absent/unknown", "--ncbi-test", str(tmp_path / "absent")]
        )
        == 2
    )


def test_model_preflight_follows_factory_identity(tmp_path, monkeypatch):
    from pathlib import Path

    from examples._spacy_operating_points import validate_model
    from openmed.core.config import get_config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(get_config(), "default_org", "OpenMed")
    short = "OpenMed-NER-DiseaseDetect-SuperClinical-434M"
    args = evaluation._parse(["--model-name", short])
    assert args.reference_threshold is None
    (tmp_path / "OpenMed" / short).mkdir(parents=True)
    with pytest.raises(ValueError, match="directory"):
        validate_model(args)

    def forbidden(*args):
        pytest.fail("Resolved local directory must be rejected before reading data")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    assert (
        evaluation.main(
            [
                "--model-name",
                "disease_detection_superclinical",
                "--ncbi-test",
                "missing",
            ]
        )
        == 2
    )
