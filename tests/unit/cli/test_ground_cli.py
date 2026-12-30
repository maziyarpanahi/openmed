"""Focused tests for grounding snapshot and CLI output parity."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from openmed.cli import main_module
from openmed.clinical.grounding import VocabLoader

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "openmed/eval/golden/fixtures/grounding_vocab_synthetic.jsonl"


def test_grounding_import_and_ground_cli_emit_the_shared_contract(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "grounding"
    exit_code = main_module.main(
        [
            "grounding",
            "import",
            "--system",
            "icd10cm",
            "--input",
            str(FIXTURE),
            "--version",
            "synthetic-fixture-1",
            "--cache-dir",
            str(cache_dir),
            "--json",
        ]
    )
    imported = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert imported["ok"] is True
    assert imported["data"]["version"] == "synthetic-fixture-1"

    exit_code = main_module.main(
        [
            "ground",
            "--text",
            "type 2 diabetes",
            "--system",
            "icd10cm",
            "--cache-dir",
            str(cache_dir),
            "--json",
        ]
    )
    output = capsys.readouterr().out
    assert exit_code == 0, output
    payload = json.loads(output)
    assert payload["ok"] is True
    assert payload["data"]["schema_version"] == "openmed.grounding.v1"
    assert payload["data"]["results"][0]["code"] == "E11.9"
    assert payload["data"]["results"][0]["confidence"] == 1.0


def test_grounding_verify_rehashes_imported_artifacts_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "grounding"
    loader = VocabLoader(cache_dir=cache_dir, local_only=True)
    manifest = loader.import_snapshot("icd10cm", FIXTURE, version="synthetic-fixture-1")
    artifact = cache_dir / "icd10cm" / manifest.artifact

    def reject_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("snapshot verification must stay offline")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    command = [
        "grounding",
        "verify",
        "--cache-dir",
        str(cache_dir),
        "--system",
        "icd10cm",
        "--json",
    ]
    expected = {
        "system": "icd10cm",
        "version": "synthetic-fixture-1",
        "artifact": manifest.artifact,
        "status": "ok",
    }
    assert main_module.main(command) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["command"] == "grounding verify"
    assert envelope["ok"] is True
    assert envelope["data"] == {"snapshots": [expected]}

    artifact.write_bytes(artifact.read_bytes() + b"\n")
    assert main_module.main(command) == 1
    output = capsys.readouterr().out
    envelope = json.loads(output)
    assert envelope["ok"] is True
    assert envelope["outcome"] == "check_failed"
    assert envelope["data"] == {"snapshots": [{**expected, "status": "mismatch"}]}
    assert str(cache_dir) not in output


def test_grounding_verify_refuses_missing_selected_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main_module.main(
        [
            "grounding",
            "verify",
            "--system",
            "loinc",
            "--cache-dir",
            str(tmp_path),
            "--json",
        ]
    )
    envelope = json.loads(capsys.readouterr().out)
    assert code == 1
    assert envelope["data"]["snapshots"] == [
        {"system": "loinc", "status": "missing", "version": None, "artifact": None}
    ]


def test_grounding_verify_reports_a_bad_manifest_without_hiding_valid_snapshots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    loader = VocabLoader(cache_dir=tmp_path, local_only=True)
    loader.import_snapshot("icd10cm", FIXTURE, version="synthetic-fixture-1")
    manifest = tmp_path / "loinc" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text("{incomplete", encoding="utf-8")

    assert (
        main_module.main(
            ["grounding", "verify", "--cache-dir", str(tmp_path), "--json"]
        )
        == 1
    )
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["outcome"] == "check_failed"
    assert [
        (row["system"], row["status"]) for row in envelope["data"]["snapshots"]
    ] == [
        ("icd10cm", "ok"),
        ("loinc", "invalid_manifest"),
    ]


def test_ground_cli_rejects_restricted_system_without_endpoint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main_module.main(
        [
            "ground",
            "--text",
            "synthetic finding",
            "--system",
            "snomed",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert payload["error"]["code"] == "restricted_terminology_unconfigured"
    assert "synthetic finding" not in json.dumps(payload)
