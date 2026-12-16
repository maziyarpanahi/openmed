"""Tests for ONNX and quantized Hugging Face publishing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from openmed.__about__ import __version__
from openmed.core import hf_publish
from openmed.core.hf_publish import HfPublishError, publish_artifact
from openmed.core.manifest_schema import validate_manifest_row


class RepositoryNotFoundError(Exception):
    pass


class FakeApi:
    def __init__(self, *, exists: bool = False) -> None:
        self.exists = exists
        self.created: list[dict[str, object]] = []
        self.uploaded: list[dict[str, object]] = []
        self.uploaded_cards: list[str] = []
        self.info_calls: list[dict[str, object]] = []

    def repo_info(self, **kwargs: object) -> object:
        self.info_calls.append(kwargs)
        if not self.exists:
            raise RepositoryNotFoundError("not found")
        return object()

    def create_repo(self, **kwargs: object) -> None:
        self.created.append(kwargs)
        self.exists = True

    def upload_folder(self, **kwargs: object) -> None:
        self.uploaded.append(kwargs)
        self.uploaded_cards.append(
            (Path(str(kwargs["folder_path"])) / "README.md").read_text(encoding="utf-8")
        )


def test_publish_onnx_artifact_targets_onnx_repo_and_updates_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact = _write_onnx_artifact(tmp_path)
    manifest = tmp_path / "models.jsonl"
    fake_api = FakeApi()
    monkeypatch.setenv("HF_WRITE_TOKEN", "secret-token")

    result = publish_artifact(
        artifact_dir=artifact,
        source_model_id="OpenMed/test-model",
        format_name="onnx",
        formats=["onnx", "webgpu"],
        manifest_path=manifest,
        api=fake_api,
        released="2026-06-27",
        git_sha="abc123",
    )

    assert result.repo_id == "OpenMed/test-model-v1-onnx"
    assert result.manifest_row["formats"] == ["onnx", "webgpu"]
    assert fake_api.created[0]["repo_id"] == "OpenMed/test-model-v1-onnx"
    assert fake_api.uploaded[0]["repo_id"] == "OpenMed/test-model-v1-onnx"
    assert "## Artifact Format" in fake_api.uploaded_cards[0]
    assert "| Runtime artifacts | onnx, webgpu |" in fake_api.uploaded_cards[0]
    assert "secret-token" not in fake_api.uploaded_cards[0]

    rows = _manifest_rows(manifest)
    assert rows == [result.manifest_row]
    assert validate_manifest_row(rows[0], line_number=1) == []


def test_publish_quantized_artifact_merges_format_without_duplicate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact = _write_onnx_artifact(tmp_path)
    manifest = tmp_path / "models.jsonl"
    existing = {
        "repo_id": "OpenMed/test-model-v1-onnx-int8",
        "formats": ["onnx"],
    }
    manifest.write_text(json.dumps(existing) + "\n", encoding="utf-8")
    fake_api = FakeApi()
    monkeypatch.setenv("HF_WRITE_TOKEN", "secret-token")

    result = publish_artifact(
        artifact_dir=artifact,
        source_model_id="OpenMed/test-model",
        format_name="int8",
        formats=["onnx", "int8", "int8"],
        manifest_path=manifest,
        api=fake_api,
        released="2026-06-27",
        git_sha="abc123",
    )

    assert result.repo_id == "OpenMed/test-model-v1-onnx-int8"
    assert result.manifest_row["formats"] == ["onnx", "int8"]
    assert "| Quantization | int8 |" in fake_api.uploaded_cards[0]
    rows = _manifest_rows(manifest)
    assert rows[0]["formats"] == ["onnx", "int8"]
    assert rows[0]["formats"].count("int8") == 1
    assert validate_manifest_row(rows[0], line_number=1) == []


def test_publish_android_onnx_artifact_renders_runtime_formats(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact = _write_onnx_artifact(tmp_path)
    manifest = tmp_path / "models.jsonl"
    fake_api = FakeApi()
    monkeypatch.setenv("HF_WRITE_TOKEN", "secret-token")

    result = publish_artifact(
        artifact_dir=artifact,
        source_model_id="OpenMed/test-model",
        format_name="onnx-android",
        formats=["onnx-android", "onnx-int8", "ort-android"],
        manifest_path=manifest,
        api=fake_api,
        released="2026-07-09",
        git_sha="abc123",
        private=True,
    )

    assert result.repo_id == "OpenMed/test-model-v1-onnx-android"
    assert result.manifest_row["formats"] == [
        "onnx-android",
        "int8",
        "ort-android",
    ]
    assert fake_api.created[0]["private"] is True
    card = fake_api.uploaded_cards[0]
    assert "## Included Artifacts" in card
    assert "`model_int8.onnx`" in card
    assert "`model_fp16.onnx`" in card
    assert "`model.ort`" in card
    assert 'pip install --upgrade "openmed[onnx-runtime]"' in card
    assert 'includeGroup("com.github.maziyarpanahi.openmed")' in card
    assert (
        f'implementation("com.github.maziyarpanahi.openmed:openmed:v{__version__}")'
        in card
    )
    assert "2,200+ medical models" in card
    assert "openmed[onnx-runtime]>=" not in card
    assert "master-SNAPSHOT" not in card
    assert "Reproducibility hash" not in card
    rows = _manifest_rows(manifest)
    assert validate_manifest_row(rows[0], line_number=1) == []


def test_publish_onnx_rerun_skips_existing_repo_without_upload(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact = _write_onnx_artifact(tmp_path)
    fake_api = FakeApi(exists=True)
    monkeypatch.setenv("HF_WRITE_TOKEN", "secret-token")

    result = publish_artifact(
        artifact_dir=artifact,
        source_model_id="OpenMed/test-model",
        format_name="onnx",
        api=fake_api,
        released="2026-06-27",
        git_sha="abc123",
    )

    assert result.repo_id == "OpenMed/test-model-v1-onnx"
    assert result.skipped is True
    assert fake_api.info_calls == [
        {
            "repo_id": "OpenMed/test-model-v1-onnx",
            "repo_type": "model",
            "token": "secret-token",
        }
    ]
    assert fake_api.created == []
    assert fake_api.uploaded == []


def test_publish_overwrite_existing_repo_avoids_creation_endpoint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact = _write_onnx_artifact(tmp_path)
    fake_api = FakeApi(exists=True)
    monkeypatch.setenv("HF_WRITE_TOKEN", "secret-token")

    result = publish_artifact(
        artifact_dir=artifact,
        source_model_id="OpenMed/test-model",
        format_name="onnx",
        api=fake_api,
        skip_existing=False,
        released="2026-06-27",
        git_sha="abc123",
    )

    assert result.skipped is False
    assert fake_api.created == []
    assert len(fake_api.uploaded) == 1


def test_publish_token_never_appears_in_logs_or_cli_output(
    tmp_path: Path,
    monkeypatch,
    capsys,
    caplog,
) -> None:
    artifact = _write_onnx_artifact(tmp_path)
    fake_api = FakeApi()
    monkeypatch.setenv("HF_WRITE_TOKEN", "secret-token")
    monkeypatch.setattr(hf_publish, "_load_hf_api", lambda: fake_api)

    hf_publish.main(
        [
            "--model",
            "OpenMed/test-model",
            "--artifact-dir",
            str(artifact),
            "--format",
            "onnx",
            "--formats",
            "onnx,webgpu",
            "--manifest",
            str(tmp_path / "models.jsonl"),
            "--git-sha",
            "abc123",
        ]
    )

    captured = capsys.readouterr()
    assert "secret-token" not in captured.out
    assert "secret-token" not in captured.err
    assert "secret-token" not in caplog.text


def test_publish_refuses_webgpu_without_passing_fp16_gate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact = _write_onnx_artifact(tmp_path, gate=False)
    fake_api = FakeApi()
    monkeypatch.setenv("HF_WRITE_TOKEN", "secret-token")

    with pytest.raises(HfPublishError, match="fp16 parity gate record"):
        publish_artifact(
            artifact_dir=artifact,
            source_model_id="OpenMed/test-model",
            format_name="onnx",
            formats=["onnx", "webgpu"],
            api=fake_api,
            git_sha="abc123",
        )

    assert fake_api.created == []
    assert fake_api.uploaded == []
    assert fake_api.info_calls == []


def test_publish_refuses_webgpu_artifact_replaced_after_the_gate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact = _write_onnx_artifact(tmp_path)
    (artifact / "model.webgpu.onnx").write_bytes(b"ungated-fp16-graph")
    fake_api = FakeApi()
    monkeypatch.setenv("HF_WRITE_TOKEN", "secret-token")

    with pytest.raises(HfPublishError, match="digest does not match") as excinfo:
        publish_artifact(
            artifact_dir=artifact,
            source_model_id="OpenMed/test-model",
            format_name="onnx",
            api=fake_api,
            git_sha="abc123",
        )

    assert str(tmp_path) not in str(excinfo.value)
    assert fake_api.uploaded == []


def test_publish_refuses_requested_webgpu_format_without_onnx_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model.webgpu.onnx").write_bytes(b"fp16-graph")
    fake_api = FakeApi()
    monkeypatch.setenv("HF_WRITE_TOKEN", "secret-token")

    with pytest.raises(HfPublishError, match="fp16 parity gate record"):
        publish_artifact(
            artifact_dir=artifact,
            source_model_id="OpenMed/test-model",
            format_name="onnx-webgpu",
            api=fake_api,
            git_sha="abc123",
        )

    assert fake_api.uploaded == []


def _write_onnx_artifact(tmp_path: Path, *, gate: bool = True) -> Path:
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    webgpu = artifact / "model.webgpu.onnx"
    webgpu.write_bytes(b"fp16-graph")
    (artifact / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bert",
                "id2label": {"0": "O", "1": "B-PERSON", "2": "I-DATE"},
            }
        ),
        encoding="utf-8",
    )
    manifest = {
        "format": "openmed-onnx",
        "formats": ["onnx", "webgpu"],
        "source_model_id": "OpenMed/test-model",
        "artifacts": [
            {"format": "onnx", "path": "model.onnx", "precision": "float32"},
            {"format": "webgpu", "path": "model.webgpu.onnx", "precision": "float16"},
        ],
    }
    if gate:
        manifest["webgpu_fp16_gate"] = {
            "passed": True,
            "tolerances": {"logit_atol": 0.05, "logit_rtol": 0.02},
            "evaluated_lengths": [8, 16],
            "artifact_sha256": hashlib.sha256(webgpu.read_bytes()).hexdigest(),
        }
    (artifact / "openmed-onnx.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    (artifact / "model.onnx").write_bytes(b"onnx")
    return artifact


def _manifest_rows(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
