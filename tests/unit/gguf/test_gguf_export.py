"""Smoke tests for embedding-backbone GGUF export."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from openmed.gguf.convert import (
    GgufExportError,
    UnsupportedGgufModelError,
    convert,
    verify_gguf_export,
)

convert_module = importlib.import_module("openmed.gguf.convert")


def test_convert_accepts_embedding_stub_and_records_gguf_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model = _write_model_config(
        tmp_path / "sapbert-stub",
        {
            "architectures": ["BertModel"],
            "model_type": "bert",
            "pipeline_tag": "feature-extraction",
            "_commit_hash": "abc123",
        },
    )
    converter = _write_converter_stub(tmp_path)
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        commands.append(command)
        output = Path(command[command.index("--outfile") + 1])
        outtype = command[command.index("--outtype") + 1]
        output.write_bytes(b"GGUF" + outtype.encode("ascii"))
        assert kwargs["check"] is True
        assert kwargs["timeout"] == 3600.0
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(convert_module.subprocess, "run", fake_run)

    output = tmp_path / "export"
    result = convert(
        model,
        output,
        converter_path=converter,
        source_model_id="cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    )

    assert result.formats == ["gguf"]
    assert [artifact.path.name for artifact in result.artifacts] == [
        "model-f16.gguf",
        "model-q8_0.gguf",
    ]
    assert [command[command.index("--outtype") + 1] for command in commands] == [
        "f16",
        "q8_0",
    ]
    assert all(
        artifact.path.read_bytes().startswith(b"GGUF") for artifact in result.artifacts
    )

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == "openmed-gguf"
    assert manifest["format_version"] == 1
    assert manifest["formats"] == ["gguf"]
    assert manifest["task"] == "feature-extraction"
    assert manifest["family"] == "bert"
    assert manifest["architecture"] == "BertModel"
    assert manifest["source_model_id"] == (
        "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
    )
    assert manifest["source_revision"] == "abc123"
    assert manifest["converter"]["outtypes"] == ["f16", "q8_0"]
    assert manifest["artifacts"] == [
        {
            "format": "gguf",
            "path": "model-f16.gguf",
            "precision": "float16",
            "quantization": "F16",
            "sha256": hashlib.sha256(b"GGUFf16").hexdigest(),
            "size_bytes": len(b"GGUFf16"),
        },
        {
            "format": "gguf",
            "path": "model-q8_0.gguf",
            "precision": "q8_0",
            "quantization": "Q8_0",
            "sha256": hashlib.sha256(b"GGUFq8_0").hexdigest(),
            "size_bytes": len(b"GGUFq8_0"),
        },
    ]
    assert json.loads((output / "config.json").read_text()) == json.loads(
        (model / "config.json").read_text()
    )


def test_convert_rejects_token_classification_before_running_converter(
    subtests, tmp_path
) -> None:
    case_root = tmp_path
    for config in [
        {
            "architectures": ["BertForTokenClassification"],
            "model_type": "bert",
        },
        {
            "architectures": ["BertModel"],
            "model_type": "bert",
            "pipeline_tag": "token-classification",
        },
    ]:
        with subtests.test(config=config):
            tmp_path = case_root / str(len(list(case_root.iterdir())))
            tmp_path.mkdir()
            with pytest.MonkeyPatch.context() as monkeypatch:
                model = _write_model_config(tmp_path / "token-classifier", config)
                converter = _write_converter_stub(tmp_path)

                def fail_if_called(*args: object, **kwargs: object) -> None:
                    raise AssertionError(
                        "converter must not run for token-classification"
                    )

                monkeypatch.setattr(convert_module.subprocess, "run", fail_if_called)

                with pytest.raises(
                    UnsupportedGgufModelError,
                    match="does not support token-classification heads.*classifier head",
                ):
                    convert(model, tmp_path / "export", converter_path=converter)


def test_convert_requires_both_outputs_before_publishing_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model = _write_model_config(
        tmp_path / "embedding",
        {"architectures": ["BertModel"], "model_type": "bert"},
    )
    converter = _write_converter_stub(tmp_path)

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        del kwargs
        outtype = command[command.index("--outtype") + 1]
        if outtype == "f16":
            Path(command[command.index("--outfile") + 1]).write_bytes(b"GGUF")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(convert_module.subprocess, "run", fake_run)

    output = tmp_path / "export"
    with pytest.raises(
        RuntimeError,
        match="q8_0 conversion did not write model-q8_0.gguf",
    ):
        convert(model, output, converter_path=converter)

    assert not (output / "model-f16.gguf").exists()
    assert not (output / "openmed-gguf.json").exists()


def test_fresh_export_records_digests_and_passes_verification(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = _fresh_export(monkeypatch, tmp_path)

    manifest = json.loads((output / "openmed-gguf.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == 1
    for entry in manifest["artifacts"]:
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        assert entry["size_bytes"] > 0
        data = (output / entry["path"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["size_bytes"] == len(data)

    result = verify_gguf_export(output)

    assert result.output_dir == output.resolve()
    assert result.manifest_path == output.resolve() / "openmed-gguf.json"
    assert [artifact.path.name for artifact in result.artifacts] == [
        "model-f16.gguf",
        "model-q8_0.gguf",
    ]
    assert [artifact.sha256 for artifact in result.artifacts] == [
        entry["sha256"] for entry in manifest["artifacts"]
    ]


def test_verify_rejects_a_changed_byte(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = _fresh_export(monkeypatch, tmp_path)
    artifact = output / "model-q8_0.gguf"
    data = bytearray(artifact.read_bytes())
    data[-1] ^= 0x01
    artifact.write_bytes(bytes(data))

    with pytest.raises(GgufExportError, match=r"^GGUF artifact digest does not"):
        verify_gguf_export(output)


def test_verify_rejects_truncated_and_deleted_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = _fresh_export(monkeypatch, tmp_path)
    artifact = output / "model-f16.gguf"
    artifact.write_bytes(artifact.read_bytes()[:-1])

    with pytest.raises(GgufExportError, match=r"^GGUF artifact size does not"):
        verify_gguf_export(output)

    artifact.unlink()
    with pytest.raises(GgufExportError, match=r"^GGUF artifact is missing"):
        verify_gguf_export(output)


@pytest.mark.parametrize(
    "bad_path",
    ["../x.gguf", "nested/../../x.gguf", "/tmp/x.gguf", "", 7],
)
def test_verify_rejects_paths_that_leave_the_export_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_path: object,
) -> None:
    output = _fresh_export(monkeypatch, tmp_path)
    outside = tmp_path / "x.gguf"
    outside.write_bytes((output / "model-f16.gguf").read_bytes())
    _edit_manifest(output, lambda manifest: _set_path(manifest, bad_path))

    with pytest.raises(GgufExportError, match=r"^GGUF artifact path") as caught:
        verify_gguf_export(output)

    assert str(tmp_path) not in str(caught.value)


def test_verify_rejects_symlink_that_leaves_the_export_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = _fresh_export(monkeypatch, tmp_path)
    outside = tmp_path / "outside.gguf"
    artifact = output / "model-f16.gguf"
    outside.write_bytes(artifact.read_bytes())
    artifact.unlink()
    artifact.symlink_to(outside)

    with pytest.raises(GgufExportError, match=r"^GGUF artifact path leaves"):
        verify_gguf_export(output)


def test_verify_rejects_manifest_without_digests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = _fresh_export(monkeypatch, tmp_path)

    def strip_digests(manifest: dict) -> None:
        for entry in manifest["artifacts"]:
            del entry["sha256"]
            del entry["size_bytes"]

    _edit_manifest(output, strip_digests)

    with pytest.raises(GgufExportError, match=r"^GGUF manifest has no artifact"):
        verify_gguf_export(output)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda m: m["artifacts"][0].update(sha256="A" * 64), "digest is invalid"),
        (lambda m: m["artifacts"][0].update(size_bytes=0), "size is invalid"),
        (lambda m: m["artifacts"][0].update(size_bytes=True), "size is invalid"),
        (lambda m: m.update(artifacts=[]), "manifest artifacts are invalid"),
        (lambda m: m.update(artifacts=["x"]), "manifest artifacts are invalid"),
        (lambda m: m.update(format="other"), "manifest format is not supported"),
        (lambda m: m.update(format_version=2), "manifest format is not supported"),
    ],
)
def test_verify_rejects_malformed_manifest_entries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    edit,
    message: str,
) -> None:
    output = _fresh_export(monkeypatch, tmp_path)
    _edit_manifest(output, edit)

    with pytest.raises(GgufExportError, match=message):
        verify_gguf_export(output)


def test_verify_rejects_missing_or_unreadable_manifest(tmp_path: Path) -> None:
    with pytest.raises(GgufExportError, match=r"^GGUF manifest not found"):
        verify_gguf_export(tmp_path)

    (tmp_path / "openmed-gguf.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(GgufExportError, match=r"^GGUF manifest is not valid JSON"):
        verify_gguf_export(tmp_path)

    (tmp_path / "openmed-gguf.json").write_text("[]", encoding="utf-8")
    with pytest.raises(GgufExportError, match=r"^GGUF manifest format is not"):
        verify_gguf_export(tmp_path)


def test_documented_manifest_example_matches_real_manifest_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = _fresh_export(monkeypatch, tmp_path)
    manifest = json.loads((output / "openmed-gguf.json").read_text(encoding="utf-8"))
    docs = Path(__file__).resolve().parents[3] / "docs" / "export-gguf.md"
    block = re.search(r"```json\n(.*?)\n```", docs.read_text(encoding="utf-8"), re.S)
    assert block is not None
    documented = json.loads(block.group(1))

    assert _key_paths(documented) == _key_paths(manifest)


def _fresh_export(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    model = _write_model_config(
        tmp_path / "embedding",
        {"architectures": ["BertModel"], "model_type": "bert"},
    )
    converter = _write_converter_stub(tmp_path)

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        del kwargs
        output = Path(command[command.index("--outfile") + 1])
        outtype = command[command.index("--outtype") + 1]
        output.write_bytes(b"GGUF" + outtype.encode("ascii") * 64)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(convert_module.subprocess, "run", fake_run)
    output = tmp_path / "export"
    convert(model, output, converter_path=converter)
    return output


def _edit_manifest(output: Path, edit) -> None:
    path = output / "openmed-gguf.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def _set_path(manifest: dict, value: object) -> None:
    manifest["artifacts"][0]["path"] = value


def _key_paths(value: object, prefix: str = "") -> set[str]:
    if isinstance(value, dict):
        paths = set()
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key
            paths.add(path)
            paths |= _key_paths(item, path)
        return paths
    if isinstance(value, list):
        paths = set()
        for item in value:
            paths |= _key_paths(item, f"{prefix}[]")
        return paths
    return set()


def _write_model_config(path: Path, config: dict[str, object]) -> Path:
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )
    return path


def _write_converter_stub(tmp_path: Path) -> Path:
    converter = tmp_path / "convert_hf_to_gguf.py"
    converter.write_text("# stub\n", encoding="utf-8")
    return converter
