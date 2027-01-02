"""Smoke tests for embedding-backbone GGUF export."""

from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path

import pytest

from openmed.gguf.convert import (
    UnsupportedGgufModelError,
    convert,
    main,
    plan_gguf_export,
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
        },
        {
            "format": "gguf",
            "path": "model-q8_0.gguf",
            "precision": "q8_0",
            "quantization": "Q8_0",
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


_EMBEDDING_CONFIG = {"architectures": ["BertModel"], "model_type": "bert"}
_TARGETS = ["model-f16.gguf", "model-q8_0.gguf", "config.json", "openmed-gguf.json"]


@pytest.fixture
def no_converter_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("converter must not run during a dry run")

    monkeypatch.setattr(convert_module.subprocess, "run", fail_if_called)
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)


def _dry_run(
    model: Path,
    output: Path,
    capsys: pytest.CaptureFixture[str],
    *extra: str,
) -> tuple[int, dict[str, object]]:
    exit_code = main(
        ["--model", str(model), "--output", str(output), "--dry-run", *extra]
    )
    captured = capsys.readouterr()
    assert captured.err == ""
    assert str(output.parent) not in captured.out
    return exit_code, json.loads(captured.out)


def test_dry_run_reports_ready_plan_without_writing(
    no_converter_run: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = _write_model_config(tmp_path / "model", _EMBEDDING_CONFIG)
    converter = _write_converter_stub(tmp_path)
    before = sorted(tmp_path.rglob("*"))

    exit_code, plan = _dry_run(
        model, tmp_path / "export", capsys, "--converter", str(converter)
    )

    assert exit_code == 0
    assert plan == {
        "ready": True,
        "reason": None,
        "task": "feature-extraction",
        "targets": _TARGETS,
        "conflicts": [],
        "outtypes": ["f16", "q8_0"],
        "converter": "convert_hf_to_gguf.py",
    }
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize(
    ("config_text", "reason"),
    [
        ('{"architectures": ["BertForTokenClassification"]}', "unsupported_model"),
        ("{}", "unsupported_model"),
        ("not json", "invalid_config"),
        ("[]", "invalid_config"),
        (None, "config_not_found"),
    ],
)
def test_dry_run_reports_unusable_checkpoint(
    no_converter_run: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    config_text: str | None,
    reason: str,
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    if config_text is not None:
        (model / "config.json").write_text(config_text, encoding="utf-8")
    converter = _write_converter_stub(tmp_path)

    exit_code, plan = _dry_run(
        model, tmp_path / "export", capsys, "--converter", str(converter)
    )

    assert exit_code == 1
    assert (plan["ready"], plan["reason"], plan["task"]) == (False, reason, None)


def test_dry_run_reports_missing_model_and_converter(
    no_converter_run: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "export"
    exit_code, plan = _dry_run(tmp_path / "missing", output, capsys)
    assert (exit_code, plan["reason"]) == (1, "model_not_found")

    model = _write_model_config(tmp_path / "model", _EMBEDDING_CONFIG)
    exit_code, plan = _dry_run(model, output, capsys)
    assert (exit_code, plan["reason"]) == (1, "converter_not_found")
    assert plan["converter"] is None


def test_dry_run_lists_conflicts_and_honours_overwrite(
    no_converter_run: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = _write_model_config(tmp_path / "model", _EMBEDDING_CONFIG)
    converter = str(_write_converter_stub(tmp_path))
    output = tmp_path / "export"
    output.mkdir()
    (output / "model-q8_0.gguf").write_bytes(b"old")

    exit_code, plan = _dry_run(model, output, capsys, "--converter", converter)
    assert (exit_code, plan["reason"]) == (1, "output_exists")
    assert plan["conflicts"] == ["model-q8_0.gguf"]

    exit_code, plan = _dry_run(
        model, output, capsys, "--converter", converter, "--overwrite"
    )
    assert (exit_code, plan["ready"], plan["reason"]) == (0, True, None)
    assert plan["conflicts"] == ["model-q8_0.gguf"]
    assert (output / "model-q8_0.gguf").read_bytes() == b"old"


@pytest.mark.parametrize("nested", ["", "nested/deeper"])
def test_plan_rejects_output_path_that_is_or_sits_under_a_file(
    no_converter_run: None,
    tmp_path: Path,
    nested: str,
) -> None:
    model = _write_model_config(tmp_path / "model", _EMBEDDING_CONFIG)
    output = tmp_path / "export"
    output.write_text("", encoding="utf-8")

    plan = plan_gguf_export(
        model,
        output / nested,
        converter_path=_write_converter_stub(tmp_path),
        overwrite=True,
    )

    assert (plan.ready, plan.reason) == (False, "output_not_a_directory")


@pytest.mark.parametrize(
    ("blocked", "reason"),
    [("config.json", "invalid_config"), ("export", "output_not_a_directory")],
)
def test_dry_run_reports_unreadable_paths_without_traceback(
    no_converter_run: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    blocked: str,
    reason: str,
) -> None:
    model = _write_model_config(tmp_path / "model", _EMBEDDING_CONFIG)
    converter = _write_converter_stub(tmp_path)

    def deny(method: str) -> None:
        original = getattr(Path, method)

        def guarded(self: Path, *args: object, **kwargs: object) -> object:
            if self.name == blocked:
                raise PermissionError(13, "Permission denied")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Path, method, guarded)

    deny("exists")
    deny("read_text")
    deny("open")

    exit_code, plan = _dry_run(
        model, tmp_path / "export", capsys, "--converter", str(converter)
    )

    assert (exit_code, plan["ready"], plan["reason"]) == (1, False, reason)


def test_dry_run_rejects_non_positive_timeout(
    no_converter_run: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--model", "m", "--output", "o", "--timeout", "0", "--dry-run"])

    assert exc_info.value.code == 2
    assert "--timeout must be positive" in capsys.readouterr().err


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
