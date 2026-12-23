"""Focused tests for the offline ``openmed redact-files`` command."""

from __future__ import annotations

import json
import socket
from datetime import datetime
from pathlib import Path

import pytest

from openmed.cli import main_module
from openmed.cli.redact_files import redact_file
from openmed.core.pii import DeidentificationResult, PIIEntity

SYNTHETIC_NAME = "Synthetic Rowan"
SYNTHETIC_PHONE = "555-0107"
# Split prefixes keep repository secret scanners quiet; the values are fake.
SYNTHETIC_TOKEN = "gh" + "p_" + "Z" * 36
SYNTHETIC_KEY = "s" + "k-" + "Q" * 32
SYNTHETIC_PEM_BODY = "U3ludGhldGljS2V5TWF0ZXJpYWw" * 2
SYNTHETIC_PEM = (
    "-----BEGIN " + "PRIVATE KEY-----\n"
    f"{SYNTHETIC_PEM_BODY}\n"
    "-----END " + "PRIVATE KEY-----"
)


def test_current_deidentification_methods_are_accepted(subtests) -> None:
    for method in ["aadhaar_mask", "format_preserve"]:
        with subtests.test(method=method):
            args = main_module.build_parser().parse_args(
                ["redact-files", "input.txt", "output.txt", "--method", method]
            )

            assert args.method == method


def test_text_file_redaction_reports_phi_free_offsets_and_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "support-export.txt"
    output_path = tmp_path / "support-export.redacted.txt"
    report_path = tmp_path / "support-export.report.json"
    input_text = f"Caller {SYNTHETIC_NAME} used {SYNTHETIC_PHONE}.\n"
    input_path.write_text(input_text, encoding="utf-8")
    calls: list[dict[str, object]] = []

    def fake_deidentify(text: str, **kwargs: object) -> DeidentificationResult:
        calls.append(dict(kwargs))
        return _fake_deidentify(text, **kwargs)

    monkeypatch.setattr("openmed.core.pii.deidentify", fake_deidentify)

    exit_code = main_module.main(
        [
            "redact-files",
            str(input_path),
            str(output_path),
            "--policy",
            "strict_no_leak",
            "--lang",
            "en",
            "--method",
            "replace",
            "--seed",
            "42",
            "--no-safety-sweep",
            "--report",
            str(report_path),
        ]
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert output_path.read_text(encoding="utf-8") == ("Caller [NAME] used [PHONE].\n")
    assert payload["format"] == "text"
    assert payload["documents"] == 1
    assert payload["redacted_documents"] == 1
    assert payload["total_spans"] == 2
    assert payload["per_label_counts"] == {"NAME": 1, "PHONE": 1}
    assert [item["start"] for item in payload["offsets"]] == [7, 28]
    assert all(SYNTHETIC_NAME not in json.dumps(item) for item in payload["offsets"])
    assert all(SYNTHETIC_PHONE not in json.dumps(item) for item in payload["offsets"])
    assert json.loads(report_path.read_text(encoding="utf-8")) == payload
    assert SYNTHETIC_NAME not in report_path.read_text(encoding="utf-8")
    assert SYNTHETIC_PHONE not in report_path.read_text(encoding="utf-8")
    assert calls[0]["policy"] == "strict_no_leak"
    assert calls[0]["lang"] == "en"
    assert calls[0]["method"] == "replace"
    assert calls[0]["seed"] == 42
    assert calls[0]["consistent"] is True
    assert calls[0]["use_safety_sweep"] is False


def test_jsonl_file_redaction_preserves_line_endings_and_line_offsets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "events.ndjson"
    output_path = tmp_path / "events.redacted.ndjson"
    input_path.write_bytes(
        (f"event one {SYNTHETIC_NAME}\r\nevent two {SYNTHETIC_PHONE}\n\n").encode(
            "utf-8"
        )
    )
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    exit_code = main_module.main(
        [
            "redact-file",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--format",
            "jsonl",
            "--json",
        ]
    )

    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    data = envelope["data"]
    assert exit_code == 0
    assert envelope["ok"] is True
    assert envelope["command"] == "redact-files"
    assert output_path.read_bytes() == (b"event one [NAME]\r\nevent two [PHONE]\n\n")
    assert data["format"] == "jsonl"
    assert data["documents"] == 2
    assert data["redacted_documents"] == 2
    assert data["total_spans"] == 2
    assert [item["line"] for item in data["offsets"]] == [1, 2]
    assert SYNTHETIC_NAME not in captured.out
    assert SYNTHETIC_PHONE not in captured.out


def test_file_redaction_errors_do_not_echo_raw_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "input.txt"
    output_path = tmp_path / "output.txt"
    input_path.write_text(SYNTHETIC_NAME, encoding="utf-8")

    def failing_deidentify(text: str, **_kwargs: object) -> None:
        raise RuntimeError(f"model failed on {text}")

    monkeypatch.setattr("openmed.core.pii.deidentify", failing_deidentify)

    exit_code = main_module.main(
        [
            "redact-files",
            str(input_path),
            str(output_path),
            "--json",
        ]
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 1
    assert payload["ok"] is False
    assert payload["error"]["code"] == "redaction_failed"
    assert SYNTHETIC_NAME not in captured.out
    assert captured.err == ""


def test_detector_flags_parse_with_secrets_on_by_default() -> None:
    parser = main_module.build_parser()

    default = parser.parse_args(["redact", "input.txt", "output.txt"])
    only_secrets = parser.parse_args(
        ["redact", "input.txt", "output.txt", "--only", "secrets"]
    )
    no_secrets = parser.parse_args(
        ["redact", "input.txt", "output.txt", "--no-secrets"]
    )

    assert (default.secrets, default.only) == (None, None)
    assert only_secrets.only == "secrets"
    assert no_secrets.secrets is False
    with pytest.raises(SystemExit):
        parser.parse_args(["redact", "input.txt", "output.txt", "--only", "all"])


def test_only_secrets_succeeds_with_model_loading_and_network_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "app.log"
    output_path = tmp_path / "app.redacted.log"
    report_path = tmp_path / "app.report.json"
    input_path.write_text(
        f"user {SYNTHETIC_NAME} pushed with GITHUB_TOKEN={SYNTHETIC_TOKEN}\n",
        encoding="utf-8",
    )
    _fail_model_loading_and_network(monkeypatch)

    exit_code = main_module.main(
        [
            "redact",
            str(input_path),
            str(output_path),
            "--only",
            "secrets",
            "--report",
            str(report_path),
        ]
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert output_path.read_text(encoding="utf-8") == (
        f"user {SYNTHETIC_NAME} pushed with GITHUB_TOKEN=[ACCESS_TOKEN]\n"
    )
    assert payload["detectors"] == ["secrets"]
    assert payload["secret_counts"] == {"access_token": 1}
    assert payload["per_label_counts"] == {"ACCESS_TOKEN": 1}
    assert [item["source"] for item in payload["offsets"]] == ["secrets"]
    assert json.loads(report_path.read_text(encoding="utf-8")) == payload
    assert SYNTHETIC_TOKEN not in captured.out
    assert SYNTHETIC_TOKEN not in report_path.read_text(encoding="utf-8")


def test_default_run_removes_both_the_token_and_the_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "support.txt"
    output_path = tmp_path / "support.redacted.txt"
    input_path.write_text(
        f"Caller {SYNTHETIC_NAME} shared token {SYNTHETIC_TOKEN} today.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    exit_code = main_module.main(["redact", str(input_path), str(output_path)])

    payload = json.loads(capsys.readouterr().out)
    redacted = output_path.read_text(encoding="utf-8")
    assert exit_code == 0
    assert redacted == "Caller [NAME] shared token [ACCESS_TOKEN] today.\n"
    assert SYNTHETIC_NAME not in redacted
    assert SYNTHETIC_TOKEN not in redacted
    assert payload["detectors"] == ["pii", "secrets"]
    assert payload["total_spans"] == 2
    assert payload["per_label_counts"] == {"ACCESS_TOKEN": 1, "NAME": 1}
    assert payload["secret_counts"] == {"access_token": 1}
    assert [item["source"] for item in payload["offsets"]] == ["pii", "secrets"]


def test_report_counts_secrets_by_category_without_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "trace.txt"
    output_path = tmp_path / "trace.redacted.txt"
    report_path = tmp_path / "trace.report.json"
    secret_values = (SYNTHETIC_TOKEN, SYNTHETIC_KEY, SYNTHETIC_PEM_BODY)
    input_path.write_text(
        f"Authorization: Bearer {SYNTHETIC_TOKEN}\n"
        f"OPENAI_API_KEY={SYNTHETIC_KEY}\n"
        f"{SYNTHETIC_PEM}\n"
        f"caller {SYNTHETIC_NAME}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    exit_code = main_module.main(
        [
            "redact",
            str(input_path),
            str(output_path),
            "--report",
            str(report_path),
            "--json",
        ]
    )

    captured = capsys.readouterr()
    data = json.loads(captured.out)["data"]
    report_text = report_path.read_text(encoding="utf-8")
    redacted = output_path.read_text(encoding="utf-8")
    assert exit_code == 0
    assert data["secret_counts"] == {
        "api_key": 1,
        "authorization_header": 1,
        "private_key": 1,
    }
    assert data["per_label_counts"]["NAME"] == 1
    for value in (*secret_values, SYNTHETIC_NAME):
        assert value not in captured.out
        assert value not in report_text
        assert value not in redacted
    assert all(
        set(item)
        <= {"document", "start", "end", "label", "replacement_length", "line", "source"}
        for item in data["offsets"]
    )


def test_no_secrets_and_only_pii_keep_the_4x_behaviour(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    subtests,
) -> None:
    input_path = tmp_path / "input.txt"
    input_path.write_text(
        f"{SYNTHETIC_NAME} token {SYNTHETIC_TOKEN}\n", encoding="utf-8"
    )
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    for flag in (["--no-secrets"], ["--only", "pii"]):
        with subtests.test(flag=flag):
            output_path = tmp_path / f"output{len(flag)}.txt"

            exit_code = main_module.main(
                ["redact", str(input_path), str(output_path), *flag]
            )

            payload = json.loads(capsys.readouterr().out)
            assert exit_code == 0
            assert output_path.read_text(encoding="utf-8") == (
                f"[NAME] token {SYNTHETIC_TOKEN}\n"
            )
            assert payload["detectors"] == ["pii"]
            assert payload["secret_counts"] == {}
            assert SYNTHETIC_TOKEN not in json.dumps(payload)


def test_conflicting_detector_flags_are_usage_errors(
    tmp_path: Path,
    capsys,
    subtests,
) -> None:
    input_path = tmp_path / "input.txt"
    output_path = tmp_path / "output.txt"
    input_path.write_text(SYNTHETIC_TOKEN, encoding="utf-8")

    for flags in (
        ["--only", "secrets", "--no-secrets"],
        ["--only", "pii", "--secrets"],
    ):
        with subtests.test(flags=flags):
            exit_code = main_module.main(
                ["redact", str(input_path), str(output_path), *flags, "--json"]
            )

            payload = json.loads(capsys.readouterr().out)
            assert exit_code == 2
            assert payload["error"]["code"] == "conflicting_detectors"
            assert not output_path.exists()
            assert SYNTHETIC_TOKEN not in json.dumps(payload)


def test_lines_format_redacts_a_multiline_private_key_on_every_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "deploy.log"
    output_path = tmp_path / "deploy.redacted.log"
    input_path.write_bytes(
        (f"start\r\n{SYNTHETIC_PEM}\n\nretry KEY={SYNTHETIC_KEY}\n").encode("utf-8")
    )
    _fail_model_loading_and_network(monkeypatch)

    exit_code = main_module.main(
        [
            "redact",
            str(input_path),
            str(output_path),
            "--format",
            "lines",
            "--only",
            "secrets",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output_path.read_bytes() == (
        b"start\r\n[PRIVATE_KEY]\n[PRIVATE_KEY]\n[PRIVATE_KEY]\n\nretry KEY=[API_KEY]\n"
    )
    assert payload["documents"] == 5
    assert payload["redacted_documents"] == 4
    assert payload["secret_counts"] == {"api_key": 1, "private_key": 3}
    assert [item["line"] for item in payload["offsets"]] == [2, 3, 4, 6]


def test_redact_file_api_accepts_secrets_only_without_a_model(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    input_path.write_text(
        f'{{"msg": "retry with {SYNTHETIC_KEY}"}}\n', encoding="utf-8"
    )

    def failing_deidentify(_text: str, **_kwargs: object) -> None:
        raise AssertionError("a model must not be loaded")

    result = redact_file(
        input_path,
        output_path,
        only="secrets",
        deidentify_fn=failing_deidentify,
    )

    assert output_path.read_text(encoding="utf-8") == (
        '{"msg": "retry with [API_KEY]"}\n'
    )
    assert result.summary.secret_counts == {"api_key": 1}
    assert result.summary.detectors == ("secrets",)
    with pytest.raises(ValueError):
        redact_file(input_path, output_path, only="secrets", secrets=False)


def _fail_model_loading_and_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a model or network call must not happen")

    monkeypatch.setattr("openmed.core.pii.deidentify", fail)
    monkeypatch.setattr("openmed.core.pii.extract_pii", fail)
    monkeypatch.setattr("openmed.core.pipeline.Pipeline", fail)
    monkeypatch.setattr("openmed.core.models.ModelLoader", fail)
    monkeypatch.setattr(socket, "create_connection", fail)
    monkeypatch.setattr(socket.socket, "connect", fail)


def _fake_deidentify(text: str, **kwargs: object) -> DeidentificationResult:
    replacements = {
        SYNTHETIC_NAME: ("[NAME]", "NAME"),
        SYNTHETIC_PHONE: ("[PHONE]", "PHONE"),
    }
    redacted = text
    entities: list[PIIEntity] = []
    for source, (replacement, label) in replacements.items():
        start = text.find(source)
        if start == -1:
            continue
        entities.append(
            PIIEntity(
                text=source,
                label=label,
                confidence=0.99,
                start=start,
                end=start + len(source),
                entity_type=label,
                original_text=source,
                redacted_text=replacement,
            )
        )
        redacted = redacted.replace(source, replacement)

    return DeidentificationResult(
        original_text=text,
        deidentified_text=redacted,
        pii_entities=entities,
        method=str(kwargs.get("method", "mask")),
        timestamp=datetime(2026, 1, 1),
    )
