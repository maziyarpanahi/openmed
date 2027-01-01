"""Focused tests for the offline ``openmed redact-files`` command."""

from __future__ import annotations

import io
import json
import socket
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from openmed.cli import main_module, redact_files
from openmed.cli.redact_files import redact_file, redact_tree
from openmed.core.errors import InferenceError
from openmed.core.pii import DeidentificationResult, PIIEntity

SYNTHETIC_NAME = "Synthetic Rowan"
SYNTHETIC_PHONE = "555-0107"
SYNTHETIC_MRN = "MRN-0000001"
LINE_ENDING_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/redact_files"
LINE_ENDING_CASES = json.loads(
    (LINE_ENDING_FIXTURES / "manifest.json").read_text(encoding="utf-8")
)


def test_standard_streams_write_only_redacted_text(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)
    monkeypatch.setattr(sys, "stdin", io.StringIO(SYNTHETIC_NAME))
    assert main_module.main(["redact", "-", "-", "--format", "text"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "[NAME]"
    assert captured.err == ""
    assert not list(tmp_path.iterdir())


def test_binary_streams_preserve_encoding_and_lines(
    tmp_path, monkeypatch, capsysbinary
):
    report = tmp_path / "report.json"
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)
    data = f"é {SYNTHETIC_PHONE}\r\n\n{SYNTHETIC_NAME}".encode("latin-1")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data)))
    args = [
        "redact",
        "--input",
        "-",
        "--output",
        "-",
        "--format",
        "lines",
        "--encoding",
        "latin-1",
        "--report",
        str(report),
    ]
    assert main_module.main(args) == 0
    captured = capsysbinary.readouterr()
    assert captured.out == "é [PHONE]\r\n\n[NAME]".encode("latin-1")
    assert captured.err == b""
    payload = report.read_text(encoding="utf-8")
    assert json.loads(payload)["total_spans"] == 2
    assert SYNTHETIC_NAME not in payload and SYNTHETIC_PHONE not in payload


def test_standard_input_and_output_independently(tmp_path, monkeypatch, capsys):
    target = tmp_path / "redacted.txt"
    monkeypatch.setattr(sys, "stdin", io.StringIO(SYNTHETIC_PHONE))
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)
    assert main_module.main(["redact", "-", str(target), "--format", "text"]) == 0
    assert target.read_text() == "[PHONE]"
    assert json.loads(capsys.readouterr().out)["total_spans"] == 1
    assert main_module.main(["redact-files", str(target), "-"]) == 0
    assert capsys.readouterr().out == "[PHONE]"


@pytest.mark.parametrize(
    "options, code",
    [
        ([], "stdin_requires_format"),
        (["--format", "auto"], "stdin_requires_format"),
        (["--format", "text", "--json"], "stdout_json_conflict"),
        (["--format", "text", "--report", "-"], "report_requires_path"),
    ],
)
def test_stream_usage_errors_precede_io(options, code, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    source = io.StringIO(SYNTHETIC_NAME)
    monkeypatch.setattr(sys, "stdin", source)
    assert main_module.main(["redact", "-", "-", *options]) == 2
    captured = capsys.readouterr()
    assert source.tell() == 0
    assert SYNTHETIC_NAME not in captured.out + captured.err
    if "--json" in options:
        assert json.loads(captured.out)["error"]["code"] == code
    else:
        assert not captured.out and captured.err
    assert not list(tmp_path.iterdir())


def test_stream_failure_does_not_publish_partial_output(monkeypatch, capsys):
    def fail_on_second_line(text, **kwargs):
        if SYNTHETIC_PHONE in text:
            raise RuntimeError(text)
        return _fake_deidentify(text, **kwargs)

    monkeypatch.setattr("openmed.core.pii.deidentify", fail_on_second_line)
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(f"{SYNTHETIC_NAME}\n{SYNTHETIC_PHONE}")
    )
    assert main_module.main(["redact", "-", "-", "--format", "lines"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert SYNTHETIC_PHONE not in captured.err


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


def test_no_offsets_omits_span_records_and_keeps_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "events.txt"
    input_path.write_text(
        f"one {SYNTHETIC_NAME}\ntwo {SYNTHETIC_PHONE}\n", encoding="utf-8"
    )
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    def run(name: str, *flags: str) -> tuple[dict[str, object], bytes]:
        output_path = tmp_path / f"{name}.txt"
        report_path = tmp_path / f"{name}.json"
        exit_code = main_module.main(
            [
                "redact-files",
                str(input_path),
                str(output_path),
                "--format",
                "lines",
                "--report",
                str(report_path),
                *flags,
            ]
        )
        payload = json.loads(capsys.readouterr().out)
        assert exit_code == 0
        assert json.loads(report_path.read_text(encoding="utf-8")) == payload
        return payload, output_path.read_bytes()

    default, default_output = run("default")
    counts_only, counts_only_output = run("counts-only", "--no-offsets")

    assert len(default["offsets"]) == default["total_spans"] == 2
    assert default["offsets_omitted"] is False
    assert counts_only == {**default, "offsets": [], "offsets_omitted": True}
    assert counts_only_output == default_output


@pytest.mark.parametrize("case", LINE_ENDING_CASES, ids=lambda case: case["name"])
def test_line_ending_fixtures_match_expected_bytes_and_summary(
    case: dict[str, Any], tmp_path: Path
) -> None:
    source = LINE_ENDING_FIXTURES / case["input"]
    output_path = tmp_path / case["expected"]

    summary = redact_file(
        source,
        output_path,
        format=case["format"],
        deidentify_fn=_fake_deidentify,
    ).summary

    expected = (LINE_ENDING_FIXTURES / case["expected"]).read_bytes()
    assert output_path.read_bytes() == expected
    assert summary.input_format == case["format"]
    assert summary.documents == case["documents"]
    assert summary.redacted_documents == case["redacted_documents"]
    assert summary.total_spans == len(case["lines"])
    assert summary.per_label_counts == {"ID": len(case["lines"])}
    assert [offset.line for offset in summary.offsets] == case["lines"]


@pytest.mark.parametrize(
    ("name", "ending"), [("lf", b"\n"), ("crlf", b"\r\n"), ("lone_cr", b"\r")]
)
def test_line_ending_fixtures_are_not_normalized(name: str, ending: bytes) -> None:
    data = (LINE_ENDING_FIXTURES / f"{name}.input.txt").read_bytes()
    text = data.replace(ending, b"")

    assert data.count(ending) == 3
    assert b"\r" not in text
    assert b"\n" not in text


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


def test_unknown_encoding_option_is_a_usage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "input.txt"
    input_path.write_text(SYNTHETIC_NAME, encoding="utf-8")
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    with pytest.raises(SystemExit) as exc_info:
        main_module.main(
            [
                "redact-files",
                str(input_path),
                str(tmp_path / "output.txt"),
                "--encoding",
                "utf-88",
            ]
        )

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert "argument --encoding: unknown text encoding" in captured.err
    assert SYNTHETIC_NAME not in captured.err
    assert list(tmp_path.iterdir()) == [input_path]


def test_unknown_encoding_from_library_has_its_own_error_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "input.txt"
    input_path.write_text(SYNTHETIC_NAME, encoding="utf-8")
    # Skip the argparse check so the name reaches redact_file.
    monkeypatch.setattr(redact_files, "_encoding_arg", str)

    exit_code = main_module.main(
        [
            "redact-files",
            str(input_path),
            str(tmp_path / "output.txt"),
            "--encoding",
            "utf-88",
            "--json",
        ]
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 2
    assert payload["ok"] is False
    assert payload["error"]["code"] == "unknown_encoding"
    assert "--encoding" in payload["error"]["message"]
    assert SYNTHETIC_NAME not in captured.out
    assert list(tmp_path.iterdir()) == [input_path]


def test_redact_file_rejects_unknown_encoding_before_opening_input(
    tmp_path: Path,
) -> None:
    # The input does not exist, so opening it first would raise FileNotFoundError.
    with pytest.raises(redact_files.UnknownEncodingError):
        redact_files.redact_file(
            tmp_path / "missing.txt",
            tmp_path / "output.txt",
            encoding="utf-88",
            deidentify_fn=_fake_deidentify,
        )

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "latin-1"])
def test_known_encodings_are_used_for_input_and_output(
    encoding: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input.txt"
    output_path = tmp_path / "output.txt"
    input_path.write_text(f"Café caller {SYNTHETIC_NAME}", encoding=encoding)
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    exit_code = main_module.main(
        [
            "redact-files",
            str(input_path),
            str(output_path),
            "--encoding",
            encoding,
        ]
    )

    assert exit_code == 0
    assert output_path.read_text(encoding=encoding) == "Café caller [NAME]"


def _fake_deidentify(text: str, **kwargs: object) -> DeidentificationResult:
    replacements = {
        SYNTHETIC_NAME: ("[NAME]", "NAME"),
        SYNTHETIC_PHONE: ("[PHONE]", "PHONE"),
        SYNTHETIC_MRN: ("[ID]", "ID"),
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


SYNTHETIC_TOKEN = "gh" + "p_" + "Z" * 36


SYNTHETIC_KEY = "s" + "k-" + "Q" * 32


SYNTHETIC_PEM_BODY = "U3ludGhldGljS2V5TWF0ZXJpYWw" * 2


SYNTHETIC_PEM = (
    "-----BEGIN " + "PRIVATE KEY-----\n"
    f"{SYNTHETIC_PEM_BODY}\n"
    "-----END " + "PRIVATE KEY-----"
)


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


CALLER_LINE = f"Caller {SYNTHETIC_NAME} used {SYNTHETIC_PHONE}."


REDACTED_LINE = "Caller [NAME] used [PHONE]."


@pytest.mark.parametrize(
    "label",
    [
        pytest.param(CALLER_LINE, id="source-text"),
        pytest.param(SYNTHETIC_NAME, id="spaces"),
        pytest.param("Rowan." * 11, id="longer-than-64"),
    ],
)
def test_unsafe_labels_are_reported_as_unknown(
    label: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    summary = _redact_hostile(tmp_path, monkeypatch, capsys, _entity(label=label))

    assert [item["label"] for item in summary["offsets"]] == ["UNKNOWN"]
    assert summary["per_label_counts"] == {"UNKNOWN": 1}


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param(True, 22, id="boolean-start"),
        pytest.param(0, True, id="boolean-end"),
        pytest.param(-1, 22, id="negative-start"),
        pytest.param(7, -1, id="negative-end"),
        pytest.param(22, 7, id="end-before-start"),
        pytest.param(7, len(CALLER_LINE) + 2, id="end-past-text"),  # text ends in \n
        pytest.param(SYNTHETIC_NAME, 22, id="source-text-start"),
    ],
)
def test_invalid_offsets_fail_closed_without_writing_files(
    start: object,
    end: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    entity = _entity(start=start, end=end)

    source, output, report = (
        tmp_path / name for name in ("input.txt", "output.txt", "report.json")
    )
    source.write_text(CALLER_LINE, encoding="utf-8")

    def malformed(text, **kwargs):
        return SimpleNamespace(original_text=text, pii_entities=[entity])

    with pytest.raises(InferenceError) as error:
        redact_file(source, output, deidentify_fn=malformed)
    monkeypatch.setattr("openmed.core.pii.deidentify", malformed)
    status = main_module.main(
        ["redact-files", str(source), str(output), "--report", str(report)]
    )
    assert status != 0
    assert not output.exists() and not report.exists()
    assert source.read_text(encoding="utf-8") == CALLER_LINE
    captured = capsys.readouterr()
    for surface in (str(error.value), captured.err, captured.out):
        assert "Rowan" not in surface and SYNTHETIC_PHONE not in surface


def test_non_string_replacement_falls_back_to_safe_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    entity = _entity(redacted_text=[SYNTHETIC_NAME])

    summary = _redact_hostile(tmp_path, monkeypatch, capsys, entity)

    assert [item["replacement_length"] for item in summary["offsets"]] == [
        len("[NAME]")
    ]
    assert SYNTHETIC_NAME not in (tmp_path / "output.txt").read_text(encoding="utf-8")


def test_offsets_index_original_line_when_detector_strips_whitespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    line = f"  \t{CALLER_LINE}  "

    summary = _redact_hostile(
        tmp_path, monkeypatch, capsys, _entity(), line=line, input_format="lines"
    )

    offset, phone = summary["offsets"]
    assert line[phone["start"] : phone["end"]] == SYNTHETIC_PHONE
    assert line[offset["start"] : offset["end"]] == SYNTHETIC_NAME
    assert (tmp_path / "output.txt").read_text(encoding="utf-8") == (
        f"  \t{REDACTED_LINE}  \n"
    )


def _entity(**overrides: object) -> SimpleNamespace:
    """Return a NAME entity for ``CALLER_LINE`` with hostile fields swapped in."""
    fields = {"start": 7, "end": 22, "label": "NAME", "redacted_text": "[NAME]"}
    return SimpleNamespace(**{**fields, **overrides})


def _redact_hostile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    entity: SimpleNamespace,
    *,
    line: str = CALLER_LINE,
    input_format: str = "text",
) -> dict:
    """Run the API and the CLI on one entity and check every surface for leaks."""
    input_path = tmp_path / "input.txt"
    output_path = tmp_path / "output.txt"
    report_path = tmp_path / "report.json"
    input_path.write_text(f"{line}\n", encoding="utf-8")

    def fake_deidentify(text: str, **_kwargs: object) -> SimpleNamespace:
        # Like the real detector, report against the stripped input.
        entities = [entity]
        if input_format == "lines":
            start = text.strip().index(SYNTHETIC_PHONE)
            entities.append(
                _entity(
                    start=start,
                    end=start + len(SYNTHETIC_PHONE),
                    label="PHONE",
                    redacted_text="[PHONE]",
                )
            )
        return SimpleNamespace(
            original_text=text.strip(),
            deidentified_text=REDACTED_LINE,
            pii_entities=entities,
        )

    summary = redact_file(
        input_path, output_path, format=input_format, deidentify_fn=fake_deidentify
    ).summary.to_dict()

    monkeypatch.setattr("openmed.core.pii.deidentify", fake_deidentify)
    exit_code = main_module.main(
        [
            "redact-files",
            str(input_path),
            str(output_path),
            "--format",
            input_format,
            "--report",
            str(report_path),
        ]
    )

    captured = capsys.readouterr()
    report = report_path.read_text(encoding="utf-8")
    assert exit_code == 0
    assert json.loads(captured.out) == summary
    assert json.loads(report) == summary
    for surface in (json.dumps(summary), report, captured.out, captured.err):
        assert "Rowan" not in surface
        assert SYNTHETIC_PHONE not in surface
    return summary


def test_check_mode_reports_spans_and_writes_no_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "support-export.txt"
    input_path.write_text(f"Caller {SYNTHETIC_NAME} used {SYNTHETIC_PHONE}.\n")
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    exit_code = main_module.main(["redact-files", str(input_path), "--check", "--json"])

    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert exit_code == 1
    assert envelope["ok"] is True
    assert envelope["outcome"] == "check_failed"
    assert envelope["data"]["total_spans"] == 2
    assert envelope["data"]["per_label_counts"] == {"NAME": 1, "PHONE": 1}
    assert SYNTHETIC_NAME not in captured.out
    assert SYNTHETIC_PHONE not in captured.out
    assert [path.name for path in tmp_path.iterdir()] == ["support-export.txt"]


def test_check_mode_exits_zero_for_clean_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "clean-note.txt"
    input_path.write_text("No identifiers in this synthetic note.\n")
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    exit_code = main_module.main(["redact-files", str(input_path), "--check", "--json"])

    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert exit_code == 0
    assert envelope["outcome"] == "completed"
    assert envelope["data"]["total_spans"] == 0
    assert [path.name for path in tmp_path.iterdir()] == ["clean-note.txt"]


def test_check_mode_text_output_reports_counts_and_stays_value_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    input_path = tmp_path / "support-export.txt"
    input_path.write_text(f"Caller {SYNTHETIC_NAME} used {SYNTHETIC_PHONE}.\n")
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    exit_code = main_module.main(["redact-files", str(input_path), "--check"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 1
    assert captured.err == ""
    assert payload["total_spans"] == 2
    assert payload["per_label_counts"] == {"NAME": 1, "PHONE": 1}
    assert [item["label"] for item in payload["offsets"]] == ["NAME", "PHONE"]
    assert SYNTHETIC_NAME not in captured.out
    assert SYNTHETIC_PHONE not in captured.out
    assert [path.name for path in tmp_path.iterdir()] == ["support-export.txt"]


def test_check_mode_rejects_an_output_path(
    tmp_path: Path,
    capsys,
    subtests,
) -> None:
    input_path = tmp_path / "input.txt"
    output_path = tmp_path / "output.txt"
    input_path.write_text(SYNTHETIC_NAME, encoding="utf-8")
    invocations = [
        ["redact-files", str(input_path), str(output_path), "--check"],
        [
            "redact-files",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--check",
        ],
    ]

    for argv in invocations:
        with subtests.test(argv=argv):
            exit_code = main_module.main([*argv, "--json"])

            captured = capsys.readouterr()
            payload = json.loads(captured.out)
            assert exit_code == 2
            assert payload["ok"] is False
            assert payload["error"]["code"] == "check_output_conflict"
            assert not output_path.exists()


SYNTHETIC_FILE_STEM = "rowan-synthetic-note"


def _make_tree(root: Path) -> None:
    (root / "sub").mkdir(parents=True)
    (root / f"{SYNTHETIC_FILE_STEM}.txt").write_text(
        f"Caller {SYNTHETIC_NAME} used {SYNTHETIC_PHONE}.\n", encoding="utf-8"
    )
    (root / "sub" / "events.jsonl").write_text(
        f'{{"msg": "{SYNTHETIC_NAME}"}}\n{{"msg": "ok"}}\n', encoding="utf-8"
    )
    (root / "sub" / "scan.bin").write_bytes(b"\x00\x01binary")


def test_recursive_redacts_text_and_skips_binary(tmp_path: Path) -> None:
    source = tmp_path / "in"
    out = tmp_path / "out"
    _make_tree(source)

    result = redact_tree(source, out, deidentify_fn=_fake_deidentify)

    assert result.totals["processed"] == 2
    assert result.totals["skipped_binary"] == 1
    redacted = (out / f"{SYNTHETIC_FILE_STEM}.txt").read_text(encoding="utf-8")
    assert SYNTHETIC_NAME not in redacted
    assert SYNTHETIC_NAME not in (out / "sub" / "events.jsonl").read_text(
        encoding="utf-8"
    )
    assert not (out / "sub" / "scan.bin").exists()


def test_recursive_default_report_has_no_file_names(tmp_path: Path) -> None:
    source = tmp_path / "in"
    _make_tree(source)

    result = redact_tree(source, tmp_path / "out", deidentify_fn=_fake_deidentify)
    report = json.dumps(result.to_dict())

    for leaked in (SYNTHETIC_FILE_STEM, "events", "scan", "sub"):
        assert leaked not in report
    assert not result.to_dict()["paths_included"]


def test_recursive_report_paths_opt_in(tmp_path: Path) -> None:
    source = tmp_path / "in"
    _make_tree(source)

    result = redact_tree(
        source,
        tmp_path / "out",
        report_paths=True,
        deidentify_fn=_fake_deidentify,
    )

    assert f"{SYNTHETIC_FILE_STEM}.txt" in result.to_dict()["files"]
    assert "sub/events.jsonl" in result.to_dict()["files"]


def test_recursive_skips_and_counts_symlink_outside_root(tmp_path: Path) -> None:
    source = tmp_path / "in"
    source.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text(f"{SYNTHETIC_NAME}\n", encoding="utf-8")
    try:
        (source / "link.txt").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    (source / "ok.txt").write_text("nothing here\n", encoding="utf-8")

    out = tmp_path / "out"
    result = redact_tree(source, out, deidentify_fn=_fake_deidentify)

    assert result.totals["skipped_symlink_outside_root"] == 1
    assert result.totals["processed"] == 1
    assert not (out / "link.txt").exists()


@pytest.mark.parametrize("relative", ["in/out", "in"])
def test_recursive_refuses_output_inside_input(tmp_path: Path, relative: str) -> None:
    source = tmp_path / "in"
    source.mkdir()

    with pytest.raises(ValueError):
        redact_tree(source, tmp_path / relative, deidentify_fn=_fake_deidentify)


def test_recursive_refuses_input_inside_output(tmp_path: Path) -> None:
    out = tmp_path / "out"
    source = out / "in"
    source.mkdir(parents=True)

    with pytest.raises(ValueError):
        redact_tree(source, out, deidentify_fn=_fake_deidentify)


def test_recursive_include_and_exclude_globs(tmp_path: Path) -> None:
    source = tmp_path / "in"
    _make_tree(source)
    out = tmp_path / "out"

    result = redact_tree(
        source,
        out,
        include=["*.txt", "*.jsonl"],
        exclude=["sub/*"],
        deidentify_fn=_fake_deidentify,
    )

    assert result.totals["processed"] == 1
    assert result.totals["skipped_by_glob"] == 2
    assert (out / f"{SYNTHETIC_FILE_STEM}.txt").exists()
    assert not (out / "sub").exists()


def test_recursive_cli_end_to_end_and_usage_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    source = tmp_path / "in"
    out = tmp_path / "out"
    _make_tree(source)
    monkeypatch.setattr("openmed.core.pii.deidentify", _fake_deidentify)

    exit_code = main_module.main(
        ["redact", str(source), "--recursive", "--output-dir", str(out), "--json"]
    )

    captured = capsys.readouterr().out
    assert exit_code == 0
    assert SYNTHETIC_FILE_STEM not in captured
    assert SYNTHETIC_NAME not in captured
    assert (out / f"{SYNTHETIC_FILE_STEM}.txt").exists()

    assert main_module.main(["redact", str(source), "--recursive"]) != 0
    assert main_module.main(["redact", str(source), "--output-dir", str(out)]) != 0
    assert (
        main_module.main(
            ["redact", str(source), "--recursive", "--output-dir", str(source / "o")]
        )
        != 0
    )


def test_recursive_cli_exits_nonzero_when_a_file_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    source = tmp_path / "in"
    source.mkdir()
    (source / "a.txt").write_text("note\n", encoding="utf-8")

    def broken(text: str, **kwargs: object) -> DeidentificationResult:
        raise RuntimeError("model unavailable")

    monkeypatch.setattr("openmed.core.pii.deidentify", broken)

    exit_code = main_module.main(
        ["redact", str(source), "--recursive", "--output-dir", str(tmp_path / "o")]
    )

    assert exit_code != 0
    assert "redaction_failed" in capsys.readouterr().out


def test_recursive_detector_flags_and_check_mode_do_not_leak(tmp_path, capsys):
    source, output = tmp_path / "input", tmp_path / "output"
    source.mkdir()
    note = source / "note.txt"
    note.write_text(SYNTHETIC_TOKEN, encoding="utf-8")
    command = [
        "redact-files",
        str(source),
        "--recursive",
        "--output-dir",
        str(output),
        "--only",
        "secrets",
        "--no-offsets",
        "--json",
    ]
    assert main_module.main([*command, "--check"]) == 2
    assert main_module.main([*command, "--report", str(note)]) == 2
    assert not output.exists()
    assert note.read_text(encoding="utf-8") == SYNTHETIC_TOKEN
    capsys.readouterr()
    assert main_module.main(command) == 0
    captured = capsys.readouterr()
    assert SYNTHETIC_TOKEN not in captured.out + captured.err
    assert SYNTHETIC_TOKEN not in (output / note.name).read_text(encoding="utf-8")
    report = json.loads(captured.out)
    [summary] = report["data"]["files"].values()
    assert summary["detectors"] == ["secrets"]
    assert summary["total_spans"] == 1
    assert summary["offsets_omitted"] and summary["offsets"] == []


def test_recursive_writes_stay_in_output_tree(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "note.txt").write_text(SYNTHETIC_TOKEN, encoding="utf-8")
    output.mkdir()
    try:
        (output / "nested").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("directory links unavailable")
    result = redact_tree(source, output, only="secrets")
    assert result.totals["errors"] == 1
    assert not (tmp_path / "note.txt").exists()
