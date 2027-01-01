"""Focused tests for the offline ``openmed redact-files`` command."""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from openmed.cli import main_module, redact_files
from openmed.cli.redact_files import redact_file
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
