"""Offline validation tests for ``openmed benchmark check-fixtures``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openmed.cli import main_module
from openmed.eval.fixture_check import (
    DUPLICATE_ID,
    LABEL_NOT_CANONICAL,
    SPAN_EMPTY_OR_INVERTED,
    SPAN_OUT_OF_BOUNDS,
    SPAN_TEXT_MISMATCH,
    TEXT_MISSING,
    check_fixture_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
I18N_FIXTURES_DIR = REPO_ROOT / "openmed" / "eval" / "golden" / "fixtures" / "i18n"


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_reports_all_six_finding_codes_with_rows_and_no_text_leak(tmp_path, capsys):
    secret_note = "SyntheticPatientAlpha-9912"
    secret_mismatch = "WrongSurfaceBeta-8831"
    rows = [
        {
            "id": "fx-missing-text",
            "gold_spans": [],
        },
        {
            "id": "fx-dup",
            "text": secret_note,
            "gold_spans": [
                {"start": 0, "end": 50, "label": "PERSON"},
            ],
        },
        {
            "id": "fx-dup",
            "text": secret_note,
            "gold_spans": [
                {"start": 5, "end": 2, "label": "PERSON"},
            ],
        },
        {
            "id": "fx-mismatch",
            "text": secret_note,
            "gold_spans": [
                {
                    "start": 0,
                    "end": 9,
                    "label": "PERSON",
                    "text": secret_mismatch,
                },
            ],
        },
        {
            "id": "fx-bad-label",
            "text": secret_note,
            "gold_spans": [
                {
                    "start": 0,
                    "end": 9,
                    "label": "COMPLETELY_UNKNOWN_CATEGORY",
                },
            ],
        },
    ]
    fixture_path = _write_jsonl(tmp_path / "bad.jsonl", rows)

    assert (
        main_module.main(["benchmark", "check-fixtures", str(fixture_path), "--json"])
        == 1
    )
    json_out = capsys.readouterr().out
    assert secret_note not in json_out
    assert secret_mismatch not in json_out
    assert "COMPLETELY_UNKNOWN_CATEGORY" not in json_out

    envelope = json.loads(json_out)
    assert envelope["ok"] is True
    assert envelope["command"] == "benchmark check-fixtures"
    assert envelope["outcome"] == "check_failed"
    findings = envelope["data"]["findings"]
    assert [
        (f["row"], f["fixture_id"], f["span_index"], f["code"]) for f in findings
    ] == [
        (1, "fx-missing-text", None, TEXT_MISSING),
        (2, "fx-dup", 0, SPAN_OUT_OF_BOUNDS),
        (3, "fx-dup", None, DUPLICATE_ID),
        (3, "fx-dup", 0, SPAN_EMPTY_OR_INVERTED),
        (4, "fx-mismatch", 0, SPAN_TEXT_MISMATCH),
        (5, "fx-bad-label", 0, LABEL_NOT_CANONICAL),
    ]

    assert main_module.main(["benchmark", "check-fixtures", str(fixture_path)]) == 1
    human_out = capsys.readouterr().out
    assert secret_note not in human_out
    assert secret_mismatch not in human_out
    lines = [line for line in human_out.splitlines() if line.strip()]
    assert len(lines) == 6
    assert "code=text_missing" in lines[0]
    assert "code=span_out_of_bounds" in lines[1]
    assert "code=duplicate_id" in lines[2]
    assert "code=span_empty_or_inverted" in lines[3]
    assert "code=span_text_mismatch" in lines[4]
    assert "code=label_not_canonical" in lines[5]


def test_json_object_and_list_formats_clean_exit_zero(tmp_path, capsys):
    rows = [
        {
            "id": "fx-ok-1",
            "text": "Name: Jordan Ellis",
            "gold_spans": [
                {"start": 6, "end": 18, "label": "PERSON", "text": "Jordan Ellis"},
            ],
        },
        {
            "id": "fx-ok-2",
            "text": "Label OTHER is explicitly allowed",
            "gold_spans": [
                {"start": 6, "end": 11, "label": "OTHER", "text": "OTHER"},
            ],
        },
    ]
    list_path = tmp_path / "list.json"
    list_path.write_text(json.dumps(rows), encoding="utf-8")
    assert (
        main_module.main(["benchmark", "check-fixtures", str(list_path), "--json"]) == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"]["finding_count"] == 0
    assert payload["data"]["row_count"] == 2
    assert "Jordan Ellis" not in json.dumps(payload)

    wrapped_path = tmp_path / "wrapped.json"
    wrapped_path.write_text(json.dumps({"fixtures": rows}), encoding="utf-8")
    assert main_module.main(["benchmark", "check-fixtures", str(wrapped_path)]) == 0
    assert "0 findings" in capsys.readouterr().out


def test_bundled_i18n_fixtures_produce_no_findings(capsys):
    i18n_files = sorted(I18N_FIXTURES_DIR.glob("??.jsonl"))
    assert i18n_files, "expected bundled i18n fixture files"

    for fixture_file in i18n_files:
        exit_code = main_module.main(
            ["benchmark", "check-fixtures", str(fixture_file), "--json"]
        )
        output = capsys.readouterr().out
        envelope = json.loads(output)
        assert exit_code == 0, f"{fixture_file.name}: {envelope}"
        assert envelope["data"]["finding_count"] == 0


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("CaseySecret.json", "{not valid json"),
        ("CaseySecret.jsonl", '{"id":"a","text":"ok"}\n{broken\n'),
        ("CaseySecret-root.json", '{"not_fixtures": 123}'),
        ("CaseySecret-nonobj.jsonl", '["not-an-object"]\n'),
    ],
    ids=["invalid-json", "invalid-jsonl", "wrong-json-root", "non-object-jsonl-row"],
)
def test_unreadable_or_non_json_returns_usage_error_without_echoing_path(
    filename, content, tmp_path, capsys
):
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8")
    assert main_module.main(["benchmark", "check-fixtures", str(path), "--json"]) == 2
    out = capsys.readouterr().out
    assert "CaseySecret" not in out
    envelope = json.loads(out)
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "invalid_fixtures"


def test_missing_file_returns_usage_error(tmp_path, capsys):
    missing = tmp_path / "CaseySecret-missing.jsonl"
    assert (
        main_module.main(["benchmark", "check-fixtures", str(missing), "--json"]) == 2
    )
    out = capsys.readouterr().out
    assert "CaseySecret" not in out
    assert json.loads(out)["error"]["code"] == "invalid_fixtures"


def test_check_fixture_rows_empty_span_and_boolean_offset():
    findings = check_fixture_rows(
        [
            {
                "id": "fx-edge",
                "text": "abc",
                "gold_spans": [
                    {"start": 1, "end": 1, "label": "PERSON"},
                    {"start": True, "end": 2, "label": "PERSON"},
                ],
            }
        ]
    )
    assert [f["code"] for f in findings] == [
        SPAN_EMPTY_OR_INVERTED,
        SPAN_OUT_OF_BOUNDS,
    ]
