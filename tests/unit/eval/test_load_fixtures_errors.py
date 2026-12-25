"""Errors raised by ``load_fixtures`` name the row and never show its content."""

from __future__ import annotations

import json
import traceback
from pathlib import Path

import pytest

from openmed.eval.harness import load_fixtures

SENTINEL = "Synthetic Rowan"
VALID_ROW = json.dumps({"fixture_id": "one", "text": "Hello", "gold_spans": []})


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        (
            "rows.jsonl",
            f'{VALID_ROW}\n{{"text": "{SENTINEL}\n',
            "benchmark fixture line 2 is not valid JSON",
        ),
        (
            "rows.jsonl",
            f'{VALID_ROW}\n\n"{SENTINEL}"\n',
            "benchmark fixture line 3 must be a JSON object",
        ),
        (
            "rows.json",
            f'[{VALID_ROW}, ["{SENTINEL}"]]',
            "benchmark fixture row 1 must be a JSON object",
        ),
        (
            "rows.json",
            f'{{"fixtures": ["{SENTINEL}"]}}',
            "benchmark fixture row 0 must be a JSON object",
        ),
    ],
)
def test_bad_rows_are_located_without_their_content(
    tmp_path: Path, name: str, content: str, message: str
) -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        load_fixtures(path)

    assert type(exc_info.value) is ValueError
    assert str(exc_info.value) == message
    shown = "".join(traceback.format_exception(exc_info.value))
    assert SENTINEL not in shown


def test_blank_lines_and_duplicate_ids_behave_as_before(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(f"\n{VALID_ROW}\n  \n", encoding="utf-8")
    assert [fixture.fixture_id for fixture in load_fixtures(path)] == ["one"]

    path.write_text(f"{VALID_ROW}\n{VALID_ROW}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_fixtures(path)
