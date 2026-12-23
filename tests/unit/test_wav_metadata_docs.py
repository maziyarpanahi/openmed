"""Keep the WAV metadata reference page in sync with the parser."""

from __future__ import annotations

import ast
import re
from dataclasses import fields
from pathlib import Path

from openmed.multimodal.wav_metadata import WavMetadata

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "multimodal" / "wav-metadata.md"
MODULE = ROOT / "openmed" / "multimodal" / "wav_metadata.py"
PYTHON_BLOCK = re.compile(r"(?ms)^```python\n(.*?)^```\s*$")
CHANGE_NOTE_PHRASES = ("change note", "contribution")


def _page() -> str:
    return PAGE.read_text(encoding="utf-8")


def _raised_categories() -> set[str]:
    tree = ast.parse(MODULE.read_text(encoding="utf-8"), filename=str(MODULE))
    categories: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name) or node.func.id != "WavMetadataError":
            continue
        assert len(node.args) == 1, ast.unparse(node)
        argument = node.args[0]
        assert isinstance(argument, ast.Constant) and isinstance(argument.value, str), (
            ast.unparse(node)
        )
        categories.add(argument.value)
    return categories


def _section(markdown: str, heading: str) -> str:
    start = markdown.index(heading) + len(heading)
    rest = markdown[start:]
    next_heading = re.search(r"(?m)^#{1,6} ", rest)
    return rest[: next_heading.start()] if next_heading else rest


def _table_rows(markdown: str, heading: str, header: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in _section(markdown, heading).splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] == header:
            continue
        if all(set(cell) <= {"-", ":", " "} for cell in cells):
            continue
        rows.append(cells)
    return rows


def test_refusal_table_lists_every_raised_category() -> None:
    rows = _table_rows(_page(), "## Refusal categories", "Category")
    documented = [row[0].strip("`") for row in rows]

    assert all(len(row) == 3 for row in rows)
    assert len(documented) == len(set(documented))
    assert set(documented) == _raised_categories()


def test_returned_field_table_matches_the_dataclass() -> None:
    rows = _table_rows(_page(), "## Returned fields", "Field")
    documented = {row[0].strip("`"): row[2] for row in rows}

    assert all(len(row) == 3 for row in rows)
    assert set(documented) == {field.name for field in fields(WavMetadata)}
    assert all(unit for unit in documented.values())


def test_page_does_not_describe_itself_as_a_change_note() -> None:
    lowered = _page().lower()

    for phrase in CHANGE_NOTE_PHRASES:
        assert phrase not in lowered


def test_every_python_snippet_runs_as_written(subtests) -> None:
    snippets = PYTHON_BLOCK.findall(_page())

    assert snippets
    for index, snippet in enumerate(snippets, start=1):
        with subtests.test(snippet=index):
            source = f"{PAGE.as_posix()}#snippet-{index}"
            exec(compile(snippet, source, "exec"), {})
