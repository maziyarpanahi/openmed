"""Drift guards for the error-code reference in the Maple guide."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from openmed.mlx.maple import (
    MAPLE_RESPONSE_ERROR_CODES,
    MapleClinicalAssistant,
    MapleTask,
)

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "maple-on-device.md"
HEADING = "### Response error codes"


def _section(text: str) -> str:
    assert text.count(HEADING) == 1
    return re.split(r"^#{2,3} ", text.split(HEADING, 1)[1], flags=re.MULTILINE)[0]


def _table_rows(text: str) -> list[list[str]]:
    lines = [line for line in _section(text).splitlines() if line.startswith("|")]
    return [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in lines[2:]  # Skip the header and its separator.
    ]


def _assert_table_matches(text: str, codes: frozenset[str]) -> None:
    documented = [row[0].strip("`") for row in _table_rows(text)]
    assert len(documented) == len(set(documented)), "duplicate code rows"
    assert set(documented) == codes


def test_error_code_table_matches_module() -> None:
    text = GUIDE.read_text(encoding="utf-8")

    _assert_table_matches(text, MAPLE_RESPONSE_ERROR_CODES)
    for row in _table_rows(text):
        assert len(row) == 3
        assert re.fullmatch(r"`[a-z_]+`", row[0])
        assert row[1].endswith(".")
        assert row[2].startswith(("Yes", "No"))


def test_code_without_a_row_is_detected() -> None:
    text = GUIDE.read_text(encoding="utf-8")

    with pytest.raises(AssertionError):
        _assert_table_matches(text, MAPLE_RESPONSE_ERROR_CODES | {"new_code"})


def test_row_with_an_unknown_code_is_detected() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    changed = text.replace("| `invalid_json` |", "| `made_up_code` |")
    assert changed != text

    with pytest.raises(AssertionError):
        _assert_table_matches(changed, MAPLE_RESPONSE_ERROR_CODES)


def test_held_for_review_example_does_not_expose_output(capsys, caplog) -> None:
    class Runner:
        def generate(self, **kwargs: object) -> str:
            return '{"spans":[{"label":"Alex Doe","text":"Alex Doe"}]}'

    blocks = re.findall(
        r"```python\n(.*?)```", _section(GUIDE.read_text(encoding="utf-8")), re.DOTALL
    )
    assert len(blocks) == 1
    namespace = {
        "maple": MapleClinicalAssistant(runner=Runner()),
        "MapleTask": MapleTask,
        "note": "Synthetic patient Alex Doe takes metformin 500 mg daily.",
    }
    exec(compile(blocks[0], str(GUIDE), "exec"), namespace)

    assert namespace["outcome"] == {
        "status": "held_for_review",
        "code": "label_not_allowed",
    }
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""
