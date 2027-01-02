"""Tests for the shared Maple response vectors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from openmed.mlx.maple import (
    MapleResponseError,
    MapleSpan,
    parse_maple_task_response,
)

FIXTURE_PATH = (
    Path(__file__).parents[2]
    / "fixtures"
    / "parity"
    / "maple_response_vectors_v1.json"
)
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
CASES: list[dict[str, Any]] = FIXTURE["cases"]


def test_shared_maple_vectors_fixture_has_required_coverage() -> None:
    assert FIXTURE["version"] == 1
    assert FIXTURE["offset_unit"] == "unicode_scalar"
    assert len(CASES) >= 16

    ids = [str(case["id"]) for case in CASES]
    assert len(ids) == len(set(ids))

    scripts = {str(case["script"]) for case in CASES}
    assert {"Arabic", "Devanagari", "Han", "Hangul", "Thai"} <= scripts
    assert any("\u200d" in str(case["source"]) for case in CASES)
    assert any("\u0301" in str(case["source"]) for case in CASES)
    assert any("\U00020000" in str(case["source"]) for case in CASES)

    errors = [case for case in CASES if "expected_error" in case]
    assert len(errors) >= 4


@pytest.mark.parametrize("case", CASES, ids=lambda case: str(case["id"]))
def test_python_parser_matches_shared_maple_vectors(
    case: dict[str, Any],
) -> None:
    task = str(case["task"])
    source = str(case["source"])
    response = str(case["response"])

    if "expected_error" in case:
        with pytest.raises(MapleResponseError) as excinfo:
            parse_maple_task_response(task, response, source)
        assert excinfo.value.code == case["expected_error"], case["id"]
        return

    result = parse_maple_task_response(task, response, source)
    expected_spans = [
        MapleSpan(int(span["start"]), int(span["end"]), str(span["label"]))
        for span in case["expected_spans"]
    ]

    if task in {"reasoning", "summarize"}:
        assert list(result.evidence) == expected_spans, case["id"]
        assert result.answer == case["expected_answer"], case["id"]
        assert list(result.uncertainties) == list(
            case["expected_uncertainties"]
        ), case["id"]
    else:
        assert list(result.entities) == expected_spans, case["id"]

    if task == "pii":
        assert result.redacted_text == case["expected_redacted_text"], case["id"]

    if task == "relations":
        assert [relation.to_dict() for relation in result.relations] == case[
            "expected_relations"
        ], case["id"]
