"""Tests for the Maple task result JSON Schema."""

from __future__ import annotations

import json

import pytest
from jsonschema import ValidationError

from openmed.mlx.maple import (
    MapleTask,
    parse_maple_task_response,
    validate_maple_task_result,
)

SOURCE = "Ada takes aspirin for migraine."
REASONING = {
    "answer": "Aspirin is taken for migraine.",
    "uncertainties": ["Dose is not stated."],
    "evidence": [{"text": "aspirin for migraine"}],
}
RESPONSES = {
    MapleTask.PII: {"spans": [{"label": "NAME", "text": "Ada"}]},
    MapleTask.ENTITIES: {"spans": [{"label": "MEDICATION", "text": "aspirin"}]},
    MapleTask.RELATIONS: {
        "entities": [
            {"label": "MEDICATION", "text": "aspirin"},
            {"label": "CONDITION", "text": "migraine"},
        ],
        "relations": [{"source": "aspirin", "target": "migraine", "label": "TREATS"}],
    },
    MapleTask.REASONING: REASONING,
    MapleTask.SUMMARIZE: REASONING,
}


def _result(task: MapleTask) -> dict:
    response = json.dumps(RESPONSES[task])
    return parse_maple_task_response(task, response, SOURCE).to_dict()


@pytest.mark.parametrize("task", list(MapleTask))
def test_parser_results_validate(task: MapleTask) -> None:
    validate_maple_task_result(_result(task))


def test_extra_top_level_key_fails() -> None:
    payload = _result(MapleTask.PII) | {"raw_output": "text"}

    with pytest.raises(ValidationError):
        validate_maple_task_result(payload)


@pytest.mark.parametrize("field", ["entities", "evidence"])
@pytest.mark.parametrize("start,end", [(-1, 3), (0, -1), (3, 3), (5, 2)])
def test_bad_span_offsets_fail(field: str, start: int, end: int) -> None:
    payload = _result(MapleTask.PII)
    payload[field] = [{"start": start, "end": end, "label": "NAME"}]

    with pytest.raises(ValidationError):
        validate_maple_task_result(payload)
