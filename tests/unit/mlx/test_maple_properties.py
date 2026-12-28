"""Offline properties of Maple's span parser and redaction contract."""

import json

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from openmed.mlx.maple import (
    MapleResponseError,
    MapleSpan,
    MapleTask,
    MapleTaskResult,
    parse_maple_task_response,
    redact_maple_spans,
)

# Each element starts a new grapheme. A requested surface may omit its marks.
CLUSTER = st.sampled_from(["a", "a\u0301", "ב", "س", "م\u064e", "😀", "👍🏽", " "])


@pytest.mark.fuzz
@settings(deadline=None)
@given(st.lists(st.tuples(CLUSTER, st.booleans()), min_size=1, max_size=32))
@example([("a\u0301", True), ("a", True), ("😀", False), ("a", True)])
def test_parsed_spans_cover_their_source_without_overlap(parts):
    source = "".join(cluster for cluster, _ in parts)
    spans = []
    cursor = 0
    for cluster, selected in parts:
        if selected:
            spans.append(
                {
                    "start": cursor,
                    "end": cursor + 1,
                    "text": cluster[0],
                    "label": "NAME",
                }
            )
        cursor += len(cluster)

    response = json.dumps({"spans": spans})
    result = parse_maple_task_response(MapleTask.PII, response, source)
    assert len(result.entities) == len(spans)
    previous_end = 0
    for entity, requested in zip(result.entities, spans):
        assert previous_end <= entity.start < entity.end <= len(source)
        assert entity.start <= requested["start"] < requested["end"] <= entity.end
        assert requested["text"] in entity.surface(source)
        previous_end = entity.end


@st.composite
def redaction_cases(draw):
    source = "".join(draw(st.lists(CLUSTER, min_size=1, max_size=24)))
    index = st.integers(0, len(source) - 1)
    pairs = draw(st.lists(st.tuples(index, index), max_size=12))
    return source, [(min(a, b), max(a, b) + 1) for a, b in pairs]


@pytest.mark.fuzz
@settings(deadline=None)
@given(redaction_cases())
@example(("س😀abcב", [(3, 5), (1, 3), (2, 4), (1, 3)]))
@example(("abc", [(0, 1), (1, 2)]))
def test_redaction_preserves_gaps_and_marks_each_overlap_group(case):
    source, ranges = case
    spans = [MapleSpan(start, end, "NAME") for start, end in ranges]

    # A group starts at a covered character unless a span crosses its left edge.
    # This keeps adjacent spans separate without using the production merge.
    expected = []
    for i, char in enumerate(source):
        if not any(start <= i < end for start, end in ranges):
            expected.append(char)
        elif not any(start < i < end for start, end in ranges):
            expected.append("[NAME]")
    assert redact_maple_spans(source, spans) == "".join(expected)


@pytest.mark.fuzz
@settings(deadline=None)
@given(st.one_of(st.text(), st.text().map(lambda text: "{" + text)))
@example('{"spans":[]}')
@example('{"spans":[null]}')
def test_arbitrary_response_has_only_documented_outcomes(response):
    try:
        result = parse_maple_task_response(MapleTask.PII, response, "س😀a\u0301ב")
    except MapleResponseError:
        return
    assert isinstance(result, MapleTaskResult)
