"""Property tests: streamed restoration does not depend on chunk boundaries."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from openmed.service.privacy_gateway import safety_sweep_tripwire
from openmed.service.privacy_proxy.app import create_app

PLACEHOLDER_PREFIX = "<<OPENMED_PHI_"
PLACEHOLDER = re.compile(r"<<OPENMED_PHI_[A-Z0-9_]+>>")
SYNTHETIC_VALUES = ("avery@example.com", "jordan@example.com", "212-555-0199")
PROMPT = "Write to {} or {}, or call {}.".format(*SYNTHETIC_VALUES)

# Text that looks like the start of a placeholder without being one.
LOOKALIKES = ("<", "<<", "<<OPENMED", "<<OPENMED_", "<<OPENMED>>", ">>", "a < b")

# Fractions of the reply length, so the cuts do not depend on token lengths.
CUTS = st.lists(st.floats(min_value=0, max_value=1), max_size=40)


class _SplitTransport:
    """Answer with one fixed reply, whole or cut into stream pieces."""

    def __init__(self, parts: list[str], cuts: list[float], as_events: bool) -> None:
        self._parts = parts
        self._cuts = cuts
        self._as_events = as_events
        self.prompts: list[str] = []

    def __call__(self, payload: dict[str, Any], **_: Any) -> Any:
        prompt = payload["messages"][0]["content"]
        self.prompts.append(prompt)
        reply = self._parts[0]
        for placeholder, part in zip(PLACEHOLDER.findall(prompt), self._parts[1:]):
            reply += placeholder + part
        return self._stream(reply) if payload.get("stream") else reply

    def _stream(self, reply: str) -> Iterator[Any]:
        inner = {round(cut * len(reply)) for cut in self._cuts}
        bounds = sorted(inner | {0, len(reply)})
        for start, end in zip(bounds, bounds[1:]):
            piece = reply[start:end]
            if self._as_events:
                yield {"choices": [{"delta": {"content": piece}}]}
            else:
                yield piece


def _assert_split_is_invisible(
    parts: list[str], cuts: list[float], as_events: bool
) -> None:
    transport = _SplitTransport(parts, cuts, as_events)
    client = TestClient(
        create_app(transport=transport, extractor=safety_sweep_tripwire),
        base_url="http://127.0.0.1",
    )
    request = {
        "model": "local-fixture",
        "messages": [{"role": "user", "content": PROMPT}],
    }

    whole = client.post("/v1/chat/completions", json=request)
    assert whole.status_code == 200
    expected = whole.json()["choices"][0]["message"]["content"]
    assert all(value in expected for value in SYNTHETIC_VALUES)

    streamed = client.post("/v1/chat/completions", json={**request, "stream": True})
    assert streamed.status_code == 200
    assert len(transport.prompts) == 2
    for value in SYNTHETIC_VALUES:
        assert not any(value in prompt for prompt in transport.prompts)

    data = [
        line.removeprefix("data: ")
        for line in streamed.text.split("\n")
        if line.startswith("data: ")
    ]
    assert data.count("[DONE]") == 1
    assert data[-1] == "[DONE]"

    receipt = json.loads(data[-2])
    assert receipt["choices"] == []
    assert receipt["openmed_receipt"]["labels"]["receipt_id"]
    choices = [json.loads(item)["choices"][0] for item in data[:-2]]
    contents = [choice["delta"].get("content", "") for choice in choices]
    assert not any(PLACEHOLDER_PREFIX in content for content in contents)
    assert "".join(contents) == expected

    finished = [choice for choice in choices if choice.get("finish_reason")]
    assert len(finished) == 1
    assert choices[-1] is finished[0]


@pytest.mark.fuzz
@settings(deadline=None)
@given(cuts=CUTS, as_events=st.booleans())
def test_restored_stream_ignores_chunk_boundaries(cuts: list[float], as_events: bool):
    _assert_split_is_invisible(["Use ", ", ", " or ", "."], cuts, as_events)


@pytest.mark.fuzz
@settings(deadline=None)
@given(
    parts=st.lists(
        st.lists(st.sampled_from((*LOOKALIKES, " ", "text")), max_size=4).map("".join),
        min_size=len(SYNTHETIC_VALUES) + 1,
        max_size=len(SYNTHETIC_VALUES) + 1,
    ),
    cuts=CUTS,
    as_events=st.booleans(),
)
def test_lookalike_text_survives_any_chunk_boundary(
    parts: list[str], cuts: list[float], as_events: bool
):
    _assert_split_is_invisible(parts, cuts, as_events)
