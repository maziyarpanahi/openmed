"""Messages API streaming through the privacy proxy as named server-sent events."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Callable, Iterable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from openmed.service.privacy_gateway import PrivacyGatewayTransportResponse
from openmed.service.privacy_proxy.app import create_app

SYNTHETIC_NAME = "Avery Example"
SYNTHETIC_PHONE = "555-0100"
SYNTHETIC_NICKNAME = 'Dr. "Ace" Example'
SYNTHETIC_VALUES = (SYNTHETIC_NAME, SYNTHETIC_PHONE, SYNTHETIC_NICKNAME)
RESPONSE_SENTINEL = "stream-response-sentinel"
PLACEHOLDER = re.compile(r"<<OPENMED_PHI_[A-Z0-9_]+_[0-9A-F]{8}_[0-9]{6,}>>")


def _extractor(text: str, **_: Any) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for value, label in (
        (SYNTHETIC_NICKNAME, "NAME"),
        (SYNTHETIC_NAME, "NAME"),
        (SYNTHETIC_PHONE, "PHONE"),
    ):
        start = text.find(value)
        if start >= 0 and not any(
            start < entity["end"] and entity["start"] < start + len(value)
            for entity in entities
        ):
            entities.append(
                {
                    "label": label,
                    "start": start,
                    "end": start + len(value),
                    "confidence": 0.99,
                }
            )
    return entities


def _no_residual(*_: Any, **__: Any) -> list[Any]:
    return []


class StreamTransport:
    """Return the stream built from the placeholders the transport received."""

    def __init__(self, build: Callable[[list[str]], Any]) -> None:
        self.build = build
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def __call__(self, payload: dict[str, Any], **kwargs: Any) -> Any:
        self.calls.append((payload, kwargs))
        return self.build(PLACEHOLDER.findall(json.dumps(payload)))


def _request(text: str | None = None) -> dict[str, Any]:
    return {
        "model": "messages-fixture",
        "max_tokens": 64,
        "stream": True,
        "messages": [
            {
                "role": "user",
                "content": text
                or f"Patient {SYNTHETIC_NAME} can be reached at {SYNTHETIC_PHONE}.",
            }
        ],
    }


def _stream(transport: Any, body: dict[str, Any] | None = None) -> Any:
    app = create_app(
        transport=transport,
        extractor=_extractor,
        tripwire_extractor=_no_residual,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        return client.post("/v1/messages", json=body or _request())


def _sse(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n"


def _message_start() -> str:
    return _sse(
        "message_start",
        {
            "message": {
                "id": "msg_upstream",
                "type": "message",
                "role": "assistant",
                "model": "messages-fixture",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 9, "output_tokens": 1},
            }
        },
    )


def _block_start(index: int, block: dict[str, Any]) -> str:
    return _sse("content_block_start", {"index": index, "content_block": block})


def _text_delta(index: int, text: str) -> str:
    return _sse(
        "content_block_delta",
        {"index": index, "delta": {"type": "text_delta", "text": text}},
    )


def _json_delta(index: int, fragment: str) -> str:
    return _sse(
        "content_block_delta",
        {
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": fragment},
        },
    )


def _block_stop(index: int) -> str:
    return _sse("content_block_stop", {"index": index})


def _message_end(stop_reason: str = "end_turn") -> list[str]:
    return [
        _sse(
            "message_delta",
            {
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 11},
            },
        ),
        _sse("message_stop", {}),
    ]


def _text_block_stream(index: int, pieces: Iterable[str]) -> list[str]:
    return [
        _block_start(index, {"type": "text", "text": ""}),
        *(_text_delta(index, piece) for piece in pieces),
        _block_stop(index),
    ]


def _split_three(token: str) -> list[str]:
    third = len(token) // 3
    return [token[:third], token[third : 2 * third], token[2 * third :]]


def _parse(response: Any) -> list[tuple[str, dict[str, Any]]]:
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "[DONE]" not in response.text
    events: list[tuple[str, dict[str, Any]]] = []
    for frame in response.text.split("\n\n"):
        if not frame:
            continue
        name_line, data_line = frame.split("\n")
        assert name_line.startswith("event: ")
        assert data_line.startswith("data: ")
        name = name_line.removeprefix("event: ")
        data = json.loads(data_line.removeprefix("data: "))
        assert data["type"] == name
        events.append((name, data))
    return events


def _assert_valid_order(events: list[tuple[str, dict[str, Any]]]) -> None:
    names = [name for name, _ in events if name != "ping"]
    assert names[0] == "message_start"
    assert names[-2:] == ["message_delta", "message_stop"]
    assert names.count("message_start") == 1
    assert names.count("message_delta") == 1
    assert names.count("message_stop") == 1
    open_blocks: dict[int, str] = {}
    started: list[int] = []
    for name, data in events:
        if name == "content_block_start":
            index = data["index"]
            assert index == len(started)
            started.append(index)
            open_blocks[index] = data["content_block"]["type"]
        elif name == "content_block_delta":
            kind = open_blocks[data["index"]]
            delta_type = data["delta"]["type"]
            if kind == "text":
                assert delta_type == "text_delta"
            if kind == "tool_use":
                assert delta_type == "input_json_delta"
        elif name == "content_block_stop":
            del open_blocks[data["index"]]
        elif name in {"message_delta", "message_stop"}:
            assert not open_blocks
    assert not open_blocks


def _blocks(events: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    blocks: dict[int, dict[str, Any]] = {}
    for name, data in events:
        if name == "content_block_start":
            blocks[data["index"]] = dict(data["content_block"], _json="")
        elif name == "content_block_delta":
            block = blocks[data["index"]]
            delta = data["delta"]
            if delta["type"] == "text_delta":
                block["text"] += delta["text"]
            elif delta["type"] == "input_json_delta":
                block["_json"] += delta["partial_json"]
    result = []
    for index in sorted(blocks):
        block = blocks[index]
        raw = block.pop("_json")
        if raw:
            block["input"] = json.loads(raw)
        result.append(block)
    return result


def _assert_value_free_error(
    events: list[tuple[str, dict[str, Any]]], response: Any, reason: str
) -> dict[str, Any]:
    names = [name for name, _ in events]
    assert names.count("error") == 1
    assert names[-1] == "error"
    assert "message_stop" not in names
    error = events[-1][1]
    assert set(error) == {"type", "error"}
    assert error["error"]["openmed_reason"] == reason
    assert error["error"]["message"] == "Privacy proxy request failed"
    for value in (RESPONSE_SENTINEL, *SYNTHETIC_VALUES):
        assert value not in json.dumps(error)
    assert RESPONSE_SENTINEL not in response.text
    return error


def test_placeholder_split_across_three_text_deltas_is_restored_once() -> None:
    def build(found: list[str]) -> list[str]:
        first, second, third = _split_three(found[0])
        return [
            _message_start(),
            *_text_block_stream(0, ["Hello ", first, second, third + ", welcome."]),
            *_message_end(),
        ]

    transport = StreamTransport(build)
    response = _stream(transport)
    events = _parse(response)

    _assert_valid_order(events)
    assert _blocks(events) == [
        {"type": "text", "text": f"Hello {SYNTHETIC_NAME}, welcome."}
    ]
    assert response.text.count(SYNTHETIC_NAME) == 1
    assert "OPENMED" not in response.text
    assert "<" not in response.text
    for value in SYNTHETIC_VALUES:
        assert value not in json.dumps(transport.calls[0][0])
    assert transport.calls[0][1]["stream"] is True
    assert transport.calls[0][1]["metadata"]["api"] == "messages"
    assert events[0][1]["message"]["id"] == "msg_upstream"
    assert events[0][1]["message"]["usage"] == {"input_tokens": 9, "output_tokens": 1}


def test_one_text_block_stream_has_a_valid_event_order() -> None:
    transport = StreamTransport(
        lambda found: [
            _message_start(),
            _sse("ping", {}),
            *_text_block_stream(0, ["Calling ", found[0], " now."]),
            *_message_end(),
        ]
    )
    events = _parse(_stream(transport))

    _assert_valid_order(events)
    assert [name for name, _ in events] == [
        "message_start",
        "ping",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[-2][1]["delta"]["stop_reason"] == "end_turn"
    assert events[-2][1]["usage"] == {"output_tokens": 11}


def test_two_block_stream_has_a_valid_event_order_and_restores_both() -> None:
    def build(found: list[str]) -> list[str]:
        name, phone = found[0], found[1]
        return [
            _message_start(),
            *_text_block_stream(0, ["First ", name[:10], name[10:], "."]),
            *_text_block_stream(1, ["Second ", phone[:-4], phone[-4:], "."]),
            *_message_end(),
        ]

    events = _parse(_stream(StreamTransport(build)))

    _assert_valid_order(events)
    assert _blocks(events) == [
        {"type": "text", "text": f"First {SYNTHETIC_NAME}."},
        {"type": "text", "text": f"Second {SYNTHETIC_PHONE}."},
    ]


def test_text_then_tool_use_stream_has_a_valid_event_order() -> None:
    def build(found: list[str]) -> list[str]:
        return [
            _message_start(),
            *_text_block_stream(0, ["Looking that up."]),
            _block_start(
                1,
                {
                    "type": "tool_use",
                    "id": "toolu_fixture",
                    "name": "lookup",
                    "input": {},
                },
            ),
            _json_delta(1, '{"name": "'),
            _json_delta(1, found[0]),
            _json_delta(1, '"}'),
            _block_stop(1),
            *_message_end("tool_use"),
        ]

    events = _parse(_stream(StreamTransport(build)))

    _assert_valid_order(events)
    blocks = _blocks(events)
    assert blocks[1]["id"] == "toolu_fixture"
    assert blocks[1]["input"] == {"name": SYNTHETIC_NAME}
    assert events[-2][1]["delta"]["stop_reason"] == "tool_use"


def test_placeholders_in_input_json_fragments_are_restored_after_reassembly() -> None:
    def build(found: list[str]) -> list[str]:
        nickname, phone = found[0], found[1]
        document = json.dumps({"who": nickname, "contact": {"phone": phone}, "n": 2})
        cut = document.index(nickname) + 7
        pieces = [document[:cut], document[cut : cut + 9], document[cut + 9 :]]
        return [
            _message_start(),
            _block_start(
                0,
                {
                    "type": "tool_use",
                    "id": "toolu_fixture",
                    "name": "lookup",
                    "input": {},
                },
            ),
            *(_json_delta(0, piece) for piece in pieces),
            _block_stop(0),
            *_message_end("tool_use"),
        ]

    body = _request(f"Ask {SYNTHETIC_NICKNAME} to call {SYNTHETIC_PHONE}.")
    response = _stream(StreamTransport(build), body)
    events = _parse(response)

    _assert_valid_order(events)
    json_deltas = [
        data["delta"]["partial_json"]
        for name, data in events
        if name == "content_block_delta"
    ]
    assert len(json_deltas) == 1
    assert json.loads(json_deltas[0]) == {
        "who": SYNTHETIC_NICKNAME,
        "contact": {"phone": SYNTHETIC_PHONE},
        "n": 2,
    }
    assert "OPENMED" not in response.text


def test_transport_failure_mid_stream_yields_one_error_event() -> None:
    def build(found: list[str]) -> Iterable[str]:
        yield _message_start()
        yield _block_start(0, {"type": "text", "text": ""})
        yield _text_delta(0, "Partial ")
        yield _text_delta(0, found[0][:9])
        raise RuntimeError(f"{RESPONSE_SENTINEL} {SYNTHETIC_NAME}")

    response = _stream(StreamTransport(build))
    events = _parse(response)

    error = _assert_value_free_error(events, response, "transport_failed")
    assert error["error"]["openmed_code"] == "privacy_proxy_transport_failed"
    assert "OPENMED" not in response.text
    assert "<" not in response.text


def test_upstream_error_event_is_replaced_by_a_value_free_error() -> None:
    transport = StreamTransport(
        lambda _found: [
            _message_start(),
            _sse(
                "error",
                {"error": {"type": "overloaded_error", "message": RESPONSE_SENTINEL}},
            ),
        ]
    )
    response = _stream(transport)

    _assert_value_free_error(_parse(response), response, "upstream_stream_error")


@pytest.mark.parametrize(
    ("mangle", "reason"),
    [
        pytest.param(
            lambda token: token[:-2] + " ", "mangled_placeholder", id="mangled"
        ),
        pytest.param(
            lambda token: token.replace("_000001>>", "_000099>>"),
            "unknown_placeholder",
            id="unknown",
        ),
    ],
)
def test_rejected_placeholders_end_the_stream_with_an_error(
    mangle: Callable[[str], str], reason: str
) -> None:
    def build(found: list[str]) -> list[str]:
        token = next(item for item in found if item.endswith("_000001>>"))
        return [
            _message_start(),
            *_text_block_stream(
                0, ["Lead text ", f"{mangle(token)} {RESPONSE_SENTINEL}", " end"]
            ),
            *_message_end(),
        ]

    response = _stream(StreamTransport(build))
    events = _parse(response)

    _assert_value_free_error(events, response, reason)
    assert "OPENMED" not in response.text


def test_sse_split_at_arbitrary_byte_boundaries_is_reassembled() -> None:
    def build(found: list[str]) -> list[bytes]:
        raw = "".join(
            [
                _message_start(),
                *_text_block_stream(0, ["Café for ", found[0], " ✓"]),
                *_message_end(),
            ]
        ).encode("utf-8")
        return [raw[offset : offset + 7] for offset in range(0, len(raw), 7)]

    events = _parse(_stream(StreamTransport(build)))

    _assert_valid_order(events)
    assert _blocks(events) == [{"type": "text", "text": f"Café for {SYNTHETIC_NAME} ✓"}]


def test_plain_text_chunks_get_a_synthesized_message() -> None:
    def build(found: list[str]) -> list[Any]:
        first, second, third = _split_three(found[0])
        return [
            "Calling ",
            first,
            PrivacyGatewayTransportResponse(text=second),
            {"text": third},
            " now.",
        ]

    events = _parse(_stream(StreamTransport(build)))

    _assert_valid_order(events)
    assert [name for name, _ in events][:2] == ["message_start", "content_block_start"]
    message = events[0][1]["message"]
    assert re.fullmatch(r"msg_[0-9a-f]{24}", message["id"])
    assert message["content"] == []
    assert message["stop_reason"] is None
    assert _blocks(events) == [
        {"type": "text", "text": f"Calling {SYNTHETIC_NAME} now."}
    ]
    assert events[-2][1]["delta"] == {"stop_reason": "end_turn", "stop_sequence": None}


def test_async_transport_with_a_stream_method_is_used() -> None:
    class AsyncStreamingTransport:
        def __init__(self) -> None:
            self.complete_called = False

        def complete(self, payload: dict[str, Any], **_: Any) -> str:
            self.complete_called = True
            return "unused"

        async def stream(self, payload: dict[str, Any], **_: Any) -> AsyncIterator[Any]:
            token = PLACEHOLDER.findall(json.dumps(payload))[1]
            for item in (_message_start(), *_text_block_stream(0, ["At ", token])):
                yield item
            for item in _message_end():
                yield item

    transport = AsyncStreamingTransport()
    events = _parse(_stream(transport))

    _assert_valid_order(events)
    assert _blocks(events) == [{"type": "text", "text": f"At {SYNTHETIC_PHONE}"}]
    assert transport.complete_called is False


def test_parsed_event_mappings_are_accepted() -> None:
    def build(found: list[str]) -> list[dict[str, Any]]:
        return [
            json.loads(frame.split("data: ", 1)[1])
            for frame in (
                _message_start(),
                *_text_block_stream(0, ["Hi ", found[0]]),
                *_message_end(),
            )
        ]

    events = _parse(_stream(StreamTransport(build)))

    _assert_valid_order(events)
    assert _blocks(events) == [{"type": "text", "text": f"Hi {SYNTHETIC_NAME}"}]


def test_complete_message_from_a_non_streaming_transport_is_replayed() -> None:
    def build(found: list[str]) -> dict[str, Any]:
        return {
            "id": "msg_upstream",
            "type": "message",
            "role": "assistant",
            "model": "messages-fixture",
            "content": [
                {"type": "text", "text": f"Hi {found[0]}"},
                {
                    "type": "tool_use",
                    "id": "toolu_fixture",
                    "name": "lookup",
                    "input": {"phone": found[1]},
                },
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 3, "output_tokens": 5},
        }

    events = _parse(_stream(StreamTransport(build)))

    _assert_valid_order(events)
    assert events[0][1]["message"]["content"] == []
    assert _blocks(events) == [
        {"type": "text", "text": f"Hi {SYNTHETIC_NAME}"},
        {
            "type": "tool_use",
            "id": "toolu_fixture",
            "name": "lookup",
            "input": {"phone": SYNTHETIC_PHONE},
        },
    ]
    assert events[-2][1]["delta"]["stop_reason"] == "tool_use"
    assert events[-2][1]["usage"] == {"output_tokens": 5}


def test_truncated_upstream_stream_is_closed_validly() -> None:
    transport = StreamTransport(
        lambda found: [
            _message_start(),
            _block_start(0, {"type": "text", "text": ""}),
            _text_delta(0, f"Hi {found[0]}"),
        ]
    )
    events = _parse(_stream(transport))

    _assert_valid_order(events)
    assert _blocks(events) == [{"type": "text", "text": f"Hi {SYNTHETIC_NAME}"}]


def test_other_block_types_pass_through_unchanged() -> None:
    server_block = {
        "type": "server_tool_use",
        "id": "srvtoolu_fixture",
        "name": "web_search",
        "input": {},
    }
    transport = StreamTransport(
        lambda _found: [
            _message_start(),
            _block_start(0, server_block),
            _json_delta(0, '{"query": "clinic hours"}'),
            _block_stop(0),
            *_message_end(),
        ]
    )
    events = _parse(_stream(transport))

    _assert_valid_order(events)
    assert events[1][1]["content_block"] == server_block
    assert events[2][1]["delta"] == {
        "type": "input_json_delta",
        "partial_json": '{"query": "clinic hours"}',
    }


@pytest.mark.parametrize(
    "frames",
    [
        pytest.param(
            [_message_start(), _text_delta(3, RESPONSE_SENTINEL)], id="unknown-index"
        ),
        pytest.param(
            [
                _message_start(),
                _block_start(0, {"type": "text", "text": ""}),
                _json_delta(0, RESPONSE_SENTINEL),
            ],
            id="mismatched-delta",
        ),
        pytest.param(
            [_message_start(), 'event: bad\ndata: {"type": "bad\\nname"}\n\n'],
            id="unsafe-event-name",
        ),
        pytest.param([_message_start(), _message_start()], id="duplicate-start"),
        pytest.param([f"data: {RESPONSE_SENTINEL}\n\n"], id="non-json-data"),
        pytest.param(
            [
                _message_start(),
                _block_start(
                    0, {"type": "tool_use", "id": "t", "name": "n", "input": {}}
                ),
                _json_delta(0, f'{{"broken": "{RESPONSE_SENTINEL}'),
                _block_stop(0),
            ],
            id="invalid-tool-json",
        ),
    ],
)
def test_malformed_upstream_events_end_with_invalid_stream_chunk(
    frames: list[str],
) -> None:
    response = _stream(StreamTransport(lambda _found: frames))

    _assert_value_free_error(_parse(response), response, "invalid_stream_chunk")


def test_messages_stream_true_is_no_longer_refused() -> None:
    transport = StreamTransport(lambda _found: ["Done."])
    response = _stream(transport)

    assert response.status_code == 200
    assert response.headers["x-privacy-proxy"] == "local"
    assert response.headers["cache-control"] == "no-cache"
    assert transport.calls[0][0]["stream"] is True
