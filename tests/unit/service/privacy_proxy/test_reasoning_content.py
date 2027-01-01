"""Thinking blocks and reasoning fields at the privacy proxy, in both API shapes."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import re
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from openmed.service.privacy_proxy.app import create_app

SYNTHETIC_NAME = "Avery Example"
SYNTHETIC_PHONE = "555-0100"
SYNTHETIC_VALUES = (SYNTHETIC_NAME, SYNTHETIC_PHONE)
# Flagged by the redaction detector but not by the tripwire, so a proxy that
# redacted thinking text would change it and break the signature.
DETECTOR_ONLY_DATE = "2031-05-17"
REASONING_SENTINEL = "reasoning-sentinel-7f3a"
FAKE_SIGNING_KEY = b"fake-signing-key-for-tests-only"
PLACEHOLDER = re.compile(r"<<OPENMED_PHI_[A-Z0-9_]+_[0-9A-F]{8}_[0-9]{6,}>>")


def _find_entities(text: str, *, dates: bool = False) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    targets = [(SYNTHETIC_NAME, "NAME"), (SYNTHETIC_PHONE, "PHONE")]
    if dates:
        targets.append((DETECTOR_ONLY_DATE, "DATE"))
    for value, label in targets:
        start = text.find(value)
        if start >= 0:
            entities.append(
                {
                    "label": label,
                    "start": start,
                    "end": start + len(value),
                    "confidence": 0.99,
                }
            )
    return entities


class Detector:
    """Synthetic detector that also records every text it was asked about."""

    def __init__(self, *, dates: bool = False) -> None:
        self.dates = dates
        self.texts: list[str] = []

    def __call__(self, text: str, **_: Any) -> list[dict[str, Any]]:
        self.texts.append(text)
        return _find_entities(text, dates=self.dates)


class Transport:
    """Build replies from the placeholders the transport actually received."""

    def __init__(self, build: Callable[[dict[str, Any], list[str]], Any]) -> None:
        self.build = build
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def __call__(self, payload: dict[str, Any], **kwargs: Any) -> Any:
        self.calls.append((payload, kwargs))
        return self.build(payload, PLACEHOLDER.findall(json.dumps(payload)))


def _client(
    transport: Any,
    *,
    tripwire: Detector | None = None,
    reasoning_fields: str = "restore",
) -> TestClient:
    return TestClient(
        create_app(
            transport=transport,
            extractor=Detector(dates=True),
            tripwire_extractor=tripwire or Detector(),
            reasoning_fields=reasoning_fields,
        ),
        base_url="http://127.0.0.1",
    )


def _sign(text: str) -> str:
    digest = hmac.new(FAKE_SIGNING_KEY, text.encode("utf-8"), hashlib.sha256)
    return base64.b64encode(digest.digest()).decode("ascii")


def _messages_request(messages: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "model": "messages-fixture",
        "max_tokens": 64,
        "messages": messages,
        **extra,
    }


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def _thinking(text: str) -> dict[str, Any]:
    return {"type": "thinking", "thinking": text, "signature": _sign(text)}


def _message(*blocks: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "msg_upstream",
        "type": "message",
        "role": "assistant",
        "model": "messages-fixture",
        "content": list(blocks),
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 5},
    }


class SigningUpstream:
    """Fake Messages upstream that signs its thinking text with an HMAC."""

    def __init__(self) -> None:
        self.issued: list[dict[str, Any]] = []
        self.verified: list[bool] = []
        self.received_blocks: list[dict[str, Any]] = []
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def __call__(self, payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        self.calls.append((payload, kwargs))
        for message in payload["messages"]:
            if message["role"] != "assistant" or isinstance(message["content"], str):
                continue
            for block in message["content"]:
                if block["type"] == "thinking":
                    self.received_blocks.append(block)
                    expected = _sign(block["thinking"])
                    self.verified.append(
                        hmac.compare_digest(expected, block["signature"])
                    )
        placeholder = PLACEHOLDER.findall(json.dumps(payload["messages"][-1]))[0]
        block = _thinking(
            f"The user mentions {placeholder}; the follow-up is on "
            f"{DETECTOR_ONLY_DATE}, so answer briefly."
        )
        self.issued.append(block)
        return _message(block, {"type": "text", "text": f"Noted {placeholder}."})


def test_signed_thinking_block_round_trips_byte_identical() -> None:
    upstream = SigningUpstream()
    first_turn = _user(f"Please call {SYNTHETIC_NAME} today.")
    with _client(upstream) as client:
        first = client.post("/v1/messages", json=_messages_request([first_turn]))
        assert first.status_code == 200
        reply = first.json()
        thinking, text = reply["content"]
        assert json.dumps(thinking, sort_keys=True) == json.dumps(
            upstream.issued[0], sort_keys=True
        )
        assert PLACEHOLDER.search(thinking["thinking"])
        assert text == {"type": "text", "text": f"Noted {SYNTHETIC_NAME}."}

        second = client.post(
            "/v1/messages",
            json=_messages_request(
                [
                    first_turn,
                    {"role": "assistant", "content": reply["content"]},
                    _user(f"Also note {SYNTHETIC_PHONE}."),
                ]
            ),
        )

    assert second.status_code == 200
    assert upstream.verified == [True]
    assert json.dumps(upstream.received_blocks[0]) == json.dumps(upstream.issued[0])
    turn_two_payload, turn_two_kwargs = upstream.calls[1]
    assert turn_two_kwargs["metadata"]["thinking_block_count"] == 1
    for value in SYNTHETIC_VALUES:
        assert value not in json.dumps(turn_two_payload)


def test_redacted_thinking_data_is_forwarded_opaque() -> None:
    tripwire = Detector()
    opaque = base64.b64encode(b"opaque upstream payload").decode("ascii")
    transport = Transport(lambda _payload, _found: "ok")
    block = {"type": "redacted_thinking", "data": opaque}
    body = _messages_request(
        [
            _user(f"Call {SYNTHETIC_NAME}."),
            {
                "role": "assistant",
                "content": [block, {"type": "text", "text": "On it."}],
            },
            _user("Thanks."),
        ]
    )
    with _client(transport, tripwire=tripwire) as client:
        response = client.post("/v1/messages", json=body)

    assert response.status_code == 200
    forwarded = transport.calls[0][0]["messages"][1]["content"][0]
    assert forwarded == block
    assert all(opaque not in text for text in tripwire.texts)
    assert transport.calls[0][1]["metadata"]["thinking_block_count"] == 1


def test_thinking_block_with_planted_identifier_is_refused() -> None:
    transport = Transport(lambda _payload, _found: "unused")
    body = _messages_request(
        [
            _user("Hello."),
            {
                "role": "assistant",
                "content": [
                    _thinking(f"The patient is {SYNTHETIC_NAME}."),
                    {"type": "text", "text": "Hi."},
                ],
            },
            _user("Continue."),
        ]
    )
    with _client(transport) as client:
        response = client.post("/v1/messages", json=body)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["openmed_code"] == "privacy_proxy_redaction_failed"
    assert error["openmed_reason"] == "thinking_block_contains_identifier"
    assert SYNTHETIC_NAME not in response.text
    assert transport.calls == []


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        pytest.param(
            _messages_request([{"role": "user", "content": [_thinking("Plan.")]}]),
            "content_block_unsupported",
            id="thinking-on-user-turn",
        ),
        pytest.param(
            _messages_request([_user("Hi.")], system=[_thinking("Plan.")]),
            "content_block_unsupported",
            id="thinking-in-system",
        ),
        pytest.param(
            _messages_request(
                [
                    _user("Hi."),
                    {
                        "role": "assistant",
                        "content": [{"type": "thinking", "thinking": "x"}],
                    },
                ]
            ),
            "content_block_invalid",
            id="missing-signature",
        ),
        pytest.param(
            _messages_request(
                [
                    _user("Hi."),
                    {"role": "assistant", "content": [{"type": "redacted_thinking"}]},
                ]
            ),
            "content_block_invalid",
            id="missing-data",
        ),
        pytest.param(
            _messages_request([_user("Hi.")], thinking={"type": SYNTHETIC_NAME}),
            "thinking_invalid",
            id="thinking-setting-free-text",
        ),
        pytest.param(
            _messages_request([_user("Hi.")], thinking="enabled"),
            "thinking_invalid",
            id="thinking-setting-not-object",
        ),
    ],
)
def test_invalid_thinking_input_is_refused(body: dict[str, Any], reason: str) -> None:
    transport = Transport(lambda _payload, _found: "unused")
    with _client(transport) as client:
        response = client.post("/v1/messages", json=body)

    assert response.status_code == 400
    assert response.json()["error"]["openmed_reason"] == reason
    assert SYNTHETIC_NAME not in response.text
    assert transport.calls == []


def test_thinking_request_setting_is_forwarded_untouched() -> None:
    detector = Detector()
    transport = Transport(lambda _payload, _found: "ok")
    setting = {"type": "enabled", "budget_tokens": 1024}
    app = create_app(
        transport=transport,
        extractor=detector,
        tripwire_extractor=Detector(),
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/v1/messages",
            json=_messages_request(
                [_user(f"Call {SYNTHETIC_NAME}.")], thinking=setting
            ),
        )

    assert response.status_code == 200
    assert transport.calls[0][0]["thinking"] == setting
    assert "enabled" not in detector.texts


def test_response_thinking_is_not_restored_or_validated() -> None:
    def build(_payload: dict[str, Any], found: list[str]) -> dict[str, Any]:
        foreign = found[0].replace("_000001>>", "_000077>>")
        return _message(
            _thinking(f"Mentions {found[0]} and {foreign}; {REASONING_SENTINEL}"),
            {"type": "text", "text": f"Hi {found[0]}."},
        )

    with _client(Transport(build)) as client:
        response = client.post(
            "/v1/messages", json=_messages_request([_user(f"Hi {SYNTHETIC_NAME}.")])
        )

    assert response.status_code == 200
    thinking, text = response.json()["content"]
    assert SYNTHETIC_NAME not in thinking["thinking"]
    assert len(PLACEHOLDER.findall(thinking["thinking"])) == 2
    assert thinking["signature"] == _sign(thinking["thinking"])
    assert text["text"] == f"Hi {SYNTHETIC_NAME}."


def _sse(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n"


def _sse_events(text: str) -> list[dict[str, Any]]:
    return [
        json.loads(frame.split("\ndata: ", 1)[1])
        for frame in text.split("\n\n")
        if frame
    ]


def test_streamed_thinking_deltas_reach_the_client_unchanged() -> None:
    thinking_pieces: list[str] = []

    def build(_payload: dict[str, Any], found: list[str]) -> list[str]:
        token = found[0]
        thinking_pieces.extend(["Considering ", token[:12], token[12:] + " first."])
        return [
            _sse(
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
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    }
                },
            ),
            _sse(
                "content_block_start",
                {"index": 0, "content_block": {"type": "thinking", "thinking": ""}},
            ),
            *(
                _sse(
                    "content_block_delta",
                    {
                        "index": 0,
                        "delta": {"type": "thinking_delta", "thinking": piece},
                    },
                )
                for piece in thinking_pieces
            ),
            _sse(
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {
                        "type": "signature_delta",
                        "signature": _sign("".join(thinking_pieces)),
                    },
                },
            ),
            _sse("content_block_stop", {"index": 0}),
            _sse(
                "content_block_start",
                {"index": 1, "content_block": {"type": "text", "text": ""}},
            ),
            _sse(
                "content_block_delta",
                {"index": 1, "delta": {"type": "text_delta", "text": f"Hi {token}"}},
            ),
            _sse("content_block_stop", {"index": 1}),
            _sse(
                "message_delta",
                {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
            ),
            _sse("message_stop", {}),
        ]

    with _client(Transport(build)) as client:
        response = client.post(
            "/v1/messages",
            json=_messages_request([_user(f"Hi {SYNTHETIC_NAME}.")], stream=True),
        )

    events = _sse_events(response.text)
    thinking_deltas = [
        event["delta"]["thinking"]
        for event in events
        if event["type"] == "content_block_delta"
        and event["delta"]["type"] == "thinking_delta"
    ]
    assert thinking_deltas == thinking_pieces
    signatures = [
        event["delta"]["signature"]
        for event in events
        if event["type"] == "content_block_delta"
        and event["delta"]["type"] == "signature_delta"
    ]
    assert signatures == [_sign("".join(thinking_pieces))]
    text = "".join(
        event["delta"]["text"]
        for event in events
        if event["type"] == "content_block_delta"
        and event["delta"]["type"] == "text_delta"
    )
    assert text == f"Hi {SYNTHETIC_NAME}"


def _chat_request(**extra: Any) -> dict[str, Any]:
    return {
        "model": "chat-fixture",
        "messages": [{"role": "user", "content": f"Call {SYNTHETIC_NAME} today."}],
        **extra,
    }


def _chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def _chat_stream_chunks(response: Any) -> list[dict[str, Any]]:
    chunks = []
    for frame in response.text.split("\n\n"):
        data = frame.removeprefix("data: ")
        if frame and data != "[DONE]":
            chunks.append(json.loads(data))
    return chunks


def _joined(chunks: list[dict[str, Any]], key: str) -> str:
    return "".join(
        choice["delta"].get(key, "") for chunk in chunks for choice in chunk["choices"]
    )


@pytest.mark.parametrize("key", ["reasoning_content", "reasoning"])
def test_reasoning_placeholder_split_across_three_deltas_is_restored_once(
    key: str,
) -> None:
    def build(_payload: dict[str, Any], found: list[str]) -> list[dict[str, Any]]:
        token = found[0]
        third = len(token) // 3
        return [
            _chunk({"role": "assistant", key: "Thinking about "}),
            _chunk({key: token[:third]}),
            _chunk({key: token[third : 2 * third]}),
            _chunk({key: token[2 * third :] + "."}),
            _chunk({"content": "Done."}, "stop"),
        ]

    with _client(Transport(build)) as client:
        response = client.post("/v1/chat/completions", json=_chat_request(stream=True))

    chunks = _chat_stream_chunks(response)
    assert _joined(chunks, key) == f"Thinking about {SYNTHETIC_NAME}."
    assert response.text.count(SYNTHETIC_NAME) == 1
    assert "OPENMED" not in response.text
    assert "<<" not in response.text
    assert _joined(chunks, "content") == "Done."


def test_non_streaming_reasoning_is_restored_by_default() -> None:
    def build(_payload: dict[str, Any], found: list[str]) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Done.",
                        "reasoning_content": f"Asked about {found[0]}.",
                    },
                    "finish_reason": "stop",
                }
            ]
        }

    with _client(Transport(build)) as client:
        body = client.post("/v1/chat/completions", json=_chat_request()).json()

    message = body["choices"][0]["message"]
    assert message["reasoning_content"] == f"Asked about {SYNTHETIC_NAME}."


def test_drop_removes_reasoning_from_responses_and_upstream_requests() -> None:
    def build(_payload: dict[str, Any], found: list[str]) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"Calling {found[0]}.",
                        # A mangled token here would reject the reply under
                        # ``restore``; ``drop`` removes it before restoration.
                        "reasoning_content": f"{REASONING_SENTINEL} {found[0][:-2]}",
                        "reasoning": REASONING_SENTINEL,
                    },
                    "finish_reason": "stop",
                }
            ]
        }

    transport = Transport(build)
    body = _chat_request(
        messages=[
            {"role": "user", "content": f"Call {SYNTHETIC_NAME}."},
            {
                "role": "assistant",
                "content": "Which number?",
                "reasoning_content": f"Need a number for {SYNTHETIC_NAME}.",
                "reasoning": "Ask for it.",
            },
            {"role": "user", "content": f"Use {SYNTHETIC_PHONE}."},
        ]
    )
    with _client(transport, reasoning_fields="drop") as client:
        response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    message = response.json()["choices"][0]["message"]
    assert "reasoning_content" not in message
    assert "reasoning" not in message
    assert message["content"] == f"Calling {SYNTHETIC_NAME}."
    upstream_assistant = transport.calls[0][0]["messages"][1]
    assert "reasoning_content" not in upstream_assistant
    assert "reasoning" not in upstream_assistant
    assert upstream_assistant["content"] == "Which number?"
    assert REASONING_SENTINEL not in response.text


def test_restore_redacts_reasoning_in_assistant_requests() -> None:
    transport = Transport(lambda _payload, _found: "ok")
    body = _chat_request(
        messages=[
            {"role": "user", "content": "Hello."},
            {
                "role": "assistant",
                "content": "Hi.",
                "reasoning_content": f"Greeting {SYNTHETIC_NAME}.",
            },
            {"role": "user", "content": "Go on."},
        ]
    )
    with _client(transport) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 200

    forwarded = transport.calls[0][0]["messages"][1]["reasoning_content"]
    assert SYNTHETIC_NAME not in forwarded
    assert PLACEHOLDER.search(forwarded)


def test_drop_removes_streamed_reasoning_deltas() -> None:
    def build(_payload: dict[str, Any], found: list[str]) -> list[dict[str, Any]]:
        return [
            _chunk({"role": "assistant", "reasoning_content": REASONING_SENTINEL}),
            _chunk({"reasoning_content": f"{REASONING_SENTINEL} {found[0][:-3]}"}),
            _chunk({"reasoning": REASONING_SENTINEL}),
            _chunk({"content": f"Calling {found[0]}."}, "stop"),
        ]

    with _client(Transport(build), reasoning_fields="drop") as client:
        response = client.post("/v1/chat/completions", json=_chat_request(stream=True))

    chunks = _chat_stream_chunks(response)
    assert REASONING_SENTINEL not in response.text
    assert all(
        "reasoning_content" not in choice["delta"]
        and "reasoning" not in choice["delta"]
        for chunk in chunks
        for choice in chunk["choices"]
    )
    assert _joined(chunks, "content") == f"Calling {SYNTHETIC_NAME}."
    assert len(chunks) == 3
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["openmed_receipt"]["labels"]["receipt_id"]


def test_reasoning_effort_is_forwarded_untouched() -> None:
    detector = Detector()
    transport = Transport(lambda _payload, _found: "ok")
    app = create_app(
        transport=transport, extractor=detector, tripwire_extractor=Detector()
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        ok = client.post(
            "/v1/chat/completions", json=_chat_request(reasoning_effort="high")
        )
        refused = client.post(
            "/v1/chat/completions", json=_chat_request(reasoning_effort=SYNTHETIC_NAME)
        )

    assert ok.status_code == 200
    assert transport.calls[0][0]["reasoning_effort"] == "high"
    assert "high" not in detector.texts
    assert refused.status_code == 400
    assert refused.json()["error"]["details"] == {"reason": "reasoning_effort_invalid"}
    assert SYNTHETIC_NAME not in refused.text
    assert len(transport.calls) == 1


def test_invalid_reasoning_fields_mode_is_rejected_without_echo() -> None:
    with pytest.raises(ValueError) as excinfo:
        create_app(transport=lambda *_a, **_k: "", reasoning_fields="keep-everything")

    assert "reasoning_fields" in str(excinfo.value)
    assert "keep-everything" not in str(excinfo.value)


def test_reasoning_and_thinking_text_stay_out_of_logs_and_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def messages_reply(_payload: dict[str, Any], found: list[str]) -> dict[str, Any]:
        return _message(
            _thinking(f"{REASONING_SENTINEL} {found[0]}"),
            {"type": "text", "text": f"Hi {found[0]}."},
        )

    def messages_bad_reply(
        _payload: dict[str, Any], found: list[str]
    ) -> dict[str, Any]:
        return _message(
            _thinking(f"{REASONING_SENTINEL} {found[0]}"),
            {"type": "text", "text": f"Hi {found[0][:-2]}"},
        )

    def messages_bad_stream(_payload: dict[str, Any], found: list[str]) -> list[str]:
        return [
            _sse(
                "content_block_start",
                {"index": 0, "content_block": {"type": "thinking", "thinking": ""}},
            ),
            _sse(
                "content_block_delta",
                {
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": REASONING_SENTINEL},
                },
            ),
            _sse("content_block_stop", {"index": 0}),
            _sse(
                "content_block_start",
                {"index": 1, "content_block": {"type": "text", "text": ""}},
            ),
            _sse(
                "content_block_delta",
                {"index": 1, "delta": {"type": "text_delta", "text": found[0][2:]}},
            ),
        ]

    def chat_bad_reply(_payload: dict[str, Any], found: list[str]) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Done.",
                        "reasoning_content": f"{REASONING_SENTINEL} {found[0][:-2]}",
                    },
                    "finish_reason": "stop",
                }
            ]
        }

    caplog.set_level(logging.DEBUG)
    error_bodies: list[str] = []
    messages_body = _messages_request([_user(f"Hi {SYNTHETIC_NAME}.")])
    with _client(Transport(messages_reply)) as client:
        ok = client.post("/v1/messages", json=messages_body)
    assert ok.status_code == 200
    with _client(Transport(messages_bad_reply)) as client:
        bad = client.post("/v1/messages", json=messages_body)
    assert bad.status_code == 502
    error_bodies.append(bad.text)
    with _client(Transport(messages_bad_stream)) as client:
        streamed = client.post("/v1/messages", json={**messages_body, "stream": True})
    error_event = streamed.text.rsplit("event: error\n", 1)[1]
    error_bodies.append(error_event)
    with _client(Transport(chat_bad_reply)) as client:
        chat_bad = client.post("/v1/chat/completions", json=_chat_request())
    assert chat_bad.status_code == 502
    error_bodies.append(chat_bad.text)

    for body in error_bodies:
        assert REASONING_SENTINEL not in body
        assert SYNTHETIC_NAME not in body
    for record in caplog.records:
        rendered = f"{record.getMessage()} {record.args!r} {record.__dict__!r}"
        assert REASONING_SENTINEL not in rendered
