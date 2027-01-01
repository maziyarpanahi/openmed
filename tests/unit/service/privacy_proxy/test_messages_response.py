"""Non-streaming Messages API responses restored by the privacy proxy."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from openmed.service.privacy_gateway import PrivacyGatewayTransportResponse
from openmed.service.privacy_proxy.app import (
    PrivacyProxy,
    PrivacyProxyResponseError,
    PrivacyProxyTransportError,
    create_app,
)
from openmed.service.privacy_proxy.messages import (
    prepare_messages_request,
    restore_messages_response,
)

SYNTHETIC_NAME = "Avery Example"
SYNTHETIC_PHONE = "555-0100"
SYNTHETIC_MRN = "MRN-0042"
SYNTHETIC_VALUES = (SYNTHETIC_NAME, SYNTHETIC_PHONE, SYNTHETIC_MRN)
RESPONSE_SENTINEL = "response-text-sentinel"
PLACEHOLDER = re.compile(r"<<OPENMED_PHI_[A-Z0-9_]+_[0-9A-F]{8}_[0-9]{6,}>>")
MESSAGE_ID = re.compile(r"msg_[0-9a-f]{24}")


def _extractor(text: str, **_: Any) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for value, label in (
        (SYNTHETIC_NAME, "NAME"),
        (SYNTHETIC_PHONE, "PHONE"),
        (SYNTHETIC_MRN, "ID_NUM"),
    ):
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


def _no_residual(*_: Any, **__: Any) -> list[Any]:
    return []


class ReplyTransport:
    """Build a reply from the placeholders the transport actually received."""

    def __init__(self, build: Callable[[list[str]], Any]) -> None:
        self.build = build
        self.payloads: list[dict[str, Any]] = []

    def __call__(self, payload: dict[str, Any], **_: Any) -> Any:
        self.payloads.append(payload)
        return self.build(PLACEHOLDER.findall(json.dumps(payload)))


def _client(transport: Any) -> TestClient:
    return TestClient(
        create_app(
            transport=transport,
            extractor=_extractor,
            tripwire_extractor=_no_residual,
        ),
        base_url="http://127.0.0.1",
    )


def _request(text: str | None = None) -> dict[str, Any]:
    return {
        "model": "messages-fixture",
        "max_tokens": 64,
        "messages": [
            {
                "role": "user",
                "content": text
                or f"Patient {SYNTHETIC_NAME} can be reached at {SYNTHETIC_PHONE}.",
            }
        ],
    }


def _message(*blocks: dict[str, Any], **fields: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "msg_upstream",
        "type": "message",
        "role": "assistant",
        "model": "messages-fixture",
        "content": list(blocks),
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 7},
    }
    body.update(fields)
    return body


def _post(transport: Any, body: dict[str, Any] | None = None) -> Any:
    with _client(transport) as client:
        return client.post("/v1/messages", json=body or _request())


def _assert_rejected(response: Any, reason: str) -> None:
    assert response.status_code == 502
    error = response.json()["error"]
    assert response.json()["type"] == "error"
    assert set(error) == {"type", "message", "openmed_code", "openmed_reason"}
    assert error["openmed_code"] == "privacy_proxy_response_rejected"
    assert error["openmed_reason"] == reason
    for value in (*SYNTHETIC_VALUES, RESPONSE_SENTINEL, "OPENMED_PHI"):
        assert value not in response.text


def test_text_block_with_two_placeholders_is_restored_exactly() -> None:
    transport = ReplyTransport(
        lambda found: _message(
            {
                "type": "text",
                "text": f"Noted: {found[0]} answers at {found[1]}, as asked.",
            }
        )
    )
    response = _post(transport)

    assert response.status_code == 200
    body = response.json()
    assert body["content"] == [
        {
            "type": "text",
            "text": f"Noted: {SYNTHETIC_NAME} answers at {SYNTHETIC_PHONE}, as asked.",
        }
    ]
    assert body["id"] == "msg_upstream"
    assert body["usage"] == {"input_tokens": 12, "output_tokens": 7}
    assert response.headers["x-privacy-proxy"] == "local"
    for value in SYNTHETIC_VALUES:
        assert value not in json.dumps(transport.payloads)


def test_tool_use_input_string_leaves_are_restored_and_stay_an_object() -> None:
    def build(found: list[str]) -> dict[str, Any]:
        return _message(
            {"type": "text", "text": "Looking that up."},
            {
                "type": "tool_use",
                "id": "toolu_fixture",
                "name": "lookup_contact",
                "input": {
                    "name": found[0],
                    "filters": {"phone": f"tel:{found[1]}", "limit": 3},
                    "tags": ["contact", True, None],
                },
            },
            stop_reason="tool_use",
        )

    response = _post(ReplyTransport(build))

    assert response.status_code == 200
    body = response.json()
    tool_use = body["content"][1]
    assert tool_use["id"] == "toolu_fixture"
    assert tool_use["name"] == "lookup_contact"
    assert isinstance(tool_use["input"], dict)
    assert tool_use["input"] == {
        "name": SYNTHETIC_NAME,
        "filters": {"phone": f"tel:{SYNTHETIC_PHONE}", "limit": 3},
        "tags": ["contact", True, None],
    }
    assert body["stop_reason"] == "tool_use"


@pytest.mark.parametrize(
    "mangle",
    [
        pytest.param(lambda token: token[:-2], id="truncated"),
        pytest.param(lambda token: token.lower(), id="lowercased"),
        pytest.param(lambda token: token.replace("<<", "<"), id="half-open"),
        pytest.param(lambda token: token[2:-2], id="unwrapped"),
    ],
)
def test_mangled_placeholder_in_text_returns_502_without_response_text(
    mangle: Callable[[str], str],
) -> None:
    transport = ReplyTransport(
        lambda found: _message(
            {"type": "text", "text": f"{RESPONSE_SENTINEL} {mangle(found[0])}"}
        )
    )

    _assert_rejected(_post(transport), "mangled_placeholder")


def test_mangled_placeholder_in_tool_input_returns_502() -> None:
    transport = ReplyTransport(
        lambda found: _message(
            {
                "type": "tool_use",
                "id": "toolu_fixture",
                "name": "lookup_contact",
                "input": {"note": f"{RESPONSE_SENTINEL} {found[0][:-3]}"},
            }
        )
    )

    _assert_rejected(_post(transport), "mangled_placeholder")


def test_placeholder_from_another_request_is_rejected_as_unknown() -> None:
    earlier: list[str] = []

    def build(found: list[str]) -> dict[str, Any]:
        if not earlier:
            earlier.extend(found)
            return _message({"type": "text", "text": "First reply."})
        return _message({"type": "text", "text": f"{RESPONSE_SENTINEL} {earlier[0]}"})

    transport = ReplyTransport(build)
    with _client(transport) as client:
        first = client.post("/v1/messages", json=_request())
        second = client.post(
            "/v1/messages",
            json=_request(f"Chart number {SYNTHETIC_MRN} for {SYNTHETIC_NAME}."),
        )

    assert first.status_code == 200
    assert earlier[0] not in json.dumps(transport.payloads[1])
    _assert_rejected(second, "unknown_placeholder")


def test_placeholder_repeated_across_blocks_is_rejected_as_duplicate() -> None:
    transport = ReplyTransport(
        lambda found: _message(
            {"type": "text", "text": f"{RESPONSE_SENTINEL} {found[0]}"},
            {
                "type": "tool_use",
                "id": "toolu_fixture",
                "name": "lookup_contact",
                "input": {"name": found[0]},
            },
        )
    )

    _assert_rejected(_post(transport), "duplicate_placeholder")


def test_plain_text_transport_reply_becomes_a_valid_message() -> None:
    transport = ReplyTransport(lambda found: f"Calling {found[0]} now.")
    with _client(transport) as client:
        first = client.post("/v1/messages", json=_request())
        second = client.post("/v1/messages", json=_request())

    assert first.status_code == 200
    body = first.json()
    assert set(body) == {
        "id",
        "type",
        "role",
        "model",
        "content",
        "stop_reason",
        "stop_sequence",
        "usage",
    }
    assert MESSAGE_ID.fullmatch(body["id"])
    assert body["id"] == second.json()["id"]
    assert body["type"] == "message"
    assert body["role"] == "assistant"
    assert body["model"] == "messages-fixture"
    assert body["content"] == [
        {"type": "text", "text": f"Calling {SYNTHETIC_NAME} now."}
    ]
    assert body["stop_reason"] == "end_turn"
    assert body["stop_sequence"] is None
    assert body["usage"] == {"input_tokens": 0, "output_tokens": 0}


def test_message_id_changes_with_the_request() -> None:
    transport = ReplyTransport(lambda _found: "Done.")
    with _client(transport) as client:
        first = client.post("/v1/messages", json=_request()).json()
        other = client.post(
            "/v1/messages", json=_request(f"Chart number {SYNTHETIC_MRN}.")
        ).json()

    assert first["id"] != other["id"]


def test_gateway_transport_response_is_wrapped_and_restored() -> None:
    transport = ReplyTransport(
        lambda found: PrivacyGatewayTransportResponse(text=f"Reach {found[1]}.")
    )
    body = _post(transport).json()

    assert body["content"] == [{"type": "text", "text": f"Reach {SYNTHETIC_PHONE}."}]
    assert body["type"] == "message"


def test_chat_shaped_transport_reply_is_converted_to_a_message() -> None:
    transport = ReplyTransport(
        lambda found: {
            "id": "chatcmpl-fixture",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"Hi {found[0]}"},
                    "finish_reason": "length",
                }
            ],
        }
    )
    body = _post(transport).json()

    assert "choices" not in body
    assert body["type"] == "message"
    assert body["content"] == [{"type": "text", "text": f"Hi {SYNTHETIC_NAME}"}]
    assert body["stop_reason"] == "max_tokens"


def test_partial_message_mapping_gets_envelope_defaults() -> None:
    transport = ReplyTransport(
        lambda found: {"content": [{"type": "text", "text": f"Hi {found[0]}"}]}
    )
    body = _post(transport).json()

    assert MESSAGE_ID.fullmatch(body["id"])
    assert body["type"] == "message"
    assert body["role"] == "assistant"
    assert body["model"] == "messages-fixture"
    assert body["stop_reason"] == "end_turn"
    assert body["stop_sequence"] is None
    assert body["usage"] == {"input_tokens": 0, "output_tokens": 0}
    assert body["content"] == [{"type": "text", "text": f"Hi {SYNTHETIC_NAME}"}]


def test_other_block_types_are_returned_unchanged() -> None:
    def build(found: list[str]) -> dict[str, Any]:
        return _message(
            {
                "type": "thinking",
                "thinking": f"Asked about {found[0]}.",
                "signature": "c2ln",
            },
            {"type": "text", "text": f"Hello {found[0]}."},
        )

    body = _post(ReplyTransport(build)).json()

    thinking, text = body["content"]
    assert thinking["type"] == "thinking"
    assert PLACEHOLDER.search(thinking["thinking"])
    assert thinking["signature"] == "c2ln"
    assert text == {"type": "text", "text": f"Hello {SYNTHETIC_NAME}."}


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(
            {
                "type": "error",
                "error": {"type": "api_error", "message": RESPONSE_SENTINEL},
            },
            id="error-object",
        ),
        pytest.param(_message({"type": "text", "text": 7}), id="text-not-string"),
        pytest.param(
            _message({"type": "tool_use", "id": "t", "name": "n", "input": "[]"}),
            id="tool-input-not-object",
        ),
        pytest.param(_message({"text": RESPONSE_SENTINEL}), id="block-without-type"),
        pytest.param(
            {"type": "message", "content": RESPONSE_SENTINEL}, id="content-str"
        ),
        pytest.param({"unexpected": RESPONSE_SENTINEL}, id="no-text"),
    ],
)
def test_unusable_transport_replies_fail_closed(reply: dict[str, Any]) -> None:
    response = _post(ReplyTransport(lambda _found: reply))

    assert response.status_code == 502
    error = response.json()["error"]
    assert response.json()["type"] == "error"
    assert set(error) == {"type", "message", "openmed_code", "openmed_reason"}
    assert error["openmed_code"] == "privacy_proxy_transport_failed"
    assert error["openmed_reason"] == "invalid_transport_response"
    assert RESPONSE_SENTINEL not in response.text


def test_restore_messages_response_uses_only_the_request_map() -> None:
    proxy = PrivacyProxy(
        transport=lambda *_args, **_kwargs: "",
        extractor=_extractor,
        tripwire_extractor=_no_residual,
    )
    prepared = prepare_messages_request(proxy, _request(), request_id="a" * 32)
    other = prepare_messages_request(
        proxy, _request(f"Chart number {SYNTHETIC_MRN}."), request_id="b" * 32
    )
    own = sorted(prepared.placeholder_map)
    foreign = next(iter(other.placeholder_map))

    restored = restore_messages_response(proxy, " ".join(own), prepared)
    assert restored["content"][0]["text"] == " ".join(
        prepared.placeholder_map[token] for token in own
    )
    with pytest.raises(PrivacyProxyResponseError) as excinfo:
        restore_messages_response(proxy, f"Hi {foreign}", prepared)
    assert excinfo.value.reason_code == "unknown_placeholder"
    with pytest.raises(PrivacyProxyTransportError):
        restore_messages_response(proxy, object(), prepared)
