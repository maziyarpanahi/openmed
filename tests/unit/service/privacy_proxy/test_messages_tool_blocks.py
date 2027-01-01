"""Tool traffic in Messages API requests is redacted before the transport."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from openmed.service.privacy_proxy.app import create_app
from openmed.service.privacy_proxy.settings import PrivacyProxyLimits

SYNTHETIC_NAME = "Avery Example"
SYNTHETIC_PHONE = "555-0100"
SYNTHETIC_MRN = "MRN-0042"
SENTINELS = (SYNTHETIC_NAME, SYNTHETIC_PHONE, SYNTHETIC_MRN)
# Deliberately unusual identifiers: the link must survive byte for byte.
TOOL_USE_ID = "toolu_01Fx-Ab_9.z"
TOOL_NAME = "lookup_chart"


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


class RecordingTransport:
    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    def __call__(self, payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.payloads.append(payload)
        return {
            "id": "msg_fixture",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "Done."}],
            "stop_reason": "end_turn",
        }

    @property
    def payload(self) -> dict[str, Any]:
        return self.payloads[0]


def _client(transport: Any, *, limits: PrivacyProxyLimits | None = None) -> TestClient:
    return TestClient(
        create_app(
            transport=transport,
            extractor=_extractor,
            tripwire_extractor=lambda *_args, **_kwargs: [],
            limits=limits,
        ),
        base_url="http://127.0.0.1",
    )


def _tool_use(tool_input: Any, **extra: Any) -> dict[str, Any]:
    return {
        "type": "tool_use",
        "id": TOOL_USE_ID,
        "name": TOOL_NAME,
        "input": tool_input,
        **extra,
    }


def _tool_result(content: Any = None, **extra: Any) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": TOOL_USE_ID}
    if content is not None:
        block["content"] = content
    block.update(extra)
    return block


def _conversation(
    tool_use: dict[str, Any], tool_result: dict[str, Any]
) -> dict[str, Any]:
    return {
        "model": "fixture-model",
        "max_tokens": 128,
        "messages": [
            {"role": "user", "content": "Find the chart."},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Looking it up."}, tool_use],
            },
            {"role": "user", "content": [tool_result]},
        ],
    }


def _forwarded_blocks(transport: RecordingTransport) -> tuple[dict, dict]:
    messages = transport.payload["messages"]
    return messages[1]["content"][1], messages[2]["content"][0]


def _assert_no_sentinel(value: Any) -> None:
    text = json.dumps(value, sort_keys=True)
    for sentinel in SENTINELS:
        assert sentinel not in text


def test_tool_use_input_leaves_are_redacted_and_identity_is_kept() -> None:
    tool_input = {
        "patient": SYNTHETIC_NAME,
        "contact": {"phone": SYNTHETIC_PHONE, "type": SYNTHETIC_MRN},
        "aliases": [SYNTHETIC_NAME, {"role": SYNTHETIC_NAME}],
        "limit": 3,
        "exact": True,
        "cursor": None,
    }
    transport = RecordingTransport()
    body = _conversation(_tool_use(tool_input), _tool_result("ok"))
    with _client(transport) as client:
        response = client.post("/v1/messages", json=body)

    assert response.status_code == 200
    tool_use, _ = _forwarded_blocks(transport)
    _assert_no_sentinel(tool_use)
    assert tool_use["type"] == "tool_use"
    assert tool_use["id"] == TOOL_USE_ID
    assert tool_use["name"] == TOOL_NAME
    forwarded_input = tool_use["input"]
    assert forwarded_input["patient"].startswith("<<OPENMED_PHI_")
    # Tool inputs are arbitrary data: even ``type`` and ``role`` keys are redacted.
    assert forwarded_input["contact"]["type"].startswith("<<OPENMED_PHI_")
    assert forwarded_input["aliases"][1]["role"].startswith("<<OPENMED_PHI_")
    assert sorted(forwarded_input) == sorted(tool_input)
    assert forwarded_input["limit"] == 3
    assert forwarded_input["exact"] is True
    assert forwarded_input["cursor"] is None


@pytest.mark.parametrize("is_error", [False, True])
def test_string_tool_result_is_redacted_and_link_fields_are_kept(
    is_error: bool,
) -> None:
    transport = RecordingTransport()
    result = _tool_result(
        f"{SYNTHETIC_NAME}, record {SYNTHETIC_MRN}, phone {SYNTHETIC_PHONE}.",
        is_error=is_error,
    )
    with _client(transport) as client:
        response = client.post(
            "/v1/messages", json=_conversation(_tool_use({}), result)
        )

    assert response.status_code == 200
    _, forwarded = _forwarded_blocks(transport)
    _assert_no_sentinel(forwarded)
    assert forwarded["content"].count("<<OPENMED_PHI_") == 3
    assert forwarded["tool_use_id"] == TOOL_USE_ID
    assert forwarded["is_error"] is is_error
    assert forwarded["type"] == "tool_result"


def test_text_block_tool_result_is_redacted() -> None:
    transport = RecordingTransport()
    result = _tool_result(
        [
            {"type": "text", "text": f"Patient {SYNTHETIC_NAME}."},
            {"type": "text", "text": f"Record {SYNTHETIC_MRN}."},
        ]
    )
    with _client(transport) as client:
        response = client.post(
            "/v1/messages", json=_conversation(_tool_use({}), result)
        )

    assert response.status_code == 200
    _, forwarded = _forwarded_blocks(transport)
    _assert_no_sentinel(forwarded)
    assert [block["type"] for block in forwarded["content"]] == ["text", "text"]
    assert all("<<OPENMED_PHI_" in block["text"] for block in forwarded["content"])


def test_tool_use_id_link_survives_byte_for_byte() -> None:
    transport = RecordingTransport()
    body = _conversation(
        _tool_use({"patient": SYNTHETIC_NAME}), _tool_result(SYNTHETIC_NAME)
    )
    with _client(transport) as client:
        client.post("/v1/messages", json=body)

    tool_use, tool_result = _forwarded_blocks(transport)
    assert tool_use["id"].encode("utf-8") == TOOL_USE_ID.encode("utf-8")
    assert tool_result["tool_use_id"].encode("utf-8") == TOOL_USE_ID.encode("utf-8")
    assert tool_use["id"] == tool_result["tool_use_id"]


def test_tool_result_without_content_is_forwarded() -> None:
    transport = RecordingTransport()
    with _client(transport) as client:
        response = client.post(
            "/v1/messages", json=_conversation(_tool_use({}), _tool_result())
        )

    assert response.status_code == 200
    _, forwarded = _forwarded_blocks(transport)
    assert forwarded == {"type": "tool_result", "tool_use_id": TOOL_USE_ID}


def test_extra_tool_block_fields_follow_the_shared_redaction_rule() -> None:
    transport = RecordingTransport()
    tool_use = _tool_use({}, cache_control={"type": "ephemeral"})
    result = _tool_result("ok", note=SYNTHETIC_NAME)
    with _client(transport) as client:
        client.post("/v1/messages", json=_conversation(tool_use, result))

    forwarded_use, forwarded_result = _forwarded_blocks(transport)
    assert forwarded_use["cache_control"] == {"type": "ephemeral"}
    assert forwarded_result["note"].startswith("<<OPENMED_PHI_")


def test_redaction_happens_before_the_transport_is_called() -> None:
    calls: list[str] = []

    def extractor(text: str, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append("extract")
        return _extractor(text, **kwargs)

    def transport(payload: dict[str, Any], **_: Any) -> str:
        calls.append("transport")
        _assert_no_sentinel(payload)
        return "Done."

    app = create_app(
        transport=transport,
        extractor=extractor,
        tripwire_extractor=lambda *_args, **_kwargs: [],
    )
    body = _conversation(
        _tool_use({"patient": SYNTHETIC_NAME}), _tool_result(SYNTHETIC_MRN)
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/v1/messages", json=body)

    assert response.status_code == 200
    assert calls[-1] == "transport"
    assert calls.count("transport") == 1


@pytest.mark.parametrize(
    "media",
    [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
        },
        {"type": "document", "source": {"type": "text", "data": SYNTHETIC_NAME}},
        {"type": "search_result", "source": SYNTHETIC_NAME, "content": []},
    ],
    ids=["image", "document", "search_result"],
)
def test_non_text_tool_result_content_is_refused(media: dict[str, Any]) -> None:
    transport = RecordingTransport()
    result = _tool_result([{"type": "text", "text": SYNTHETIC_NAME}, media])
    with _client(transport) as client:
        response = client.post(
            "/v1/messages", json=_conversation(_tool_use({}), result)
        )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["openmed_reason"] == "unsupported_content_part"
    assert error["details"]["part_type"] == (
        "unknown" if media["type"] == "search_result" else media["type"]
    )
    for sentinel in SENTINELS:
        assert sentinel not in response.text
    assert transport.payloads == []


@pytest.mark.parametrize(
    ("block", "reason"),
    [
        ({"type": "tool_use", "name": TOOL_NAME, "input": {}}, "tool_use_invalid"),
        (
            {"type": "tool_use", "id": "", "name": TOOL_NAME, "input": {}},
            "tool_use_invalid",
        ),
        ({"type": "tool_use", "id": TOOL_USE_ID, "input": {}}, "tool_use_invalid"),
        (
            {"type": "tool_use", "id": TOOL_USE_ID, "name": TOOL_NAME},
            "tool_use_invalid",
        ),
        (
            {
                "type": "tool_use",
                "id": TOOL_USE_ID,
                "name": TOOL_NAME,
                "input": SYNTHETIC_NAME,
            },
            "tool_use_invalid",
        ),
        ({"type": "tool_result", "content": SYNTHETIC_NAME}, "tool_result_invalid"),
        (
            {"type": "tool_result", "tool_use_id": 7, "content": SYNTHETIC_NAME},
            "tool_result_invalid",
        ),
        (
            {
                "type": "tool_result",
                "tool_use_id": TOOL_USE_ID,
                "is_error": "yes",
            },
            "tool_result_invalid",
        ),
        (
            {
                "type": "tool_result",
                "tool_use_id": TOOL_USE_ID,
                "content": {"text": SYNTHETIC_NAME},
            },
            "tool_result_invalid",
        ),
        (
            {
                "type": "tool_result",
                "tool_use_id": TOOL_USE_ID,
                "content": [SYNTHETIC_NAME],
            },
            "content_block_invalid",
        ),
        (
            {
                "type": "tool_result",
                "tool_use_id": TOOL_USE_ID,
                "content": [{"type": "text", "text": 7}],
            },
            "content_block_invalid",
        ),
        (
            {
                "type": "tool_result",
                "tool_use_id": TOOL_USE_ID,
                "content": [_tool_use({})],
            },
            "unsupported_content_part",
        ),
    ],
    ids=[
        "use-missing-id",
        "use-empty-id",
        "use-missing-name",
        "use-missing-input",
        "use-string-input",
        "result-missing-id",
        "result-numeric-id",
        "result-string-is-error",
        "result-object-content",
        "result-bare-string-item",
        "result-non-string-text",
        "result-nested-tool-use",
    ],
)
def test_malformed_tool_blocks_return_coded_400_without_text(
    block: dict[str, Any], reason: str
) -> None:
    transport = RecordingTransport()
    body = {
        "model": "fixture-model",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": [block]}],
    }
    with _client(transport) as client:
        response = client.post("/v1/messages", json=body)

    assert response.status_code == 400
    assert response.json()["error"]["openmed_reason"] == reason
    for sentinel in SENTINELS:
        assert sentinel not in response.text
    assert transport.payloads == []


@pytest.mark.parametrize(
    "block",
    [_tool_use({"patient": SYNTHETIC_NAME}), _tool_result(SYNTHETIC_NAME)],
    ids=["tool_use", "tool_result"],
)
def test_tool_blocks_are_refused_in_the_system_prompt(block: dict[str, Any]) -> None:
    transport = RecordingTransport()
    body = _conversation(_tool_use({}), _tool_result("ok"))
    body["system"] = [block]
    with _client(transport) as client:
        response = client.post("/v1/messages", json=body)

    assert response.status_code == 400
    assert response.json()["error"]["openmed_reason"] == "content_block_unsupported"
    assert transport.payloads == []


def test_text_under_tool_input_type_keys_counts_toward_the_text_limit() -> None:
    # The shared pre-redaction count skips ``type`` keys and sees only the
    # 46 identifier characters here; the redaction walk sends 64 to the detector.
    transport = RecordingTransport()
    body = {
        "model": "fixture-model",
        "max_tokens": 128,
        "messages": [
            {"role": "assistant", "content": [_tool_use({"type": "x" * 64})]},
            {"role": "user", "content": [_tool_result()]},
        ],
    }
    with _client(transport, limits=PrivacyProxyLimits(max_text_chars=50)) as client:
        response = client.post("/v1/messages", json=body)

    assert response.status_code == 413
    assert response.json()["error"]["openmed_reason"] == "text_length_exceeded"
    assert transport.payloads == []


def test_extra_text_block_fields_are_redacted_in_messages_and_tool_results() -> None:
    citation = {"type": "char_location", "cited_text": SYNTHETIC_NAME}
    text_block = {
        "type": "text",
        "text": "See record.",
        "citations": [citation],
        "cache_control": {"type": "ephemeral"},
    }
    transport = RecordingTransport()
    body = _conversation(_tool_use({}), _tool_result([dict(text_block)]))
    body["messages"][0]["content"] = [dict(text_block)]
    with _client(transport) as client:
        response = client.post("/v1/messages", json=body)

    assert response.status_code == 200
    _assert_no_sentinel(transport.payload)
    top_level = transport.payload["messages"][0]["content"][0]
    _, tool_result = _forwarded_blocks(transport)
    for forwarded in (top_level, tool_result["content"][0]):
        assert forwarded["cache_control"] == {"type": "ephemeral"}
        assert forwarded["citations"][0]["type"] == "char_location"
        assert forwarded["citations"][0]["cited_text"].startswith("<<OPENMED_PHI_")
