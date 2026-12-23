"""Policy receipts on privacy-proxy chat-completion responses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from openmed.core.schemas import verify_policy_receipt
from openmed.service.privacy_gateway import PrivacyGatewayPolicy
from openmed.service.privacy_proxy.app import create_app
from openmed.service.privacy_proxy.receipts import (
    CHAT_COMPLETION_RECEIPT_TYPE,
    PROXY_RECEIPT_ID_HEADER,
    ProxyRedactionSummary,
    new_receipt_id,
    proxy_policy_receipt,
)
from openmed.service.receipts import receipt_content_digest
from openmed.service.signing_keys import KeyringIntegrityError, SigningKeyring

SYNTHETIC_NAME = "Avery Example-5094"
SYNTHETIC_PHONE = "555-0194"
SYNTHETIC_VALUES = (SYNTHETIC_NAME, SYNTHETIC_PHONE)
PROMPT = f"Please call {SYNTHETIC_NAME} at {SYNTHETIC_PHONE}."
RECEIPT_SECRET = b"synthetic-proxy-receipt-key-5094"
RECEIPT_KEY_ID = "proxy-receipt-key-1"
PLACEHOLDER = re.compile(r"<<OPENMED_PHI_[A-Z0-9_]+_[0-9A-F]{8}_[0-9]{6,}>>")
RECEIPT_ENV_VARS = (
    "OPENMED_SERVICE_RECEIPT_SIGNING_KEYRING_FILE",
    "OPENMED_SERVICE_RECEIPT_SIGNING_SECRET",
    "OPENMED_SERVICE_RECEIPT_SIGNING_SECRET_FILE",
    "OPENMED_SERVICE_RECEIPT_SIGNING_KEY_ID",
)


@pytest.fixture(autouse=True)
def _no_receipt_key_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in RECEIPT_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _entity(text: str, value: str, label: str) -> dict[str, Any]:
    start = text.index(value)
    return {
        "label": label,
        "start": start,
        "end": start + len(value),
        "confidence": 0.99,
    }


def _extractor(text: str, **_: Any) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    if SYNTHETIC_NAME in text:
        entities.append(_entity(text, SYNTHETIC_NAME, "NAME"))
    if SYNTHETIC_PHONE in text:
        entities.append(_entity(text, SYNTHETIC_PHONE, "PHONE"))
    return entities


def _client(transport: Any, **kwargs: Any) -> TestClient:
    return TestClient(
        create_app(
            transport=transport,
            extractor=_extractor,
            tripwire_extractor=lambda *_args, **_kwargs: [],
            **kwargs,
        ),
        base_url="http://127.0.0.1",
    )


def _keyring() -> SigningKeyring:
    return SigningKeyring.single(RECEIPT_SECRET, key_id=RECEIPT_KEY_ID)


def _request(*, stream: bool = False, content: str = PROMPT) -> dict[str, Any]:
    return {
        "model": "local-fixture",
        "stream": stream,
        "messages": [{"role": "user", "content": content}],
    }


def _data_lines(text: str) -> list[str]:
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]


def _chunks(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in _data_lines(text) if line != "[DONE]"]


def _assert_value_free(receipt: dict[str, Any], *forbidden: str) -> None:
    wire = json.dumps(receipt, sort_keys=True)
    for value in (*SYNTHETIC_VALUES, *forbidden):
        assert value not in wire
    assert "OPENMED_PHI" not in wire


def _echo_completion(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": payload["messages"][0]["content"],
                },
                "finish_reason": "stop",
            }
        ]
    }


# Non-streaming responses -----------------------------------------------------


def test_completion_carries_a_signed_receipt_that_verifies_offline() -> None:
    forwarded: list[dict[str, Any]] = []

    def transport(payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        forwarded.append(payload)
        return _echo_completion(payload, **kwargs)

    with _client(transport, receipt_signing_keyring=_keyring()) as client:
        response = client.post("/v1/chat/completions", json=_request())

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == PROMPT
    receipt = body["openmed_receipt"]
    assert receipt["receipt_type"] == CHAT_COMPLETION_RECEIPT_TYPE
    assert receipt["decision"] == "restored"
    assert receipt["counts"] == {
        "entities": 2,
        "entities.NAME": 1,
        "entities.PHONE": 1,
        "placeholders": 2,
        "rejected_placeholders": 0,
        "restored_placeholders": 2,
        "tripwire_residual_entities": 0,
        "unreturned_placeholders": 0,
    }
    assert receipt["flags"] == {
        "reply_restored": True,
        "route.shadow": False,
        "stream": False,
        "tripwire_clear": True,
    }
    assert receipt["labels"]["route"] == "chat_completions"
    # The injected transport is the local_only "injected-transport" route (#5146).
    assert receipt["labels"]["route.provider_id"] == "injected-transport"
    assert receipt["labels"]["route.egress_class"] == "local_only"
    assert receipt["digests"]["route.table"].startswith("sha256:")
    assert (
        response.headers[PROXY_RECEIPT_ID_HEADER] == (receipt["labels"]["receipt_id"])
    )
    assert receipt["signature"]["key_id"] == RECEIPT_KEY_ID

    # Verifiable from the JSON text alone, with only the receipt key.
    outcome = verify_policy_receipt(
        json.dumps(receipt), RECEIPT_SECRET, key_id=RECEIPT_KEY_ID
    )
    assert outcome.valid, outcome.reason_code
    redacted_request = json.dumps(
        forwarded[0], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    assert receipt["digests"]["redacted_request"] == receipt_content_digest(
        RECEIPT_SECRET, "redacted_request", redacted_request
    )
    assert "transport_response" in receipt["digests"]
    _assert_value_free(receipt, forwarded[0]["messages"][0]["content"])

    tampered = {**receipt, "counts": {**receipt["counts"], "placeholders": 0}}
    assert verify_policy_receipt(tampered, RECEIPT_SECRET).reason_code == (
        "signature_mismatch"
    )


def test_completion_without_a_key_carries_an_unsigned_receipt() -> None:
    with _client(lambda payload, **_: payload["messages"][0]["content"]) as client:
        response = client.post("/chat/completions", json=_request())

    assert response.status_code == 200
    receipt = response.json()["openmed_receipt"]
    assert receipt["signature"] is None
    assert {"redacted_request", "transport_response"}.isdisjoint(receipt["digests"])
    assert receipt["digests"]["redaction_model"].startswith("sha256:")
    assert verify_policy_receipt(receipt, RECEIPT_SECRET).reason_code == (
        "receipt_unsigned"
    )


def test_receipt_counts_placeholders_the_reply_did_not_return() -> None:
    def transport(payload: dict[str, Any], **_: Any) -> str:
        tokens = PLACEHOLDER.findall(payload["messages"][0]["content"])
        return f"Only {tokens[0]} came back."

    with _client(transport) as client:
        response = client.post("/v1/chat/completions", json=_request())

    counts = response.json()["openmed_receipt"]["counts"]
    assert counts["placeholders"] == 2
    assert counts["restored_placeholders"] == 1
    assert counts["unreturned_placeholders"] == 1


def test_request_without_identifiers_still_gets_a_receipt() -> None:
    with _client(lambda payload, **_: "No identifiers here.") as client:
        response = client.post(
            "/v1/chat/completions",
            json=_request(content="Summarize the visit plan."),
        )

    counts = response.json()["openmed_receipt"]["counts"]
    assert counts["entities"] == 0
    assert counts["placeholders"] == 0
    assert counts["restored_placeholders"] == 0


def test_transport_cannot_supply_its_own_receipt() -> None:
    forged = {"receipt_type": "forged.receipt", "decision": "allow"}

    def transport(payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        return {**_echo_completion(payload, **kwargs), "openmed_receipt": forged}

    with _client(transport) as client:
        response = client.post("/v1/chat/completions", json=_request())

    receipt = response.json()["openmed_receipt"]
    assert receipt["receipt_type"] == CHAT_COMPLETION_RECEIPT_TYPE
    assert receipt["labels"]["receipt_id"] == response.headers[PROXY_RECEIPT_ID_HEADER]


def test_custom_policy_names_are_recorded_as_custom() -> None:
    summary = ProxyRedactionSummary(
        receipt_id=new_receipt_id(),
        policy=PrivacyGatewayPolicy(name="Ward 7 Policy"),
        redaction_model="synthetic-redactor",
        entity_counts={"NAME": 1, "not a label": 2},
        placeholder_count=3,
    )

    receipt = proxy_policy_receipt(
        summary,
        restored_placeholders=3,
        stream=False,
        issued_at="2026-12-23T00:00:00Z",
    )

    assert receipt.policy.policy_id == "custom"
    assert receipt.policy.digest.startswith("sha256:")
    assert receipt.counts["entities"] == 3
    assert receipt.counts["entities.NAME"] == 1
    assert receipt.counts["entities.OTHER"] == 2
    assert receipt.signature is None


def test_unusable_receipt_key_fails_closed_before_the_transport() -> None:
    calls: list[dict[str, Any]] = []

    class BrokenResolver:
        def current(self) -> Any:
            raise KeyringIntegrityError("keyring_unreadable")

    def transport(payload: dict[str, Any], **_: Any) -> str:
        calls.append(payload)
        return "unused"

    with _client(transport, receipt_signing_keyring=BrokenResolver()) as client:
        response = client.post("/v1/chat/completions", json=_request())

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "message": "Privacy proxy request failed",
            "type": "server_error",
            "param": None,
            "code": "privacy_proxy_not_configured",
            "openmed_reason": "receipt_key_unavailable",
            "details": {"reason": "receipt_key_unavailable"},
        }
    }
    assert calls == []
    assert PROXY_RECEIPT_ID_HEADER not in response.headers


def test_receipt_key_is_read_from_the_shared_service_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "OPENMED_SERVICE_RECEIPT_SIGNING_SECRET", RECEIPT_SECRET.decode("ascii")
    )

    with _client(_echo_completion) as client:
        response = client.post("/v1/chat/completions", json=_request())

    receipt = response.json()["openmed_receipt"]
    assert verify_policy_receipt(receipt, RECEIPT_SECRET).valid


# Streaming responses ---------------------------------------------------------


def _assert_receipt_chunk_is_last(text: str) -> dict[str, Any]:
    lines = _data_lines(text)
    assert lines[-1] == "[DONE]"
    assert lines.count("[DONE]") == 1
    chunks = _chunks(text)
    receipts = [chunk for chunk in chunks if "openmed_receipt" in chunk]
    assert len(receipts) == 1
    assert chunks[-1] is receipts[0]
    assert receipts[0]["choices"] == []
    assert receipts[0]["object"] == "chat.completion.chunk"
    assert {chunk["id"] for chunk in chunks} == {receipts[0]["id"]}
    return receipts[0]


def test_stream_ends_with_one_receipt_chunk_before_done() -> None:
    def transport(payload: dict[str, Any], **_: Any):
        for token in PLACEHOLDER.findall(payload["messages"][0]["content"]):
            yield {"choices": [{"delta": {"content": token + " "}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    with _client(transport, receipt_signing_keyring=_keyring()) as client:
        response = client.post("/v1/chat/completions", json=_request(stream=True))

    assert response.status_code == 200
    chunk = _assert_receipt_chunk_is_last(response.text)
    receipt = chunk["openmed_receipt"]
    assert receipt["labels"]["receipt_id"] == response.headers[PROXY_RECEIPT_ID_HEADER]
    assert receipt["flags"]["stream"] is True
    assert receipt["counts"]["restored_placeholders"] == 2
    assert verify_policy_receipt(json.dumps(receipt), RECEIPT_SECRET).valid
    assert "transport_response" not in receipt["digests"]
    assert "redacted_request" in receipt["digests"]
    _assert_value_free(receipt)


def test_stream_without_a_finish_reason_still_sends_the_receipt_once() -> None:
    def transport(payload: dict[str, Any], **_: Any):
        token = PLACEHOLDER.findall(payload["messages"][0]["content"])[0]
        yield "Call "
        yield token[:10]
        yield token[10:]

    with _client(transport) as client:
        response = client.post("/v1/chat/completions", json=_request(stream=True))

    chunk = _assert_receipt_chunk_is_last(response.text)
    chunks = _chunks(response.text)
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunk["openmed_receipt"]["counts"]["restored_placeholders"] == 1
    assert chunk["openmed_receipt"]["counts"]["unreturned_placeholders"] == 1


def test_transport_done_markers_are_held_until_after_the_receipt() -> None:
    def transport(payload: dict[str, Any], **_: Any):
        yield 'data: {"choices":[{"delta":{"content":"Noted"}}]}\n\n'
        yield "data: [DONE]\n\n"

    with _client(transport) as client:
        response = client.post("/v1/chat/completions", json=_request(stream=True))

    _assert_receipt_chunk_is_last(response.text)
    content = "".join(
        chunk["choices"][0]["delta"].get("content", "")
        for chunk in _chunks(response.text)
        if chunk["choices"]
    )
    assert content == "Noted"


def test_transport_cannot_supply_a_receipt_chunk() -> None:
    def transport(payload: dict[str, Any], **_: Any):
        yield {"choices": [], "openmed_receipt": {"receipt_type": "forged.receipt"}}
        yield {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}

    with _client(transport) as client:
        response = client.post("/v1/chat/completions", json=_request(stream=True))

    chunk = _assert_receipt_chunk_is_last(response.text)
    assert chunk["openmed_receipt"]["receipt_type"] == CHAT_COMPLETION_RECEIPT_TYPE


def test_failed_stream_sends_no_receipt_and_no_done() -> None:
    def transport(payload: dict[str, Any], **_: Any):
        token = PLACEHOLDER.findall(payload["messages"][0]["content"])[0]
        yield token
        yield token

    with _client(transport) as client:
        response = client.post("/v1/chat/completions", json=_request(stream=True))

    assert '"reason":"duplicate_placeholder"' in response.text
    assert "openmed_receipt" not in response.text
    assert "data: [DONE]" not in response.text


# OpenAI chunk-shape parsing ----------------------------------------------------


@dataclass(frozen=True)
class _Delta:
    role: Optional[str]
    content: Optional[str]


@dataclass(frozen=True)
class _Choice:
    index: int
    delta: _Delta
    finish_reason: Optional[str]


@dataclass(frozen=True)
class _ChatCompletionChunk:
    id: str
    object: str
    created: int
    model: str
    choices: tuple[_Choice, ...]


def _parse_chunk(data: dict[str, Any]) -> _ChatCompletionChunk:
    """Parse the fields a typed OpenAI-style client reads; extras are ignored."""

    assert data["object"] == "chat.completion.chunk"
    return _ChatCompletionChunk(
        id=str(data["id"]),
        object=str(data["object"]),
        created=int(data["created"]),
        model=str(data["model"]),
        choices=tuple(
            _Choice(
                index=int(choice["index"]),
                delta=_Delta(
                    role=choice["delta"].get("role"),
                    content=choice["delta"].get("content"),
                ),
                finish_reason=choice.get("finish_reason"),
            )
            for choice in data["choices"]
        ),
    )


def test_openai_chunk_parsing_accepts_the_receipt_chunk() -> None:
    def transport(payload: dict[str, Any], **_: Any):
        content = payload["messages"][0]["content"]
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        yield {"choices": [{"delta": {"content": content}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    with _client(transport) as client:
        response = client.post("/v1/chat/completions", json=_request(stream=True))

    parsed = [_parse_chunk(chunk) for chunk in _chunks(response.text)]
    text = "".join(
        chunk.choices[0].delta.content or "" for chunk in parsed if chunk.choices
    )
    assert text == PROMPT
    assert parsed[-1].choices == ()
    assert [chunk.choices[0].finish_reason for chunk in parsed if chunk.choices][
        -1
    ] == "stop"


# Value-free sentinel -----------------------------------------------------------


@pytest.mark.parametrize("stream", [False, True])
def test_receipts_and_headers_hold_no_identifiers(stream: bool) -> None:
    forwarded: list[str] = []

    def transport(payload: dict[str, Any], **_: Any) -> Any:
        content = payload["messages"][0]["content"]
        forwarded.append(content)
        if stream:
            return iter([content])
        return content

    with _client(transport, receipt_signing_keyring=_keyring()) as client:
        response = client.post("/v1/chat/completions", json=_request(stream=stream))

    if stream:
        receipt = _chunks(response.text)[-1]["openmed_receipt"]
    else:
        receipt = response.json()["openmed_receipt"]
    _assert_value_free(receipt, forwarded[0], PROMPT)
    headers = json.dumps(dict(response.headers))
    for value in (*SYNTHETIC_VALUES, "OPENMED_PHI"):
        assert value not in headers
