"""Egress-checked Messages API upstream for the privacy proxy (offline)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from openmed.service.egress import (
    EGRESS_MODE_ENV_VAR,
    EGRESS_RULES_ENV_VAR,
    EgressPolicy,
)
from openmed.service.privacy_proxy.app import PrivacyProxy, create_app
from openmed.service.privacy_proxy.messages import prepare_messages_request
from openmed.service.privacy_proxy.messages_upstream import (
    DEFAULT_ANTHROPIC_VERSION,
    MESSAGES_UPSTREAM_REASON_CODES,
    MessagesUpstream,
    MessagesUpstreamCredentialError,
    MessagesUpstreamDeniedError,
    MessagesUpstreamError,
    MessagesUpstreamTimeoutError,
)
from openmed.service.secret_files import SecretSourceError

BASE_URL = "https://messages-upstream.example.test"
UPSTREAM_HOST = "messages-upstream.example.test"
PUBLIC_IP = "93.184.216.34"
API_KEY = "synthetic-upstream-key-5127"
INBOUND_KEY = "synthetic-inbound-key-0001"
SYNTHETIC_NAME = "Avery Example"
SYNTHETIC_MRN = "MRN-0042"
SENTINELS = (SYNTHETIC_NAME, SYNTHETIC_MRN)


@pytest.fixture(autouse=True)
def _clean_egress_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (EGRESS_MODE_ENV_VAR, EGRESS_RULES_ENV_VAR, "OPENMED_OFFLINE"):
        monkeypatch.delenv(name, raising=False)


def _resolver(host: str, port: int) -> list[str]:
    return [PUBLIC_IP]


def _allow(**extra: Any) -> EgressPolicy:
    rule = {
        "purposes": ["privacy_gateway"],
        "destination": BASE_URL,
        "allow_credentials": True,
        **extra,
    }
    return EgressPolicy.from_rules([rule], resolver=_resolver)


@pytest.fixture
def key_file(tmp_path: Path) -> Path:
    path = tmp_path / "messages_api_key"
    path.write_text(API_KEY + "\n", encoding="utf-8")
    path.chmod(0o600)
    return path


class Recorder:
    """``httpx.MockTransport`` handler that records every request it sees."""

    def __init__(self, respond: Any) -> None:
        self.requests: list[httpx.Request] = []
        self.bodies: list[bytes] = []
        self._respond = respond

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(await request.aread())
        return self._respond(request, json.loads(self.bodies[-1]))

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def _upstream(recorder: Recorder, key_file: Path | None, **kwargs: Any) -> Any:
    kwargs.setdefault("egress_policy", _allow())
    return MessagesUpstream(
        BASE_URL,
        credential_file=str(key_file) if key_file is not None else None,
        http_transport=recorder.transport,
        **kwargs,
    )


def _extractor(text: str, **_: Any) -> list[dict[str, Any]]:
    entities = []
    for value, label in ((SYNTHETIC_NAME, "NAME"), (SYNTHETIC_MRN, "ID_NUM")):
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


def _no_entities(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
    return []


def _messages_request(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "fixture-model",
        "max_tokens": 64,
        "system": f"Patient {SYNTHETIC_NAME}.",
        "messages": [
            {"role": "user", "content": f"Summarize chart {SYNTHETIC_MRN}."},
        ],
    }
    body.update(overrides)
    return body


def _echo_message(_request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
    text = body["messages"][0]["content"]
    return httpx.Response(
        200,
        json={
            "id": "msg_fixture",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
        },
    )


def _assert_free_of(text: str, *values: str) -> None:
    for value in values:
        assert value not in text


def test_upstream_receives_the_redacted_body_key_and_pinned_version(
    key_file: Path,
) -> None:
    recorder = Recorder(_echo_message)
    app = create_app(
        transport=_upstream(recorder, key_file),
        extractor=_extractor,
        tripwire_extractor=_no_entities,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/v1/messages",
            json=_messages_request(),
            headers={"x-api-key": INBOUND_KEY, "anthropic-version": "1999-01-01"},
        )

    assert response.status_code == 200
    assert response.json()["content"][0]["text"] == f"Summarize chart {SYNTHETIC_MRN}."
    assert len(recorder.requests) == 1
    request = recorder.requests[0]
    assert request.method == "POST"
    assert str(request.url) == f"{BASE_URL}/v1/messages"
    assert request.headers["x-api-key"] == API_KEY
    assert request.headers["anthropic-version"] == DEFAULT_ANTHROPIC_VERSION
    assert request.headers["content-type"] == "application/json"
    assert "authorization" not in request.headers
    sent = recorder.bodies[0].decode("utf-8")
    _assert_free_of(sent, *SENTINELS, INBOUND_KEY)
    _assert_free_of(json.dumps(dict(request.headers)), *SENTINELS, INBOUND_KEY)
    forwarded = json.loads(sent)
    assert forwarded["system"].startswith("Patient <<OPENMED_PHI_")
    assert forwarded["model"] == "fixture-model"
    assert forwarded["max_tokens"] == 64


def test_the_pinned_version_comes_from_config_not_the_client(key_file: Path) -> None:
    recorder = Recorder(_echo_message)
    upstream = _upstream(recorder, key_file, anthropic_version="2026-10-21")

    asyncio.run(upstream(_messages_request(), metadata={"api": "messages"}))

    assert recorder.requests[0].headers["anthropic-version"] == "2026-10-21"
    assert upstream.audit_metadata()["anthropic_version"] == "2026-10-21"


def test_a_rotated_key_file_is_read_on_every_call(key_file: Path) -> None:
    recorder = Recorder(_echo_message)
    upstream = _upstream(recorder, key_file)
    asyncio.run(upstream(_messages_request()))
    key_file.write_text("synthetic-rotated-key-0002", encoding="utf-8")
    asyncio.run(upstream(_messages_request()))

    keys = [request.headers["x-api-key"] for request in recorder.requests]
    assert keys == [API_KEY, "synthetic-rotated-key-0002"]


def test_no_key_file_sends_no_key() -> None:
    recorder = Recorder(_echo_message)
    upstream = _upstream(recorder, None)

    asyncio.run(upstream(_messages_request()))

    assert "x-api-key" not in recorder.requests[0].headers


def _sse(name: str, data: dict[str, Any]) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()


def test_a_streamed_response_is_passed_on_and_restored_event_by_event(
    key_file: Path,
) -> None:
    proxy = PrivacyProxy(extractor=_extractor, tripwire_extractor=_no_entities)
    payload = _messages_request(
        messages=[{"role": "user", "content": f"{SYNTHETIC_NAME} {SYNTHETIC_MRN}"}],
    )
    # The Messages route does not stream yet, so the redacted request is
    # prepared as non-streaming and switched to streaming for the upstream.
    prepared = prepare_messages_request(proxy, payload, request_id="a" * 32)
    streamed_payload = {**prepared.payload, "stream": True}
    produced: list[int] = []

    def respond(_request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        name_token, mrn_token = body["messages"][0]["content"].split(" ")
        frames = [
            _sse("message_start", {"type": "message_start", "message": {}}),
            _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            b": keep-alive comment\n\n",
            _sse("ping", {"type": "ping"}),
        ]
        for token in (name_token, " / ", mrn_token):
            frames.append(
                _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": token},
                    },
                )
            )
        frames += [
            _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            _sse(
                "message_delta",
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            ),
            _sse("message_stop", {"type": "message_stop"}),
        ]
        raw = b"".join(frames)

        async def chunks() -> AsyncIterator[bytes]:
            # Seven-byte chunks split event names, data lines and placeholders.
            for start in range(0, len(raw), 7):
                produced.append(start)
                yield raw[start : start + 7]

        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=chunks()
        )

    recorder = Recorder(respond)
    upstream = _upstream(recorder, key_file)

    async def consume() -> list[tuple[dict[str, Any], int]]:
        events = await upstream(
            streamed_payload, stream=True, metadata={"api": "messages"}
        )
        return [(event, len(produced)) async for event in events]

    received = asyncio.run(consume())

    names = [event["type"] for event, _ in received]
    assert names == [
        "message_start",
        "content_block_start",
        "ping",
        "content_block_delta",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    # Events arrive as their bytes do, not after the whole body is buffered.
    arrival = [count for _, count in received]
    assert arrival == sorted(arrival)
    assert arrival[0] < arrival[-1]
    restored = [proxy.restore_value(event, prepared) for event, _ in received]
    text = "".join(
        event["delta"]["text"]
        for event in restored
        if event["type"] == "content_block_delta"
    )
    assert text == f"{SYNTHETIC_NAME} / {SYNTHETIC_MRN}"
    assert recorder.requests[0].headers["accept"] == "text/event-stream"
    _assert_free_of(recorder.bodies[0].decode("utf-8"), *SENTINELS)


def test_an_upstream_error_event_ends_the_stream_without_its_text(
    key_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    def respond(_request: httpx.Request, _body: dict[str, Any]) -> httpx.Response:
        raw = _sse("message_start", {"type": "message_start", "message": {}})
        raw += _sse(
            "error",
            {
                "type": "error",
                "error": {"type": "overloaded_error", "message": SYNTHETIC_NAME},
            },
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=raw
        )

    upstream = _upstream(Recorder(respond), key_file)

    async def consume() -> list[Any]:
        events = await upstream(_messages_request(stream=True), stream=True)
        return [event async for event in events]

    with pytest.raises(MessagesUpstreamError) as caught:
        asyncio.run(consume())

    assert caught.value.reason_code == "upstream_stream_error"
    _assert_free_of(str(caught.value) + caplog.text, SYNTHETIC_NAME)


@pytest.mark.parametrize(
    "raw",
    [
        _sse("content_block_delta", {"type": "message_stop"}),
        b"event: message_start\ndata: not-json\n\n",
        b'data: {"no_type": true}\n\n',
    ],
    ids=["name-type-mismatch", "non-json-data", "unnamed-untyped"],
)
def test_malformed_stream_events_are_rejected(key_file: Path, raw: bytes) -> None:
    def respond(_request: httpx.Request, _body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=raw
        )

    upstream = _upstream(Recorder(respond), key_file)

    async def consume() -> list[Any]:
        events = await upstream(_messages_request(stream=True), stream=True)
        return [event async for event in events]

    with pytest.raises(MessagesUpstreamError) as caught:
        asyncio.run(consume())
    assert caught.value.reason_code == "upstream_invalid_response"


def test_a_stream_request_answered_with_json_is_rejected(key_file: Path) -> None:
    upstream = _upstream(Recorder(_echo_message), key_file)

    with pytest.raises(MessagesUpstreamError) as caught:
        asyncio.run(upstream(_messages_request(stream=True), stream=True))
    assert caught.value.reason_code == "upstream_invalid_response"


@pytest.mark.parametrize(
    ("policy", "egress_reason"),
    [
        (EgressPolicy(mode="deny"), "egress_disabled"),
        (EgressPolicy(resolver=_resolver), "no_matching_rule"),
        (
            EgressPolicy.from_rules(
                [{"purposes": ["privacy_gateway"], "destination": BASE_URL}],
                resolver=_resolver,
            ),
            "credentials_not_permitted",
        ),
        (_allow(max_request_bytes=16), "budget_exceeded"),
    ],
    ids=["deny-mode", "no-rule", "credentials-not-allowed", "byte-budget"],
)
def test_an_egress_denial_opens_no_connection(
    key_file: Path,
    policy: EgressPolicy,
    egress_reason: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    recorder = Recorder(_echo_message)
    upstream = _upstream(recorder, key_file, egress_policy=policy)

    with pytest.raises(MessagesUpstreamDeniedError) as caught:
        asyncio.run(upstream(_messages_request()))

    assert recorder.requests == []
    assert caught.value.status_code == 503
    assert caught.value.reason_code == "egress_denied"
    assert caught.value.egress_reason_code == egress_reason
    _assert_free_of(caplog.text + str(caught.value), UPSTREAM_HOST, API_KEY)


def test_a_denial_is_decided_before_the_key_file_is_read(key_file: Path) -> None:
    recorder = Recorder(_echo_message)
    upstream = _upstream(recorder, key_file, egress_policy=EgressPolicy(mode="deny"))
    key_file.unlink()

    with pytest.raises(MessagesUpstreamDeniedError):
        asyncio.run(upstream(_messages_request()))

    # With the policy allowing the call, the missing file is what fails.
    allowed = _upstream(recorder, None)
    allowed._credential_file = str(key_file)
    with pytest.raises(MessagesUpstreamCredentialError) as caught:
        asyncio.run(allowed(_messages_request()))
    assert caught.value.secret_code == "secret_file_unreadable"
    assert recorder.requests == []


def test_a_denied_call_through_the_proxy_returns_a_messages_shaped_503(
    key_file: Path,
) -> None:
    recorder = Recorder(_echo_message)
    app = create_app(
        transport=_upstream(recorder, key_file, egress_policy=EgressPolicy()),
        extractor=_extractor,
        tripwire_extractor=_no_entities,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/v1/messages", json=_messages_request())

    assert response.status_code == 503
    assert response.json() == {
        "type": "error",
        "error": {
            "type": "api_error",
            "message": "Privacy proxy request failed",
            "openmed_code": "privacy_proxy_upstream_denied",
            "openmed_reason": "egress_denied",
        },
    }
    assert recorder.requests == []


def test_a_chat_completions_call_is_refused_before_any_decision(
    key_file: Path,
) -> None:
    recorder = Recorder(_echo_message)
    upstream = _upstream(recorder, key_file, egress_policy=EgressPolicy(mode="deny"))

    with pytest.raises(MessagesUpstreamError) as caught:
        asyncio.run(upstream({"messages": []}, metadata={"api": "chat.completions"}))

    assert caught.value.reason_code == "upstream_api_unsupported"
    assert not isinstance(caught.value, MessagesUpstreamDeniedError)
    assert recorder.requests == []


def test_a_redirect_is_refused_and_not_followed(key_file: Path) -> None:
    def respond(_request: httpx.Request, _body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(307, headers={"location": "https://elsewhere.test/"})

    recorder = Recorder(respond)
    upstream = _upstream(recorder, key_file)

    with pytest.raises(MessagesUpstreamError) as caught:
        asyncio.run(upstream(_messages_request()))

    assert caught.value.reason_code == "upstream_redirect_refused"
    assert len(recorder.requests) == 1


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (400, "upstream_client_error"),
        (401, "upstream_unauthorized"),
        (403, "upstream_unauthorized"),
        (429, "upstream_rate_limited"),
        (500, "upstream_server_error"),
        (529, "upstream_server_error"),
    ],
)
def test_upstream_status_errors_are_value_free(
    key_file: Path, status: int, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    def respond(_request: httpx.Request, _body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            status,
            json={
                "type": "error",
                "error": {"type": "x", "message": f"echo {SYNTHETIC_NAME}"},
            },
        )

    upstream = _upstream(Recorder(respond), key_file)

    with pytest.raises(MessagesUpstreamError) as caught:
        asyncio.run(upstream(_messages_request()))

    assert caught.value.reason_code == reason
    assert caught.value.status_code == 502
    _assert_free_of(
        str(caught.value) + caplog.text, SYNTHETIC_NAME, API_KEY, UPSTREAM_HOST
    )


@pytest.mark.parametrize(
    ("error", "expected", "reason"),
    [
        (
            httpx.ReadTimeout("synthetic"),
            MessagesUpstreamTimeoutError,
            "upstream_timeout",
        ),
        (
            httpx.ConnectError("synthetic"),
            MessagesUpstreamError,
            "upstream_unreachable",
        ),
    ],
    ids=["timeout", "unreachable"],
)
def test_transport_failures_map_to_controlled_errors(
    key_file: Path, error: Exception, expected: type, reason: str
) -> None:
    def respond(_request: httpx.Request, _body: dict[str, Any]) -> httpx.Response:
        raise error

    upstream = _upstream(Recorder(respond), key_file)

    with pytest.raises(expected) as caught:
        asyncio.run(upstream(_messages_request()))

    assert caught.value.reason_code == reason
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_a_timeout_through_the_proxy_is_a_messages_shaped_504(key_file: Path) -> None:
    def respond(_request: httpx.Request, _body: dict[str, Any]) -> httpx.Response:
        raise httpx.ReadTimeout("synthetic")

    app = create_app(
        transport=_upstream(Recorder(respond), key_file),
        extractor=_extractor,
        tripwire_extractor=_no_entities,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/v1/messages", json=_messages_request())

    assert response.status_code == 504
    error = response.json()["error"]
    assert error["type"] == "timeout_error"
    assert error["openmed_code"] == "privacy_proxy_upstream_timeout"
    assert error["openmed_reason"] == "upstream_timeout"


def test_an_oversized_response_is_rejected(key_file: Path) -> None:
    upstream = _upstream(Recorder(_echo_message), key_file, max_response_bytes=32)

    with pytest.raises(MessagesUpstreamError) as caught:
        asyncio.run(upstream(_messages_request()))
    assert caught.value.reason_code == "upstream_response_too_large"


def test_a_non_object_response_is_rejected(key_file: Path) -> None:
    def respond(_request: httpx.Request, _body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(200, json=["not", "an", "object"])

    upstream = _upstream(Recorder(respond), key_file)

    with pytest.raises(MessagesUpstreamError) as caught:
        asyncio.run(upstream(_messages_request()))
    assert caught.value.reason_code == "upstream_invalid_response"


def test_successful_calls_log_no_url_key_or_text(
    key_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    upstream = _upstream(Recorder(_echo_message), key_file)

    asyncio.run(upstream(_messages_request()))

    _assert_free_of(caplog.text, UPSTREAM_HOST, API_KEY, *SENTINELS)
    _assert_free_of(repr(upstream), UPSTREAM_HOST, API_KEY)
    assert set(upstream.audit_metadata()) == {
        "type",
        "anthropic_version",
        "endpoint_hash",
    }


@pytest.mark.parametrize(
    "base_url",
    [
        "messages-upstream.example.test",
        "ftp://messages-upstream.example.test",
        "https://user:secret@messages-upstream.example.test",
        "https://messages-upstream.example.test?key=secret",
        "https://messages-upstream.example.test#secret",
    ],
    ids=["no-scheme", "ftp", "userinfo", "query", "fragment"],
)
def test_invalid_base_urls_are_refused_without_echo(base_url: str) -> None:
    with pytest.raises(ValueError) as caught:
        MessagesUpstream(base_url)
    _assert_free_of(str(caught.value), "secret", UPSTREAM_HOST)


@pytest.mark.parametrize("version", ["latest", "2023-6-1", "", 20230601])
def test_the_pinned_version_must_be_a_date(version: Any) -> None:
    with pytest.raises(ValueError, match="anthropic_version"):
        MessagesUpstream(BASE_URL, anthropic_version=version)


def test_a_missing_key_file_fails_at_construction_without_the_path(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing-key-file"
    with pytest.raises(SecretSourceError) as caught:
        MessagesUpstream(BASE_URL, credential_file=str(missing))
    assert "messages_upstream_credential_file" in str(caught.value)
    assert str(missing) not in str(caught.value)


def test_reason_codes_are_controlled() -> None:
    assert "upstream_stream_error" in MESSAGES_UPSTREAM_REASON_CODES
    assert all(code.islower() for code in MESSAGES_UPSTREAM_REASON_CODES)


def test_an_oversized_stream_event_is_rejected(key_file: Path) -> None:
    def respond(_request: httpx.Request, _body: dict[str, Any]) -> httpx.Response:
        raw = _sse("message_start", {"type": "message_start", "pad": "x" * 64})
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=raw
        )

    upstream = _upstream(Recorder(respond), key_file, max_event_bytes=32)

    async def consume() -> list[Any]:
        events = await upstream(_messages_request(stream=True), stream=True)
        return [event async for event in events]

    with pytest.raises(MessagesUpstreamError) as caught:
        asyncio.run(consume())
    assert caught.value.reason_code == "upstream_response_too_large"


def test_the_chat_route_cannot_use_the_messages_upstream(key_file: Path) -> None:
    recorder = Recorder(_echo_message)
    app = create_app(
        transport=_upstream(recorder, key_file),
        extractor=_extractor,
        tripwire_extractor=_no_entities,
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "fixture-model",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert response.status_code == 502
    assert response.json()["error"]["openmed_reason"] == "upstream_api_unsupported"
    assert recorder.requests == []
