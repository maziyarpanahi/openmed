"""Offline tests for the egress-checked OpenAI-compatible proxy upstream.

Every test injects ``httpx.MockTransport`` or spies on the client factory, so
no socket is opened. Hosts, credentials and identifiers are synthetic.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from openmed.core.offline import OFFLINE_ENV_VAR
from openmed.service import egress as egress_module
from openmed.service.egress import (
    EGRESS_MODE_ENV_VAR,
    EGRESS_RULES_ENV_VAR,
    EGRESS_RULES_FILE_ENV_VAR,
    EgressPolicy,
    active_egress_decision,
)
from openmed.service.privacy_proxy import upstreams as upstreams_module
from openmed.service.privacy_proxy.app import create_app
from openmed.service.privacy_proxy.upstreams import (
    UPSTREAM_CREDENTIAL_SETTING,
    UPSTREAM_REASON_CODES,
    EgressCheckedUpstream,
    OpenAICompatibleUpstream,
    PrivacyProxyUpstreamCredentialError,
    PrivacyProxyUpstreamDeniedError,
    PrivacyProxyUpstreamError,
    PrivacyProxyUpstreamTimeoutError,
)
from openmed.service.secret_files import SecretSourceError

UPSTREAM_ORIGIN = "https://llm-upstream.example.org"
UPSTREAM_BASE_URL = f"{UPSTREAM_ORIGIN}/v1"
UPSTREAM_HOST = "llm-upstream.example.org"
CONFIGURED_CREDENTIAL = "configured-fake-upstream-key-0001"
ROTATED_CREDENTIAL = "rotated-fake-upstream-key-0002"
INBOUND_CREDENTIAL = "inbound-fake-client-key-9999"
SYNTHETIC_NAME = "Avery Example"
SYNTHETIC_PHONE = "555-0100"
PROMPT = f"Please call {SYNTHETIC_NAME} at {SYNTHETIC_PHONE}."


@pytest.fixture(autouse=True)
def _clean_egress_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        EGRESS_MODE_ENV_VAR,
        EGRESS_RULES_ENV_VAR,
        EGRESS_RULES_FILE_ENV_VAR,
        OFFLINE_ENV_VAR,
    ):
        monkeypatch.delenv(name, raising=False)


def _credential_file(tmp_path: Path, value: str = CONFIGURED_CREDENTIAL) -> str:
    path = tmp_path / "upstream_api_key"
    path.write_text(value + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return str(path)


def _allow(**extra: Any) -> EgressPolicy:
    rule = {
        "purposes": ["privacy_gateway"],
        "destination": UPSTREAM_ORIGIN,
        "allow_credentials": True,
        **extra,
    }
    return EgressPolicy.from_rules([rule])


class _Recorder:
    """MockTransport handler that records requests and replays responses."""

    def __init__(self, *responses: httpx.Response) -> None:
        self.requests: list[httpx.Request] = []
        self.bodies: list[bytes] = []
        self.decisions: list[Any] = []
        self._responses = list(responses)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(request.read())
        self.decisions.append(active_egress_decision())
        if self._responses:
            return self._responses.pop(0)
        return httpx.Response(200, json=_chat_reply("ok"))

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def _chat_reply(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-synthetic",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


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


def _proxy_client(upstream: Any) -> TestClient:
    return TestClient(
        create_app(
            transport=upstream,
            extractor=_extractor,
            tripwire_extractor=lambda *_args, **_kwargs: [],
        ),
        base_url="http://127.0.0.1",
    )


def _upstream(
    recorder: _Recorder,
    tmp_path: Path,
    *,
    policy: EgressPolicy | None = None,
    **kwargs: Any,
) -> OpenAICompatibleUpstream:
    return OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL,
        credential_file=_credential_file(tmp_path),
        egress_policy=policy if policy is not None else _allow(),
        http_transport=recorder.transport,
        **kwargs,
    )


def _echo_redacted_handler(recorder: _Recorder):
    def handler(request: httpx.Request) -> httpx.Response:
        recorder(request)
        payload = json.loads(request.content)
        return httpx.Response(200, json=_chat_reply(payload["messages"][0]["content"]))

    return handler


def _assert_value_free(text: str) -> None:
    for needle in (
        UPSTREAM_HOST,
        UPSTREAM_BASE_URL,
        CONFIGURED_CREDENTIAL,
        ROTATED_CREDENTIAL,
        INBOUND_CREDENTIAL,
        SYNTHETIC_NAME,
        SYNTHETIC_PHONE,
        "OPENMED_PHI",
        "upstream_api_key",
    ):
        assert needle not in text


# ---------------------------------------------------------------------------
# Redacted body and credential
# ---------------------------------------------------------------------------


def test_upstream_gets_redacted_body_and_configured_credential_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    recorder = _Recorder()
    upstream = OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL,
        credential_file=_credential_file(tmp_path),
        egress_policy=_allow(),
        http_transport=httpx.MockTransport(_echo_redacted_handler(recorder)),
    )

    with _proxy_client(upstream) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "upstream-fixture",
                "temperature": 0.2,
                "messages": [{"role": "user", "content": PROMPT}],
            },
            headers={
                "Authorization": f"Bearer {INBOUND_CREDENTIAL}",
                "X-Api-Key": INBOUND_CREDENTIAL,
                "Cookie": f"session={INBOUND_CREDENTIAL}",
            },
        )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == PROMPT
    assert len(recorder.requests) == 1
    sent = recorder.requests[0]
    assert str(sent.url) == f"{UPSTREAM_BASE_URL}/chat/completions"
    assert sent.method == "POST"
    assert sent.headers["authorization"] == f"Bearer {CONFIGURED_CREDENTIAL}"
    assert sent.headers["content-type"] == "application/json"
    assert "x-api-key" not in sent.headers
    assert "cookie" not in sent.headers
    assert INBOUND_CREDENTIAL not in json.dumps(dict(sent.headers))
    body = json.loads(recorder.bodies[0])
    forwarded = json.dumps(body)
    assert SYNTHETIC_NAME not in forwarded
    assert SYNTHETIC_PHONE not in forwarded
    assert "OPENMED_PHI" in forwarded
    assert body["model"] == "upstream-fixture"
    assert body["temperature"] == 0.2
    assert INBOUND_CREDENTIAL not in forwarded
    # HTTPX logs request URLs at INFO; the upstream suppresses them.
    _assert_value_free(caplog.text)


def test_upstream_posts_the_payload_unchanged_inside_an_egress_scope(
    tmp_path: Path,
) -> None:
    recorder = _Recorder()
    upstream = _upstream(recorder, tmp_path)
    payload = {
        "model": "upstream-fixture",
        "messages": [
            {"role": "user", "content": "<<OPENMED_PHI_NAME_ABCDEF01_000001>>"}
        ],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 32,
    }

    result = asyncio.run(upstream(payload, request_id="req-1", metadata={}))

    assert result == _chat_reply("ok")
    assert recorder.bodies[0] == json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    decision = recorder.decisions[0]
    assert decision is not None and decision.allowed
    assert decision.purpose == "privacy_gateway"
    assert decision.data_class == "deidentified_text"
    assert decision.credential == "bearer"
    assert decision.body_bytes == len(recorder.bodies[0])
    assert decision.covers_url(str(recorder.requests[0].url))


def test_upstream_without_a_credential_file_sends_no_authorization() -> None:
    recorder = _Recorder()
    upstream = OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL,
        egress_policy=EgressPolicy.from_rules(
            [{"purposes": ["privacy_gateway"], "destination": UPSTREAM_ORIGIN}]
        ),
        http_transport=recorder.transport,
    )

    asyncio.run(upstream.complete({"model": "m", "messages": []}))

    assert "authorization" not in recorder.requests[0].headers
    assert recorder.decisions[0].credential == "none"


def test_production_path_uses_the_pinned_egress_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _Recorder()
    factory_calls: list[dict[str, Any]] = []
    clients: list[httpx.AsyncClient] = []
    real_factory = egress_module.egress_async_http_client

    def spy_factory(**kwargs: Any) -> httpx.AsyncClient:
        factory_calls.append(kwargs)
        client = real_factory(timeout=kwargs["timeout"], transport=recorder.transport)
        clients.append(client)
        return client

    monkeypatch.setattr(upstreams_module, "egress_async_http_client", spy_factory)
    upstream = OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL,
        credential_file=_credential_file(tmp_path),
        egress_policy=_allow(),
        timeout=12.5,
        connect_timeout=2.5,
    )

    asyncio.run(upstream.complete({"model": "m", "messages": []}))

    assert factory_calls[0]["transport"] is None
    timeout = factory_calls[0]["timeout"]
    assert timeout.read == 12.5 and timeout.connect == 2.5
    assert clients[0].follow_redirects is False
    assert clients[0].trust_env is False


# ---------------------------------------------------------------------------
# Egress denial
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("policy_name", "egress_reason"),
    [
        ("deny_mode", "egress_disabled"),
        ("no_rule", "no_matching_rule"),
        ("credentials_not_allowed", "credentials_not_permitted"),
        ("offline", "offline_mode"),
    ],
)
def test_egress_denial_returns_503_before_any_request_is_built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy_name: str,
    egress_reason: str,
) -> None:
    policies = {
        "deny_mode": EgressPolicy(mode="deny"),
        "no_rule": EgressPolicy(),
        "credentials_not_allowed": EgressPolicy.from_rules(
            [{"purposes": ["privacy_gateway"], "destination": UPSTREAM_ORIGIN}]
        ),
        "offline": EgressPolicy.from_rules(
            [
                {
                    "purposes": ["privacy_gateway"],
                    "destination": UPSTREAM_ORIGIN,
                    "allow_credentials": True,
                }
            ],
            local_only=True,
        ),
    }
    recorder = _Recorder()
    upstream = _upstream(recorder, tmp_path, policy=policies[policy_name])
    built: list[str] = []

    def no_client(**_: Any) -> Any:
        built.append("client")
        raise AssertionError("no client may be built after an egress denial")

    def no_secret(*_: Any, **__: Any) -> str:
        built.append("secret")
        raise AssertionError("the credential must not be read after a denial")

    monkeypatch.setattr(upstreams_module, "egress_async_http_client", no_client)
    monkeypatch.setattr(upstreams_module, "read_secret_file", no_secret)

    with pytest.raises(PrivacyProxyUpstreamDeniedError) as exc_info:
        asyncio.run(upstream.complete({"model": "m", "messages": []}))
    assert exc_info.value.egress_reason_code == egress_reason

    with _proxy_client(upstream) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": PROMPT}]},
        )

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "privacy_proxy_not_configured"
    assert error["details"] == {"reason": "egress_denied"}
    assert built == []
    assert recorder.requests == []
    _assert_value_free(response.text)


def test_byte_budget_denial_sends_nothing(tmp_path: Path) -> None:
    recorder = _Recorder()
    upstream = _upstream(recorder, tmp_path, policy=_allow(max_request_bytes=16))

    with pytest.raises(PrivacyProxyUpstreamDeniedError) as exc_info:
        asyncio.run(
            upstream.complete({"model": "m", "messages": [{"content": PROMPT}]})
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.egress_reason_code == "budget_exceeded"
    assert recorder.requests == []


def test_invalid_egress_configuration_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EGRESS_MODE_ENV_VAR, "not-a-mode")
    recorder = _Recorder()
    upstream = OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL,
        credential_file=_credential_file(tmp_path),
        http_transport=recorder.transport,
    )

    with pytest.raises(PrivacyProxyUpstreamDeniedError) as exc_info:
        asyncio.run(upstream.complete({"model": "m", "messages": []}))

    assert exc_info.value.egress_reason_code == "policy_unavailable"
    assert recorder.requests == []


def test_connect_time_egress_denial_maps_to_503(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise egress_module.EgressDenied("resolution_failed")

    upstream = OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL,
        credential_file=_credential_file(tmp_path),
        egress_policy=_allow(),
        http_transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PrivacyProxyUpstreamDeniedError) as exc_info:
        asyncio.run(upstream.complete({"model": "m", "messages": []}))

    assert exc_info.value.egress_reason_code == "resolution_failed"
    assert exc_info.value.__cause__ is None


# ---------------------------------------------------------------------------
# Redirects, statuses and value-free errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_responses_are_refused_and_not_followed(
    tmp_path: Path, status: int
) -> None:
    recorder = _Recorder(
        httpx.Response(status, headers={"Location": f"{UPSTREAM_ORIGIN}/elsewhere"})
    )
    upstream = _upstream(recorder, tmp_path)

    with _proxy_client(upstream) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": PROMPT}]},
        )

    assert response.status_code == 502
    assert response.json()["error"] == {
        "message": "Privacy proxy request failed",
        "type": "server_error",
        "param": None,
        "code": "privacy_proxy_transport_failed",
        "openmed_reason": "upstream_redirect_refused",
        "details": {"reason": "upstream_redirect_refused"},
    }
    assert len(recorder.requests) == 1
    _assert_value_free(response.text)


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (400, "upstream_client_error"),
        (401, "upstream_unauthorized"),
        (403, "upstream_unauthorized"),
        (404, "upstream_client_error"),
        (429, "upstream_rate_limited"),
        (500, "upstream_server_error"),
        (503, "upstream_server_error"),
    ],
)
def test_error_statuses_map_to_value_free_reasons(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    status: int,
    reason: str,
) -> None:
    caplog.set_level(logging.DEBUG)
    echoed = {
        "error": {
            "message": (
                f"bad key {CONFIGURED_CREDENTIAL} for {UPSTREAM_BASE_URL}: "
                f"{SYNTHETIC_NAME} <<OPENMED_PHI_NAME_ABCDEF01_000001>>"
            )
        }
    }
    recorder = _Recorder(httpx.Response(status, json=echoed))
    upstream = _upstream(recorder, tmp_path)

    with _proxy_client(upstream) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": PROMPT}]},
        )

    assert response.status_code == 502
    assert response.json()["error"]["details"] == {"reason": reason}
    assert reason in UPSTREAM_REASON_CODES
    _assert_value_free(response.text)
    _assert_value_free(caplog.text)
    assert upstream.endpoint_hash[:16] in caplog.text


@pytest.mark.parametrize(
    ("failure", "error_type", "status", "reason"),
    [
        (httpx.ReadTimeout, PrivacyProxyUpstreamTimeoutError, 504, "upstream_timeout"),
        (
            httpx.ConnectTimeout,
            PrivacyProxyUpstreamTimeoutError,
            504,
            "upstream_timeout",
        ),
        (httpx.ConnectError, PrivacyProxyUpstreamError, 502, "upstream_unreachable"),
        (
            httpx.RemoteProtocolError,
            PrivacyProxyUpstreamError,
            502,
            "upstream_unreachable",
        ),
    ],
)
def test_transport_failures_are_value_free(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    failure: type[Exception],
    error_type: type[Exception],
    status: int,
    reason: str,
) -> None:
    caplog.set_level(logging.DEBUG)

    def handler(request: httpx.Request) -> httpx.Response:
        raise failure(f"cannot reach {request.url} with {CONFIGURED_CREDENTIAL}")

    upstream = OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL,
        credential_file=_credential_file(tmp_path),
        egress_policy=_allow(),
        http_transport=httpx.MockTransport(handler),
    )

    with pytest.raises(error_type) as exc_info:
        asyncio.run(upstream.complete({"model": "m", "messages": []}))
    assert exc_info.value.reason_code == reason
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    _assert_value_free(str(exc_info.value))

    with _proxy_client(upstream) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": PROMPT}]},
        )
    assert response.status_code == status
    assert response.json()["error"]["details"] == {"reason": reason}
    _assert_value_free(response.text)
    _assert_value_free(caplog.text)


@pytest.mark.parametrize(
    ("content", "headers"),
    [
        (b"not json", {"content-type": "application/json"}),
        (b"[1, 2]", {"content-type": "application/json"}),
        (b"\xff\xfe", {"content-type": "application/json"}),
    ],
    ids=["not-json", "json-array", "not-utf8"],
)
def test_invalid_upstream_bodies_are_rejected(
    tmp_path: Path, content: bytes, headers: dict[str, str]
) -> None:
    recorder = _Recorder(httpx.Response(200, content=content, headers=headers))
    upstream = _upstream(recorder, tmp_path)

    with pytest.raises(PrivacyProxyUpstreamError) as exc_info:
        asyncio.run(upstream.complete({"model": "m", "messages": []}))

    assert exc_info.value.reason_code == "upstream_invalid_response"


def test_oversized_upstream_body_is_rejected(tmp_path: Path) -> None:
    reply = json.dumps(_chat_reply("x" * 512)).encode()
    recorder = _Recorder(
        httpx.Response(200, content=reply),
        httpx.Response(200, stream=_ChunkStream([reply[:200], reply[200:]])),
    )
    upstream = _upstream(recorder, tmp_path, max_response_bytes=256)

    for _ in range(2):
        with pytest.raises(PrivacyProxyUpstreamError) as exc_info:
            asyncio.run(upstream.complete({"model": "m", "messages": []}))
        assert exc_info.value.reason_code == "upstream_response_too_large"


def test_unserializable_payload_is_refused_before_sending(tmp_path: Path) -> None:
    recorder = _Recorder()
    upstream = _upstream(recorder, tmp_path)

    with pytest.raises(PrivacyProxyUpstreamError) as exc_info:
        asyncio.run(upstream.complete({"model": "m", "temperature": float("nan")}))

    assert exc_info.value.reason_code == "upstream_request_invalid"
    assert recorder.requests == []


def test_unsupported_api_shape_is_refused(tmp_path: Path) -> None:
    recorder = _Recorder()
    upstream = _upstream(recorder, tmp_path)

    with pytest.raises(PrivacyProxyUpstreamError) as exc_info:
        asyncio.run(upstream.complete({"input": "x"}, metadata={"api": "images"}))

    assert exc_info.value.reason_code == "upstream_api_unsupported"
    assert recorder.requests == []


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def _sse(*events: Any) -> bytes:
    lines = []
    for event in events:
        data = event if isinstance(event, str) else json.dumps(event)
        lines.append(f"data: {data}\n\n")
    return "".join(lines).encode("utf-8")


def _delta(content: str, finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-synthetic",
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": content}, "finish_reason": finish}
        ],
    }


def test_streaming_upstream_is_restored_through_the_proxy(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    seen: list[httpx.Request] = []
    streams: list[_ChunkStream] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        payload = json.loads(request.content)
        token = payload["messages"][0]["content"].split(" ")[2]
        body = b": keep-alive comment\n\n" + _sse(
            _delta("Calling "),
            _delta(token),
            _delta(".", finish="stop"),
            "[DONE]",
        )
        # Split mid-line and inside the placeholder to exercise buffering.
        stream = _ChunkStream([body[:5], body[5:61], body[61:97], body[97:]])
        streams.append(stream)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=stream
        )

    upstream = OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL,
        credential_file=_credential_file(tmp_path),
        egress_policy=_allow(),
        http_transport=httpx.MockTransport(handler),
    )

    with _proxy_client(upstream) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "m",
                "stream": True,
                "messages": [{"role": "user", "content": PROMPT}],
            },
        ) as response:
            assert response.status_code == 200
            lines = list(response.iter_lines())

    events = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
    # The final chunk carries the policy receipt with an empty ``choices`` list.
    content = "".join(
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event["choices"]
    )
    assert content == f"Calling {SYNTHETIC_NAME}."
    assert events[-1]["choices"] == []
    assert "openmed_receipt" in events[-1]
    assert [line for line in lines if line][-1] == "data: [DONE]"
    assert seen[0].headers["accept"] == "text/event-stream"
    assert json.loads(seen[0].content)["stream"] is True
    assert SYNTHETIC_NAME not in seen[0].content.decode()
    assert streams[0].closed
    _assert_value_free(caplog.text)


def test_stream_parser_handles_named_events_and_multiline_data(tmp_path: Path) -> None:
    raw = (
        b'event: message\r\ndata: {"a":\r\ndata: 1}\r\n\r\n'
        b"id: 7\nretry: 10\ndata:[DONE]\n\n"
    )
    recorder = _Recorder(httpx.Response(200, stream=_ChunkStream([raw])))
    collected: list[tuple[str | None, str]] = []

    class _Collecting(OpenAICompatibleUpstream):
        def stream_item(self, event: str | None, data: str) -> Any:
            collected.append((event, data))
            return super().stream_item(event, data)

    upstream = _Collecting(
        UPSTREAM_BASE_URL,
        credential_file=_credential_file(tmp_path),
        egress_policy=_allow(),
        http_transport=recorder.transport,
    )

    async def run() -> list[Any]:
        items = await upstream.stream({"model": "m", "stream": True})
        return [item async for item in items]

    assert asyncio.run(run()) == [{"a": 1}, "[DONE]"]
    assert collected == [("message", '{"a":\n1}'), (None, "[DONE]")]


def test_stream_refusals_surface_before_the_stream_starts(tmp_path: Path) -> None:
    recorder = _Recorder(httpx.Response(500, content=b"upstream exploded"))
    upstream = _upstream(recorder, tmp_path)

    with _proxy_client(upstream) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "stream": True,
                "messages": [{"role": "user", "content": PROMPT}],
            },
        )

    assert response.status_code == 502
    assert response.json()["error"]["details"] == {"reason": "upstream_server_error"}


@pytest.mark.parametrize(
    ("chunks", "reason"),
    [
        ([b"data: " + b"x" * 300 + b"\n\n"], "upstream_response_too_large"),
        ([b"data: " + b"y" * 300], "upstream_response_too_large"),
        ([b"data: not-json\n\n"], "upstream_invalid_response"),
        ([b"data: \xff\n\n"], "upstream_invalid_response"),
    ],
    ids=["long-event", "unterminated-line", "not-json", "not-utf8"],
)
def test_bad_stream_events_end_the_stream_with_an_error_event(
    tmp_path: Path, chunks: list[bytes], reason: str
) -> None:
    recorder = _Recorder(httpx.Response(200, stream=_ChunkStream(chunks)))
    upstream = _upstream(recorder, tmp_path, max_event_bytes=128)

    with _proxy_client(upstream) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "m",
                "stream": True,
                "messages": [{"role": "user", "content": PROMPT}],
            },
        ) as response:
            lines = list(response.iter_lines())

    errors = [
        json.loads(line[6:])["error"]
        for line in lines
        if line.startswith("data: {") and '"error"' in line
    ]
    assert errors and errors[-1]["details"] == {"reason": reason}
    assert "data: [DONE]" not in lines


def test_stream_read_timeout_becomes_an_error_event(tmp_path: Path) -> None:
    class _TimeoutStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse(_delta("partial"))
            raise httpx.ReadTimeout("slow upstream")

    recorder = _Recorder(httpx.Response(200, stream=_TimeoutStream()))
    upstream = _upstream(recorder, tmp_path)

    async def run() -> list[Any]:
        items = await upstream.stream({"model": "m", "stream": True})
        return [item async for item in items]

    with pytest.raises(PrivacyProxyUpstreamTimeoutError):
        asyncio.run(run())


# ---------------------------------------------------------------------------
# Credential file
# ---------------------------------------------------------------------------


def test_credential_is_reread_so_rotation_needs_no_restart(tmp_path: Path) -> None:
    recorder = _Recorder()
    path = _credential_file(tmp_path)
    upstream = OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL,
        credential_file=path,
        egress_policy=_allow(),
        http_transport=recorder.transport,
    )

    asyncio.run(upstream.complete({"model": "m"}))
    Path(path).write_text(ROTATED_CREDENTIAL, encoding="utf-8")
    asyncio.run(upstream.complete({"model": "m"}))

    assert [request.headers["authorization"] for request in recorder.requests] == [
        f"Bearer {CONFIGURED_CREDENTIAL}",
        f"Bearer {ROTATED_CREDENTIAL}",
    ]


def test_credential_that_disappears_returns_503_without_a_request(
    tmp_path: Path,
) -> None:
    recorder = _Recorder()
    path = _credential_file(tmp_path)
    upstream = OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL,
        credential_file=path,
        egress_policy=_allow(),
        http_transport=recorder.transport,
    )
    Path(path).unlink()

    with _proxy_client(upstream) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": PROMPT}]},
        )

    assert response.status_code == 503
    assert response.json()["error"] == {
        "message": "Privacy proxy request failed",
        "type": "server_error",
        "param": None,
        "code": "privacy_proxy_not_configured",
        "openmed_reason": "upstream_credential_unavailable",
        "details": {"reason": "upstream_credential_unavailable"},
    }
    assert recorder.requests == []
    _assert_value_free(response.text)

    with pytest.raises(PrivacyProxyUpstreamCredentialError) as exc_info:
        asyncio.run(upstream.complete({"model": "m"}))
    assert exc_info.value.secret_code == "secret_file_unreadable"


def test_unsafe_credential_files_fail_at_construction(tmp_path: Path) -> None:
    open_file = tmp_path / "world_readable_key"
    open_file.write_text(CONFIGURED_CREDENTIAL, encoding="utf-8")
    os.chmod(open_file, 0o644)
    header_breaking = tmp_path / "multi_token_key"
    header_breaking.write_text("fake key\r\nX-Injected: 1", encoding="utf-8")
    os.chmod(header_breaking, 0o600)
    cases = [
        (str(open_file), True, "secret_file_permissions_too_open"),
        (str(tmp_path / "missing_key"), False, "secret_file_unreadable"),
        (str(header_breaking), False, "secret_file_invalid_encoding"),
    ]

    for path, enforce, code in cases:
        with pytest.raises(SecretSourceError) as exc_info:
            OpenAICompatibleUpstream(
                UPSTREAM_BASE_URL,
                credential_file=path,
                enforce_credential_permissions=enforce,
            )
        assert exc_info.value.code == code
        assert exc_info.value.setting == UPSTREAM_CREDENTIAL_SETTING
        assert path not in str(exc_info.value)
        assert CONFIGURED_CREDENTIAL not in str(exc_info.value)


def test_production_profile_enforces_credential_permissions_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_file = tmp_path / "group_readable_key"
    open_file.write_text(CONFIGURED_CREDENTIAL, encoding="utf-8")
    os.chmod(open_file, 0o640)

    monkeypatch.setenv("OPENMED_PROFILE", "prod")
    with pytest.raises(SecretSourceError):
        OpenAICompatibleUpstream(UPSTREAM_BASE_URL, credential_file=str(open_file))

    monkeypatch.setenv("OPENMED_PROFILE", "dev")
    OpenAICompatibleUpstream(UPSTREAM_BASE_URL, credential_file=str(open_file))


# ---------------------------------------------------------------------------
# Construction and value-free surfaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "ftp://llm-upstream.example.org/v1",
        "https://user:pass@llm-upstream.example.org/v1",
        "https://llm-upstream.example.org/v1?key=leak",
        "https://llm-upstream.example.org/v1#frag",
        "llm-upstream.example.org/v1",
        "https://llm upstream.example.org",
        "",
        None,
    ],
    ids=[
        "ftp",
        "userinfo",
        "query",
        "fragment",
        "relative",
        "whitespace",
        "empty",
        "none",
    ],
)
def test_invalid_base_urls_are_refused_without_echo(base_url: Any) -> None:
    with pytest.raises(ValueError) as exc_info:
        OpenAICompatibleUpstream(base_url)
    assert "llm-upstream" not in str(exc_info.value)
    assert "pass" not in str(exc_info.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": float("inf")},
        {"connect_timeout": -1},
        {"timeout": True},
        {"max_response_bytes": 0},
        {"max_event_bytes": 1.5},
    ],
    ids=["zero", "infinite", "negative", "bool", "zero-bytes", "float-bytes"],
)
def test_invalid_bounds_are_refused(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        OpenAICompatibleUpstream(UPSTREAM_BASE_URL, **kwargs)


def test_audit_metadata_and_repr_hold_only_the_endpoint_hash(tmp_path: Path) -> None:
    upstream = OpenAICompatibleUpstream(
        UPSTREAM_BASE_URL + "/", credential_file=_credential_file(tmp_path)
    )

    metadata = upstream.audit_metadata()

    assert metadata["type"] == "openai_compatible"
    assert len(metadata["endpoint_hash"]) == 64
    assert upstream.endpoint_hash == metadata["endpoint_hash"]
    _assert_value_free(json.dumps(metadata))
    _assert_value_free(repr(upstream))


def test_base_class_requires_a_provider_shape(tmp_path: Path) -> None:
    class _NoPaths(EgressCheckedUpstream):
        def credential_headers(self, credential: str) -> dict[str, str]:
            return {"x-provider-key": credential}

    recorder = _Recorder()
    upstream = _NoPaths(
        UPSTREAM_BASE_URL, egress_policy=_allow(), http_transport=recorder.transport
    )

    with pytest.raises(PrivacyProxyUpstreamError) as exc_info:
        asyncio.run(upstream.complete({"model": "m"}))
    assert exc_info.value.reason_code == "upstream_api_unsupported"
    assert recorder.requests == []


def test_reason_codes_are_controlled_tokens() -> None:
    for code in UPSTREAM_REASON_CODES:
        assert code.replace("_", "").isalpha() and code.islower()
