"""Proxy errors use the error shape each client SDK parses."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from openmed.guard.operational_limits import OperationalLimits
from openmed.service.auth import APIKeyCredential, ServiceAuthConfig, hash_api_key
from openmed.service.privacy_proxy import app as app_module
from openmed.service.privacy_proxy.app import (
    PrivacyProxyConfigurationError,
    PrivacyProxyError,
    PrivacyProxyLimitError,
    PrivacyProxyRedactionError,
    PrivacyProxyRequestError,
    PrivacyProxyResponseError,
    PrivacyProxyTimeoutError,
    PrivacyProxyTransportError,
    create_app,
)
from openmed.service.privacy_proxy.messages import (
    messages_error_payload,
    messages_stream_error_event,
)

SENTINEL = "SYNTHETIC-ERROR-SENTINEL-5131"
SYNTHETIC_NAME = "Avery Example"
VALID_KEY = "synthetic-proxy-key-5131"
CHAT_PATHS = ("/v1/chat/completions", "/chat/completions")
MESSAGES_PATHS = ("/v1/messages", "/messages")
OPENAI_KEYS = {"message", "type", "param", "code", "openmed_reason", "details"}
MESSAGES_KEYS = {"type", "message", "openmed_code", "openmed_reason"}


def _no_entities(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
    return []


def _echo(payload: dict[str, Any], **_: Any) -> str:
    return "ok"


def _client(transport: Any = _echo, **kwargs: Any) -> TestClient:
    kwargs.setdefault("extractor", _no_entities)
    kwargs.setdefault("tripwire_extractor", _no_entities)
    return TestClient(
        create_app(transport=transport, **kwargs), base_url="http://127.0.0.1"
    )


def _chat(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "fixture-model",
        "messages": [{"role": "user", "content": f"{SENTINEL} {SYNTHETIC_NAME}"}],
    }
    body.update(overrides)
    return body


def _messages(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "fixture-model",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": f"{SENTINEL} {SYNTHETIC_NAME}"}],
    }
    body.update(overrides)
    return body


def _assert_value_free(response: Any) -> None:
    for marker in (SENTINEL, SYNTHETIC_NAME, "OPENMED_PHI"):
        assert marker not in response.text


def _openai_error(response: Any) -> dict[str, Any]:
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == OPENAI_KEYS
    assert body["error"]["param"] is None
    return body["error"]


def _messages_error(response: Any) -> dict[str, Any]:
    body = response.json()
    assert set(body) == {"type", "error"}
    assert body["type"] == "error"
    assert set(body["error"]) == MESSAGES_KEYS
    return body["error"]


@pytest.mark.parametrize("path", CHAT_PATHS)
def test_refused_chat_request_returns_openai_shape_with_reason(path: str) -> None:
    with _client() as client:
        response = client.post(path, json=_chat(stream="yes"))

    assert response.status_code == 400
    error = _openai_error(response)
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "privacy_proxy_invalid_request"
    assert error["openmed_reason"] == "stream_invalid"
    # The 4.x envelope fields stay, so existing clients keep working.
    assert error["details"] == {"reason": "stream_invalid"}
    assert error["message"] == "Privacy proxy request failed"
    _assert_value_free(response)


@pytest.mark.parametrize("path", MESSAGES_PATHS)
def test_refused_messages_request_returns_messages_shape_with_reason(
    path: str,
) -> None:
    with _client() as client:
        response = client.post(path, json=_messages(max_tokens=0))

    assert response.status_code == 400
    error = _messages_error(response)
    assert error == {
        "type": "invalid_request_error",
        "message": "Privacy proxy request failed",
        "openmed_code": "privacy_proxy_invalid_request",
        "openmed_reason": "max_tokens_invalid",
    }
    _assert_value_free(response)


def _failing_transport(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError(f"upstream refused {SENTINEL}")


def _leaky_extractor(text: str, **_: Any) -> Any:
    raise RuntimeError(f"detector failed on {text}")


@pytest.mark.parametrize(
    ("kwargs", "status", "code", "reason", "openai_type", "messages_type"),
    [
        (
            {"transport": _failing_transport},
            502,
            "privacy_proxy_transport_failed",
            "transport_failed",
            "server_error",
            "api_error",
        ),
        (
            {"transport": None},
            503,
            "privacy_proxy_not_configured",
            "missing_transport",
            "server_error",
            "api_error",
        ),
        (
            {"extractor": _leaky_extractor},
            400,
            "privacy_proxy_redaction_failed",
            "redaction_failed",
            "invalid_request_error",
            "invalid_request_error",
        ),
    ],
    ids=["transport-failure", "no-transport", "redaction-failure"],
)
def test_route_failures_keep_status_and_map_types_per_shape(
    kwargs: dict[str, Any],
    status: int,
    code: str,
    reason: str,
    openai_type: str,
    messages_type: str,
) -> None:
    transport = kwargs.pop("transport", _echo)
    with _client(transport, **kwargs) as client:
        chat = client.post("/v1/chat/completions", json=_chat())
        messages = client.post("/v1/messages", json=_messages())

    assert chat.status_code == messages.status_code == status
    chat_error = _openai_error(chat)
    assert (chat_error["type"], chat_error["code"], chat_error["openmed_reason"]) == (
        openai_type,
        code,
        reason,
    )
    messages_error = _messages_error(messages)
    assert (
        messages_error["type"],
        messages_error["openmed_code"],
        messages_error["openmed_reason"],
    ) == (messages_type, code, reason)
    _assert_value_free(chat)
    _assert_value_free(messages)


@pytest.mark.parametrize(
    ("exc", "openai_type", "messages_type"),
    [
        (PrivacyProxyRequestError(), "invalid_request_error", "invalid_request_error"),
        (
            app_module._UnsupportedRequestMediaTypeError(),
            "invalid_request_error",
            "invalid_request_error",
        ),
        (
            PrivacyProxyRedactionError(),
            "invalid_request_error",
            "invalid_request_error",
        ),
        (PrivacyProxyLimitError(), "invalid_request_error", "request_too_large"),
        (PrivacyProxyTransportError(), "server_error", "api_error"),
        (PrivacyProxyResponseError(), "server_error", "api_error"),
        (PrivacyProxyError(), "server_error", "api_error"),
        (PrivacyProxyConfigurationError(), "server_error", "api_error"),
        (PrivacyProxyTimeoutError(), "server_error", "timeout_error"),
    ],
    ids=[
        "request",
        "media-type",
        "redaction",
        "limit",
        "transport",
        "response",
        "unexpected",
        "configuration",
        "timeout",
    ],
)
def test_every_proxy_error_code_maps_to_both_shapes(
    exc: PrivacyProxyError, openai_type: str, messages_type: str
) -> None:
    openai = app_module._error_payload(exc)["error"]
    messages = messages_error_payload(exc)

    assert openai["type"] == openai_type
    assert openai["code"] == exc.error_code
    assert openai["openmed_reason"] == exc.reason_code
    assert messages["type"] == "error"
    assert messages["error"]["type"] == messages_type
    assert messages["error"]["openmed_code"] == exc.error_code
    assert messages["error"]["openmed_reason"] == exc.reason_code


def test_chat_stream_errors_use_the_openai_shape() -> None:
    def transport(payload: dict[str, Any], **_: Any) -> list[Any]:
        return ["partial ", 42]

    with _client(transport) as client:
        response = client.post("/v1/chat/completions", json=_chat(stream=True))

    assert response.status_code == 200
    frames = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    error = frames[-1]["error"]
    assert set(error) == OPENAI_KEYS
    assert error["type"] == "server_error"
    assert error["code"] == "privacy_proxy_response_rejected"
    assert error["openmed_reason"] == "invalid_stream_chunk"
    _assert_value_free(response)


def test_messages_stream_error_event_is_a_named_sse_frame() -> None:
    frame = messages_stream_error_event(PrivacyProxyTimeoutError())

    text = frame.decode("utf-8")
    assert text.startswith("event: error\ndata: ")
    assert text.endswith("\n\n")
    payload = json.loads(text.split("data: ", 1)[1])
    assert payload == {
        "type": "error",
        "error": {
            "type": "timeout_error",
            "message": "Privacy proxy request failed",
            "openmed_code": "privacy_proxy_timeout",
            "openmed_reason": "stream_duration_exceeded",
        },
    }


def _auth() -> ServiceAuthConfig:
    return ServiceAuthConfig(
        enabled=True,
        api_keys=(
            APIKeyCredential(
                key_id="proxy-key",
                key_hash=hash_api_key(VALID_KEY),
                principal="proxy-client",
                scopes=("pii:write",),
            ),
        ),
        failure_rate_limit_rps=0.0,
    )


def test_authentication_failures_use_each_route_shape() -> None:
    with _client(auth_config=_auth()) as client:
        chat = client.post("/v1/chat/completions", json=_chat())
        messages = client.post("/v1/messages", json=_messages())
        wrong_key = client.post(
            "/v1/messages",
            json=_messages(),
            headers={"x-api-key": "synthetic-wrong-key"},
        )
        accepted = client.post(
            "/v1/messages", json=_messages(), headers={"x-api-key": VALID_KEY}
        )

    assert chat.status_code == messages.status_code == wrong_key.status_code == 401
    chat_error = _openai_error(chat)
    assert chat_error["type"] == "authentication_error"
    assert chat_error["code"] == "authentication_required"
    assert chat_error["openmed_reason"] == "authentication_required"
    messages_error = _messages_error(messages)
    assert messages_error["type"] == "authentication_error"
    assert messages_error["openmed_code"] == "authentication_required"
    assert _messages_error(wrong_key)["openmed_code"] == "invalid_credentials"
    # Headers the shared middleware set survive the re-render.
    assert "www-authenticate" in messages.headers
    assert int(messages.headers["content-length"]) == len(messages.content)
    assert accepted.status_code == 200
    for response in (chat, messages, wrong_key):
        _assert_value_free(response)
        assert "synthetic-wrong-key" not in response.text


def test_untrusted_host_rejection_uses_the_messages_shape() -> None:
    with _client() as client:
        response = client.post(
            "/v1/messages",
            json=_messages(),
            headers={"host": "rebound.attacker.example.test"},
        )

    assert response.status_code == 400
    error = _messages_error(response)
    assert error["type"] == "invalid_request_error"
    assert error["openmed_code"] == "bad_request"
    # The shared envelope's reason is a sentence, so the code stands in for it.
    assert error["openmed_reason"] == "bad_request"


def test_body_limit_rejection_maps_to_each_shape() -> None:
    limits = OperationalLimits(max_request_bytes=64)
    with _client(operational_limits=limits) as client:
        chat = client.post("/v1/chat/completions", json=_chat())
        messages = client.post("/v1/messages", json=_messages())

    assert chat.status_code == messages.status_code == 413
    chat_error = _openai_error(chat)
    assert chat_error["type"] == "invalid_request_error"
    assert chat_error["code"] == "request_size_exceeded"
    messages_error = _messages_error(messages)
    assert messages_error["type"] == "request_too_large"
    assert messages_error["openmed_reason"] == "request_size_exceeded"
    _assert_value_free(chat)
    _assert_value_free(messages)


def test_non_sdk_routes_and_success_bodies_are_untouched() -> None:
    with _client() as client:
        health = client.get("/health")
        unknown = client.post("/v1/unknown", json={})
        ok = client.post("/v1/messages", json=_messages())

    assert health.json() == {"status": "ok", "transport_configured": True}
    assert unknown.status_code == 404
    assert unknown.json() == {"detail": "Not Found"}
    assert ok.status_code == 200
    assert ok.json()["type"] == "message"


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b'{"detail": "Not Found"}',
        b'{"error": {"code": "x", "type": "server_error"}}',
        b'{"type": "error", "error": {"type": "api_error"}}',
        b'{"error": "flat"}',
    ],
    ids=["invalid-json", "framework", "openai-shaped", "messages-shaped", "flat"],
)
def test_only_the_shared_envelope_is_reshaped(body: bytes) -> None:
    assert app_module._reshape_service_error(body, 400, "messages") is None


API_SHAPED_PATHS = (
    "/v1/responses",
    "/responses",
    "/v1/embeddings",
    "/embeddings",
    "/v1/decisions",
    "/decisions",
)


def test_api_shaped_route_paths_match_the_registered_routes() -> None:
    from openmed.service.privacy_proxy import decisions, embeddings_api, responses_api

    registered = {
        responses_api.RESPONSES_PATH,
        responses_api.RESPONSES_COMPATIBILITY_PATH,
        embeddings_api.EMBEDDINGS_PATH,
        embeddings_api.EMBEDDINGS_COMPATIBILITY_PATH,
        decisions.DECISIONS_PATH,
        decisions.DECISIONS_COMPATIBILITY_PATH,
    }
    assert set(app_module._OPENAI_SHAPED_ROUTE_PATHS) == registered
    assert set(API_SHAPED_PATHS) == registered


@pytest.mark.parametrize("path", API_SHAPED_PATHS)
def test_pre_route_rejections_on_api_shaped_routes_use_the_openai_shape(
    path: str,
) -> None:
    limits = OperationalLimits(max_request_bytes=64)
    with _client(auth_config=_auth()) as client:
        unauthenticated = client.post(path, json=_chat())
        rebound = client.post(
            path,
            json=_chat(),
            headers={"host": "rebound.attacker.example.test"},
        )
    with _client(operational_limits=limits) as client:
        oversized = client.post(path, json=_chat())

    assert unauthenticated.status_code == 401
    assert _openai_error(unauthenticated)["code"] == "authentication_required"
    assert "www-authenticate" in unauthenticated.headers
    assert rebound.status_code == 400
    assert _openai_error(rebound)["code"] == "bad_request"
    assert oversized.status_code == 413
    assert _openai_error(oversized)["type"] == "invalid_request_error"
    for response in (unauthenticated, rebound, oversized):
        _assert_value_free(response)


@pytest.mark.parametrize("path", API_SHAPED_PATHS)
def test_refused_api_shaped_request_returns_openai_shape(path: str) -> None:
    with _client() as client:
        response = client.post(path, json={"model": "", SENTINEL: SYNTHETIC_NAME})

    assert response.status_code in {400, 503}
    error = _openai_error(response)
    assert error["openmed_reason"] == error["details"]["reason"]
    _assert_value_free(response)
