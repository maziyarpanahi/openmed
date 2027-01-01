"""Focused tests for the OpenAI-compatible local privacy proxy."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from openmed.service.privacy_proxy.app import PrivacyProxyLimits, create_app

SYNTHETIC_NAME = "Avery Example"
SYNTHETIC_PHONE = "555-0100"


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


def _client(transport: Any) -> TestClient:
    return TestClient(
        create_app(
            transport=transport,
            extractor=_extractor,
            tripwire_extractor=lambda *_args, **_kwargs: [],
        ),
        base_url="http://127.0.0.1",
    )


def test_chat_completion_redacts_payload_before_transport_and_restores_response():
    seen_payloads: list[dict[str, Any]] = []

    def transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        seen_payloads.append(payload)
        redacted = payload["messages"][0]["content"]
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": redacted},
                    "finish_reason": "stop",
                }
            ]
        }

    prompt = f"Please call {SYNTHETIC_NAME} at {SYNTHETIC_PHONE}."
    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "local-fixture",
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == prompt
    assert "mapping" not in response.json()
    assert seen_payloads
    forwarded = json.dumps(seen_payloads[0], sort_keys=True)
    assert SYNTHETIC_NAME not in forwarded
    assert SYNTHETIC_PHONE not in forwarded
    assert "OPENMED_PHI" in forwarded


def test_chat_completion_rejects_duplicated_response_placeholders():
    def transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        token = payload["messages"][0]["content"]
        return {"content": f"{token} {token}"}

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "local-fixture",
                "messages": [{"role": "user", "content": SYNTHETIC_NAME}],
            },
        )

    assert response.status_code == 502
    assert response.json()["error"]["details"]["reason"] == "duplicate_placeholder"
    assert SYNTHETIC_NAME not in response.text


def test_streaming_completion_restores_split_placeholders_without_mapping():
    seen_payloads: list[dict[str, Any]] = []

    def transport(payload: dict[str, Any], **_: Any):
        seen_payloads.append(payload)
        redacted = payload["messages"][0]["content"]
        token = redacted.split(" ", 1)[-1]
        yield "The contact is "
        yield token[: len(token) // 2]
        yield token[len(token) // 2 :]

    prompt = f"Contact {SYNTHETIC_NAME}"
    with _client(transport) as client:
        with client.stream(
            "POST",
            "/chat/completions",
            json={
                "model": "local-fixture",
                "stream": True,
                "messages": [{"role": "user", "content": prompt}],
            },
        ) as response:
            assert response.status_code == 200
            lines = list(response.iter_lines())
            stream_text = "\n".join(lines)
            events = [
                json.loads(line[6:]) for line in lines if line.startswith("data: {")
            ]
            assert stream_text.rstrip().endswith("data: [DONE]")

    content = "".join(
        event["choices"][0]["delta"].get("content", "") for event in events
    )
    assert SYNTHETIC_NAME in content
    assert "OPENMED_PHI" not in content
    assert "mapping" not in stream_text
    assert seen_payloads
    assert SYNTHETIC_NAME not in json.dumps(seen_payloads[0])


def test_streaming_completion_stops_before_restoring_a_duplicate_placeholder():
    def transport(payload: dict[str, Any], **_: Any):
        token = payload["messages"][0]["content"]
        yield token
        yield token

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "local-fixture",
                "stream": True,
                "messages": [{"role": "user", "content": SYNTHETIC_NAME}],
            },
        )

    assert response.status_code == 200
    assert response.text.count(SYNTHETIC_NAME) == 1
    assert '"reason":"duplicate_placeholder"' in response.text
    assert "data: [DONE]" not in response.text


def test_streaming_openai_chunks_restore_placeholder_split_across_events():
    def transport(payload: dict[str, Any], **_: Any):
        redacted = payload["messages"][0]["content"]
        token = redacted.split(" ", 1)[-1]
        yield {"choices": [{"delta": {"content": "Answer "}}]}
        yield {"choices": [{"delta": {"content": token[:8]}}]}
        yield {"choices": [{"delta": {"content": token[8:]}}]}

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "local-fixture",
                "stream": True,
                "messages": [{"role": "user", "content": SYNTHETIC_NAME}],
            },
        )

    assert response.status_code == 200
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    content = "".join(
        event["choices"][0]["delta"].get("content", "") for event in events
    )
    assert content == f"Answer {SYNTHETIC_NAME}"
    assert "OPENMED_PHI" not in response.text


def test_same_request_has_deterministic_redacted_payload_and_response_id():
    seen_payloads: list[dict[str, Any]] = []

    def transport(payload: dict[str, Any], **_: Any) -> str:
        seen_payloads.append(payload)
        return payload["messages"][0]["content"]

    request = {
        "model": "local-fixture",
        "messages": [{"role": "user", "content": f"Hi {SYNTHETIC_NAME}"}],
    }
    with _client(transport) as client:
        first = client.post("/v1/chat/completions", json=request)
        second = client.post("/v1/chat/completions", json=request)

    assert first.status_code == second.status_code == 200
    assert seen_payloads[0] == seen_payloads[1]
    assert first.json()["id"] == second.json()["id"]


def test_unconfigured_proxy_is_local_and_fails_closed_without_echoing_input():
    prompt = f"Contact {SYNTHETIC_NAME}"
    with TestClient(create_app(), base_url="http://127.0.0.1") as client:
        health = client.get("/health")
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "local-fixture",
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    assert health.status_code == 200
    assert health.json()["transport_configured"] is False
    assert response.status_code == 503
    assert prompt not in response.text


@pytest.mark.parametrize(
    "content_type",
    ["application/json; charset=utf-8", "Application/JSON; Charset=UTF-8"],
)
def test_chat_completion_accepts_json_content_type_with_charset(content_type: str):
    seen_payloads: list[dict[str, Any]] = []

    def transport(payload: dict[str, Any], **_: Any) -> str:
        seen_payloads.append(payload)
        return payload["messages"][0]["content"]

    prompt = f"Contact {SYNTHETIC_NAME} at {SYNTHETIC_PHONE}."
    body = json.dumps(
        {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            content=body,
            headers={"Content-Type": content_type},
        )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == prompt
    assert len(seen_payloads) == 1


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/chat/completions"])
@pytest.mark.parametrize(
    "headers",
    [
        [("Content-Type", "text/plain")],
        [],
        [("Content-Type", "application/json"), ("Content-Type", "text/plain")],
    ],
    ids=["non-json", "missing", "conflicting"],
)
def test_chat_completion_rejects_unsupported_media_type_without_reading_body(
    path: str, headers: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
):
    def read_body(_request: Request) -> None:
        pytest.fail("Unsupported media type reached the request body reader")

    def transport(*_args: Any, **_kwargs: Any) -> str:
        pytest.fail("Unsupported media type reached the transport")

    monkeypatch.setattr(Request, "stream", read_body)
    prompt = f"Contact {SYNTHETIC_NAME} at {SYNTHETIC_PHONE}."
    body = json.dumps(
        {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")

    with _client(transport) as client:
        response = client.post(path, content=body, headers=headers)

    assert response.status_code == 415
    assert response.json() == {
        "error": {
            "code": "privacy_proxy_invalid_request",
            "message": "Privacy proxy request failed",
            "details": {"reason": "unsupported_content_type"},
        }
    }
    assert SYNTHETIC_NAME not in response.text
    assert SYNTHETIC_PHONE not in response.text
    assert prompt not in response.text


def test_chat_completion_returns_safe_400_for_malformed_json():
    with TestClient(create_app(), base_url="http://127.0.0.1") as client:
        response = client.post(
            "/v1/chat/completions",
            content=f'{{"messages": "{SYNTHETIC_NAME}',
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["details"]["reason"] == "invalid_json"
    assert SYNTHETIC_NAME not in response.text


def _echo_transport(payload: dict[str, Any], **_: Any) -> str:
    return payload["messages"][0]["content"]


def _failing_transport(*_args: Any, **_kwargs: Any) -> str:
    raise RuntimeError(SYNTHETIC_NAME)


def _failing_extractor(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
    raise RuntimeError(SYNTHETIC_NAME)


_CHAT_BODY = json.dumps(
    {
        "model": "local-fixture",
        "messages": [{"role": "user", "content": f"Contact {SYNTHETIC_NAME}"}],
    }
)
_JSON_HEADERS = {"Content-Type": "application/json"}


def _post_chat(
    *,
    path: str = "/v1/chat/completions",
    body: str = _CHAT_BODY,
    headers: dict[str, str] | None = None,
    **options: Any,
) -> Any:
    app_options: dict[str, Any] = {
        "transport": _echo_transport,
        "extractor": _extractor,
        "tripwire_extractor": lambda *_args, **_kwargs: [],
        **options,
    }
    with TestClient(create_app(**app_options), base_url="http://127.0.0.1") as client:
        return client.post(path, content=body, headers=headers or _JSON_HEADERS)


def _assert_error_carries_no_content(response: Any) -> None:
    exposed = f"{response.text} {dict(response.headers)}"
    assert SYNTHETIC_NAME not in exposed
    assert "OPENMED_PHI" not in exposed


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/chat/completions"])
@pytest.mark.parametrize(
    ("status", "options", "id_without_header"),
    [
        (400, {"body": f'{{"messages": "{SYNTHETIC_NAME}'}, False),
        (400, {"body": json.dumps([SYNTHETIC_NAME])}, False),
        (400, {"extractor": _failing_extractor}, True),
        (413, {"limits": PrivacyProxyLimits(max_text_chars=1)}, True),
        (415, {"headers": {"Content-Type": "text/plain"}}, False),
        (502, {"transport": _failing_transport}, True),
        (503, {"transport": None}, True),
    ],
    ids=[
        "malformed-json",
        "non-object-json",
        "redaction-failure",
        "limit",
        "media-type",
        "transport-failure",
        "unconfigured",
    ],
)
def test_error_responses_carry_the_proxy_and_success_request_id_headers(
    path: str, status: int, options: dict[str, Any], id_without_header: bool
):
    request_id = {"X-Request-ID": "synthetic-request-1"}
    success = _post_chat(path=path, headers={**_JSON_HEADERS, **request_id})
    success_without_header = _post_chat(path=path)
    assert success.status_code == success_without_header.status_code == 200

    headers = options.get("headers", _JSON_HEADERS)
    error = _post_chat(path=path, **{**options, "headers": {**headers, **request_id}})
    error_without_header = _post_chat(path=path, **options)

    for response in (error, error_without_header):
        assert response.status_code == status
        assert response.headers["x-privacy-proxy"] == "local"
        _assert_error_carries_no_content(response)
    assert error.headers["x-request-id"] == success.headers["x-request-id"]
    assert error_without_header.headers.get("x-request-id") == (
        success_without_header.headers["x-request-id"] if id_without_header else None
    )


def test_invalid_request_id_error_has_no_request_id_header():
    response = _post_chat(headers={**_JSON_HEADERS, "X-Request-ID": SYNTHETIC_NAME})

    assert response.status_code == 400
    assert response.json()["error"]["details"]["reason"] == "request_id_invalid"
    assert response.headers["x-privacy-proxy"] == "local"
    assert "x-request-id" not in response.headers
    _assert_error_carries_no_content(response)


def test_unhashable_body_still_returns_a_safe_error_without_request_id():
    # A lone surrogate is valid JSON but has no UTF-8 form to hash.
    body = json.dumps({"messages": [{"role": "user", "content": "\ud800"}]})
    response = _post_chat(body=body)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "privacy_proxy_error"
    assert response.headers["x-privacy-proxy"] == "local"
    assert "x-request-id" not in response.headers
