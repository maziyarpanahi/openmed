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
QUOTED_NAME = 'Avery "Ace" Example'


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
    if QUOTED_NAME in text:
        entities.append(_entity(text, QUOTED_NAME, "NAME"))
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


def _tool_call_request(arguments: Any) -> dict[str, Any]:
    return {
        "model": "local-fixture",
        "messages": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": SYNTHETIC_NAME,
                        "type": "function",
                        "function": {
                            "name": SYNTHETIC_PHONE,
                            "arguments": arguments,
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": SYNTHETIC_PHONE,
                "content": "tool result",
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_record",
                    "parameters": {"type": "object"},
                },
            }
        ],
    }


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


def test_identifier_in_tool_config_name_is_refused_before_transport():
    calls = []
    request = _tool_call_request("{}")
    request["tools"][0]["function"]["name"] = SYNTHETIC_PHONE
    with _client(lambda payload, **kw: calls.append(payload)) as client:
        response = client.post("/v1/chat/completions", json=request)
    assert response.status_code == 400
    assert "tool_definition_contains_identifier" in response.text
    assert SYNTHETIC_PHONE not in response.text
    assert calls == []


def test_tool_call_arguments_are_redacted_as_json_with_identifiers_intact():
    seen_payloads: list[dict[str, Any]] = []
    original_arguments = {
        "name": QUOTED_NAME,
        "phone": SYNTHETIC_PHONE,
        "type": SYNTHETIC_NAME,
        "nested": {"contact": SYNTHETIC_NAME},
    }

    def transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        seen_payloads.append(payload)
        tool_call = payload["messages"][0]["tool_calls"][0]
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": tool_call["id"],
                                "type": "function",
                                "function": {
                                    "name": tool_call["function"]["name"],
                                    "arguments": tool_call["function"]["arguments"],
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_tool_call_request(json.dumps(original_arguments)),
        )

    assert response.status_code == 200
    forwarded = seen_payloads[0]
    forwarded_call = forwarded["messages"][0]["tool_calls"][0]
    forwarded_arguments_text = forwarded_call["function"]["arguments"]
    forwarded_arguments = json.loads(forwarded_arguments_text)

    assert forwarded_call["id"] == SYNTHETIC_NAME
    assert forwarded_call["function"]["name"] == SYNTHETIC_PHONE
    assert forwarded["messages"][1]["tool_call_id"] == SYNTHETIC_PHONE
    assert forwarded["tools"][0]["function"]["name"] == "lookup_record"
    assert forwarded_arguments.keys() == original_arguments.keys()
    assert forwarded_arguments["name"] != QUOTED_NAME
    assert forwarded_arguments["phone"] != SYNTHETIC_PHONE
    assert forwarded_arguments["type"] != SYNTHETIC_NAME
    assert forwarded_arguments["nested"]["contact"] != SYNTHETIC_NAME
    assert "OPENMED_PHI" in forwarded_arguments_text
    assert QUOTED_NAME not in forwarded_arguments_text
    assert SYNTHETIC_PHONE not in forwarded_arguments_text

    restored_call = response.json()["choices"][0]["message"]["tool_calls"][0]
    assert restored_call["id"] == SYNTHETIC_NAME
    assert restored_call["function"]["name"] == SYNTHETIC_PHONE
    assert json.loads(restored_call["function"]["arguments"]) == original_arguments


def test_legacy_function_call_preserves_name_and_redacts_json_arguments():
    seen_payloads: list[dict[str, Any]] = []
    original_arguments = {"patient": SYNTHETIC_NAME, "phone": SYNTHETIC_PHONE}

    def transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        seen_payloads.append(payload)
        function_call = payload["messages"][0]["function_call"]
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "function_call": function_call,
                    },
                    "finish_reason": "function_call",
                }
            ]
        }

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "local-fixture",
                "messages": [
                    {
                        "role": "assistant",
                        "content": None,
                        "function_call": {
                            "name": SYNTHETIC_PHONE,
                            "arguments": json.dumps(original_arguments),
                        },
                    }
                ],
            },
        )

    assert response.status_code == 200
    forwarded_call = seen_payloads[0]["messages"][0]["function_call"]
    assert forwarded_call["name"] == SYNTHETIC_PHONE
    assert SYNTHETIC_NAME not in forwarded_call["arguments"]
    assert SYNTHETIC_PHONE not in forwarded_call["arguments"]

    restored_call = response.json()["choices"][0]["message"]["function_call"]
    assert restored_call["name"] == SYNTHETIC_PHONE
    assert json.loads(restored_call["arguments"]) == original_arguments


@pytest.mark.parametrize(
    "arguments",
    [
        f'{{"patient": "{SYNTHETIC_NAME}"',
        {"patient": SYNTHETIC_NAME},
        '{"patient": NaN}',
    ],
    ids=["malformed-json", "not-encoded-json", "non-standard-json"],
)
def test_tool_call_arguments_must_be_json(arguments: Any):
    def transport(*_args: Any, **_kwargs: Any) -> str:
        pytest.fail("Invalid tool arguments reached the transport")

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_tool_call_request(arguments),
        )

    assert response.status_code == 400
    assert response.json()["error"]["details"]["reason"] == "tool_arguments_invalid"
    assert SYNTHETIC_NAME not in response.text
    assert SYNTHETIC_PHONE not in response.text
    assert "patient" not in response.text


def test_non_json_tool_arguments_in_response_fail_closed():
    invalid_response_arguments = f'{{"patient": "{SYNTHETIC_NAME}"'

    def transport(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": invalid_response_arguments,
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_tool_call_request("{}"),
        )

    assert response.status_code == 502
    assert response.json()["error"]["details"]["reason"] == "tool_arguments_invalid"
    assert SYNTHETIC_NAME not in response.text
    assert "patient" not in response.text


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
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event["choices"]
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
        event["choices"][0]["delta"].get("content", "")
        for event in events
        if event["choices"]
    )
    assert content == f"Answer {SYNTHETIC_NAME}"
    assert "OPENMED_PHI" not in response.text


def _tool_call_chunk(index: int, arguments: str, **choice: Any) -> dict[str, Any]:
    call = {"index": index, "function": {"arguments": arguments}}
    return {"choices": [{"index": 0, "delta": {"tool_calls": [call]}, **choice}]}


def _tool_call_stream(chunks_for: Any) -> tuple[list[dict[str, Any]], str]:
    def transport(payload: dict[str, Any], **_: Any):
        yield from chunks_for(payload["messages"][0]["content"].split(" "))

    message = {"role": "user", "content": f"{SYNTHETIC_NAME} {SYNTHETIC_PHONE}"}
    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "local-fixture", "stream": True, "messages": [message]},
        )

    assert response.status_code == 200
    lines = response.text.splitlines()
    events = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
    return events, response.text


def _arguments(events: list[dict[str, Any]], index: int = 0) -> str:
    return "".join(
        call["function"]["arguments"]
        for event in events
        for choice in event.get("choices", [])
        for call in choice["delta"].get("tool_calls", [])
        if call["index"] == index
    )


@pytest.mark.parametrize("cuts", [(20,), (5, 20)], ids=["two", "three"])
def test_streaming_tool_call_arguments_restore_split_placeholder(cuts: tuple[int]):
    def chunks(tokens: list[str]) -> list[dict[str, Any]]:
        text = f'{{"name": "{tokens[0]}"}}'
        start = text.index("<<")
        bounds = [0, *(start + cut for cut in cuts), len(text)]
        return [_tool_call_chunk(0, text[a:b]) for a, b in zip(bounds, bounds[1:])]

    events, text = _tool_call_stream(chunks)

    assert _arguments(events) == f'{{"name": "{SYNTHETIC_NAME}"}}'
    assert "<<" not in text
    assert "OPENMED" not in text
    assert text.rstrip().endswith("data: [DONE]")


def test_streaming_tool_call_arguments_keep_one_buffer_per_tool_call():
    def chunks(tokens: list[str]) -> list[dict[str, Any]]:
        halves = (slice(None, 10), slice(10, None))
        return [_tool_call_chunk(i, tokens[i][part]) for part in halves for i in (0, 1)]

    events, text = _tool_call_stream(chunks)

    assert _arguments(events, 0) == SYNTHETIC_NAME
    assert _arguments(events, 1) == SYNTHETIC_PHONE
    assert "OPENMED" not in text


def test_streaming_tool_call_arguments_flush_before_the_finish_chunk():
    def chunks(_: list[str]) -> list[dict[str, Any]]:
        return [
            _tool_call_chunk(0, '{"expr": "1'),
            _tool_call_chunk(0, " <", finish_reason="tool_calls"),
        ]

    events, _ = _tool_call_stream(chunks)
    receipt = events.pop()
    assert receipt["choices"] == []
    assert receipt["openmed_receipt"]["labels"]["receipt_id"]
    finishes = [i for i, e in enumerate(events) if e["choices"][0].get("finish_reason")]

    assert finishes == [len(events) - 1]
    assert _arguments(events) == '{"expr": "1 <'


def test_streaming_tool_call_arguments_reject_unknown_placeholder():
    def chunks(tokens: list[str]) -> list[dict[str, Any]]:
        unknown = tokens[0][:-4] + "99>>"
        return [_tool_call_chunk(0, unknown[:5]), _tool_call_chunk(0, unknown[5:])]

    _, text = _tool_call_stream(chunks)

    assert '"reason":"mangled_placeholder"' in text
    assert "<<" not in text
    assert "data: [DONE]" not in text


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
            "message": "Privacy proxy request failed",
            "type": "invalid_request_error",
            "param": None,
            "code": "privacy_proxy_invalid_request",
            "openmed_reason": "unsupported_content_type",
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


def test_tool_config_passes_through_byte_identical_while_content_is_redacted():
    """Tool/response-format config is never rewritten; message content still is (#5124)."""
    seen_payloads: list[dict[str, Any]] = []

    def transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        seen_payloads.append(payload)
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

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_record",
                "description": "Look up a record",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "status": {
                            "type": "string",
                            "enum": ["active", "inactive"],
                            "description": "Record status",
                        }
                    },
                },
            },
        }
    ]
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "out",
            "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
        },
    }
    functions = [
        {
            "name": "lookup_record",
            "description": "Look up a record",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["active", "inactive"],
                        "description": "Record status",
                    }
                },
            },
        }
    ]

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "local-fixture",
                "messages": [{"role": "user", "content": f"hello {SYNTHETIC_NAME}"}],
                "tools": tools,
                "tool_choice": "auto",
                "functions": functions,
                "response_format": response_format,
            },
        )

    assert response.status_code == 200
    assert seen_payloads
    forwarded = seen_payloads[0]
    assert forwarded["tools"] == tools
    assert forwarded["functions"] == functions
    assert forwarded["response_format"] == response_format
    assert forwarded["tool_choice"] == "auto"
    assert SYNTHETIC_NAME not in json.dumps(forwarded["messages"], sort_keys=True)


def test_identifier_in_tool_definition_is_rejected_closed():
    """An identifier inside a tool schema fails the request closed (#5124)."""
    seen_payloads: list[dict[str, Any]] = []

    def transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        seen_payloads.append(payload)
        return {"choices": []}

    tools = [
        {
            "type": "function",
            "function": {
                "name": "notify",
                "description": f"Notify {SYNTHETIC_NAME} of the result",
            },
        }
    ]

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "local-fixture",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": tools,
            },
        )

    assert response.status_code == 400
    assert (
        response.json()["error"]["details"]["reason"]
        == "tool_definition_contains_identifier"
    )
    assert seen_payloads == []
    assert SYNTHETIC_NAME not in response.text


def test_identifier_in_functions_definition_is_rejected_closed():
    """An identifier inside a legacy functions definition fails closed (#5124)."""
    seen_payloads: list[dict[str, Any]] = []

    def transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        seen_payloads.append(payload)
        return {"choices": []}

    functions = [
        {
            "name": "notify",
            "description": f"Notify {SYNTHETIC_NAME} of the result",
            "parameters": {"type": "object", "properties": {}},
        }
    ]

    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "local-fixture",
                "messages": [{"role": "user", "content": "hello"}],
                "functions": functions,
            },
        )

    assert response.status_code == 400
    assert (
        response.json()["error"]["details"]["reason"]
        == "tool_definition_contains_identifier"
    )
    assert seen_payloads == []
    assert SYNTHETIC_NAME not in response.text
