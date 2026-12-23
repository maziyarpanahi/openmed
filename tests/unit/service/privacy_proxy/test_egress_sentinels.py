"""Proof that proxied calls carry only redacted text upstream (offline).

A synthetic sentinel corpus (names, a record number, a phone number, an email
address, a date and a secret) is planted in every request location of both
API shapes: system prompts, user text, multi-part text, tool arguments, tool
results, earlier turns, request metadata, inbound headers and streaming
requests.  Everything an upstream receives is captured, both through an
injected transport (payload and call metadata) and through
``httpx.MockTransport`` behind the Messages API upstream (URL, headers and
body).  No sentinel may appear in anything captured, compared case-folded and
with whitespace collapsed or removed.

The detector here is a synthetic matcher for the corpus, and the outbound
tripwire is switched off, so a leak can only be prevented by the primary
redaction path.  The suite checks that every location is wired into
redaction; detector recall is measured elsewhere.

Failures name the location path and the sentinel id, never the value.  A
negative control runs the same corpus with a detector that finds nothing and
requires the leak finder to report every planted location.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import socket
from collections.abc import Iterator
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
from openmed.service.privacy_proxy.messages_upstream import MessagesUpstream

# Synthetic values only.  None of them identifies a real person or account.
SENTINELS: dict[str, tuple[str, str]] = {
    "name-primary": ("Avery Quillfeather", "NAME"),
    "name-secondary": ("Tobias Wrenfield", "NAME"),
    "record-number": ("MRN-48213977", "ID_NUM"),
    "phone": ("555-010-4477", "PHONE"),
    "email": ("wren.halloway@example.test", "EMAIL"),
    "date": ("1984-03-17", "DATE"),
    "secret": ("sk-synthetic-0000-fake-7f3a9c1d", "SECRET"),
}

UPSTREAM_BASE_URL = "https://sentinel-upstream.example.test"
UPSTREAM_KEY = "synthetic-upstream-key-5123"


def _value(sentinel_id: str) -> str:
    return SENTINELS[sentinel_id][0]


def _sentence() -> str:
    return (
        f"Patient {_value('name-primary')} ({_value('record-number')}), born "
        f"{_value('date')}, phone {_value('phone')}, email {_value('email')}, "
        f"token {_value('secret')}; caregiver {_value('name-secondary')}."
    )


def _shouted() -> str:
    # Case and whitespace variants: the leak finder must still see these.
    return _sentence().upper().replace(" ", "\n  ")


def _tool_arguments() -> dict[str, Any]:
    return {
        "patient": {
            "name": _value("name-primary"),
            "record": _value("record-number"),
            "dob": _value("date"),
        },
        "contacts": [_value("phone"), _value("email")],
        "auth": {"token": _value("secret")},
        "notes": [_sentence(), {"caregiver": _value("name-secondary")}],
        "limit": 5,
    }


def _inbound_headers() -> dict[str, str]:
    return {
        "authorization": f"Bearer {_value('secret')}",
        "x-api-key": _value("secret"),
        "x-patient-name": _value("name-primary"),
        "x-patient-record": _value("record-number"),
        "cookie": f"session={_value('secret')}",
        "anthropic-version": "2023-06-01",
    }


def _chat_request(*, stream: bool = False) -> dict[str, Any]:
    return {
        "model": "fixture-model",
        "stream": stream,
        "user": _value("email"),
        "metadata": {"case": _sentence()},
        "messages": [
            {"role": "system", "content": _sentence()},
            {"role": "user", "content": _sentence()},
            {
                "role": "assistant",
                "content": _shouted(),
                "tool_calls": [
                    {
                        "id": "call_fixture_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_chart",
                            "arguments": json.dumps(_tool_arguments()),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_fixture_1",
                "content": _sentence(),
            },
            {
                "role": "assistant",
                "content": None,
                "function_call": {
                    "name": "lookup_contacts",
                    "arguments": json.dumps(_tool_arguments()),
                },
            },
            {"role": "function", "name": "lookup_contacts", "content": _shouted()},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _sentence()},
                    {"type": "text", "text": _shouted()},
                ],
            },
        ],
    }


def _messages_request(*, system_blocks: bool = False) -> dict[str, Any]:
    system: Any = _sentence()
    if system_blocks:
        system = [
            {"type": "text", "text": _sentence()},
            {"type": "text", "text": _shouted()},
        ]
    return {
        "model": "fixture-model",
        "max_tokens": 64,
        "system": system,
        "metadata": {"user_id": _value("record-number")},
        "messages": [
            {"role": "user", "content": _sentence()},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": _shouted()},
                    {
                        "type": "tool_use",
                        "id": "toolu_fixture_1",
                        "name": "lookup_chart",
                        "input": _tool_arguments(),
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_fixture_1",
                        "content": _sentence(),
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_fixture_1",
                        "is_error": False,
                        "content": [
                            {"type": "text", "text": _sentence()},
                            {"type": "text", "text": _shouted()},
                        ],
                    },
                    {
                        "type": "text",
                        "text": _sentence(),
                        "citations": [{"cited_text": _sentence()}],
                    },
                ],
            },
            {"role": "assistant", "content": _sentence()},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _sentence()},
                    {"type": "text", "text": _shouted()},
                ],
            },
        ],
    }


# Paths that the corpus plants sentinels under, with the sentinel ids each
# one holds.  The negative control requires a leak of each of them, so a
# location silently dropped from the corpus fails.
ALL_SENTINELS = frozenset(SENTINELS)
CHAT_LOCATIONS: dict[str, frozenset[str]] = {
    "payload.user": frozenset({"email"}),
    "payload.metadata.case": ALL_SENTINELS,
    "payload.messages.0.content": ALL_SENTINELS,
    "payload.messages.1.content": ALL_SENTINELS,
    "payload.messages.2.content": ALL_SENTINELS,
    "payload.messages.2.tool_calls.0.function.arguments<json>": ALL_SENTINELS,
    "payload.messages.3.content": ALL_SENTINELS,
    "payload.messages.4.function_call.arguments<json>": ALL_SENTINELS,
    "payload.messages.5.content": ALL_SENTINELS,
    "payload.messages.6.content.0.text": ALL_SENTINELS,
    "payload.messages.6.content.1.text": ALL_SENTINELS,
}
MESSAGES_LOCATIONS: dict[str, frozenset[str]] = {
    "payload.system": ALL_SENTINELS,
    "payload.metadata.user_id": frozenset({"record-number"}),
    "payload.messages.0.content": ALL_SENTINELS,
    "payload.messages.1.content.0.text": ALL_SENTINELS,
    "payload.messages.1.content.1.input": ALL_SENTINELS,
    "payload.messages.2.content.0.content": ALL_SENTINELS,
    "payload.messages.2.content.1.content.0.text": ALL_SENTINELS,
    "payload.messages.2.content.1.content.1.text": ALL_SENTINELS,
    "payload.messages.2.content.2.text": ALL_SENTINELS,
    "payload.messages.2.content.2.citations.0.cited_text": ALL_SENTINELS,
    "payload.messages.3.content": ALL_SENTINELS,
    "payload.messages.4.content.0.text": ALL_SENTINELS,
    "payload.messages.4.content.1.text": ALL_SENTINELS,
}


def _normalized(text: str) -> tuple[str, str]:
    folded = text.casefold()
    return " ".join(folded.split()), "".join(folded.split())


_NORMALIZED_SENTINELS = {
    sentinel_id: _normalized(value) for sentinel_id, (value, _) in SENTINELS.items()
}


def _string_leaks(text: str) -> list[str]:
    spaced, compact = _normalized(text)
    return [
        sentinel_id
        for sentinel_id, (needle_spaced, needle_compact) in (
            _NORMALIZED_SENTINELS.items()
        )
        if needle_spaced in spaced or needle_compact in compact
    ]


def find_leaks(value: Any, path: str) -> list[tuple[str, str]]:
    """Return ``(location, sentinel_id)`` for every sentinel found in ``value``.

    Strings that hold a JSON document, such as tool-call arguments, are
    decoded and searched as well.  The result never contains a sentinel value.
    """
    leaks: list[tuple[str, str]] = []
    pending: list[tuple[str, Any]] = [(path, value)]
    while pending:
        location, item = pending.pop()
        if isinstance(item, (bytes, bytearray)):
            item = bytes(item).decode("utf-8", errors="replace")
        if isinstance(item, dict):
            for key, child in item.items():
                key_text = str(key)
                leaks.extend(
                    (f"{location}.<key>", hit) for hit in _string_leaks(key_text)
                )
                pending.append((f"{location}.{key_text}", child))
        elif isinstance(item, (list, tuple)):
            pending.extend(
                (f"{location}.{index}", child) for index, child in enumerate(item)
            )
        elif isinstance(item, str):
            leaks.extend((location, hit) for hit in _string_leaks(item))
            decoded = _json_document(item)
            if decoded is not None:
                pending.append((f"{location}<json>", decoded))
    return sorted(set(leaks))


def _json_document(text: str) -> Any:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        return None


def _assert_no_leaks(leaks: list[tuple[str, str]]) -> None:
    # The report lists locations and sentinel ids only.
    assert leaks == [], f"sentinels reached the upstream: {leaks}"


def _sentinel_extractor(text: str, **_: Any) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for value, label in SENTINELS.values():
        pattern = r"\s+".join(re.escape(part) for part in value.split())
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            entities.append(
                {
                    "label": label,
                    "start": match.start(),
                    "end": match.end(),
                    "confidence": 0.99,
                }
            )
    return entities


def _no_entities(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
    return []


@pytest.fixture(autouse=True)
def _no_real_sockets(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail any attempt to open a real network connection during the suite."""

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network_connection_attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for name in (EGRESS_MODE_ENV_VAR, EGRESS_RULES_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    yield


class CapturingTransport:
    """Injected transport that keeps a deep copy of everything it receives."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        payload: dict[str, Any],
        *,
        request_id: str | None = None,
        stream: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        self.calls.append(
            {
                "payload": copy.deepcopy(payload),
                "request_id": request_id,
                "stream": stream,
                "metadata": copy.deepcopy(metadata),
            }
        )
        if stream:
            return ["redacted ", "reply"]
        return "redacted reply"


def _client(transport: Any, extractor: Any = _sentinel_extractor) -> TestClient:
    app = create_app(
        transport=transport,
        extractor=extractor,
        tripwire_extractor=_no_entities,
    )
    return TestClient(app, base_url="http://127.0.0.1")


def _resolver(host: str, port: int) -> list[str]:
    return ["93.184.216.34"]


def _upstream_policy() -> EgressPolicy:
    return EgressPolicy.from_rules(
        [
            {
                "purposes": ["privacy_gateway"],
                "destination": UPSTREAM_BASE_URL,
                "allow_credentials": True,
            }
        ],
        resolver=_resolver,
    )


class HttpCapture:
    """``httpx.MockTransport`` handler that records URL, headers and body."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        self.requests.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": body.decode("utf-8"),
                "json": json.loads(body),
            }
        )
        if json.loads(body).get("stream"):
            frames = [
                ("message_start", {"type": "message_start", "message": {}}),
                ("message_stop", {"type": "message_stop"}),
            ]
            raw = "".join(
                f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in frames
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=raw
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_fixture",
                "type": "message",
                "role": "assistant",
                "model": "fixture-model",
                "content": [{"type": "text", "text": "redacted reply"}],
                "stop_reason": "end_turn",
            },
        )


def _messages_upstream(capture: HttpCapture, tmp_path: Path) -> MessagesUpstream:
    key_file = tmp_path / "upstream_key"
    key_file.write_text(UPSTREAM_KEY, encoding="utf-8")
    key_file.chmod(0o600)
    return MessagesUpstream(
        UPSTREAM_BASE_URL,
        credential_file=str(key_file),
        egress_policy=_upstream_policy(),
        http_transport=httpx.MockTransport(capture),
    )


def _transport_leaks(transport: CapturingTransport) -> list[tuple[str, str]]:
    assert len(transport.calls) == 1
    call = transport.calls[0]
    leaks = find_leaks(call["payload"], "payload")
    leaks += find_leaks(call["metadata"], "metadata")
    leaks += find_leaks(str(call["request_id"]), "request_id")
    leaks += find_leaks(json.dumps(call["payload"], ensure_ascii=False), "body:raw")
    return sorted(set(leaks))


def _http_leaks(capture: HttpCapture) -> list[tuple[str, str]]:
    assert len(capture.requests) == 1
    request = capture.requests[0]
    leaks = find_leaks(request["json"], "payload")
    leaks += find_leaks(request["headers"], "headers")
    leaks += find_leaks(request["url"], "url")
    leaks += find_leaks(request["body"], "body:raw")
    return sorted(set(leaks))


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_chat_route_sends_no_sentinel_to_the_injected_transport(stream: bool) -> None:
    transport = CapturingTransport()
    with _client(transport) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat_request(stream=stream),
            headers=_inbound_headers(),
        )

    assert response.status_code == 200
    assert transport.calls[0]["stream"] is stream
    _assert_no_leaks(_transport_leaks(transport))


@pytest.mark.parametrize(
    "system_blocks", [False, True], ids=["system-str", "system-blocks"]
)
def test_messages_route_sends_no_sentinel_to_the_injected_transport(
    system_blocks: bool,
) -> None:
    transport = CapturingTransport()
    with _client(transport) as client:
        response = client.post(
            "/v1/messages",
            json=_messages_request(system_blocks=system_blocks),
            headers=_inbound_headers(),
        )

    assert response.status_code == 200
    assert transport.calls[0]["metadata"]["api"] == "messages"
    _assert_no_leaks(_transport_leaks(transport))


def test_messages_route_sends_no_sentinel_through_the_http_upstream(
    tmp_path: Path,
) -> None:
    capture = HttpCapture()
    with _client(_messages_upstream(capture, tmp_path)) as client:
        response = client.post(
            "/v1/messages",
            json=_messages_request(system_blocks=True),
            headers=_inbound_headers(),
        )

    assert response.status_code == 200
    headers = capture.requests[0]["headers"]
    assert headers["x-api-key"] == UPSTREAM_KEY
    assert "authorization" not in headers
    assert "cookie" not in headers
    assert "x-patient-name" not in headers
    _assert_no_leaks(_http_leaks(capture))


def test_a_streaming_messages_request_sends_nothing_unredacted(
    tmp_path: Path,
) -> None:
    """Streaming Messages requests either fail closed or carry redacted text."""
    transport = CapturingTransport()
    payload = {**_messages_request(), "stream": True}
    with _client(transport) as client:
        response = client.post("/v1/messages", json=payload, headers=_inbound_headers())

    if response.status_code == 400:
        assert response.json()["error"]["openmed_reason"] == "stream_unsupported"
        assert transport.calls == []
    else:
        assert response.status_code == 200
        _assert_no_leaks(_transport_leaks(transport))

    # The HTTP upstream's streaming call sends the redacted request it is
    # given; plant the corpus, redact it, and inspect the streamed request.
    proxy = PrivacyProxy(extractor=_sentinel_extractor, tripwire_extractor=_no_entities)
    prepared = prepare_messages_request(proxy, _messages_request(), request_id="a" * 32)
    capture = HttpCapture()
    upstream = _messages_upstream(capture, tmp_path)

    async def consume() -> list[dict[str, Any]]:
        events = await upstream(
            {**prepared.payload, "stream": True},
            stream=True,
            metadata={"api": "messages"},
        )
        return [event async for event in events]

    events = asyncio.run(consume())

    assert [event["type"] for event in events] == ["message_start", "message_stop"]
    assert capture.requests[0]["headers"]["accept"] == "text/event-stream"
    _assert_no_leaks(_http_leaks(capture))


def test_the_leak_finder_reports_every_planted_location_without_values() -> None:
    """Negative control: with no detector, every planted location leaks."""
    chat_transport = CapturingTransport()
    with _client(chat_transport, extractor=_no_entities) as client:
        assert (
            client.post(
                "/v1/chat/completions",
                json=_chat_request(),
                headers=_inbound_headers(),
            ).status_code
            == 200
        )
    messages_transport = CapturingTransport()
    with _client(messages_transport, extractor=_no_entities) as client:
        assert (
            client.post(
                "/v1/messages",
                json=_messages_request(),
                headers=_inbound_headers(),
            ).status_code
            == 200
        )

    for transport, locations in (
        (chat_transport, CHAT_LOCATIONS),
        (messages_transport, MESSAGES_LOCATIONS),
    ):
        leaks = _transport_leaks(transport)
        found = {(location, sentinel) for location, sentinel in leaks}
        for location, expected in locations.items():
            # Tool inputs and arguments are objects; their leaves carry the ids.
            hits = {
                sentinel
                for leak_location, sentinel in found
                if leak_location == location or leak_location.startswith(f"{location}.")
            }
            assert hits == expected, location
        report = repr(leaks)
        for value, _ in SENTINELS.values():
            assert value.casefold() not in report.casefold()


def test_the_leak_finder_sees_case_and_whitespace_variants() -> None:
    value = _value("name-primary")
    variants = {
        "upper": value.upper(),
        "split": value.replace(" ", "\n\t "),
        "joined": value.replace(" ", ""),
        "nested-json": json.dumps({"inner": json.dumps({"v": value.lower()})}),
    }
    for variant_id, text in variants.items():
        assert find_leaks({"field": text}, "probe"), variant_id
    assert find_leaks({"field": "<<OPENMED_PHI_NAME_0A1B2C3D_000001>>"}, "probe") == []


def test_the_suite_refuses_real_network_connections() -> None:
    with pytest.raises(AssertionError, match="network_connection_attempted"):
        socket.create_connection(("192.0.2.1", 443), timeout=0.01)


# Tool-call and tool-use identifiers (``id``, ``tool_call_id``,
# ``tool_use_id``) and function names inside real tool structures are
# forwarded byte for byte by design, so the corpus never plants sentinels
# there.  The cases below are fields that only share those names: they sit
# outside any tool structure, yet the identifier rule still keeps them
# verbatim.  Tracked in #5121; remove the marker when the rule is anchored.
_LOOKALIKE_FIELDS = {
    "tool-calls-id": {"tool_calls": [{"id": "SENTINEL"}]},
    "tool-call-id": {"tool_call_id": "SENTINEL"},
    "tools-function-name": {"tools": [{"function": {"name": "SENTINEL"}}]},
}


@pytest.mark.xfail(
    strict=True,
    reason="identifier rule matches look-alike metadata fields (#5121)",
)
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("field", sorted(_LOOKALIKE_FIELDS))
def test_lookalike_identifier_fields_outside_tool_structures_are_redacted(
    route: str, field: str
) -> None:
    metadata = json.loads(
        json.dumps(_LOOKALIKE_FIELDS[field]).replace("SENTINEL", _value("name-primary"))
    )
    payload: dict[str, Any] = {
        "model": "fixture-model",
        "metadata": metadata,
        "messages": [{"role": "user", "content": "hello"}],
    }
    if route == "/v1/messages":
        payload["max_tokens"] = 16
    transport = CapturingTransport()
    with _client(transport) as client:
        assert client.post(route, json=payload).status_code == 200

    _assert_no_leaks(_transport_leaks(transport))
