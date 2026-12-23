"""Proof that proxied calls carry only redacted text upstream (offline).

A synthetic sentinel corpus (names, a record number, a phone number, an email
address, a date and a secret) is planted in every request location of the
three API shapes.  Chat completions and Messages carry it in system prompts,
user text, multi-part text, tool arguments, tool results, earlier turns,
request metadata, inbound headers and streaming requests.  Decisions carry it
in the context document (``input``), every question's instructions, every
choice value and description, every score level label, the question names
and inbound headers.  Everything an upstream receives is captured, both
through an injected transport (payload and call metadata) and through
``httpx.MockTransport`` behind the Messages API and Decisions upstreams (URL,
headers and body).  No sentinel may appear in anything captured, compared
case-folded and with whitespace collapsed or removed.

The detector here is a synthetic matcher for the corpus, and the outbound
tripwire is switched off, so a leak can only be prevented by the primary
redaction path.  The suite checks that every location is wired into
redaction; detector recall is measured elsewhere.

Failures name the location path and the sentinel id, never the value.  A
negative control runs the same corpus with a detector that finds nothing and
requires the leak finder to report every planted location; a second control
removes option-label redaction from the Decisions route and requires the
suite to report exactly the option-label locations.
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
from openmed.service.model_router import RouteTable
from openmed.service.privacy_proxy.app import PrivacyProxy, create_app
from openmed.service.privacy_proxy.messages import prepare_messages_request
from openmed.service.privacy_proxy.messages_upstream import MessagesUpstream
from openmed.service.privacy_proxy.upstreams import DecisionsUpstream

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


# --- Decisions-shaped traffic (#6011) -------------------------------------
#
# The Decisions route only runs behind a route-table provider that speaks
# ``openai_decisions``, so these cases bind the capturing upstream through a
# route table instead of ``create_app(transport=...)``.

DECISIONS_MODEL = "fixture-decider"
DECISIONS_PROVIDER = "sentinel-decider"


def _decisions_request() -> dict[str, Any]:
    return {
        "model": DECISIONS_MODEL,
        # The context documents travel in ``input``, the only text input the
        # Decisions shape accepts.
        "input": (f"Referral letter. {_sentence()}\n\nDischarge summary. {_shouted()}"),
        "questions": [
            {
                "type": "predicate",
                # Question names are caller metadata; they never leave.
                "name": "chart.MRN-48213977",
                "instructions": f"Should someone call back? {_sentence()}",
            },
            {
                "type": "choice",
                "name": "caregiver.TobiasWrenfield",
                "instructions": _shouted(),
                "choices": [
                    {"value": _value("name-primary"), "description": _sentence()},
                    {"value": _value("record-number")},
                    {"value": _value("email"), "description": _shouted()},
                    {"value": f"phone {_value('phone')}"},
                    {"value": f"born {_value('date')}"},
                    {"value": f"token {_value('secret')}"},
                    {"value": _value("name-secondary")},
                ],
            },
            {
                "type": "score",
                "name": "dob.1984-03-17",
                "instructions": _sentence(),
                "levels": [
                    {"label": f"call {_value('phone')}"},
                    {"label": f"{_value('name-secondary')} on {_value('date')}"},
                    {"label": f"token {_value('secret')}"},
                ],
            },
        ],
    }


# Upstream locations of the screened Decisions body.  Choice values travel in
# their choice's description, so ``choices.<j>.description`` is the location
# of choice ``j``'s value (and description).
DECISIONS_OPTION_LABEL_LOCATIONS: dict[str, frozenset[str]] = {
    "payload.questions.1.choices.0.description": ALL_SENTINELS,
    "payload.questions.1.choices.1.description": frozenset({"record-number"}),
    "payload.questions.1.choices.2.description": ALL_SENTINELS,
    "payload.questions.1.choices.3.description": frozenset({"phone"}),
    "payload.questions.1.choices.4.description": frozenset({"date"}),
    "payload.questions.1.choices.5.description": frozenset({"secret"}),
    "payload.questions.1.choices.6.description": frozenset({"name-secondary"}),
    "payload.questions.2.levels.0.label": frozenset({"phone"}),
    "payload.questions.2.levels.1.label": frozenset({"name-secondary", "date"}),
    "payload.questions.2.levels.2.label": frozenset({"secret"}),
}
DECISIONS_LOCATIONS: dict[str, frozenset[str]] = {
    "payload.input": ALL_SENTINELS,
    "payload.questions.0.instructions": ALL_SENTINELS,
    "payload.questions.1.instructions": ALL_SENTINELS,
    "payload.questions.2.instructions": ALL_SENTINELS,
    **DECISIONS_OPTION_LABEL_LOCATIONS,
}


def _decisions_answer(body: dict[str, Any]) -> dict[str, Any]:
    """Answer the screened body with valid, uniform probabilities."""
    answers: list[dict[str, Any]] = []
    for question in body["questions"]:
        if question["type"] == "predicate":
            answers.append(
                {"type": "predicate", "name": question["name"], "probability": 0.5}
            )
        elif question["type"] == "choice":
            values = [choice["value"] for choice in question["choices"]]
            answers.append(
                {
                    "type": "choice",
                    "name": question["name"],
                    "choice": values[0],
                    "probabilities": [
                        {"value": value, "probability": 1 / len(values)}
                        for value in values
                    ],
                }
            )
        else:
            levels = question["levels"]
            answers.append(
                {
                    "type": "score",
                    "name": question["name"],
                    # Level indices only: an answer that echoed a screened
                    # label would carry a placeholder and be refused.
                    "probabilities": [
                        {"value": index, "probability": 1 / len(levels)}
                        for index in range(len(levels))
                    ],
                }
            )
    return {"model": "remote-decider", "answers": answers}


class DecisionsCapturingTransport(CapturingTransport):
    """Injected Decisions upstream: records the call and answers it validly."""

    def __call__(self, payload: dict[str, Any], **kwargs: Any) -> Any:
        super().__call__(payload, **kwargs)
        return _decisions_answer(payload)


class DecisionsHttpCapture(HttpCapture):
    """``httpx.MockTransport`` handler for the Decisions upstream."""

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
        return httpx.Response(200, json=_decisions_answer(json.loads(body)))


def _decisions_table() -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": DECISIONS_PROVIDER,
                    "api_shape": "openai_decisions",
                    "egress_class": "public_internet",
                    "endpoint": f"{UPSTREAM_BASE_URL}/decisions",
                }
            ],
            "routes": [
                {
                    "route_id": "sentinel-decisions",
                    "surface": "proxy",
                    "tasks": ["classify"],
                    "models": [DECISIONS_MODEL],
                    "providers": [DECISIONS_PROVIDER],
                    "data_class": "redacted_text",
                }
            ],
        }
    )


def _decisions_client(
    upstream: Any, extractor: Any = _sentinel_extractor
) -> TestClient:
    app = create_app(
        route_table=_decisions_table(),
        upstreams={DECISIONS_PROVIDER: upstream},
        extractor=extractor,
        tripwire_extractor=_no_entities,
    )
    return TestClient(app, base_url="http://127.0.0.1")


def _decisions_upstream(capture: HttpCapture, tmp_path: Path) -> DecisionsUpstream:
    key_file = tmp_path / "decisions_upstream_key"
    key_file.write_text(UPSTREAM_KEY, encoding="utf-8")
    key_file.chmod(0o600)
    return DecisionsUpstream(
        UPSTREAM_BASE_URL,
        credential_file=str(key_file),
        egress_policy=_upstream_policy(),
        http_transport=httpx.MockTransport(capture),
    )


def _post_decisions(client: TestClient) -> Any:
    response = client.post(
        "/v1/decisions", json=_decisions_request(), headers=_inbound_headers()
    )
    assert response.status_code == 200, response.json()
    return response


def _location_hits(
    leaks: list[tuple[str, str]], locations: dict[str, frozenset[str]]
) -> dict[str, frozenset[str]]:
    return {
        location: frozenset(
            sentinel
            for leak_location, sentinel in leaks
            if leak_location == location or leak_location.startswith(f"{location}.")
        )
        for location in locations
    }


def test_decisions_route_sends_no_sentinel_to_the_injected_upstream() -> None:
    transport = DecisionsCapturingTransport()
    with _decisions_client(transport) as client:
        response = _post_decisions(client)

    call = transport.calls[0]
    assert call["metadata"]["api"] == "decisions"
    payload = call["payload"]
    # Names and choices travel as ordinals; every location was screened.
    assert [question["name"] for question in payload["questions"]] == [
        "q0",
        "q1",
        "q2",
    ]
    assert [choice["value"] for choice in payload["questions"][1]["choices"]] == [
        f"option_{j}" for j in range(7)
    ]
    for location in DECISIONS_LOCATIONS:
        value: Any = {"payload": payload}
        for part in location.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
        assert "<<OPENMED_PHI_" in value, location
    _assert_no_leaks(_transport_leaks(transport))
    # The caller still gets its own question names back.
    assert [answer["name"] for answer in response.json()["answers"]] == [
        "chart.MRN-48213977",
        "caregiver.TobiasWrenfield",
        "dob.1984-03-17",
    ]


def test_decisions_route_sends_no_sentinel_through_the_http_upstream(
    tmp_path: Path,
) -> None:
    capture = DecisionsHttpCapture()
    with _decisions_client(_decisions_upstream(capture, tmp_path)) as client:
        _post_decisions(client)

    request = capture.requests[0]
    assert request["url"] == f"{UPSTREAM_BASE_URL}/decisions"
    headers = request["headers"]
    assert headers["authorization"] == f"Bearer {UPSTREAM_KEY}"
    assert "cookie" not in headers
    assert "x-api-key" not in headers
    assert "x-patient-name" not in headers
    _assert_no_leaks(_http_leaks(capture))


def test_decisions_negative_control_reports_every_planted_location() -> None:
    """With no detector, every Decisions location leaks except question names."""
    transport = DecisionsCapturingTransport()
    with _decisions_client(transport, extractor=_no_entities) as client:
        _post_decisions(client)

    leaks = _transport_leaks(transport)
    assert _location_hits(leaks, DECISIONS_LOCATIONS) == DECISIONS_LOCATIONS
    # Question names are renamed, not redacted, so they never leave.
    names = {
        question["name"] for question in transport.calls[0]["payload"]["questions"]
    }
    assert names == {"q0", "q1", "q2"}
    report = repr(leaks)
    for value, _ in SENTINELS.values():
        assert value.casefold() not in report.casefold()


def test_removing_option_label_redaction_fails_the_decisions_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A test double that skips option labels is caught at those labels only."""
    redact = PrivacyProxy._redact_value

    def skip_option_labels(self: PrivacyProxy, value: Any, **kwargs: Any) -> Any:
        path = tuple(str(part) for part in kwargs.get("path", ()))
        if "choices" in path or "levels" in path:
            return value
        return redact(self, value, **kwargs)

    monkeypatch.setattr(PrivacyProxy, "_redact_value", skip_option_labels)
    transport = DecisionsCapturingTransport()
    with _decisions_client(transport) as client:
        _post_decisions(client)

    leaks = _transport_leaks(transport)
    assert leaks, "the suite must fail when option labels are not redacted"
    with pytest.raises(AssertionError):
        _assert_no_leaks(leaks)
    payload_leaks = [leak for leak in leaks if leak[0].startswith("payload.")]
    assert _location_hits(payload_leaks, DECISIONS_OPTION_LABEL_LOCATIONS) == (
        DECISIONS_OPTION_LABEL_LOCATIONS
    )
    # Only option labels leak: the input and instructions are still redacted.
    assert {
        location
        for location, _ in payload_leaks
        if not location.startswith(tuple(DECISIONS_OPTION_LABEL_LOCATIONS))
    } == set()


# The release-gate row for the no-egress proof: one entry per upstream API
# shape, naming the route and the cases above that prove it.  The proxy guide
# repeats the row; the test below keeps the two in step.
NO_EGRESS_PROOF_ROW: dict[str, dict[str, Any]] = {
    "OpenAI chat completions": {
        "route": "/v1/chat/completions",
        "cases": ("test_chat_route_sends_no_sentinel_to_the_injected_transport",),
        "control": "test_the_leak_finder_reports_every_planted_location_without_values",
    },
    "Messages": {
        "route": "/v1/messages",
        "cases": (
            "test_messages_route_sends_no_sentinel_to_the_injected_transport",
            "test_messages_route_sends_no_sentinel_through_the_http_upstream",
            "test_a_streaming_messages_request_sends_nothing_unredacted",
        ),
        "control": "test_the_leak_finder_reports_every_planted_location_without_values",
    },
    "Decisions": {
        "route": "/v1/decisions",
        "cases": (
            "test_decisions_route_sends_no_sentinel_to_the_injected_upstream",
            "test_decisions_route_sends_no_sentinel_through_the_http_upstream",
        ),
        "control": "test_removing_option_label_redaction_fails_the_decisions_proof",
    },
}


def test_the_release_gate_row_lists_the_three_upstream_shapes() -> None:
    assert list(NO_EGRESS_PROOF_ROW) == [
        "OpenAI chat completions",
        "Messages",
        "Decisions",
    ]
    for entry in NO_EGRESS_PROOF_ROW.values():
        for name in (*entry["cases"], entry["control"]):
            assert callable(globals().get(name)), name

    guide = (
        Path(__file__).resolve().parents[4] / "docs" / "service" / "privacy-proxy.md"
    ).read_text(encoding="utf-8")
    rows = [line for line in guide.splitlines() if line.startswith("| No-egress proof")]
    assert len(rows) == 1
    for shape, entry in NO_EGRESS_PROOF_ROW.items():
        assert shape in rows[0], shape
        assert f"`{entry['route']}`" in rows[0], shape
