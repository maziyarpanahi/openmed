"""The privacy proxy's OpenAI-compatible Decisions route.

Every upstream is an ``httpx.MockTransport`` behind a ``DecisionsUpstream``,
so no socket is opened. Identifiers, hosts and credentials are synthetic.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from openmed.compliance.audit_chain import CoreAuditSink
from openmed.core.offline import OFFLINE_ENV_VAR
from openmed.core.schemas import PolicyReceipt, verify_policy_receipt
from openmed.service.auth import APIKeyCredential, ServiceAuthConfig, hash_api_key
from openmed.service.egress import (
    EGRESS_MODE_ENV_VAR,
    EGRESS_RULES_ENV_VAR,
    EGRESS_RULES_FILE_ENV_VAR,
    EgressPolicy,
)
from openmed.service.model_router import RouteTable, receipt_route_section
from openmed.service.privacy_proxy.app import create_app
from openmed.service.privacy_proxy.decisions import (
    DECISIONS_REFUSAL_REASON_CODES,
    DECISIONS_RESPONSE_REASON_CODES,
)
from openmed.service.privacy_proxy.receipts import PROXY_RECEIPT_ID_HEADER
from openmed.service.privacy_proxy.upstreams import (
    DecisionsUpstream,
    PrivacyProxyUpstreamError,
)
from openmed.service.signing_keys import SigningKeyring
from openmed.structured.decision import DECISION_ADVISORY

UPSTREAM_ORIGIN = "https://decisions-upstream.example.org"
UPSTREAM_BASE_URL = f"{UPSTREAM_ORIGIN}/v1"
CREDENTIAL = "fake-decisions-upstream-key-5193"
PATIENT = "Avery Example-5193"
CLINICIAN = "Jordan Sample-5193"
RECORD = "MRN-5193-0001"
MODEL = "triage-decider"
RECEIPT_SECRET = b"synthetic-decisions-receipt-key"
RECEIPT_KEY_ID = "decisions-test"
SENTINELS = (PATIENT, CLINICIAN, RECORD, CREDENTIAL, "example.org")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        EGRESS_MODE_ENV_VAR,
        EGRESS_RULES_ENV_VAR,
        EGRESS_RULES_FILE_ENV_VAR,
        OFFLINE_ENV_VAR,
        "OPENMED_SERVICE_RECEIPT_SIGNING_KEYRING_FILE",
        "OPENMED_SERVICE_RECEIPT_SIGNING_SECRET",
        "OPENMED_SERVICE_RECEIPT_SIGNING_SECRET_FILE",
        "OPENMED_SERVICE_RECEIPT_SIGNING_KEY_ID",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("a socket was opened")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _entity(text: str, value: str, label: str) -> dict[str, Any]:
    start = text.index(value)
    return {
        "label": label,
        "start": start,
        "end": start + len(value),
        "confidence": 0.99,
    }


class _Extractor:
    """Detects the planted identifiers; ``miss`` leaves some undetected."""

    def __init__(self, *, miss: tuple[str, ...] = ()) -> None:
        self.calls = 0
        self.miss = miss

    def __call__(self, text: str, **_: Any) -> list[dict[str, Any]]:
        self.calls += 1
        found = []
        for value, label in ((PATIENT, "NAME"), (CLINICIAN, "NAME"), (RECORD, "ID")):
            if value in text and value not in self.miss:
                found.append(_entity(text, value, label))
        return found


def _tripwire_on(value: str):
    def tripwire(text: str, **_: Any) -> list[dict[str, Any]]:
        return [_entity(text, value, "ID")] if value in text else []

    return tripwire


def _no_tripwire(*_: Any, **__: Any) -> list[Any]:
    return []


class _Recorder:
    """MockTransport handler that records requests and replays one answer."""

    def __init__(self, answer: Any = None) -> None:
        self.requests: list[httpx.Request] = []
        self.answer = answer

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        answer = self.answer(body) if callable(self.answer) else self.answer
        return httpx.Response(200, json=answer)

    @property
    def sent(self) -> dict[str, Any]:
        (request,) = self.requests
        return json.loads(request.content)


def _credential_file(tmp_path: Path) -> str:
    path = tmp_path / "decisions_api_key"
    path.write_text(CREDENTIAL + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return str(path)


def _allow() -> EgressPolicy:
    return EgressPolicy.from_rules(
        [
            {
                "purposes": ["privacy_gateway"],
                "destination": UPSTREAM_ORIGIN,
                "allow_credentials": True,
            }
        ]
    )


def _table() -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "hosted-decider",
                    "api_shape": "openai_decisions",
                    "egress_class": "public_internet",
                    "endpoint": f"{UPSTREAM_BASE_URL}/decisions",
                },
                {
                    "provider_id": "chat-only",
                    "api_shape": "openai_chat",
                    "egress_class": "loopback",
                    "endpoint": "http://127.0.0.1:9193/v1/chat/completions",
                },
            ],
            "routes": [
                {
                    "route_id": "hosted-decisions",
                    "surface": "proxy",
                    "tasks": ["classify"],
                    "models": [MODEL],
                    "providers": ["hosted-decider"],
                    "data_class": "redacted_text",
                },
                {
                    "route_id": "chat-classify",
                    "surface": "proxy",
                    "tasks": ["classify"],
                    "models": ["chat-model"],
                    "providers": ["chat-only"],
                    "data_class": "redacted_text",
                },
            ],
        }
    )


def _request(model: str = MODEL) -> dict[str, Any]:
    return {
        "model": model,
        "input": f"{PATIENT} reported chest pain after the visit.",
        "questions": [
            {
                "type": "predicate",
                "name": "needs_callback",
                "instructions": f"Should {CLINICIAN} call back today?",
            },
            {
                "type": "choice",
                "name": "route_to",
                "instructions": "Pick the queue.",
                "choices": [
                    {"value": RECORD, "description": f"Open the chart of {PATIENT}"},
                    {"value": "no_action"},
                ],
            },
            {
                "type": "score",
                "name": "urgency",
                "levels": [{"label": "low"}, {"label": "high"}],
            },
        ],
    }


def _answer(choice: str = "option_1", **overrides: Any) -> dict[str, Any]:
    answer = {
        "model": "remote-decider-v1",
        "answers": [
            {"type": "predicate", "name": "q0", "probability": 0.73},
            {
                "type": "choice",
                "name": "q1",
                # The provider's own choice disagrees with its probabilities.
                "choice": choice,
                "probabilities": [
                    {"value": "option_0", "probability": 0.8},
                    {"value": "option_1", "probability": 0.2},
                ],
            },
            {
                "type": "score",
                "name": "q2",
                "score": 1,
                "probabilities": [
                    {"label": "low", "value": 0, "probability": 0.25},
                    {"label": "high", "value": 1, "probability": 0.75},
                ],
            },
        ],
    }
    answer.update(overrides)
    return answer


def _client(
    recorder: _Recorder,
    tmp_path: Path,
    *,
    extractor: Any = None,
    tripwire: Any = _no_tripwire,
    audit_sink: Any = None,
    chat_calls: list[str] | None = None,
    auth_config: ServiceAuthConfig | None = None,
) -> TestClient:
    upstream = DecisionsUpstream(
        UPSTREAM_BASE_URL,
        credential_file=_credential_file(tmp_path),
        egress_policy=_allow(),
        http_transport=httpx.MockTransport(recorder),
    )

    def chat_only(*_: Any, **__: Any) -> Any:
        if chat_calls is not None:
            chat_calls.append("chat-only")
        raise AssertionError("the chat provider must not serve a decision")

    return TestClient(
        create_app(
            auth_config=auth_config,
            route_table=_table(),
            upstreams={"hosted-decider": upstream, "chat-only": chat_only},
            extractor=extractor or _Extractor(),
            tripwire_extractor=tripwire,
            receipt_signing_keyring=SigningKeyring.single(
                RECEIPT_SECRET, key_id=RECEIPT_KEY_ID
            ),
            audit_sink=audit_sink,
        ),
        base_url="http://127.0.0.1",
    )


def _assert_value_free(*texts: str) -> None:
    rendered = "\n".join(texts)
    for sentinel in SENTINELS:
        assert sentinel not in rendered, sentinel


def _openmed_logs(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name.startswith("openmed")
    )


@pytest.mark.parametrize("route", ["/v1/decisions", "/decisions"])
def test_decisions_aliases_require_the_same_write_scope(
    route: str, tmp_path: Path, no_sockets: None
) -> None:
    recorder = _Recorder(_answer())
    auth = ServiceAuthConfig(
        enabled=True,
        deny_by_default=False,
        api_keys=tuple(
            APIKeyCredential(
                key_id=name,
                key_hash=hash_api_key(f"synthetic-{name}-only"),
                principal=name,
                scopes=(f"{name}:write",),
            )
            for name in ("pii", "decisions")
        ),
    )
    with _client(recorder, tmp_path, auth_config=auth) as client:
        denied = client.post(
            route, json=_request(), headers={"x-api-key": "synthetic-pii-only"}
        )
        assert denied.status_code == 403
        assert not recorder.requests
        allowed = client.post(
            route, json=_request(), headers={"x-api-key": "synthetic-decisions-only"}
        )
        assert allowed.status_code == 200
        assert len(recorder.requests) == 1


def test_upstream_receives_screened_text_with_ordinal_names(
    tmp_path: Path, no_sockets: None
) -> None:
    recorder = _Recorder(_answer())

    with _client(recorder, tmp_path) as client:
        response = client.post("/v1/decisions", json=_request())

    assert response.status_code == 200, response.text
    (request,) = recorder.requests
    assert str(request.url) == f"{UPSTREAM_BASE_URL}/decisions"
    assert request.headers["authorization"] == f"Bearer {CREDENTIAL}"
    sent = recorder.sent
    _assert_value_free(request.content.decode("utf-8"))
    assert "<<OPENMED_PHI_NAME_" in sent["input"]
    assert [question["name"] for question in sent["questions"]] == ["q0", "q1", "q2"]
    assert sent["questions"][0]["type"] == "predicate"
    assert "<<OPENMED_PHI_NAME_" in sent["questions"][0]["instructions"]
    choices = sent["questions"][1]["choices"]
    assert [choice["value"] for choice in choices] == ["option_0", "option_1"]
    # Each screened choice value travels in its description.
    assert choices[0]["description"].startswith("<<OPENMED_PHI_ID_")
    assert ": Open the chart of <<OPENMED_PHI_NAME_" in choices[0]["description"]
    assert choices[1]["description"] == "no_action"
    assert sent["questions"][2]["levels"] == [{"label": "low"}, {"label": "high"}]
    assert sent["model"] == MODEL


def test_client_gets_its_own_names_and_the_highest_probability_choice(
    tmp_path: Path, no_sockets: None
) -> None:
    recorder = _Recorder(_answer(choice="option_1"))

    with _client(recorder, tmp_path) as client:
        response = client.post("/decisions", json=_request())

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == MODEL
    predicate, choice, score = body["answers"]
    assert predicate == {
        "type": "predicate",
        "name": "needs_callback",
        "probability": 0.73,
    }
    # The provider said option_1; its probabilities say option_0.
    assert choice["name"] == "route_to"
    assert choice["choice"] == RECORD
    assert choice["probabilities"] == [
        {"value": RECORD, "probability": 0.8},
        {"value": "no_action", "probability": 0.2},
    ]
    assert score["name"] == "urgency"
    assert score["score"] == pytest.approx(0.75)
    assert [item["label"] for item in score["probabilities"]] == ["low", "high"]
    assert body["openmed"] == {
        "advisory": DECISION_ADVISORY,
        "autonomous_action": False,
        "remote_unqualified": True,
        "review_required": True,
    }


@pytest.mark.parametrize(
    "answer",
    [
        _answer(choice="option_7"),
        _answer(
            answers=[
                {"type": "predicate", "name": "q0", "probability": 0.5},
                {
                    "type": "choice",
                    "name": "q1",
                    "probabilities": [
                        {"value": "option_0", "probability": 0.5},
                        {"value": "option_9", "probability": 0.5},
                    ],
                },
                {"type": "score", "name": "q2", "score": 0},
            ]
        ),
        _answer(answers=[{"type": "predicate", "name": "q0", "probability": 0.5}]),
        _answer(
            answers=[
                {"type": "predicate", "name": "q0", "probability": 1.5},
                _answer()["answers"][1],
                _answer()["answers"][2],
            ]
        ),
    ],
    ids=["unknown-choice", "unknown-probability", "missing-answer", "out-of-bounds"],
)
def test_invalid_answer_returns_502_with_a_reason_and_no_text(
    tmp_path: Path, no_sockets: None, answer: dict[str, Any]
) -> None:
    recorder = _Recorder(answer)

    with _client(recorder, tmp_path) as client:
        response = client.post("/v1/decisions", json=_request())

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "privacy_proxy_response_rejected"
    assert error["details"] == {"reason": "decisions_response_invalid"}
    assert "decisions_response_invalid" in DECISIONS_RESPONSE_REASON_CODES
    _assert_value_free(response.text)
    assert "openmed_receipt" not in response.text


def test_answer_holding_a_placeholder_returns_502_unexpected_placeholder(
    tmp_path: Path, no_sockets: None
) -> None:
    def echo_placeholder(body: dict[str, Any]) -> dict[str, Any]:
        token = body["input"].split(" ")[0]
        answer = _answer()
        answer["answers"][0]["rationale"] = f"Because {token} said so"
        return answer

    recorder = _Recorder(echo_placeholder)

    with _client(recorder, tmp_path) as client:
        response = client.post("/v1/decisions", json=_request())
        mangled = _Recorder(_answer(note="openmed-phi fragment"))
    with _client(mangled, tmp_path) as client:
        mangled_response = client.post("/v1/decisions", json=_request())

    for result in (response, mangled_response):
        assert result.status_code == 502
        assert result.json()["error"]["details"] == {"reason": "unexpected_placeholder"}
        assert "OPENMED_PHI" not in result.text
        _assert_value_free(result.text)


@pytest.mark.parametrize(
    ("model", "reason"),
    [
        ("unrouted-decider", "no_route"),
        ("chat-model", "api_shape_unsupported"),
    ],
    ids=["no-route", "chat-provider"],
)
def test_denied_route_opens_no_upstream_connection(
    tmp_path: Path, no_sockets: None, model: str, reason: str
) -> None:
    recorder = _Recorder(_answer())
    chat_calls: list[str] = []
    sink = CoreAuditSink()

    with _client(recorder, tmp_path, audit_sink=sink, chat_calls=chat_calls) as client:
        response = client.post("/v1/decisions", json=_request(model))

    assert response.status_code == 503
    assert response.json()["error"]["details"] == {"reason": reason}
    assert recorder.requests == []
    assert chat_calls == []
    (entry,) = sink.records
    assert entry.payload["task"] == "classify"
    assert (entry.payload["refusal_code"] or entry.payload["reason_code"]) == reason
    _assert_value_free(response.text, json.dumps(sink.to_payload()))


def test_route_stays_off_without_a_route_table(no_sockets: None) -> None:
    extractor = _Extractor()
    calls: list[Any] = []

    with TestClient(
        create_app(
            transport=lambda *args, **kwargs: calls.append(args),
            extractor=extractor,
            tripwire_extractor=_no_tripwire,
        ),
        base_url="http://127.0.0.1",
    ) as client:
        response = client.post("/v1/decisions", json=_request())

    assert response.status_code == 503
    assert response.json()["error"]["details"] == {"reason": "api_shape_unsupported"}
    assert extractor.calls == 0
    assert calls == []


def test_choice_value_that_trips_the_tripwire_sends_nothing(
    tmp_path: Path, no_sockets: None
) -> None:
    recorder = _Recorder(_answer())

    with _client(
        recorder,
        tmp_path,
        extractor=_Extractor(miss=(RECORD,)),
        tripwire=_tripwire_on(RECORD),
    ) as client:
        response = client.post("/v1/decisions", json=_request())

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "privacy_proxy_redaction_failed"
    assert error["details"] == {"reason": "outbound_tripwire_detected"}
    assert recorder.requests == []
    _assert_value_free(response.text)


def test_receipt_marks_the_answer_remote_unqualified_and_review_required(
    tmp_path: Path, no_sockets: None, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    recorder = _Recorder(_answer())
    sink = CoreAuditSink()

    with _client(recorder, tmp_path, audit_sink=sink) as client:
        response = client.post(
            "/v1/decisions", json=_request(), headers={"x-request-id": "req-5193"}
        )

    assert response.status_code == 200, response.text
    raw = response.json()["openmed_receipt"]
    receipt = PolicyReceipt.from_dict(raw)
    assert response.headers[PROXY_RECEIPT_ID_HEADER] == receipt.receipt_digest
    assert receipt.receipt_type == "privacy_proxy.decisions"
    assert receipt.labels["api"] == "decisions"
    assert receipt.labels["tripwire"] == "passed"
    assert receipt.labels["transport"] == "openai_decisions"
    assert receipt.flags["remote_unqualified"] is True
    assert receipt.flags["review_required"] is True
    assert receipt.flags["autonomous_action"] is False
    assert receipt.flags["restoration_applied"] is False
    assert receipt.counts["questions"] == 3
    assert receipt.counts["entities"] == 4
    assert receipt.counts["placeholders_sent"] == 4
    assert receipt.digests["upstream_endpoint"].startswith("sha256:")
    section = receipt_route_section(raw)
    assert section is not None
    assert section["provider_id"] == "hosted-decider"
    assert section["egress_class"] == "public_internet"
    assert section["route_id"] == "hosted-decisions"
    assert section["decision_event"] == sink.records[0].entry_hash
    assert verify_policy_receipt(raw, RECEIPT_SECRET).valid
    _assert_value_free(
        json.dumps(raw),
        str(dict(response.headers)),
        json.dumps(sink.to_payload()),
        _openmed_logs(caplog),
    )


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ({"model": MODEL, "input": PATIENT}, "decisions_request_invalid"),
        (
            {**_request(), "questions": [{"type": "freeform", "name": PATIENT}]},
            "decisions_request_unsupported",
        ),
        (
            {**_request(), "input": [{"role": "user", "content": PATIENT}]},
            "decisions_request_unsupported",
        ),
        ({**_request(), "temperature": 0}, "decisions_request_invalid"),
    ],
    ids=["missing-questions", "unsupported-type", "messages-input", "extra-field"],
)
def test_malformed_requests_are_refused_before_any_extractor_call(
    tmp_path: Path, no_sockets: None, body: dict[str, Any], reason: str
) -> None:
    recorder = _Recorder(_answer())
    extractor = _Extractor()

    with _client(recorder, tmp_path, extractor=extractor) as client:
        response = client.post("/v1/decisions", json=body)

    assert response.status_code == 400
    assert response.json()["error"]["details"] == {"reason": reason}
    assert reason in DECISIONS_REFUSAL_REASON_CODES
    assert extractor.calls == 0
    assert recorder.requests == []
    _assert_value_free(response.text)


def test_decisions_upstream_serves_only_unstreamed_decisions(tmp_path: Path) -> None:
    recorder = _Recorder(_answer())
    upstream = DecisionsUpstream(
        UPSTREAM_BASE_URL,
        credential_file=_credential_file(tmp_path),
        egress_policy=_allow(),
        http_transport=httpx.MockTransport(recorder),
    )

    with pytest.raises(PrivacyProxyUpstreamError) as chat:
        asyncio.run(upstream({"messages": []}, metadata={"api": "chat.completions"}))
    with pytest.raises(PrivacyProxyUpstreamError) as streamed:
        asyncio.run(
            upstream({"input": "x"}, stream=True, metadata={"api": "decisions"})
        )
    answer = asyncio.run(upstream({"input": "x"}, metadata={"api": "decisions"}))

    assert chat.value.reason_code == "upstream_api_unsupported"
    assert streamed.value.reason_code == "upstream_api_unsupported"
    assert answer == _answer()
    assert len(recorder.requests) == 1
    assert upstream.audit_metadata()["type"] == "openai_decisions"
    assert CREDENTIAL not in repr(upstream)
