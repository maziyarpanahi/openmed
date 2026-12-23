"""Route decisions are recorded in receipts and on the unified audit chain."""

from __future__ import annotations

import json
import logging
import re
import socket
from datetime import datetime, timezone
from typing import Any

import pytest
from fastapi.testclient import TestClient

import openmed
from openmed.compliance.audit_chain import CoreAuditSink
from openmed.core.audit_chain import AuditChain, AuditEventEntry
from openmed.core.audit_events import AuditEventError, audit_event_schema
from openmed.core.schemas import PolicyReceipt, verify_policy_receipt
from openmed.processing.outputs import EntityPrediction, PredictionResult
from openmed.service import runtime as service_runtime
from openmed.service.app import create_app as create_service_app
from openmed.service.model_router import (
    ROUTE_DECISION_EVENT_TYPE,
    SHADOW_EVENT_TYPE,
    TRANSITION_EVENT_TYPE,
    ApiShape,
    EgressClass,
    RouteContext,
    RouteDecision,
    RouteEvidence,
    RouteOutcome,
    RouteTable,
    receipt_route_section,
    record_route_decision,
    route_decision_event,
    with_route_section,
)
from openmed.service.model_router.bindings import ModelRouteDenied, RouteBinding
from openmed.service.model_router.decision_providers import (
    DecisionRouteDeniedError,
    local_decision_provider,
    route_decision_backend,
)
from openmed.service.model_router.evidence import RouteEvidenceError
from openmed.service.model_router.shadow import _request_digest
from openmed.service.privacy_gateway import (
    SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR,
    InMemoryReidentificationStore,
    PrivacyGatewayAuditTrail,
)
from openmed.service.privacy_gateway_routing import GATEWAY_MODEL_ALIAS
from openmed.service.privacy_proxy.app import create_app as create_proxy_app
from openmed.service.signing_keys import SigningKeyring
from openmed.structured.decision import (
    DETERMINISTIC_DECISION_BACKEND,
    DecisionMode,
    DecisionRequest,
)

SYNTHETIC_NAME = "Avery Example-5146"
PHONE = "555-0146"
NOTE = f"Patient {SYNTHETIC_NAME} called {PHONE}."
LOOPBACK_URL = "http://127.0.0.1:9146/v1/chat/completions"
REMOTE_URL = "https://remote-upstream-5146.example.test/v1/chat/completions"
CREDENTIAL_FILE = "/run/secrets/synthetic-upstream-5146-key"
UNROUTED_MODEL = "unrouted-model-5146"
REQUEST_ID = "req-route-evidence-5146"
RECEIPT_SECRET = b"synthetic-route-evidence-receipt-key"
RECEIPT_KEY_ID = "route-evidence-test"
TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
SENTINELS = (
    SYNTHETIC_NAME,
    PHONE,
    "OPENMED_PHI",
    LOOPBACK_URL,
    REMOTE_URL,
    "example.test",
    "127.0.0.1",
    CREDENTIAL_FILE,
    UNROUTED_MODEL,
    REQUEST_ID,
    "remote-model",
)


def _table(*, data_class: str = "redacted_text") -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "loopback-chat",
                    "api_shape": "openai_chat",
                    "egress_class": "loopback",
                    "endpoint": LOOPBACK_URL,
                },
                {
                    "provider_id": "remote-chat",
                    "api_shape": "openai_chat",
                    "egress_class": "public_internet",
                    "endpoint": REMOTE_URL,
                    "credential_file": CREDENTIAL_FILE,
                },
            ],
            "routes": [
                {
                    "route_id": "remote-summaries",
                    "surface": "proxy",
                    "tasks": ["chat", "summarize"],
                    "models": ["remote-model"],
                    "providers": ["remote-chat"],
                    "data_class": data_class,
                },
                {
                    "route_id": "loopback-chat",
                    "surface": "proxy",
                    "tasks": ["chat"],
                    "models": ["loopback-model"],
                    "providers": ["loopback-chat"],
                    "data_class": data_class,
                },
            ],
        }
    )


def _context(model: str = "remote-model", task: Any = "chat") -> RouteContext:
    return RouteContext(
        surface="proxy",
        task=task,
        model=model,
        data_class="redacted_text",
        tripwire_passed=True,
    )


def _rendered(*items: Any) -> str:
    return "\n".join(
        item if isinstance(item, str) else json.dumps(item, sort_keys=True, default=str)
        for item in items
    )


def _openmed_logs(caplog: pytest.LogCaptureFixture) -> str:
    # The test client's own httpx request log names its base URL; only
    # OpenMed's records are under test.
    return "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name.startswith("openmed")
    )


def _assert_value_free(*items: Any) -> None:
    rendered = _rendered(*items)
    for sentinel in SENTINELS:
        assert sentinel not in rendered, sentinel


class _BrokenSink:
    def append(self, event_type: str, payload: Any) -> Any:
        raise OSError(f"disk full near {SYNTHETIC_NAME}")


# -- event allowlist ------------------------------------------------------------


def test_model_router_event_types_are_registered_value_free_allowlists() -> None:
    for event_type in (
        ROUTE_DECISION_EVENT_TYPE,
        SHADOW_EVENT_TYPE,
        TRANSITION_EVENT_TYPE,
    ):
        assert audit_event_schema(event_type) is not None

    decision = _table().resolve(_context())
    payload = route_decision_event(decision, context=_context())
    chain = AuditChain()
    chain.append_event(ROUTE_DECISION_EVENT_TYPE, payload)

    with pytest.raises(AuditEventError) as unlisted:
        chain.append_event(ROUTE_DECISION_EVENT_TYPE, {**payload, "model": "x"})
    assert unlisted.value.reason == "field_unlisted"
    with pytest.raises(AuditEventError) as free_text:
        chain.append_event(ROUTE_DECISION_EVENT_TYPE, {**payload, "reason_code": NOTE})
    assert free_text.value.reason == "field_invalid"
    with pytest.raises(AuditEventError):
        chain.append_event(ROUTE_DECISION_EVENT_TYPE, {**payload, "outcome": "maybe"})
    assert len(chain.event_entries) == 1
    assert NOTE not in chain.to_json()


def test_route_table_transition_and_shadow_payload_shapes_are_accepted() -> None:
    digest = "sha256:" + "a" * 64
    chain = AuditChain()
    chain.append_event(
        TRANSITION_EVENT_TYPE,
        {
            "action": "promote",
            "sequence": 1,
            "from_digest": None,
            "to_digest": digest,
            "previous_digest": None,
            "last_known_good_digest": digest,
            "table_digest": digest,
        },
    )
    with pytest.raises(AuditEventError):
        chain.append_event(
            TRANSITION_EVENT_TYPE,
            {
                "action": "promote",
                "sequence": 2,
                "from_digest": "not a digest",
                "to_digest": digest,
                "previous_digest": None,
                "last_known_good_digest": None,
                "table_digest": digest,
            },
        )
    assert chain.verify().valid


# -- event payload --------------------------------------------------------------


def test_decision_event_records_ids_classes_digests_and_codes_only() -> None:
    table = _table()
    decision = table.resolve(_context())
    moment = datetime(2026, 12, 23, 10, 30, tzinfo=timezone.utc)

    payload = route_decision_event(
        decision, context=_context(), request_id=REQUEST_ID, timestamp=moment
    )

    assert payload == {
        "surface": "proxy",
        "task": "chat",
        "data_class": "redacted_text",
        "outcome": "allow",
        "reason_code": "route_matched",
        "refusal_code": None,
        "route_id": "remote-summaries",
        "provider_id": "remote-chat",
        "egress_class": "public_internet",
        "fallback_reason": None,
        "fallback_from": None,
        "table_digest": table.digest,
        "request_digest": _request_digest(REQUEST_ID),
        "timestamp": "2026-12-23T10:30:00Z",
    }
    _assert_value_free(payload)


def test_decision_event_drops_tasks_outside_the_vocabulary() -> None:
    context = _context(task=f"summarize {SYNTHETIC_NAME}")
    decision = _table().resolve(context)

    payload = route_decision_event(decision, context=context)

    assert decision.reason_code == "task_not_allowed"
    assert payload["task"] is None
    assert payload["outcome"] == "deny"
    assert TIMESTAMP_RE.fullmatch(payload["timestamp"])
    _assert_value_free(payload)


def test_fallback_decision_records_the_reason_and_the_passed_over_provider() -> None:
    decision = RouteDecision(
        outcome=RouteOutcome.ALLOW,
        reason_code="fallback_selected",
        table_digest="sha256:" + "b" * 64,
        route_id="remote-summaries",
        provider_id="loopback-chat",
        egress_class=EgressClass.LOOPBACK,
        fallback_reason="primary_circuit_open",
        fallback_from="remote-chat",
    )

    payload = route_decision_event(decision)
    section = RouteEvidence(decision).receipt_fields()

    assert payload["fallback_reason"] == "primary_circuit_open"
    assert payload["fallback_from"] == "remote-chat"
    assert payload["surface"] is None
    assert section["labels"]["route.fallback_reason"] == "primary_circuit_open"
    assert section["labels"]["route.fallback_from"] == "remote-chat"


def test_record_route_decision_accepts_chains_sinks_and_trails() -> None:
    decision = _table().resolve(_context())
    chain = AuditChain()
    sink = CoreAuditSink()
    trail = PrivacyGatewayAuditTrail()

    hashes = [
        record_route_decision(target, decision, context=_context())
        for target in (chain, sink, trail)
    ]

    assert record_route_decision(None, decision) is None
    assert hashes[0] == chain.head_hash
    assert hashes[1] == sink.records[0].entry_hash
    assert hashes[2] == trail.chain.head_hash
    assert trail.records == ()  # gateway records list privacy_gateway.* only
    for target_chain in (chain, sink.chain, trail.chain):
        (entry,) = target_chain.event_entries
        assert isinstance(entry, AuditEventEntry)
        assert entry.event_type == ROUTE_DECISION_EVENT_TYPE


def test_failing_sink_is_reported_with_a_code_and_no_error_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    decision = _table().resolve(_context())

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RouteEvidenceError) as error:
            record_route_decision(_BrokenSink(), decision, context=_context())

    assert error.value.reason_code == "route_audit_unavailable"
    assert error.value.__cause__ is None
    assert "route decision not recorded" in caplog.text
    _assert_value_free(str(error.value), caplog.text)


# -- receipts -------------------------------------------------------------------


def _receipt() -> PolicyReceipt:
    return PolicyReceipt(
        receipt_type="privacy_proxy.chat_completion",
        decision="restored",
        labels={"route": "chat_completions"},
        flags={"stream": False},
    )


def test_route_section_is_signed_with_the_receipt_and_reads_back() -> None:
    decision = _table().resolve(_context())
    event = "sha256:" + "c" * 64
    receipt = with_route_section(
        _receipt(), RouteEvidence(decision, decision_event=event)
    )
    signed = receipt.sign(RECEIPT_SECRET, key_id=RECEIPT_KEY_ID)

    assert receipt.labels["route"] == "chat_completions"
    assert receipt_route_section(signed.to_dict()) == {
        "provider_id": "remote-chat",
        "egress_class": "public_internet",
        "reason_code": "route_matched",
        "route_id": "remote-summaries",
        "fallback_reason": None,
        "fallback_from": None,
        "table_digest": decision.table_digest,
        "decision_event": event,
        "shadow": False,
    }
    assert verify_policy_receipt(signed.to_json(), RECEIPT_SECRET).valid
    tampered = signed.to_dict()
    tampered["labels"]["route.provider_id"] = "loopback-chat"
    assert verify_policy_receipt(tampered, RECEIPT_SECRET).reason_code == (
        "signature_mismatch"
    )
    assert receipt_route_section(_receipt()) is None


def test_route_section_refuses_signed_or_already_routed_receipts() -> None:
    evidence = RouteEvidence(_table().resolve(_context()), shadowed=True)
    routed = with_route_section(_receipt(), evidence)

    assert routed.flags["route.shadow"] is True
    with pytest.raises(ValueError):
        with_route_section(routed, evidence)
    with pytest.raises(ValueError):
        with_route_section(
            _receipt().sign(RECEIPT_SECRET, key_id=RECEIPT_KEY_ID), evidence
        )
    with pytest.raises(TypeError):
        RouteEvidence({"provider_id": "remote-chat"})  # type: ignore[arg-type]


# -- bindings -------------------------------------------------------------------


def _binding(sink: Any, transports: dict[str, Any] | None = None) -> RouteBinding:
    return RouteBinding(
        _table(),
        transports
        if transports is not None
        else {"remote-chat": object(), "loopback-chat": object()},
        audit_sink=sink,
    )


def test_binding_records_an_allowed_decision_before_returning_it() -> None:
    sink = CoreAuditSink()

    routed = _binding(sink).select(_context(), request_id=REQUEST_ID)

    (entry,) = sink.records
    assert routed.decision_event == entry.entry_hash
    assert routed.evidence.decision is routed.decision
    assert routed.evidence.decision_event == entry.entry_hash
    assert entry.payload["outcome"] == "allow"
    assert entry.payload["provider_id"] == "remote-chat"
    assert entry.payload["request_digest"] == _request_digest(REQUEST_ID)


def test_binding_records_denials_with_their_reason_code() -> None:
    sink = CoreAuditSink()
    binding = _binding(sink, transports={"remote-chat": object()})

    with pytest.raises(ModelRouteDenied) as unrouted:
        binding.select(_context(UNROUTED_MODEL))
    with pytest.raises(ModelRouteDenied) as missing:
        binding.select(_context("loopback-model"))

    assert unrouted.value.reason_code == "no_route"
    assert missing.value.reason_code == "provider_transport_missing"
    first, second = sink.records
    assert first.payload["outcome"] == "deny"
    assert first.payload["reason_code"] == "no_route"
    assert first.payload["provider_id"] is None
    assert second.payload["outcome"] == "allow"
    assert second.payload["refusal_code"] == "provider_transport_missing"
    assert second.payload["provider_id"] == "loopback-chat"
    _assert_value_free(sink.to_payload())


def test_binding_records_an_api_shape_refusal() -> None:
    sink = CoreAuditSink()

    with pytest.raises(ModelRouteDenied) as refused:
        _binding(sink).select(_context(), api_shapes=(ApiShape.MESSAGES,))

    assert refused.value.reason_code == "api_shape_unsupported"
    (entry,) = sink.records
    assert entry.payload["outcome"] == "allow"
    assert entry.payload["refusal_code"] == "api_shape_unsupported"
    assert entry.payload["provider_id"] == "remote-chat"
    _assert_value_free(sink.to_payload())


def test_unrecorded_allowed_decision_is_refused_and_a_denial_keeps_its_code() -> None:
    binding = _binding(_BrokenSink())

    with pytest.raises(ModelRouteDenied) as allowed:
        binding.select(_context())
    with pytest.raises(ModelRouteDenied) as denied:
        binding.select(_context(UNROUTED_MODEL))

    assert allowed.value.reason_code == "route_audit_unavailable"
    assert allowed.value.decision is not None
    assert allowed.value.decision.allowed
    assert denied.value.reason_code == "no_route"


def test_binding_without_a_sink_records_nothing() -> None:
    routed = _binding(None).select(_context())

    assert routed.decision_event is None
    assert routed.evidence.decision_event is None


# -- privacy proxy --------------------------------------------------------------


def _extractor(text: str, **_: Any) -> list[dict[str, Any]]:
    entities = []
    for label, value in (("NAME", SYNTHETIC_NAME), ("PHONE", PHONE)):
        if value in text:
            start = text.index(value)
            entities.append(
                {
                    "label": label,
                    "start": start,
                    "end": start + len(value),
                    "confidence": 0.99,
                }
            )
    return entities


def _echo(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": payload["messages"][-1]["content"],
                },
                "finish_reason": "stop",
            }
        ]
    }


@pytest.fixture
def no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("a socket was opened")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _proxy_client(sink: Any, calls: list[str]) -> TestClient:
    def remote(payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        calls.append("remote-chat")
        return _echo(payload, **kwargs)

    def loopback(payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        calls.append("loopback-chat")
        return _echo(payload, **kwargs)

    return TestClient(
        create_proxy_app(
            route_table=_table(),
            upstreams={"remote-chat": remote, "loopback-chat": loopback},
            extractor=_extractor,
            tripwire_extractor=lambda *args, **kwargs: [],
            receipt_signing_keyring=SigningKeyring.single(
                RECEIPT_SECRET, key_id=RECEIPT_KEY_ID
            ),
            audit_sink=sink,
        ),
        base_url="http://127.0.0.1",
    )


def _chat(model: str, *, stream: bool = False) -> dict[str, Any]:
    return {
        "model": model,
        "stream": stream,
        "messages": [{"role": "user", "content": NOTE}],
    }


def test_proxied_response_receipt_names_the_provider_and_table_digest(
    no_sockets: None, caplog: pytest.LogCaptureFixture
) -> None:
    sink = CoreAuditSink()
    calls: list[str] = []

    with caplog.at_level(logging.DEBUG):
        with _proxy_client(sink, calls) as client:
            response = client.post(
                "/v1/chat/completions",
                json=_chat("remote-model"),
                headers={"x-request-id": REQUEST_ID},
            )

    assert response.status_code == 200
    assert calls == ["remote-chat"]
    receipt = response.json()["openmed_receipt"]
    (entry,) = sink.records
    assert receipt_route_section(receipt) == {
        "provider_id": "remote-chat",
        "egress_class": "public_internet",
        "reason_code": "route_matched",
        "route_id": "remote-summaries",
        "fallback_reason": None,
        "fallback_from": None,
        "table_digest": _table().digest,
        "decision_event": entry.entry_hash,
        "shadow": False,
    }
    assert verify_policy_receipt(receipt, RECEIPT_SECRET).valid
    assert entry.event_type == ROUTE_DECISION_EVENT_TYPE
    assert entry.payload["request_digest"].startswith("sha256:")
    assert sink.verify()
    _assert_value_free(receipt, sink.to_payload(), _openmed_logs(caplog))


def test_streamed_response_receipt_carries_the_route_section(
    no_sockets: None,
) -> None:
    sink = CoreAuditSink()
    calls: list[str] = []

    with _proxy_client(sink, calls) as client:
        response = client.post(
            "/v1/chat/completions", json=_chat("loopback-model", stream=True)
        )

    assert response.status_code == 200
    events = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    receipt = events[-1]["openmed_receipt"]
    section = receipt_route_section(receipt)
    assert section is not None
    assert section["provider_id"] == "loopback-chat"
    assert section["egress_class"] == "loopback"
    assert section["decision_event"] == sink.records[0].entry_hash
    _assert_value_free(receipt, sink.to_payload())


def test_denied_proxy_request_leaves_a_chain_event_with_the_reason_code(
    no_sockets: None, caplog: pytest.LogCaptureFixture
) -> None:
    chain = AuditChain()
    calls: list[str] = []

    with caplog.at_level(logging.DEBUG):
        with _proxy_client(chain, calls) as client:
            unrouted = client.post(
                "/v1/chat/completions",
                json=_chat(UNROUTED_MODEL),
                headers={"x-request-id": REQUEST_ID},
            )
            bad_task = client.post(
                "/v1/chat/completions",
                json=_chat("remote-model"),
                headers={"x-openmed-task": f"rewrite {SYNTHETIC_NAME}"},
            )

    assert unrouted.status_code == bad_task.status_code == 503
    assert unrouted.json()["error"]["details"] == {"reason": "no_route"}
    assert calls == []
    first, second = chain.event_entries
    assert first.payload["outcome"] == "deny"
    assert first.payload["reason_code"] == "no_route"
    assert first.payload["request_digest"].startswith("sha256:")
    assert second.payload["reason_code"] == "task_not_allowed"
    assert second.payload["task"] is None
    assert chain.verify().valid
    _assert_value_free(
        chain.to_dict(), unrouted.text, bad_task.text, _openmed_logs(caplog)
    )


def test_proxy_refuses_before_egress_when_the_decision_cannot_be_recorded(
    no_sockets: None,
) -> None:
    calls: list[str] = []

    with _proxy_client(_BrokenSink(), calls) as client:
        response = client.post("/v1/chat/completions", json=_chat("remote-model"))

    assert response.status_code == 503
    assert response.json()["error"]["details"] == {"reason": "route_audit_unavailable"}
    assert calls == []
    _assert_value_free(response.text)


# -- REST privacy gateway -------------------------------------------------------


class _FakeLoader:
    def __init__(self, config: Any) -> None:
        self.config = config

    def resolve_model_name(self, model_name: str) -> str:
        return model_name

    def loaded_models(self) -> dict[str, dict[str, int]]:
        return {}


@pytest.fixture
def gateway_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_runtime, "ModelLoader", _FakeLoader)
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    for name in (
        SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR,
        "OPENMED_SERVICE_PRELOAD_MODELS",
        "OPENMED_SERVICE_KEEP_ALIVE",
        "OPENMED_SERVICE_MAX_RESIDENT_MODELS",
        "OPENMED_SERVICE_RECEIPT_SIGNING_KEYRING_FILE",
        "OPENMED_SERVICE_RECEIPT_SIGNING_SECRET",
        "OPENMED_SERVICE_RECEIPT_SIGNING_SECRET_FILE",
        "OPENMED_SERVICE_RECEIPT_SIGNING_KEY_ID",
    ):
        monkeypatch.delenv(name, raising=False)

    def fake_extract(text: str, **_: Any) -> PredictionResult:
        entities = [
            EntityPrediction(
                text=value,
                label=label,
                confidence=0.99,
                start=text.index(value),
                end=text.index(value) + len(value),
            )
            for label, value in (("NAME", SYNTHETIC_NAME), ("PHONE", PHONE))
            if value in text
        ]
        return PredictionResult(
            text=text,
            entities=entities,
            model_name="fixture-pii-model",
            timestamp=datetime.now().isoformat(),
        )

    monkeypatch.setattr(openmed, "extract_pii", fake_extract)


def _gateway_table(surface: str = "gateway") -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "gateway-remote",
                    "api_shape": "openmed_local",
                    "egress_class": "public_internet",
                    "endpoint": REMOTE_URL,
                }
            ],
            "routes": [
                {
                    "route_id": "gateway-chat",
                    "surface": surface,
                    "tasks": ["chat"],
                    "models": [GATEWAY_MODEL_ALIAS],
                    "providers": ["gateway-remote"],
                    "data_class": "redacted_text",
                }
            ],
        }
    )


def _gateway_post(table: RouteTable, calls: list[str]) -> tuple[Any, Any]:
    def transport(redacted_text: str, **_: Any) -> str:
        calls.append(redacted_text)
        return f"Echo: {redacted_text}"

    app = create_service_app(
        receipt_signing_keyring=SigningKeyring.single(
            RECEIPT_SECRET, key_id=RECEIPT_KEY_ID
        )
    )
    trail = PrivacyGatewayAuditTrail()
    app.state.privacy_gateway_audit_trail = trail
    app.state.privacy_gateway_store = InMemoryReidentificationStore()
    app.state.model_route_table = table
    app.state.model_route_transports = {"gateway-remote": transport}
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/privacy-gateway/complete",
            json={"text": NOTE, "confidence_threshold": 0.9},
        )
    return response, trail


def test_gateway_receipt_names_the_route_next_to_its_audit_record(
    gateway_env: None, no_sockets: None
) -> None:
    calls: list[str] = []

    response, trail = _gateway_post(_gateway_table(), calls)

    assert response.status_code == 200
    assert len(calls) == 1 and SYNTHETIC_NAME not in calls[0]
    receipt = response.json()["receipt"]
    route_event, gateway_event = trail.chain.event_entries
    assert route_event.event_type == ROUTE_DECISION_EVENT_TYPE
    assert route_event.payload["surface"] == "gateway"
    assert route_event.payload["provider_id"] == "gateway-remote"
    assert gateway_event.event_type == "privacy_gateway.forwarded"
    section = receipt_route_section(receipt)
    assert section is not None
    assert section["provider_id"] == "gateway-remote"
    assert section["egress_class"] == "public_internet"
    assert section["table_digest"] == _gateway_table().digest
    assert section["decision_event"] == route_event.entry_hash
    assert receipt["digests"]["audit_record"] == gateway_event.entry_hash
    assert verify_policy_receipt(receipt, RECEIPT_SECRET).valid
    assert trail.verify()
    _assert_value_free(receipt, trail.chain.to_dict())


def test_denied_gateway_request_leaves_a_chain_event_and_sends_nothing(
    gateway_env: None, no_sockets: None
) -> None:
    calls: list[str] = []

    response, trail = _gateway_post(_gateway_table(surface="proxy"), calls)

    assert response.status_code == 503
    assert response.json()["error"]["details"]["reason"] == "no_route"
    assert calls == []
    # The service retries the gateway operation; every attempt is one decision
    # and all of them carry the request's digest.
    events = trail.chain.event_entries
    assert events
    for event in events:
        assert event.event_type == ROUTE_DECISION_EVENT_TYPE
        assert event.payload["outcome"] == "deny"
        assert event.payload["reason_code"] == "no_route"
    assert len({event.payload["request_digest"] for event in events}) == 1
    assert trail.records == ()
    _assert_value_free(trail.chain.to_dict(), response.text)


# -- decision providers ---------------------------------------------------------


def _decision_table(*, model: str = "deterministic-decision") -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "local-decisions",
                    "api_shape": "openmed_local",
                    "egress_class": "local_only",
                }
            ],
            "routes": [
                {
                    "route_id": "local-classify",
                    "surface": "decisions",
                    "tasks": ["classify"],
                    "models": [model],
                    "providers": ["local-decisions"],
                    "data_class": "raw_text",
                }
            ],
        }
    )


def _decision_request() -> DecisionRequest:
    return DecisionRequest(
        mode=DecisionMode.FIXED_CHOICE,
        input_text=NOTE,
        options=("call_back", "no_action"),
        timeout_ms=5000,
    )


def test_routed_decision_backend_records_allowed_and_denied_calls() -> None:
    sink = CoreAuditSink()
    model = DETERMINISTIC_DECISION_BACKEND.identity.model_id
    provider = local_decision_provider(
        "local-decisions", DETERMINISTIC_DECISION_BACKEND
    )
    allowed = route_decision_backend(
        provider, _decision_table(model=model), audit_sink=sink
    )
    denied = route_decision_backend(
        provider, _decision_table(model="other-model"), audit_sink=sink
    )

    allowed.check(_decision_request())
    with pytest.raises(DecisionRouteDeniedError) as error:
        denied.check(_decision_request())

    assert error.value.reason_code == "no_route"
    first, second = sink.records
    assert first.payload["surface"] == "decisions"
    assert first.payload["task"] == "classify"
    assert first.payload["outcome"] == "allow"
    assert first.payload["provider_id"] == "local-decisions"
    assert second.payload["outcome"] == "deny"
    assert second.payload["reason_code"] == "no_route"
    _assert_value_free(sink.to_payload())
