"""Tests for the privacy gateway redaction proxy."""

from __future__ import annotations

import hashlib
import importlib
import json
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

import openmed
from openmed.core.audit_chain import AuditChain, AuditEventEntry, verify_chain
from openmed.core.schemas import PolicyReceipt, verify_policy_receipt
from openmed.processing.outputs import EntityPrediction, PredictionResult
from openmed.service import runtime as service_runtime
from openmed.service.app import create_app
from openmed.service.privacy_gateway import (
    HttpExternalLLMTransport,
    InMemoryReidentificationStore,
    PrivacyGateway,
    PrivacyGatewayAuditTrail,
    PrivacyGatewayEntity,
    PrivacyGatewayPolicy,
    PrivacyPolicyViolation,
    PrivacyReidentificationError,
    PrivacyTransportError,
    PrivacyTripwireViolation,
    build_placeholder_token,
    privacy_gateway_receipt,
    redact_text,
    reidentify_placeholders,
)
from openmed.service.receipts import receipt_content_digest
from openmed.service.signing_keys import KeyringIntegrityError, SigningKeyring


class FakeLoader:
    """Minimal service loader double for gateway endpoint tests."""

    def __init__(self, config: Any) -> None:
        self.config = config

    def resolve_model_name(self, model_name: str) -> str:
        return model_name

    def loaded_models(self) -> dict[str, dict[str, int]]:
        return {}


def _span(text: str, value: str) -> tuple[int, int]:
    start = text.index(value)
    return start, start + len(value)


def _entity(label: str, text: str, value: str, confidence: float = 0.99) -> dict:
    start, end = _span(text, value)
    return {
        "label": label,
        "start": start,
        "end": end,
        "confidence": confidence,
    }


def test_privacy_gateway_round_trip_redacts_before_transport_and_reidentifies():
    note = "Patient Maria Garcia called 555-0100."
    seen_prompts: list[str] = []

    def detector(text: str, **_: Any) -> list[dict[str, Any]]:
        return [
            _entity("NAME", text, "Maria Garcia"),
            _entity("PHONE", text, "555-0100"),
        ]

    def transport(redacted_text: str, **_: Any) -> str:
        seen_prompts.append(redacted_text)
        return f"Model echoed: {redacted_text}"

    gateway = PrivacyGateway(
        transport=transport,
        extractor=detector,
        tripwire_extractor=lambda *args, **kwargs: [],
    )

    result = gateway.complete(note)

    assert result.reidentified_text == f"Model echoed: {note}"
    assert seen_prompts
    assert "Maria Garcia" not in seen_prompts[0]
    assert "555-0100" not in seen_prompts[0]
    assert "<<OPENMED_PHI_NAME_" in seen_prompts[0]
    assert result.entity_counts == {"NAME": 1, "PHONE": 1}
    assert result.receipt.receipt_type == "privacy_gateway.completion"
    assert result.receipt.decision == "forwarded"
    assert result.receipt.signature is None
    assert result.receipt.issued_at is None
    assert gateway.audit_trail.verify() is True
    entry = gateway.audit_trail.records[-1]
    assert result.audit_record_hash == entry.entry_hash.removeprefix("sha256:")
    assert result.audit_verified is True
    assert "audit_verified" not in result.to_dict()
    assert "audit_record_hash" not in result.to_dict()
    assert PrivacyGatewayAuditTrail.verify_records(gateway.audit_trail.records)


def test_legacy_audit_records_require_complete_unchanged_links():
    rows = []
    previous = "0" * 64
    for status in ("blocked", "forwarded"):
        row = {"status": status, "previous_hash": previous}
        encoded = json.dumps(row, separators=(",", ":"), sort_keys=True)
        previous = hashlib.sha256(encoded.encode()).hexdigest()
        rows.append(dict(row, record_hash=previous))
    assert PrivacyGatewayAuditTrail.verify_records(rows)
    assert not PrivacyGatewayAuditTrail.verify_records(rows[1:])
    rows[0]["status"] = "forwarded"
    assert not PrivacyGatewayAuditTrail.verify_records(rows)


def test_privacy_gateway_low_confidence_fails_closed_and_forwards_nothing():
    note = "Patient Maria Garcia called."
    transport_calls = 0
    audit_trail = PrivacyGatewayAuditTrail()

    def detector(text: str, **_: Any) -> list[dict[str, Any]]:
        return [_entity("NAME", text, "Maria Garcia", confidence=0.42)]

    def transport(redacted_text: str, **_: Any) -> str:
        nonlocal transport_calls
        transport_calls += 1
        return redacted_text

    gateway = PrivacyGateway(
        transport=transport,
        extractor=detector,
        tripwire_extractor=lambda *args, **kwargs: [],
        audit_trail=audit_trail,
    )

    with pytest.raises(PrivacyPolicyViolation):
        gateway.complete(note, policy=PrivacyGatewayPolicy(min_confidence=0.9))

    assert transport_calls == 0
    assert audit_trail.records[-1].event_type == "privacy_gateway.blocked"
    assert audit_trail.records[-1].payload["reason_code"] == (
        "redaction_confidence_below_threshold"
    )


def test_placeholder_tokens_are_collision_free_across_100k_entities():
    entity_count = 100_000
    text = " ".join("x" for _ in range(entity_count))
    entities = [
        PrivacyGatewayEntity(
            label="NAME",
            start=index * 2,
            end=(index * 2) + 1,
            confidence=0.99,
        )
        for index in range(entity_count)
    ]

    session = redact_text(text, entities, request_id="stress-request")

    assert len(session.placeholder_map) == entity_count
    assert len(set(session.placeholder_map)) == entity_count
    assert len(set(session.placeholder_hashes)) == entity_count


def test_reidentifier_rejects_unknown_or_mangled_placeholders():
    known = build_placeholder_token("NAME", request_id="req-1", index=1)

    with pytest.raises(PrivacyReidentificationError):
        reidentify_placeholders(
            "Hello <<OPENMED_PHI_NAME_DEADBEEF_000001>>",
            {known: "Maria Garcia"},
        )

    with pytest.raises(PrivacyReidentificationError):
        reidentify_placeholders(
            "Hello OPENMED_PHI_NAME_DEADBEEF_000001",
            {known: "Maria Garcia"},
        )


def test_audit_trail_is_hash_chained_tamper_evident_and_phi_free():
    note = "Patient Maria Garcia called."
    audit_trail = PrivacyGatewayAuditTrail()

    def detector(text: str, **_: Any) -> list[dict[str, Any]]:
        return [_entity("NAME", text, "Maria Garcia")]

    gateway = PrivacyGateway(
        transport=lambda redacted_text, **_: f"Echo {redacted_text}",
        extractor=detector,
        tripwire_extractor=lambda *args, **kwargs: [],
        audit_trail=audit_trail,
    )

    result = gateway.complete(note)

    assert audit_trail.verify() is True
    tampered = audit_trail.chain.to_dict()
    tampered["entries"][0]["payload"]["entity_counts"] = {"NAME": 99}
    tampered_result = verify_chain(tampered)
    assert not tampered_result.valid and tampered_result.sequence == 0
    assert (
        audit_trail.contains_plaintext(
            [note, "Maria Garcia", result.external_response, result.reidentified_text]
        )
        is False
    )


def test_outbound_tripwire_blocks_residual_phi_before_transport():
    note = "Call 555-0100."
    transport_calls = 0

    def tripwire(text: str, **_: Any) -> list[dict[str, Any]]:
        return [_entity("PHONE", text, "555-0100")]

    def transport(redacted_text: str, **_: Any) -> str:
        nonlocal transport_calls
        transport_calls += 1
        return redacted_text

    gateway = PrivacyGateway(
        transport=transport,
        extractor=lambda *args, **kwargs: [],
        tripwire_extractor=tripwire,
    )

    with pytest.raises(PrivacyTripwireViolation):
        gateway.complete(note)

    assert transport_calls == 0


def test_privacy_gateway_service_route_uses_configured_transport(
    monkeypatch: pytest.MonkeyPatch,
):
    note = "Patient Maria Garcia called."
    seen_prompts: list[str] = []

    monkeypatch.setattr(service_runtime, "ModelLoader", FakeLoader)
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    monkeypatch.delenv("OPENMED_SERVICE_PRELOAD_MODELS", raising=False)
    monkeypatch.delenv("OPENMED_SERVICE_KEEP_ALIVE", raising=False)
    monkeypatch.delenv("OPENMED_SERVICE_MAX_RESIDENT_MODELS", raising=False)

    def fake_extract(text: str, **_: Any) -> PredictionResult:
        start, end = _span(text, "Maria Garcia")
        return PredictionResult(
            text=text,
            entities=[
                EntityPrediction(
                    text="Maria Garcia",
                    label="NAME",
                    confidence=0.99,
                    start=start,
                    end=end,
                )
            ],
            model_name="fixture-pii-model",
            timestamp=datetime.now().isoformat(),
        )

    def transport(redacted_text: str, **_: Any) -> str:
        seen_prompts.append(redacted_text)
        return f"Route echo: {redacted_text}"

    monkeypatch.setattr(openmed, "extract_pii", fake_extract)
    app = create_app()
    app.state.privacy_gateway_transport = transport
    app.state.privacy_gateway_audit_trail = PrivacyGatewayAuditTrail()
    app.state.privacy_gateway_store = InMemoryReidentificationStore()

    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/privacy-gateway/complete",
            json={"text": note, "confidence_threshold": 0.9},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["reidentified_text"] == f"Route echo: {note}"
    assert "Maria Garcia" not in seen_prompts[0]
    chain = app.state.privacy_gateway_audit_trail.chain
    # 5.0: the receipt's audit_record digest is the unified-chain entry hash
    # that replaced the 4.x ``audit`` member.
    assert "audit" not in payload
    assert payload["receipt"]["digests"]["audit_record"] == chain.head_hash
    assert chain.verify().valid is True
    assert chain.event_entries[-1].event_type == "privacy_gateway.forwarded"


# --- Policy receipts on forwarded requests (#5110) -------------------------

RECEIPT_SECRET = b"synthetic-gateway-receipt-key-5110"
RECEIPT_KEY_ID = "gateway-receipts-test"
GATEWAY_NOTE = "Patient Zed Quill-5110 called 555-0142 about the visit."
GATEWAY_VALUES = ("Zed Quill-5110", "555-0142")


def _gateway_detector(text: str, **_: Any) -> list[dict[str, Any]]:
    return [
        _entity("NAME", text, "Zed Quill-5110"),
        _entity("PHONE", text, "555-0142"),
    ]


def _assert_receipt_is_value_free(receipt: Any, payload: dict[str, Any]) -> None:
    rendered = json.dumps(receipt)
    for value in (
        GATEWAY_NOTE,
        *GATEWAY_VALUES,
        payload["redacted_prompt"],
        payload["external_response"],
        payload["reidentified_text"],
        "OPENMED_PHI",
        *payload["placeholder_hashes"],
    ):
        assert value not in rendered


def test_forwarded_request_receipt_records_policy_counts_and_digests() -> None:
    audit_trail = PrivacyGatewayAuditTrail()
    gateway = PrivacyGateway(
        transport=lambda redacted_text, **_: f"Summary of {redacted_text}",
        extractor=_gateway_detector,
        tripwire_extractor=lambda *args, **kwargs: [],
        audit_trail=audit_trail,
    )
    policy = PrivacyGatewayPolicy(
        name="strict", disallowed_entity_categories=frozenset({"ssn"})
    )

    result = gateway.complete(GATEWAY_NOTE, policy=policy, model_name="fixture-pii")
    receipt = result.receipt.to_dict()

    assert receipt["source_schema"] == "openmed.service.privacy_gateway.v1"
    assert receipt["policy"]["policy_id"] == "strict"
    assert receipt["policy"]["digest"].startswith("sha256:")
    assert receipt["counts"] == {
        "entities": 2,
        "entities.NAME": 1,
        "entities.PHONE": 1,
        "placeholders": 2,
        "response_placeholders": 2,
        "tripwire_residual_entities": 0,
    }
    assert receipt["flags"] == {"placeholders_validated": True, "tripwire_clear": True}
    assert receipt["labels"] == {"transport": "function"}
    assert receipt["digests"]["detector"] == (
        "sha256:" + hashlib.sha256(b"fixture-pii").hexdigest()
    )
    assert receipt["digests"]["audit_record"] == audit_trail.records[-1].entry_hash
    assert set(receipt["digests"]) == {"audit_record", "detector", "placeholders"}
    _assert_receipt_is_value_free(receipt, result.to_dict())
    assert "audit" not in result.to_dict()

    other = PrivacyGatewayPolicy(name="strict", min_confidence=0.95)
    changed = gateway.complete(GATEWAY_NOTE, policy=other, model_name="fixture-pii")
    assert changed.receipt.policy.digest != result.receipt.policy.digest


def test_receipt_names_a_free_form_policy_custom_and_hashes_the_endpoint() -> None:
    transport = HttpExternalLLMTransport(endpoint="https://llm.example.invalid/v1")
    receipt = privacy_gateway_receipt(
        policy=PrivacyGatewayPolicy(name="Ward 7 Policy"),
        detector="fixture-pii",
        transport=transport.audit_metadata(),
        entity_counts={},
        placeholder_hashes=(),
        response_placeholder_count=0,
    )

    assert receipt.policy.policy_id == "custom"
    assert receipt.labels == {"transport": "http"}
    assert receipt.digests["transport_endpoint"] == (
        "sha256:" + hashlib.sha256(b"https://llm.example.invalid/v1").hexdigest()
    )
    assert "audit_record" not in receipt.digests
    assert "Ward" not in receipt.to_json()
    assert "example.invalid" not in receipt.to_json()


def test_with_receipt_refuses_a_receipt_of_another_type() -> None:
    gateway = PrivacyGateway(
        transport=lambda redacted_text, **_: redacted_text,
        extractor=_gateway_detector,
        tripwire_extractor=lambda *args, **kwargs: [],
    )
    result = gateway.complete(GATEWAY_NOTE)

    with pytest.raises(ValueError, match="privacy-gateway"):
        result.with_receipt(PolicyReceipt(receipt_type="decision", decision="success"))


def _gateway_app(
    monkeypatch: pytest.MonkeyPatch,
    transport: Any,
    **app_kwargs: Any,
) -> tuple[Any, PrivacyGatewayAuditTrail]:
    monkeypatch.setattr(service_runtime, "ModelLoader", FakeLoader)
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    for name in (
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
        entities = []
        for label, value in (("NAME", "Zed Quill-5110"), ("PHONE", "555-0142")):
            if value in text:
                start, end = _span(text, value)
                entities.append(
                    EntityPrediction(
                        text=value, label=label, confidence=0.99, start=start, end=end
                    )
                )
        return PredictionResult(
            text=text,
            entities=entities,
            model_name="fixture-pii-model",
            timestamp=datetime.now().isoformat(),
        )

    monkeypatch.setattr(openmed, "extract_pii", fake_extract)
    app = create_app(**app_kwargs)
    audit_trail = PrivacyGatewayAuditTrail()
    app.state.privacy_gateway_transport = transport
    app.state.privacy_gateway_audit_trail = audit_trail
    app.state.privacy_gateway_store = InMemoryReidentificationStore()
    return app, audit_trail


def test_route_returns_a_signed_receipt_that_verifies_outside_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, audit_trail = _gateway_app(
        monkeypatch,
        lambda redacted_text, **_: f"Summary of {redacted_text}",
        receipt_signing_keyring=SigningKeyring.single(
            RECEIPT_SECRET, key_id=RECEIPT_KEY_ID
        ),
    )

    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/privacy-gateway/complete",
            json={"text": GATEWAY_NOTE, "confidence_threshold": 0.9},
        )

    assert response.status_code == 200
    payload = response.json()
    assert "audit" not in payload
    assert payload["reidentified_text"] == f"Summary of {GATEWAY_NOTE}"
    # Only the response text and the key are needed to verify the receipt.
    wire = json.dumps(payload["receipt"])
    outcome = verify_policy_receipt(wire, RECEIPT_SECRET, key_id=RECEIPT_KEY_ID)
    assert outcome.valid is True
    receipt = payload["receipt"]
    assert receipt["issued_at"].endswith("Z")
    assert receipt["signature"]["key_id"] == RECEIPT_KEY_ID
    assert receipt["digests"]["redacted_prompt"] == receipt_content_digest(
        RECEIPT_SECRET, "redacted_prompt", payload["redacted_prompt"]
    )
    assert receipt["digests"]["external_response"] == receipt_content_digest(
        RECEIPT_SECRET, "external_response", payload["external_response"]
    )
    assert receipt["digests"]["audit_record"] == audit_trail.records[-1].entry_hash
    _assert_receipt_is_value_free(receipt, payload)
    tampered = {**receipt, "counts": {**receipt["counts"], "entities": 0}}
    assert verify_policy_receipt(tampered, RECEIPT_SECRET).reason_code == (
        "signature_mismatch"
    )


def test_route_without_a_key_returns_an_unsigned_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, _ = _gateway_app(monkeypatch, lambda redacted_text, **_: redacted_text)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        payload = client.post(
            "/privacy-gateway/complete", json={"text": GATEWAY_NOTE}
        ).json()

    receipt = payload["receipt"]
    assert receipt["signature"] is None
    assert {"redacted_prompt", "external_response"}.isdisjoint(receipt["digests"])
    assert verify_policy_receipt(receipt, RECEIPT_SECRET).reason_code == (
        "receipt_unsigned"
    )


def test_tripwire_block_returns_no_receipt_and_is_still_audited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport_calls: list[str] = []

    def transport(redacted_text: str, **_: Any) -> str:
        transport_calls.append(redacted_text)
        return redacted_text

    app, audit_trail = _gateway_app(
        monkeypatch,
        transport,
        receipt_signing_keyring=SigningKeyring.single(
            RECEIPT_SECRET, key_id=RECEIPT_KEY_ID
        ),
    )
    module = importlib.import_module("openmed.service.privacy_gateway")
    monkeypatch.setattr(
        module,
        "safety_sweep_tripwire",
        lambda text, **_: [{"label": "PHONE", "start": 0, "end": 4, "score": 1.0}],
    )

    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/privacy-gateway/complete", json={"text": GATEWAY_NOTE})

    assert response.status_code == 400
    body = response.json()
    assert "receipt" not in body
    assert body["error"]["details"]["reason"] == "outbound_tripwire_detected"
    assert transport_calls == []
    record = audit_trail.records[-1]
    assert record.event_type == "privacy_gateway.blocked"
    assert record.payload["reason_code"] == "outbound_tripwire_detected"
    assert record.payload["residual_counts"] == {"PHONE": 1}
    assert audit_trail.verify() is True
    for value in GATEWAY_VALUES:
        assert value not in response.text


def test_unusable_receipt_key_fails_closed_before_egress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport_calls: list[str] = []

    class BrokenResolver:
        def current(self) -> Any:
            raise KeyringIntegrityError("keyring_unreadable")

    def transport(redacted_text: str, **_: Any) -> str:
        transport_calls.append(redacted_text)
        return redacted_text

    app, audit_trail = _gateway_app(
        monkeypatch, transport, receipt_signing_keyring=BrokenResolver()
    )

    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/privacy-gateway/complete", json={"text": GATEWAY_NOTE})

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert transport_calls == []
    assert audit_trail.records == ()
    for value in GATEWAY_VALUES:
        assert value not in response.text


def test_openapi_documents_the_gateway_receipt_instead_of_the_audit_hash() -> None:
    operation = create_app().openapi()["paths"]["/privacy-gateway/complete"]["post"]
    schema = operation["responses"]["200"]["content"]["application/json"]["schema"]

    assert "audit" not in schema["properties"]
    assert "receipt" in schema["required"]
    assert schema["properties"]["receipt"]["type"] == "object"
    assert "signature" in schema["properties"]["receipt"]["required"]


def _gateway(
    chain: AuditChain, transport: Any, *, confidence: float = 0.99
) -> PrivacyGateway:
    def detector(text: str, **_: Any) -> list[dict[str, Any]]:
        return [_entity("NAME", text, "Maria Garcia", confidence=confidence)]

    return PrivacyGateway(
        transport=transport,
        extractor=detector,
        tripwire_extractor=lambda *args, **kwargs: [],
        audit_trail=PrivacyGatewayAuditTrail(chain),
    )


def test_each_gateway_outcome_appends_one_event_on_the_unified_chain(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    from openmed.cli import main_module

    note = "Patient Maria Garcia called."
    chain = AuditChain()

    def failing_transport(*_: Any, **__: Any) -> str:
        raise PrivacyTransportError(
            "synthetic outage", reason_code="transport_unavailable"
        )

    result = _gateway(chain, lambda text, **_: f"Echo {text}").complete(
        note, request_id="req-forwarded-1"
    )
    assert len(chain.entries) == 1
    with pytest.raises(PrivacyPolicyViolation):
        _gateway(chain, lambda text, **_: text, confidence=0.1).complete(
            note, request_id="req-blocked-1"
        )
    assert len(chain.entries) == 2
    with pytest.raises(PrivacyTransportError):
        _gateway(chain, failing_transport).complete(note, request_id="req-error-1")
    assert len(chain.entries) == 3

    entries = chain.event_entries
    assert all(isinstance(entry, AuditEventEntry) for entry in entries)
    assert [entry.event_type for entry in entries] == [
        "privacy_gateway.forwarded",
        "privacy_gateway.blocked",
        "privacy_gateway.transport_error",
    ]
    assert result.receipt.digests["audit_record"] == entries[0].entry_hash
    assert [entry.payload["reason_code"] for entry in entries] == [
        None,
        "redaction_confidence_below_threshold",
        "transport_unavailable",
    ]
    forwarded = entries[0].payload
    assert forwarded["request_id"] == "req-forwarded-1"
    assert forwarded["entity_counts"] == {"NAME": 1}
    assert all(item.startswith("sha256:") for item in forwarded["placeholder_hashes"])
    assert forwarded["policy_name"] == "strict"

    path = chain.write(tmp_path / "chain.json")
    serialized = path.read_text(encoding="utf-8")
    for value in (note, "Maria Garcia", "synthetic outage", result.external_response):
        assert value not in serialized
    assert main_module.main(["audit", "verify-chain", str(path)]) == 0
    assert "Event entries: 3" in capsys.readouterr().out


def test_gateway_records_unsafe_policy_names_and_request_ids_by_digest_only():
    chain = AuditChain()
    gateway = _gateway(chain, lambda text, **_: f"Echo {text}")

    gateway.complete(
        "Patient Maria Garcia called.",
        policy=PrivacyGatewayPolicy(name="Maria Garcia policy"),
        request_id="-leading-dash",
    )

    payload = chain.event_entries[0].payload
    assert "policy_name" not in payload and "request_id" not in payload
    assert payload["policy_hash"].startswith("sha256:")
    assert payload["request_id_hash"].startswith("sha256:")
    assert "Maria Garcia" not in chain.to_json()
    assert chain.verify()


def test_gateway_trail_rejects_foreign_chains():
    with pytest.raises(TypeError):
        PrivacyGatewayAuditTrail(object())  # type: ignore[arg-type]
