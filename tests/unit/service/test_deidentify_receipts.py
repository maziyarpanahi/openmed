"""Policy receipts on every REST de-identification response (5.0 default)."""

from __future__ import annotations

import importlib
import json
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

import openmed
from openmed.core.deidentification_receipt import receipt_content_digest
from openmed.core.pii import DeidentificationResult, PIIEntity
from openmed.core.schemas import verify_policy_receipt
from openmed.core.streaming import StreamingDeidentificationEvent
from openmed.service import runtime as service_runtime
from openmed.service.app import create_app
from openmed.service.receipts import (
    RECEIPT_SIGNING_KEY_ID_ENV_VAR,
    RECEIPT_SIGNING_KEYRING_FILE_ENV_VAR,
    RECEIPT_SIGNING_SECRET_ENV_VAR,
    RECEIPT_SIGNING_SECRET_FILE_ENV_VAR,
)
from openmed.service.signing_keys import KeyringIntegrityError, SigningKeyring

LOOPBACK_BASE_URL = "http://127.0.0.1"
SECRET = b"synthetic-receipt-signing-secret-5108"
KEY_ID = "receipts-5108"
SYNTHETIC_NAME = "Quorra Synthfield"
SYNTHETIC_PHONE = "555-0142"
SOURCE_TEXT = f"Patient {SYNTHETIC_NAME} called from {SYNTHETIC_PHONE}."
OUTPUT_TEXT = "Patient [NAME] called from [PHONE]."
IDENTIFIERS = (SYNTHETIC_NAME, "Quorra", "Synthfield", SYNTHETIC_PHONE, SOURCE_TEXT)


class _FakeLoader:
    def __init__(self, config: Any) -> None:
        self.config = config

    def resolve_model_name(self, model_name: str) -> str:
        return model_name

    def loaded_models(self) -> dict[str, Any]:
        return {}

    def unload_model(self, model_name: str) -> dict[str, Any]:
        return {"model_name": model_name, "models": 0, "tokenizers": 0, "pipelines": 0}

    def unload_all_models(self) -> dict[str, int]:
        return {"models": 0, "tokenizers": 0, "pipelines": 0}


@pytest.fixture(autouse=True)
def _service(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    monkeypatch.setenv("OPENMED_SERVICE_SECURITY_PROFILE", "dev")
    for name in (
        "OPENMED_SERVICE_PRELOAD_MODELS",
        "OPENMED_SERVICE_KEEP_ALIVE",
        "OPENMED_SERVICE_BATCHING_ENABLED",
        "OPENMED_SERVICE_COALESCING_ENABLED",
        "OPENMED_SERVICE_CORS_ORIGINS",
        "OPENMED_SERVICE_TRUSTED_HOSTS",
        RECEIPT_SIGNING_KEYRING_FILE_ENV_VAR,
        RECEIPT_SIGNING_SECRET_ENV_VAR,
        RECEIPT_SIGNING_SECRET_FILE_ENV_VAR,
        RECEIPT_SIGNING_KEY_ID_ENV_VAR,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(service_runtime, "ModelLoader", _FakeLoader)


def _result(**kwargs: Any) -> DeidentificationResult:
    entities = [
        PIIEntity(
            text=SYNTHETIC_NAME,
            label="NAME",
            confidence=0.98,
            start=8,
            end=8 + len(SYNTHETIC_NAME),
            entity_type="NAME",
            redacted_text="[NAME]",
            original_text=SYNTHETIC_NAME,
            canonical_label="PERSON",
            action="mask",
        ),
        PIIEntity(
            text=SYNTHETIC_PHONE,
            label="PHONE",
            confidence=0.97,
            start=SOURCE_TEXT.index(SYNTHETIC_PHONE),
            end=SOURCE_TEXT.index(SYNTHETIC_PHONE) + len(SYNTHETIC_PHONE),
            entity_type="PHONE",
            redacted_text="[PHONE]",
            original_text=SYNTHETIC_PHONE,
            canonical_label="PHONE",
            action="mask",
        ),
    ]
    return DeidentificationResult(
        original_text=SOURCE_TEXT,
        deidentified_text=OUTPUT_TEXT,
        pii_entities=entities,
        method="mask",
        timestamp=datetime(2026, 12, 1, 12, 0, 0),
        **kwargs,
    )


def _client(**kwargs: Any) -> TestClient:
    return TestClient(
        create_app(**kwargs),
        base_url=LOOPBACK_BASE_URL,
        raise_server_exceptions=False,
    )


def _signed_client() -> TestClient:
    return _client(receipt_signing_keyring=SigningKeyring.single(SECRET, key_id=KEY_ID))


def _assert_value_free(receipt: dict[str, Any]) -> None:
    serialized = json.dumps(receipt)
    for value in (*IDENTIFIERS, "[NAME]", "[PHONE]", OUTPUT_TEXT):
        assert value not in serialized


def test_every_deidentify_response_carries_a_verified_receipt(monkeypatch):
    library = _result()
    monkeypatch.setattr(openmed, "deidentify", lambda *args, **kwargs: library)

    with _signed_client() as client:
        response = client.post(
            "/pii/deidentify", json={"text": SOURCE_TEXT, "method": "mask"}
        )

    assert response.status_code == 200
    # The receipt-free shape and its announcement are gone.
    for header in ("deprecation", "link", "preference-applied"):
        assert header not in response.headers
    assert response.headers["cache-control"] == "no-store"
    receipt = response.json()["receipt"]

    verification = verify_policy_receipt(receipt, SECRET, key_id=KEY_ID)
    assert verification.valid and verification.reason_code == "verified"
    assert receipt["receipt_type"] == "deidentification"
    assert receipt["decision"] == "completed"
    assert receipt["source_schema"] == "openmed.deidentification_result.v1"
    assert receipt["counts"] == {
        "entities": 2,
        "entities.PERSON": 1,
        "entities.PHONE": 1,
        "actions.mask": 2,
    }
    assert receipt["labels"]["method"] == "mask"
    assert receipt["flags"]["mapping_returned"] is False
    assert receipt["digests"] == {
        "input_text": receipt_content_digest(SECRET, "input_text", SOURCE_TEXT),
        "output_text": receipt_content_digest(SECRET, "output_text", OUTPUT_TEXT),
    }
    _assert_value_free(receipt)

    # Negative controls: a tampered count or another key fails verification.
    tampered = {**receipt, "counts": {**receipt["counts"], "entities": 1}}
    assert verify_policy_receipt(tampered, SECRET).reason_code == "signature_mismatch"
    assert verify_policy_receipt(receipt, b"wrong-key").reason_code == (
        "signature_mismatch"
    )


def test_rest_receipt_is_the_library_receipt_rekeyed(monkeypatch):
    library = _result()
    monkeypatch.setattr(openmed, "deidentify", lambda *args, **kwargs: library)

    with _signed_client() as client:
        body = client.post("/pii/deidentify", json={"text": SOURCE_TEXT}).json()

    rest = body["receipt"]
    python = library.receipt.to_dict()
    ignored = {"digests", "issued_at", "signature"}
    assert {key: value for key, value in rest.items() if key not in ignored} == {
        key: value for key, value in python.items() if key not in ignored
    }


def test_mapping_flag_follows_the_response_body(monkeypatch):
    library = _result(mapping={"[NAME]": SYNTHETIC_NAME})
    monkeypatch.setattr(openmed, "deidentify", lambda *args, **kwargs: library)

    with _signed_client() as client:
        body = client.post(
            "/pii/deidentify", json={"text": SOURCE_TEXT, "keep_mapping": True}
        ).json()

    assert body["mapping"] == {"[NAME]": SYNTHETIC_NAME}
    assert body["receipt"]["flags"]["mapping_returned"] is True
    assert verify_policy_receipt(body["receipt"], SECRET).valid
    _assert_value_free(body["receipt"])


@pytest.mark.parametrize(
    ("params", "headers", "applied"),
    [
        ({}, {"Prefer": "return=receipt"}, "return=receipt"),
        ({}, {"Prefer": 'return="receipt"'}, "return=receipt"),
        ({"include_receipt": "true"}, {}, None),
        ({"include_receipt": "false"}, {}, None),
        ({}, {"Prefer": "return=minimal"}, None),
    ],
    ids=["prefer", "prefer-quoted", "flag-on", "flag-off", "other-preference"],
)
def test_the_4_3_opt_in_is_accepted_as_a_no_op(monkeypatch, params, headers, applied):
    monkeypatch.setattr(openmed, "deidentify", lambda *args, **kwargs: _result())

    with _signed_client() as client:
        plain = client.post("/pii/deidentify", json={"text": SOURCE_TEXT})
        opted = client.post(
            "/pii/deidentify",
            json={"text": SOURCE_TEXT},
            params=params,
            headers=headers,
        )

    assert opted.status_code == plain.status_code == 200
    assert opted.headers.get("preference-applied") == applied
    assert "deprecation" not in opted.headers

    def _shape(body: dict[str, Any]) -> dict[str, Any]:
        receipt = body["receipt"]
        return {
            **body,
            "receipt": {
                key: value
                for key, value in receipt.items()
                if key not in {"issued_at", "signature"}
            },
        }

    assert _shape(opted.json()) == _shape(plain.json())


def test_receipt_is_unsigned_without_a_key(monkeypatch):
    monkeypatch.setattr(openmed, "deidentify", lambda *args, **kwargs: _result())

    with _client() as client:
        receipt = client.post("/pii/deidentify", json={"text": SOURCE_TEXT}).json()[
            "receipt"
        ]

    assert receipt["signature"] is None
    assert receipt["digests"] == {}
    assert verify_policy_receipt(receipt, SECRET).reason_code == "receipt_unsigned"


def test_body_without_a_library_receipt_still_gets_one(monkeypatch):
    module = importlib.import_module("openmed.service.app")

    async def bare_body(request, endpoint, payload, operation, **kwargs):
        return {
            "deidentified_text": OUTPUT_TEXT,
            "pii_entities": [
                {"text": SYNTHETIC_NAME, "canonical_label": "PERSON"},
                {"text": SYNTHETIC_PHONE, "canonical_label": "not-canonical"},
            ],
            "method": "mask",
        }

    monkeypatch.setattr(module, "_run_maybe_coalesced", bare_body)
    with _signed_client() as client:
        receipt = client.post("/pii/deidentify", json={"text": SOURCE_TEXT}).json()[
            "receipt"
        ]

    assert verify_policy_receipt(receipt, SECRET).valid
    assert receipt["counts"]["entities.unmapped"] == 1
    _assert_value_free(receipt)


def test_malformed_embedded_receipt_is_rebuilt_from_the_body(monkeypatch):
    module = importlib.import_module("openmed.service.app")

    async def odd_body(request, endpoint, payload, operation, **kwargs):
        return {
            "deidentified_text": OUTPUT_TEXT,
            "pii_entities": [{"canonical_label": "PERSON"}],
            "method": "mask",
            "receipt": {"receipt_type": "Not A Token"},
        }

    monkeypatch.setattr(module, "_run_maybe_coalesced", odd_body)
    with _signed_client() as client:
        receipt = client.post("/pii/deidentify", json={"text": SOURCE_TEXT}).json()[
            "receipt"
        ]

    assert verify_policy_receipt(receipt, SECRET).valid
    assert receipt["receipt_type"] == "deidentification"
    assert receipt["counts"]["entities.PERSON"] == 1


def test_unavailable_receipt_key_fails_before_inference(monkeypatch):
    calls: list[int] = []

    def counting(*args: Any, **kwargs: Any) -> DeidentificationResult:
        calls.append(1)
        return _result()

    class BrokenResolver:
        def current(self):
            raise KeyringIntegrityError("keyring_unreadable")

    monkeypatch.setattr(openmed, "deidentify", counting)
    with _client(receipt_signing_keyring=BrokenResolver()) as client:
        response = client.post("/pii/deidentify", json={"text": SOURCE_TEXT})
        stream = client.post("/pii/deidentify/stream", json={"text": SOURCE_TEXT})

    for failed in (response, stream):
        assert failed.status_code == 500
        assert failed.json()["error"]["code"] == "internal_error"
        assert SYNTHETIC_NAME not in failed.text
    assert calls == []


def _stream(client: TestClient, payload: dict[str, Any]) -> list[dict[str, Any]]:
    with client.stream("POST", "/pii/deidentify/stream", json=payload) as response:
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        return [json.loads(line) for line in response.iter_lines() if line]


def test_stream_ends_with_one_signed_receipt(monkeypatch):
    name_start = SOURCE_TEXT.index(SYNTHETIC_NAME)
    spans = (
        {
            "start": name_start,
            "end": name_start + len(SYNTHETIC_NAME),
            "entity_type": "NAME",
            "canonical_label": "PERSON",
            "action": "mask",
        },
    )

    def core(*args: Any, **kwargs: Any):
        yield StreamingDeidentificationEvent(redacted_text="Patient [NAME] ")
        yield StreamingDeidentificationEvent(redacted_text="called.")
        yield StreamingDeidentificationEvent(
            redacted_text="", final=True, spans=spans, audit_record={"span_count": 1}
        )

    monkeypatch.setattr("openmed.service.streaming.deidentify_stream", core)
    with _signed_client() as client:
        events = _stream(
            client,
            {"text": SOURCE_TEXT, "chunk_size": 8, "policy": "hipaa_safe_harbor"},
        )

    assert [event["type"] for event in events] == [
        "chunk",
        "chunk",
        "final",
        "receipt",
    ]
    receipt = events[-1]["receipt"]
    assert verify_policy_receipt(receipt, SECRET, key_id=KEY_ID).valid
    assert receipt["source_schema"] == "openmed.deidentification_stream.v1"
    assert receipt["decision"] == "completed"
    assert receipt["reason_codes"] == []
    assert receipt["counts"] == {
        "actions.mask": 1,
        "chunks": 2,
        "documents": 1,
        "entities": 1,
        "entities.PERSON": 1,
    }
    assert receipt["policy"]["policy_id"] == "hipaa_safe_harbor"
    assert receipt["digests"] == {
        "input_text": receipt_content_digest(SECRET, "input_text", SOURCE_TEXT),
        "output_text": receipt_content_digest(
            SECRET, "output_text", "Patient [NAME] called."
        ),
    }
    _assert_value_free(receipt)


def test_stream_receipt_after_a_partial_failure_counts_no_document(monkeypatch):
    def failing(*args: Any, **kwargs: Any):
        yield StreamingDeidentificationEvent(redacted_text="Patient [NAME] ")
        raise RuntimeError(f"backend failed on {SYNTHETIC_NAME}")

    monkeypatch.setattr("openmed.service.streaming.deidentify_stream", failing)
    with _signed_client() as client:
        events = _stream(client, {"text": SOURCE_TEXT, "chunk_size": 8})

    assert [event["type"] for event in events] == ["chunk", "error", "receipt"]
    assert events[1]["error"]["code"] == "internal_error"
    receipt = events[-1]["receipt"]
    assert verify_policy_receipt(receipt, SECRET).valid
    assert receipt["decision"] == "failed"
    assert receipt["reason_codes"] == ["internal_error"]
    assert receipt["counts"] == {"chunks": 1, "documents": 0, "entities": 0}
    # No output digest for a document that never completed.
    assert set(receipt["digests"]) == {"input_text"}
    assert "mapping_returned" in receipt["flags"]
    assert receipt["flags"]["mapping_returned"] is False
    _assert_value_free(receipt)
    assert SYNTHETIC_NAME not in json.dumps(events)


def test_stream_receipt_is_unsigned_without_a_key(monkeypatch):
    def core(*args: Any, **kwargs: Any):
        yield StreamingDeidentificationEvent(redacted_text="safe output")
        yield StreamingDeidentificationEvent(redacted_text="", final=True)

    monkeypatch.setattr("openmed.service.streaming.deidentify_stream", core)
    with _client() as client:
        events = _stream(client, {"text": "synthetic input", "chunk_size": 4})

    receipt = events[-1]["receipt"]
    assert receipt["signature"] is None
    assert receipt["digests"] == {}
    assert verify_policy_receipt(receipt, SECRET).reason_code == "receipt_unsigned"


def test_openapi_documents_the_receipt_as_required():
    spec = create_app().openapi()
    operation = spec["paths"]["/pii/deidentify"]["post"]
    ok = operation["responses"]["200"]
    assert set(ok["headers"]) == {"Preference-Applied"}
    schema = ok["content"]["application/json"]["schema"]
    assert schema["required"] == ["receipt"]
    receipt = schema["properties"]["receipt"]
    assert receipt["type"] == "object"
    assert "signature" in receipt["required"]
    assert "$ref" not in json.dumps(receipt)

    parameters = {item["name"]: item for item in operation["parameters"]}
    flag = parameters["include_receipt"]
    assert flag["deprecated"] is True
    assert flag["required"] is False
