"""Policy receipts on the gRPC Deidentify and StreamDeidentify RPCs (#5165)."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import grpc
import pytest
from fastapi.testclient import TestClient

import openmed
from openmed.core.pii import DeidentificationResult, PIIEntity
from openmed.core.schemas import PolicyReceipt, verify_policy_receipt
from openmed.core.schemas.evidence_ref import EvidenceRef
from openmed.core.schemas.policy_receipt import ReceiptPolicy
from openmed.core.streaming import StreamingDeidentificationEvent
from openmed.service import runtime as service_runtime
from openmed.service.api_compatibility import (
    DEFAULT_PROTO_BASELINE_PATH,
    check_grpc_compatibility,
)
from openmed.service.app import create_app
from openmed.service.grpc_server import (
    create_grpc_server,
    policy_receipt_message,
    policy_receipt_to_dict,
)
from openmed.service.proto.generated import openmed_pb2, openmed_pb2_grpc
from openmed.service.receipts import (
    RECEIPT_SIGNING_KEY_ID_ENV_VAR,
    RECEIPT_SIGNING_KEYRING_FILE_ENV_VAR,
    RECEIPT_SIGNING_SECRET_ENV_VAR,
    RECEIPT_SIGNING_SECRET_FILE_ENV_VAR,
)
from openmed.service.signing_keys import KeyringIntegrityError, SigningKeyring

SECRET = b"synthetic-receipt-signing-secret-5165"
KEY_ID = "receipts-5165"
SYNTHETIC_NAME = "Quorra Synthfield"
SOURCE_TEXT = f"Patient {SYNTHETIC_NAME} visited cardiology."
OUTPUT_TEXT = "Patient [NAME] visited cardiology."
CHUNKS = ("Patient Quorra ", "Synthfield visited cardiology.")
FRAGMENTS = ("Patient [NAME] ", "visited cardiology.")
VOLATILE = ("issued_at", "signature")


class _FakeLoader:
    def __init__(self, config: Any) -> None:
        self.config = config

    def resolve_model_name(self, model_name: str) -> str:
        return model_name

    def create_pipeline(self, model_name: str, **kwargs: Any) -> object:
        return object()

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
        "OPENMED_SERVICE_MAX_RESIDENT_MODELS",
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


def _keyring() -> SigningKeyring:
    return SigningKeyring.single(SECRET, key_id=KEY_ID)


def _result() -> DeidentificationResult:
    start = SOURCE_TEXT.index(SYNTHETIC_NAME)
    entity = PIIEntity(
        text=SYNTHETIC_NAME,
        label="NAME",
        confidence=0.98,
        start=start,
        end=start + len(SYNTHETIC_NAME),
        entity_type="NAME",
        redacted_text="[NAME]",
        canonical_label="PERSON",
        action="mask",
    )
    return DeidentificationResult(
        original_text=SOURCE_TEXT,
        deidentified_text=OUTPUT_TEXT,
        pii_entities=[entity],
        method="mask",
        timestamp=datetime(2026, 12, 1, 12, 0, 0),
    )


def _core_stream(*args: Any, **kwargs: Any):
    for fragment in FRAGMENTS:
        yield StreamingDeidentificationEvent(redacted_text=fragment)
    start = SOURCE_TEXT.index(SYNTHETIC_NAME)
    span = {
        "start": start,
        "end": start + len(SYNTHETIC_NAME),
        "entity_type": "NAME",
        "canonical_label": "PERSON",
        "action": "mask",
    }
    yield StreamingDeidentificationEvent(
        redacted_text="", final=True, spans=(span,), audit_record={"span_count": 1}
    )


class _Grpc:
    def __init__(self, **kwargs: Any) -> None:
        runtime = service_runtime.ServiceRuntime.from_env()
        self.server = create_grpc_server(runtime=runtime, max_workers=2, **kwargs)
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        self.stub = openmed_pb2_grpc.OpenMedServiceStub(self.channel)

    def __enter__(self) -> Any:
        return self.stub

    def __exit__(self, *exc: Any) -> None:
        self.channel.close()
        self.server.stop(0).wait()


def _rest() -> TestClient:
    return TestClient(
        create_app(receipt_signing_keyring=_keyring()),
        base_url="http://127.0.0.1",
        raise_server_exceptions=False,
    )


def _stable(receipt: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in receipt.items() if key not in VOLATILE}


def _assert_value_free(receipt: dict[str, Any]) -> None:
    serialized = json.dumps(receipt)
    for value in (SYNTHETIC_NAME, "Quorra", "Synthfield", SOURCE_TEXT, "[NAME]"):
        assert value not in serialized


def test_unary_receipt_matches_rest_after_normalization(monkeypatch):
    monkeypatch.setattr(openmed, "deidentify", lambda *args, **kwargs: _result())

    with _rest() as client:
        rest = client.post(
            "/pii/deidentify",
            json={"text": SOURCE_TEXT, "method": "mask", "lang": "en"},
        ).json()["receipt"]
    with _Grpc(receipt_signing_keyring=_keyring()) as stub:
        response = stub.Deidentify(
            openmed_pb2.DeidentifyRequest(text=SOURCE_TEXT, method="mask", lang="en"),
            timeout=10,
        )

    assert response.HasField("receipt")
    receipt = policy_receipt_to_dict(response.receipt)
    assert _stable(receipt) == _stable(rest)
    assert receipt["signature"]["key_id"] == rest["signature"]["key_id"] == KEY_ID
    verification = verify_policy_receipt(receipt, SECRET, key_id=KEY_ID)
    assert verification.valid and verification.reason_code == "verified"
    tampered = {**receipt, "counts": {**receipt["counts"], "entities": 9}}
    assert verify_policy_receipt(tampered, SECRET).reason_code == "signature_mismatch"
    _assert_value_free(receipt)


def test_stream_receipt_arrives_once_on_the_final_message(monkeypatch):
    monkeypatch.setattr("openmed.service.grpc_server.deidentify_stream", _core_stream)
    monkeypatch.setattr("openmed.service.streaming.deidentify_stream", _core_stream)

    with _Grpc(receipt_signing_keyring=_keyring()) as stub:
        messages = list(
            stub.StreamDeidentify(
                openmed_pb2.DeidentifyStreamRequest(
                    request=openmed_pb2.DeidentifyRequest(method="mask", lang="en"),
                    chunks=list(CHUNKS),
                    max_buffer=128,
                ),
                timeout=10,
            )
        )
    with _rest() as client:
        with client.stream(
            "POST",
            "/pii/deidentify/stream",
            json={
                "text": "".join(CHUNKS),
                "method": "mask",
                "lang": "en",
                "chunk_size": 16,
            },
        ) as response:
            events = [json.loads(line) for line in response.iter_lines() if line]

    assert [message.HasField("receipt") for message in messages] == [
        False,
        False,
        True,
    ]
    assert messages[-1].final is True
    receipt = policy_receipt_to_dict(messages[-1].receipt)
    assert verify_policy_receipt(receipt, SECRET, key_id=KEY_ID).valid
    assert receipt["source_schema"] == "openmed.deidentification_stream.v1"
    assert receipt["counts"] == {
        "actions.mask": 1,
        "chunks": 2,
        "documents": 1,
        "entities": 1,
        "entities.PERSON": 1,
    }
    rest = events[-1]["receipt"]
    assert events[-1]["type"] == "receipt"
    assert _stable(receipt) == _stable(rest)
    _assert_value_free(receipt)


def test_failed_stream_ends_with_a_status_and_no_receipt(monkeypatch):
    def failing(*args: Any, **kwargs: Any):
        yield StreamingDeidentificationEvent(redacted_text=FRAGMENTS[0])
        raise RuntimeError(f"backend failed on {SYNTHETIC_NAME}")

    monkeypatch.setattr("openmed.service.grpc_server.deidentify_stream", failing)
    received: list[Any] = []
    with _Grpc(receipt_signing_keyring=_keyring()) as stub:
        with pytest.raises(grpc.RpcError) as raised:
            for message in stub.StreamDeidentify(
                openmed_pb2.DeidentifyStreamRequest(
                    request=openmed_pb2.DeidentifyRequest(method="mask"),
                    chunks=list(CHUNKS),
                ),
                timeout=10,
            ):
                received.append(message)

    assert raised.value.code() == grpc.StatusCode.INTERNAL
    assert SYNTHETIC_NAME not in (raised.value.details() or "")
    assert [message.HasField("receipt") for message in received] == [False]


def test_unsigned_without_a_key(monkeypatch):
    monkeypatch.setattr(openmed, "deidentify", lambda *args, **kwargs: _result())

    with _Grpc() as stub:
        response = stub.Deidentify(
            openmed_pb2.DeidentifyRequest(text=SOURCE_TEXT), timeout=10
        )

    receipt = policy_receipt_to_dict(response.receipt)
    assert not response.receipt.HasField("signature")
    assert receipt["signature"] is None
    assert receipt["digests"] == {}
    assert verify_policy_receipt(receipt, SECRET).reason_code == "receipt_unsigned"


def test_environment_key_signs_grpc_receipts(monkeypatch):
    monkeypatch.setenv(RECEIPT_SIGNING_SECRET_ENV_VAR, SECRET.decode())
    monkeypatch.setenv(RECEIPT_SIGNING_KEY_ID_ENV_VAR, KEY_ID)
    monkeypatch.setattr(openmed, "deidentify", lambda *args, **kwargs: _result())

    with _Grpc() as stub:
        response = stub.Deidentify(
            openmed_pb2.DeidentifyRequest(text=SOURCE_TEXT), timeout=10
        )

    assert response.receipt.signature.key_id == KEY_ID
    receipt = policy_receipt_to_dict(response.receipt)
    assert verify_policy_receipt(receipt, SECRET, key_id=KEY_ID).valid


def test_unavailable_receipt_key_fails_before_inference(monkeypatch):
    calls: list[str] = []

    def counting(*args: Any, **kwargs: Any) -> DeidentificationResult:
        calls.append("deidentify")
        return _result()

    def counting_stream(*args: Any, **kwargs: Any):
        calls.append("stream")
        yield from _core_stream()

    class BrokenResolver:
        def current(self):
            raise KeyringIntegrityError("keyring_unreadable")

    monkeypatch.setattr(openmed, "deidentify", counting)
    monkeypatch.setattr(
        "openmed.service.grpc_server.deidentify_stream", counting_stream
    )
    with _Grpc(receipt_signing_keyring=BrokenResolver()) as stub:
        with pytest.raises(grpc.RpcError) as unary:
            stub.Deidentify(openmed_pb2.DeidentifyRequest(text=SOURCE_TEXT), timeout=10)
        with pytest.raises(grpc.RpcError) as stream:
            list(
                stub.StreamDeidentify(
                    openmed_pb2.DeidentifyStreamRequest(
                        request=openmed_pb2.DeidentifyRequest(),
                        chunks=list(CHUNKS),
                    ),
                    timeout=10,
                )
            )

    for raised in (unary, stream):
        assert raised.value.code() == grpc.StatusCode.INTERNAL
        assert SYNTHETIC_NAME not in (raised.value.details() or "")
    assert calls == []


def test_message_round_trips_every_receipt_member():
    receipt = PolicyReceipt(
        receipt_type="deidentification",
        decision="failed",
        source_schema="openmed.deidentification_stream.v1",
        policy=ReceiptPolicy(
            policy_id="hipaa_safe_harbor", version="1", digest="sha256:" + "a" * 64
        ),
        reason_codes=("timeout",),
        counts={"entities": 3, "entities.PERSON": 2},
        count_bands={"entities": "1-5"},
        digests={"input_text": "hmac-sha256:" + "b" * 64},
        labels={"method": "mask", "model.id": "openmed:synthetic"},
        flags={"mapping_returned": False, "detector.ml": True},
        evidence=(
            EvidenceRef(
                kind="digest", evidence_type="source", digest="sha256:" + "c" * 64
            ),
            EvidenceRef(
                kind="text_span",
                evidence_type="span",
                digest="sha256:" + "d" * 64,
                location={"start": 0, "end": 4},
                media_type="text/plain",
            ),
        ),
        issued_at="2026-12-01T12:00:00Z",
    ).sign(SECRET, key_id=KEY_ID)
    payload = receipt.to_dict()

    message = policy_receipt_message(payload)
    wire = openmed_pb2.PolicyReceipt.FromString(message.SerializeToString())

    assert policy_receipt_to_dict(wire) == payload
    assert verify_policy_receipt(policy_receipt_to_dict(wire), SECRET).valid
    minimal = PolicyReceipt(receipt_type="deidentification", decision="completed")
    assert policy_receipt_to_dict(policy_receipt_message(minimal.to_dict())) == (
        minimal.to_dict()
    )


def test_receipt_fields_are_committed_to_the_protobuf_baseline():
    report = check_grpc_compatibility()
    baseline = json.loads(DEFAULT_PROTO_BASELINE_PATH.read_text(encoding="utf-8"))
    fields = {
        message["name"]: {field["name"]: field for field in message["fields"]}
        for message in baseline["messages"]
    }

    assert report.is_checked and report.breaking == ()
    assert not [issue for issue in report.added if issue.member == "receipt"]
    deidentify = fields["openmed.service.v1.DeidentifyResponse"]["receipt"]
    stream = fields["openmed.service.v1.DeidentifyStreamResponse"]["receipt"]
    assert (deidentify["number"], stream["number"]) == (10, 5)
    assert "openmed.service.v1.PolicyReceipt" in fields
