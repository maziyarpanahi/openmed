"""Opt-in policy receipts and the receipt-free shape announcement (P5)."""

import importlib
import json

import pytest
from fastapi.testclient import TestClient

from openmed.core.schemas import verify_policy_receipt
from openmed.service.app import create_app
from openmed.service.receipts import (
    RECEIPT_SIGNING_KEY_ID_ENV_VAR,
    RECEIPT_SIGNING_KEYRING_FILE_ENV_VAR,
    RECEIPT_SIGNING_SECRET_ENV_VAR,
    RECEIPT_SIGNING_SECRET_FILE_ENV_VAR,
    prefers_receipt,
    receipt_content_digest,
    receipt_signing_keyring_from_env,
)
from openmed.service.signing_keys import (
    KeyringIntegrityError,
    SigningKeyring,
    derive_key_id,
)
from openmed.structured.decision import DecisionRequest, decide
from tests.unit.service.test_decision_api import _payload
from tests.unit.service.test_decision_negotiation import (
    PRIVATE_INPUT,
    _openai_body,
)

SECRET = b"synthetic-receipt-signing-secret-5263"
KEY_ID = "receipts-2026-12"
SOURCE_TEXT = "Patient Jane Roe-5263 called from 555-0199."
OUTPUT_TEXT = "Patient [NAME] called from [PHONE]."
DEIDENTIFIED = {
    "deidentified_text": OUTPUT_TEXT,
    "pii_entities": [
        {"text": "Jane Roe-5263", "canonical_label": "PERSON"},
        {"text": "555-0199", "canonical_label": "PHONE"},
        {"text": "Roe", "canonical_label": "not-a-canonical-label"},
    ],
    "method": "mask",
}


@pytest.fixture(autouse=True)
def _service(monkeypatch):
    module = importlib.import_module("openmed.service.app")
    monkeypatch.setenv("OPENMED_SERVICE_SECURITY_PROFILE", "dev")
    for name in (
        RECEIPT_SIGNING_KEYRING_FILE_ENV_VAR,
        RECEIPT_SIGNING_SECRET_ENV_VAR,
        RECEIPT_SIGNING_SECRET_FILE_ENV_VAR,
        RECEIPT_SIGNING_KEY_ID_ENV_VAR,
    ):
        monkeypatch.delenv(name, raising=False)

    async def fake_deidentified(request, endpoint, payload, operation, **kwargs):
        return dict(DEIDENTIFIED)

    monkeypatch.setattr(module, "_run_maybe_coalesced", fake_deidentified)


def _client(**kwargs):
    return TestClient(create_app(**kwargs), base_url="http://127.0.0.1")


def _signed_client():
    return _client(receipt_signing_keyring=SigningKeyring.single(SECRET, key_id=KEY_ID))


def _assert_legacy_notice(response):
    assert response.headers["deprecation"].startswith("@")
    assert int(response.headers["deprecation"][1:]) > 0
    assert '#policy-receipts>; rel="deprecation"' in response.headers["link"]
    assert "preference-applied" not in response.headers
    assert "Prefer" in response.headers["vary"]


def test_receipt_notice_on_legacy_successes_only():
    with _client() as client:
        body = _payload()
        decision = client.post("/v1/decisions", json=body)
        pii = client.post("/pii/deidentify", json={"text": SOURCE_TEXT})
        assert decision.status_code == pii.status_code == 200
        assert decision.json() == decide(DecisionRequest.from_dict(body)).to_dict()
        assert pii.json() == DEIDENTIFIED
        for response in (pii, decision):
            _assert_legacy_notice(response)
        assert "deprecation" not in client.get("/health").headers
        assert "deprecation" not in client.post("/pii/deidentify", json={}).headers


def test_prefer_header_adds_a_verified_deidentification_receipt():
    with _signed_client() as client:
        response = client.post(
            "/pii/deidentify",
            json={"text": SOURCE_TEXT},
            headers={"Prefer": "return=receipt"},
        )

    assert response.status_code == 200
    assert response.headers["preference-applied"] == "return=receipt"
    assert "deprecation" not in response.headers
    assert "Prefer" in response.headers["vary"]
    body = response.json()
    receipt = body.pop("receipt")
    assert body == DEIDENTIFIED

    verification = verify_policy_receipt(receipt, SECRET, key_id=KEY_ID)
    assert verification.valid and verification.reason_code == "verified"
    assert receipt["receipt_type"] == "deidentification"
    assert receipt["decision"] == "completed"
    assert receipt["counts"] == {
        "entities": 3,
        "entities.PERSON": 1,
        "entities.PHONE": 1,
        "entities.unmapped": 1,
    }
    assert receipt["labels"] == {"method": "mask"}
    assert receipt["flags"] == {"mapping_returned": False}
    assert receipt["digests"] == {
        "input_text": receipt_content_digest(SECRET, "input_text", SOURCE_TEXT),
        "output_text": receipt_content_digest(SECRET, "output_text", OUTPUT_TEXT),
    }
    serialized = json.dumps(receipt)
    for value in ("Jane", "Roe-5263", "555-0199", "[NAME]", SOURCE_TEXT):
        assert value not in serialized

    tampered = {**receipt, "counts": {**receipt["counts"], "entities": 2}}
    assert verify_policy_receipt(tampered, SECRET).reason_code == "signature_mismatch"
    assert verify_policy_receipt(receipt, b"wrong-key").reason_code == (
        "signature_mismatch"
    )


def test_query_flag_adds_receipts_to_both_decision_shapes():
    with _signed_client() as client:
        openmed = client.post("/v1/decisions?include_receipt=true", json=_payload())
        openai = client.post(
            "/v1/decisions", json=_openai_body(), params={"include_receipt": "true"}
        )

    for response in (openmed, openai):
        assert response.status_code == 200
        assert "deprecation" not in response.headers
        assert "preference-applied" not in response.headers
        receipt = response.json()["receipt"]
        assert verify_policy_receipt(receipt, SECRET).valid
        assert receipt["receipt_type"] == "decision"
        assert receipt["flags"]["autonomous_action"] is False
        assert receipt["digests"] == {}
        assert PRIVATE_INPUT not in json.dumps(receipt)

    result = openmed.json()
    expected = decide(DecisionRequest.from_dict(_payload())).to_dict()
    assert {key: value for key, value in result.items() if key != "receipt"} == (
        expected
    )
    assert result["receipt"]["decision"] == expected["state"]
    assert result["receipt"]["labels"]["mode"] == expected["mode"]
    assert result["receipt"]["counts"] == {"options": len(expected["option_scores"])}
    openai_receipt = openai.json()["receipt"]
    assert openai_receipt["decision"] == openai.json()["openmed"]["state"]
    assert openai_receipt["flags"]["review_required"] is True


def test_receipts_are_unsigned_without_a_key():
    with _client() as client:
        response = client.post(
            "/pii/deidentify?include_receipt=true", json={"text": SOURCE_TEXT}
        )

    receipt = response.json()["receipt"]
    assert receipt["signature"] is None
    assert receipt["digests"] == {}
    assert verify_policy_receipt(receipt, SECRET).reason_code == "receipt_unsigned"


def test_service_reads_the_receipt_signing_secret_from_the_environment(
    monkeypatch,
):
    monkeypatch.setenv(RECEIPT_SIGNING_SECRET_ENV_VAR, SECRET.decode())
    with _client() as client:
        response = client.post(
            "/pii/deidentify",
            json={"text": SOURCE_TEXT},
            headers={"Prefer": 'return="receipt"'},
        )

    receipt = response.json()["receipt"]
    assert receipt["signature"]["key_id"] == derive_key_id(SECRET)
    assert verify_policy_receipt(receipt, SECRET).valid


def test_receipt_keyring_environment_rules(tmp_path):
    assert receipt_signing_keyring_from_env({}) is None
    secret_file = tmp_path / "receipt.secret"
    secret_file.write_bytes(SECRET)
    keyring = receipt_signing_keyring_from_env(
        {
            RECEIPT_SIGNING_SECRET_FILE_ENV_VAR: str(secret_file),
            RECEIPT_SIGNING_KEY_ID_ENV_VAR: KEY_ID,
        }
    )
    key = keyring.current().signing_key()
    assert (key.key_id, key.secret) == (KEY_ID, SECRET)
    # Webhook keys never sign receipts.
    assert (
        receipt_signing_keyring_from_env(
            {"OPENMED_WEBHOOK_SIGNING_SECRET": SECRET.decode()}
        )
        is None
    )
    with pytest.raises(KeyringIntegrityError):
        receipt_signing_keyring_from_env(
            {
                RECEIPT_SIGNING_SECRET_ENV_VAR: SECRET.decode(),
                RECEIPT_SIGNING_SECRET_FILE_ENV_VAR: str(secret_file),
            }
        )


def test_unavailable_signing_key_fails_closed_without_detail():
    class BrokenResolver:
        def current(self):
            raise KeyringIntegrityError("keyring_unreadable")

    with _client(receipt_signing_keyring=BrokenResolver()) as client:
        response = client.post(
            "/pii/deidentify", json={"text": SOURCE_TEXT}, params={"include_receipt": 1}
        )
        legacy = client.post("/pii/deidentify", json={"text": SOURCE_TEXT})

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert SOURCE_TEXT not in response.text
    assert legacy.status_code == 200


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (["return=receipt"], True),
        (["RETURN = Receipt"], True),
        (['return="receipt"; detail=full'], True),
        (["wait=10, return=receipt"], True),
        (["respond-async", "return=receipt"], True),
        (["return=minimal, return=receipt"], False),
        (["return=representation"], False),
        (["returns=receipt"], False),
        (["receipt"], False),
        ([], False),
    ],
)
def test_prefer_header_parsing(headers, expected):
    assert prefers_receipt(headers) is expected


def test_openapi_documents_the_opt_in_and_the_optional_member():
    spec = create_app().openapi()
    for path in ("/pii/deidentify", "/v1/decisions"):
        operation = spec["paths"][path]["post"]
        parameters = {item["name"]: item for item in operation["parameters"]}
        flag = parameters["include_receipt"]
        assert flag["in"] == "query"
        assert flag["required"] is False
        assert flag["schema"]["type"] == "boolean"
        ok = operation["responses"]["200"]
        assert {"Deprecation", "Link", "Preference-Applied", "Vary"} <= set(
            ok["headers"]
        )
        schema = ok["content"]["application/json"]["schema"]
        shapes = schema.get("oneOf", [schema])
        for shape in shapes:
            receipt = shape["properties"]["receipt"]
            assert receipt["type"] == "object"
            assert "signature" in receipt["required"]
            assert "receipt" not in shape.get("required", [])
            assert "$ref" not in json.dumps(receipt)
