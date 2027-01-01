"""Unit tests for the shared privacy-proxy receipt helper."""

from __future__ import annotations

import json
from typing import Any

import pytest

from openmed.core.schemas.policy_receipt import PolicyReceipt
from openmed.service.privacy_gateway import PrivacyGatewayPolicy
from openmed.service.privacy_proxy.receipts import (
    PRIVACY_PROXY_RECEIPT_ID_HEADER,
    privacy_proxy_receipt,
    receipt_headers,
)
from openmed.service.signing_keys import SigningKey

REQUEST_ID = "0123456789abcdef0123456789abcdef"
SECRET = b"synthetic-receipt-secret-0001"
ENDPOINT_HASH = "a" * 64
ISSUED_AT = "2026-01-01T00:00:00Z"


def _receipt(**overrides: Any) -> PolicyReceipt:
    values: dict[str, Any] = {
        "api": "responses",
        "request_id": REQUEST_ID,
        "policy": PrivacyGatewayPolicy(),
        "redaction_model": "synthetic-redaction-model",
        "text_units": 3,
        "placeholders_sent": 2,
        "placeholders_restored": 1,
        "issued_at": ISSUED_AT,
    }
    values.update(overrides)
    return privacy_proxy_receipt(**values)


class _Upstream:
    def __init__(self, metadata: Any) -> None:
        self._metadata = metadata

    def audit_metadata(self) -> Any:
        if isinstance(self._metadata, Exception):
            raise self._metadata
        return self._metadata


def test_receipt_records_counts_digests_and_labels_only() -> None:
    receipt = _receipt()

    assert receipt.receipt_type == "privacy_proxy.responses"
    assert receipt.decision == "completed"
    assert receipt.source_schema == "openmed.service.privacy_proxy.v1"
    assert receipt.counts == {
        "placeholders_restored": 1,
        "placeholders_sent": 2,
        "text_units": 3,
    }
    assert receipt.labels == {
        "api": "responses",
        "transport": "injected",
        "tripwire": "passed",
    }
    assert receipt.flags["restoration_applied"] is True
    assert set(receipt.digests) == {"redaction_model", "request_id"}
    serialized = json.dumps(receipt.to_dict())
    assert REQUEST_ID not in serialized
    assert "synthetic-redaction-model" not in serialized
    assert receipt.issued_at == ISSUED_AT
    assert receipt.signature is None


def test_dotted_api_names_map_to_a_receipt_type() -> None:
    receipt = _receipt(api="chat.completions")

    assert receipt.receipt_type == "privacy_proxy.chat_completions"
    assert receipt.labels["api"] == "chat.completions"


def test_receipt_without_restoration_and_with_route_counts() -> None:
    receipt = _receipt(placeholders_restored=None, counts={"inputs": 4})

    assert "placeholders_restored" not in receipt.counts
    assert receipt.counts["inputs"] == 4
    assert receipt.flags["restoration_applied"] is False


@pytest.mark.parametrize("api", ["", "Responses", "chat completions", None, 3])
def test_invalid_api_names_are_refused(api: Any) -> None:
    with pytest.raises(ValueError, match="api must be"):
        _receipt(api=api)


def test_upstream_endpoint_hash_and_type_are_recorded() -> None:
    upstream = _Upstream({"type": "openai_compatible", "endpoint_hash": ENDPOINT_HASH})

    receipt = _receipt(transport=upstream)

    assert receipt.labels["transport"] == "openai_compatible"
    assert receipt.digests["upstream_endpoint"] == f"sha256:{ENDPOINT_HASH}"


@pytest.mark.parametrize(
    "metadata",
    [
        RuntimeError("synthetic failure"),
        ["not", "a", "mapping"],
        {"type": "Not A Label", "endpoint_hash": "https://llm.example.org"},
        {"type": "openai_compatible", "endpoint_hash": "A" * 64},
    ],
)
def test_untrusted_transport_metadata_is_not_copied(metadata: Any) -> None:
    receipt = _receipt(transport=_Upstream(metadata))

    assert "upstream_endpoint" not in receipt.digests
    assert "llm.example.org" not in json.dumps(receipt.to_dict())
    if not (isinstance(metadata, dict) and metadata["type"] == "openai_compatible"):
        assert receipt.labels["transport"] == "injected"


def test_policy_identity_is_a_name_and_a_settings_digest() -> None:
    strict = _receipt()
    relaxed = _receipt(policy=PrivacyGatewayPolicy(min_confidence=0.2))
    custom = _receipt(policy=PrivacyGatewayPolicy(name="Ward 7 / Night"))

    assert strict.policy.policy_id == "privacy_proxy.strict"
    assert strict.policy.digest != relaxed.policy.digest
    assert custom.policy.policy_id == "privacy_proxy.custom"
    assert "Ward" not in json.dumps(custom.to_dict())


def test_active_signing_key_signs_and_retired_key_does_not() -> None:
    active = SigningKey(key_id="proxy-receipts-1", state="active", secret=SECRET)
    retired = SigningKey(key_id="proxy-receipts-0", state="retired")

    signed = _receipt(signing_key=active)
    unsigned = _receipt(signing_key=retired)

    assert signed.signature is not None
    assert signed.verify(SECRET, key_id="proxy-receipts-1").valid
    assert unsigned.signature is None
    assert SECRET.decode() not in json.dumps(signed.to_dict())


def test_receipt_header_names_the_receipt_digest() -> None:
    receipt = _receipt()

    assert receipt_headers(receipt) == {
        PRIVACY_PROXY_RECEIPT_ID_HEADER: receipt.receipt_digest
    }
    assert receipt.receipt_digest.startswith("sha256:")
