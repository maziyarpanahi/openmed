"""Tests for the canonical PolicyReceipt envelope (contract item P1)."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass

import pytest
from jsonschema import Draft202012Validator

from openmed.core.audit import stable_hash
from openmed.core.schemas import SCHEMA_NAMES, load_schema
from openmed.core.schemas.evidence_ref import EvidenceRef
from openmed.core.schemas.policy_receipt import (
    POLICY_RECEIPT_PROJECTIONS,
    RECEIPT_INVALID,
    RECEIPT_UNSIGNED,
    SIGNATURE_ALGORITHM_UNSUPPORTED,
    SIGNATURE_KEY_MISMATCH,
    SIGNATURE_MISMATCH,
    VERIFIED,
    PolicyReceipt,
    PolicyReceiptError,
    PolicyReceiptProjectionRegistry,
    ReceiptPolicy,
    canonical_receipt_bytes,
    project_policy_receipt,
    receipt_digest,
    register_policy_receipt_projection,
    sign_policy_receipt,
    verify_policy_receipt,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

KEY = b"synthetic-test-key-0123456789abcdef"
OTHER_KEY = b"synthetic-other-key-0123456789abcd"
MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


def _digest(char: str) -> str:
    return "sha256:" + char * 64


def _receipt(**overrides: object) -> PolicyReceipt:
    fields: dict[str, object] = {
        "receipt_type": "private_learning.round_outcome",
        "decision": "accepted",
        "source_schema": "openmed.training.federated_status.v1",
        "policy": ReceiptPolicy("private_learning.round", "1.0.0", _digest("1")),
        "reason_codes": ("quorum_met", "budget_within_limit"),
        "counts": {"accepted_updates": 5, "rejected_updates": 1},
        "count_bands": {"participants": "ge_5"},
        "digests": {"manifest": _digest("2")},
        "labels": {"stability_label": "experimental"},
        "flags": {"release_authority_granted": False},
        "evidence": (
            EvidenceRef.for_digest("test_results", _digest("3")),
            EvidenceRef.for_digest("checkpoint", _digest("4")),
        ),
        "issued_at": "2026-11-29T00:00:00Z",
    }
    fields.update(overrides)
    return PolicyReceipt(**fields)  # type: ignore[arg-type]


def _validator() -> Draft202012Validator:
    schema = load_schema("policy_receipt")
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _errors(payload: object) -> list[str]:
    return [error.message for error in _validator().iter_errors(payload)]


# --- schema ----------------------------------------------------------------


def test_schema_is_registered_and_embeds_the_evidence_ref_schema() -> None:
    assert "policy_receipt" in SCHEMA_NAMES
    receipt_schema = load_schema("policy_receipt")
    evidence_schema = load_schema("evidence_ref")
    header = {"$id", "$schema", "title", "description", "schema_version"}
    body = {key: value for key, value in evidence_schema.items() if key not in header}

    assert receipt_schema["$defs"]["evidence_ref"] == body
    assert receipt_schema["schema_version"] == 1


def test_minimal_receipt_is_explicitly_unsigned_and_validates() -> None:
    receipt = PolicyReceipt(receipt_type="deidentification", decision="completed")
    payload = receipt.to_dict()

    assert payload["signature"] is None
    assert payload["policy"] is None
    assert payload["evidence"] == []
    assert set(payload) == set(load_schema("policy_receipt")["required"])
    assert _errors(payload) == []


def test_full_receipt_round_trips_and_validates() -> None:
    receipt = _receipt()
    payload = receipt.to_dict()

    assert _errors(payload) == []
    assert PolicyReceipt.from_dict(payload) == receipt
    assert PolicyReceipt.from_json(receipt.to_json()) == receipt
    signed = receipt.sign(KEY, key_id="synthetic-test")
    assert _errors(signed.to_dict()) == []
    assert PolicyReceipt.from_json(signed.to_json()) == signed


def test_canonical_bytes_ignore_input_order() -> None:
    first = _receipt()
    second = _receipt(
        reason_codes=("budget_within_limit", "quorum_met", "quorum_met"),
        counts={"rejected_updates": 1, "accepted_updates": 5},
        evidence=tuple(reversed(first.evidence)) + first.evidence[:1],
    )

    assert first.canonical_bytes() == second.canonical_bytes()
    assert first.receipt_digest == second.receipt_digest
    assert first.reason_codes == ("budget_within_limit", "quorum_met")
    assert [ref.evidence_type for ref in first.evidence] == [
        "checkpoint",
        "test_results",
    ]


def test_canonical_form_matches_the_audit_report_canonical_json() -> None:
    receipt = _receipt()
    unsigned = receipt.unsigned_dict()
    compact = json.dumps(
        unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )

    assert canonical_receipt_bytes(unsigned) == compact.encode("ascii")
    assert receipt.receipt_digest == stable_hash(unsigned)
    assert receipt_digest(receipt.to_dict()) == receipt.receipt_digest


def test_non_canonical_wire_order_is_refused() -> None:
    payload = _receipt().to_dict()
    payload["reason_codes"] = list(reversed(payload["reason_codes"]))
    with pytest.raises(PolicyReceiptError) as codes:
        PolicyReceipt.from_dict(payload)
    assert codes.value.reason_code == "record_not_canonical"

    payload = _receipt().to_dict()
    payload["evidence"] = list(reversed(payload["evidence"]))
    with pytest.raises(PolicyReceiptError) as refs:
        PolicyReceipt.from_dict(payload)
    assert refs.value.reason_code == "record_not_canonical"


# --- value-free validation ---------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "field", "reason"),
    [
        ({"receipt_type": "Free text"}, "receipt_type", "token_invalid"),
        ({"decision": "READY"}, "decision", "token_invalid"),
        ({"counts": {"accepted": -1}}, "counts", "count_invalid"),
        ({"counts": {"accepted": True}}, "counts", "count_invalid"),
        ({"counts": {"accepted": 1.5}}, "counts", "count_invalid"),
        ({"counts": {"Patient Count": 1}}, "counts", "key_invalid"),
        ({"digests": {"manifest": "not-a-digest"}}, "digests", "digest_invalid"),
        ({"labels": {"note": "placeholder free-form message"}}, "labels", None),
        ({"labels": {"path": "/placeholder/path"}}, "labels", "label_invalid"),
        ({"count_bands": {"sites": "Many Sites"}}, "count_bands", "band_invalid"),
        ({"flags": {"granted": "yes"}}, "flags", "flag_invalid"),
        ({"reason_codes": ("Free text",)}, "reason_codes", "reason_code_invalid"),
        ({"issued_at": "yesterday"}, "issued_at", "timestamp_invalid"),
        ({"evidence": ({"digest": "x"},)}, "evidence", "evidence_invalid"),
    ],
)
def test_invalid_members_fail_without_echoing_values(
    overrides: dict[str, object], field: str, reason: str | None
) -> None:
    with pytest.raises(PolicyReceiptError) as caught:
        _receipt(**overrides)

    assert caught.value.field == field
    if reason is not None:
        assert caught.value.reason_code == reason
    message = str(caught.value)
    assert all(marker not in message for marker in MARKERS)
    for value in overrides.values():
        if isinstance(value, dict):
            assert all(str(item) not in message for item in value.values())


def test_forbidden_fields_are_refused_by_python_and_schema() -> None:
    for case in FORBIDDEN_FIELD_CASES:
        payload = _receipt().to_dict()
        payload[case.field] = case.value

        with pytest.raises(PolicyReceiptError) as caught:
            PolicyReceipt.from_dict(payload)

        assert caught.value.reason_code == "field_unknown"
        assert all(marker not in str(caught.value) for marker in MARKERS)
        assert _errors(payload)


def test_floats_are_not_canonical() -> None:
    with pytest.raises(PolicyReceiptError) as caught:
        canonical_receipt_bytes({"epsilon": 0.5})
    assert caught.value.reason_code == "document_not_canonical"
    with pytest.raises(PolicyReceiptError):
        PolicyReceipt.from_json('{"schema_version": 1.0}')


# --- signing ----------------------------------------------------------------


def test_signed_receipt_verifies_offline() -> None:
    receipt = _receipt()
    signed = sign_policy_receipt(receipt, KEY, key_id="synthetic-test")

    assert receipt.signature is None
    assert signed.is_signed
    assert signed.receipt_digest == receipt.receipt_digest
    for candidate in (signed, signed.to_dict(), signed.to_json()):
        result = verify_policy_receipt(candidate, KEY, key_id="synthetic-test")
        assert result
        assert result.reason_code == VERIFIED
        assert result.receipt_digest == receipt.receipt_digest
    assert signed.verify(KEY).valid


def test_signing_is_deterministic() -> None:
    first = _receipt().sign(KEY, key_id="synthetic-test")
    second = _receipt().sign(KEY, key_id="synthetic-test")

    assert first.canonical_bytes() == second.canonical_bytes()


def test_tampered_receipt_fails_verification() -> None:
    payload = _receipt().sign(KEY, key_id="synthetic-test").to_dict()
    tampered = copy.deepcopy(payload)
    tampered["counts"]["accepted_updates"] = 6

    result = verify_policy_receipt(tampered, KEY)

    assert not result
    assert result.reason_code == SIGNATURE_MISMATCH


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda payload: payload.update(signature=None), RECEIPT_UNSIGNED),
        (
            lambda payload: payload["signature"].update(algorithm="HMAC-SHA1"),
            SIGNATURE_ALGORITHM_UNSUPPORTED,
        ),
        (lambda payload: payload.update(decision="Accepted"), RECEIPT_INVALID),
        (lambda payload: payload.update(extra=1), RECEIPT_INVALID),
    ],
)
def test_verification_reason_codes(mutate, reason: str) -> None:
    payload = _receipt().sign(KEY, key_id="synthetic-test").to_dict()
    mutate(payload)

    result = verify_policy_receipt(payload, KEY)

    assert not result
    assert result.reason_code == reason


def test_schema_invalid_wire_form_does_not_verify() -> None:
    payload = _receipt().sign(KEY, key_id="synthetic-test").to_dict()
    payload["evidence"][0]["locator"] = None

    assert list(_validator().iter_errors(payload))
    result = verify_policy_receipt(payload, KEY)

    assert not result
    assert result.reason_code == RECEIPT_INVALID


def test_wrong_key_and_wrong_key_id_fail() -> None:
    signed = _receipt().sign(KEY, key_id="synthetic-test")

    assert verify_policy_receipt(signed, OTHER_KEY).reason_code == SIGNATURE_MISMATCH
    assert (
        verify_policy_receipt(signed, KEY, key_id="synthetic-other").reason_code
        == SIGNATURE_KEY_MISMATCH
    )


@pytest.mark.parametrize("key", [b"", "", None])
def test_a_key_is_always_caller_supplied(key: object) -> None:
    with pytest.raises(PolicyReceiptError) as signing:
        _receipt().sign(key, key_id="synthetic-test")  # type: ignore[arg-type]
    assert signing.value.reason_code == "signing_key_missing"
    with pytest.raises(PolicyReceiptError):
        verify_policy_receipt(_receipt(), key)  # type: ignore[arg-type]


def test_invalid_key_id_is_refused() -> None:
    with pytest.raises(PolicyReceiptError) as caught:
        _receipt().sign(KEY, key_id="/placeholder/path")
    assert caught.value.reason_code == "key_id_invalid"
    assert "/placeholder/path" not in str(caught.value)


# --- projections --------------------------------------------------------------


@dataclass(frozen=True)
class _SyntheticReceipt:
    accepted: int


@dataclass(frozen=True)
class _SyntheticChild(_SyntheticReceipt):
    pass


@dataclass(frozen=True)
class _SelfProjecting:
    def to_policy_receipt(self) -> PolicyReceipt:
        return PolicyReceipt(receipt_type="synthetic.self", decision="recorded")


def _project(record: _SyntheticReceipt) -> PolicyReceipt:
    return PolicyReceipt(
        receipt_type="synthetic.bespoke",
        decision="recorded",
        counts={"accepted": record.accepted},
    )


def test_registry_projects_registered_classes_only_by_exact_type() -> None:
    registry = PolicyReceiptProjectionRegistry()
    registry.register(_SyntheticReceipt, _project)

    projected = registry.project(_SyntheticReceipt(accepted=3))
    assert projected.counts == {"accepted": 3}
    assert _SyntheticReceipt in registry
    assert registry.registered_classes() == (_SyntheticReceipt,)
    with pytest.raises(PolicyReceiptError) as missing:
        registry.project(_SyntheticChild(accepted=3))
    assert missing.value.reason_code == "projection_missing"


def test_registry_falls_back_to_to_policy_receipt() -> None:
    registry = PolicyReceiptProjectionRegistry()
    assert registry.project(_SelfProjecting()).receipt_type == "synthetic.self"


def test_registry_refuses_duplicates_and_bad_results() -> None:
    registry = PolicyReceiptProjectionRegistry()
    registry.register(_SyntheticReceipt, _project)
    with pytest.raises(PolicyReceiptError) as duplicate:
        registry.register(_SyntheticReceipt, _project)
    assert duplicate.value.reason_code == "projection_already_registered"

    registry.register(_SyntheticReceipt, lambda record: {"bad": 1}, replace=True)
    with pytest.raises(PolicyReceiptError) as invalid:
        registry.project(_SyntheticReceipt(accepted=1))
    assert invalid.value.reason_code == "projection_invalid"

    with pytest.raises(PolicyReceiptError):
        registry.register("not a class", _project)  # type: ignore[arg-type]
    registry.unregister(_SyntheticReceipt)
    assert _SyntheticReceipt not in registry


def test_default_registry_helpers() -> None:
    register_policy_receipt_projection(_SyntheticChild, _project)
    try:
        assert project_policy_receipt(_SyntheticChild(accepted=2)).counts == {
            "accepted": 2
        }
    finally:
        POLICY_RECEIPT_PROJECTIONS.unregister(_SyntheticChild)
    assert _SyntheticChild not in POLICY_RECEIPT_PROJECTIONS
