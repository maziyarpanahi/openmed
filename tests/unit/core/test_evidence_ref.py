"""Tests for the canonical value-free EvidenceRef record (contract item E1)."""

from __future__ import annotations

import hashlib
import json

import pytest
from jsonschema import Draft202012Validator

from openmed.core.schemas import SCHEMA_NAMES, load_schema
from openmed.core.schemas.evidence_ref import (
    EVIDENCE_REF_KIND_DIGEST,
    EVIDENCE_REF_KIND_TEXT_SPAN,
    EvidenceRef,
    EvidenceRefError,
    canonical_digest,
)
from openmed.core.schemas.span import hmac_text_hash
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

DIGEST = "sha256:" + "a" * 64
MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


def _validator() -> Draft202012Validator:
    schema = load_schema("evidence_ref")
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _errors(payload: object) -> list[str]:
    return [error.message for error in _validator().iter_errors(payload)]


def test_schema_is_registered_with_the_core_records() -> None:
    assert "evidence_ref" in SCHEMA_NAMES
    schema = load_schema("evidence_ref")
    assert schema["schema_version"] == 1
    assert schema["$id"].startswith("https://openmed.life/schemas/")


def test_digest_reference_round_trips_and_validates() -> None:
    ref = EvidenceRef.for_digest(
        "round_manifest",
        DIGEST,
        media_type="application/json",
        evidence_schema="openmed.training.federated_round.v1",
        locator="art_ABCDEFGHIJKLMNOP",
    )

    payload = ref.to_dict()
    assert payload == {
        "digest": DIGEST,
        "evidence_schema": "openmed.training.federated_round.v1",
        "evidence_type": "round_manifest",
        "kind": EVIDENCE_REF_KIND_DIGEST,
        "locator": "art_ABCDEFGHIJKLMNOP",
        "media_type": "application/json",
        "schema_version": 1,
    }
    assert _errors(payload) == []
    assert EvidenceRef.from_dict(payload) == ref
    assert EvidenceRef.from_json(ref.to_json()) == ref
    assert hash(EvidenceRef.from_dict(payload)) == hash(ref)


def test_optional_members_are_omitted_when_unset() -> None:
    payload = EvidenceRef.for_digest("test_results", DIGEST).to_dict()

    assert set(payload) == {"digest", "evidence_type", "kind", "schema_version"}
    assert _errors(payload) == []


@pytest.mark.parametrize(
    "member", ["evidence_schema", "location", "locator", "media_type"]
)
def test_optional_members_are_refused_as_null(member: str) -> None:
    payload = EvidenceRef.for_digest("test_results", DIGEST).to_dict()
    payload[member] = None

    assert _errors(payload)
    with pytest.raises(EvidenceRefError) as caught:
        EvidenceRef.from_dict(payload)
    assert caught.value.reason_code == "field_null"
    assert caught.value.field == member


def test_text_span_reference_carries_offsets_and_a_keyed_digest() -> None:
    text_hash = hmac_text_hash("SYNTHETIC", "synthetic-test-key")
    ref = EvidenceRef.for_text_span(text_hash, 4, 13)

    payload = ref.to_dict()
    assert payload["kind"] == EVIDENCE_REF_KIND_TEXT_SPAN
    assert payload["location"] == {"end": 13, "start": 4}
    assert payload["digest"] == text_hash
    assert _errors(payload) == []
    assert EvidenceRef.from_dict(payload) == ref


@pytest.mark.parametrize(
    "location",
    [
        {"start": 5, "end": 5},
        {"start": 6, "end": 5},
        {"start": -1, "end": 5},
        {"start": True, "end": 5},
        {"start": 0},
        {"start": 0, "end": 4, "page": 1},
    ],
)
def test_text_span_rejects_malformed_offsets(location: dict[str, object]) -> None:
    with pytest.raises(EvidenceRefError) as caught:
        EvidenceRef(
            kind=EVIDENCE_REF_KIND_TEXT_SPAN,
            evidence_type="text",
            digest=DIGEST,
            location=location,
        )
    assert caught.value.reason_code == "location_invalid"


def test_digest_kind_rejects_a_location_in_python_and_schema() -> None:
    with pytest.raises(EvidenceRefError) as caught:
        EvidenceRef(
            kind=EVIDENCE_REF_KIND_DIGEST,
            evidence_type="text",
            digest=DIGEST,
            location={"start": 0, "end": 1},
        )
    assert caught.value.reason_code == "location_not_allowed"
    payload = EvidenceRef.for_digest("text", DIGEST).to_dict()
    payload["location"] = {"start": 0, "end": 1}
    assert _errors(payload)


def test_text_span_without_location_fails_the_schema() -> None:
    payload = EvidenceRef.for_text_span(DIGEST, 0, 1).to_dict()
    del payload["location"]
    assert _errors(payload)


def test_json_and_bytes_constructors_hash_and_drop_the_content() -> None:
    document = {"round": 3, "state": "aggregated"}
    ref = EvidenceRef.for_json("round_manifest", document)

    expected = hashlib.sha256(
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert ref.digest == f"sha256:{expected}" == canonical_digest(document)
    assert ref.media_type == "application/json"
    assert "aggregated" not in ref.to_json()

    blob = EvidenceRef.for_bytes("checkpoint", b"synthetic-bytes")
    assert blob.digest == "sha256:" + hashlib.sha256(b"synthetic-bytes").hexdigest()


def test_canonical_digest_refuses_floats() -> None:
    with pytest.raises(EvidenceRefError) as caught:
        canonical_digest({"epsilon": 0.5})
    assert caught.value.reason_code == "document_not_canonical"


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("digest", "md5:" + "a" * 32, "digest_invalid"),
        ("digest", "sha256:" + "A" * 64, "digest_invalid"),
        ("evidence_type", "Round Manifest", "token_invalid"),
        ("media_type", "not a media type", "media_invalid"),
        ("evidence_schema", "/placeholder/path", "schema_invalid"),
        ("locator", "/placeholder/path", "locator_invalid"),
        ("locator", "https://placeholder.invalid/endpoint", "locator_invalid"),
    ],
)
def test_invalid_members_fail_without_echoing_values(
    field: str, value: str, reason: str
) -> None:
    payload = EvidenceRef.for_digest("round_manifest", DIGEST).to_dict()
    payload[field] = value

    with pytest.raises(EvidenceRefError) as caught:
        EvidenceRef.from_dict(payload)

    assert caught.value.reason_code == reason
    assert caught.value.field == field
    assert value not in str(caught.value)
    assert _errors(payload)


def test_forbidden_fields_are_refused_without_echoing_them() -> None:
    for case in FORBIDDEN_FIELD_CASES:
        payload = EvidenceRef.for_digest("round_manifest", DIGEST).to_dict()
        payload[case.field] = case.value

        with pytest.raises(EvidenceRefError) as caught:
            EvidenceRef.from_dict(payload)

        assert caught.value.reason_code == "field_unknown"
        message = str(caught.value)
        assert case.field not in message
        assert all(marker not in message for marker in MARKERS)
        assert _errors(payload)


def test_missing_and_wrong_version_members_are_refused() -> None:
    payload = EvidenceRef.for_digest("round_manifest", DIGEST).to_dict()
    del payload["digest"]
    with pytest.raises(EvidenceRefError) as missing:
        EvidenceRef.from_dict(payload)
    assert (missing.value.reason_code, missing.value.field) == (
        "field_missing",
        "digest",
    )

    payload = EvidenceRef.for_digest("round_manifest", DIGEST).to_dict()
    payload["schema_version"] = 2
    with pytest.raises(EvidenceRefError) as version:
        EvidenceRef.from_dict(payload)
    assert version.value.reason_code == "schema_version_unsupported"


@pytest.mark.parametrize(
    "text",
    [
        '{"digest": "x", "digest": "y"}',
        '{"schema_version": 1.0}',
        '{"schema_version": NaN}',
        "[]",
        "not json",
    ],
)
def test_strict_json_parsing(text: str) -> None:
    with pytest.raises(EvidenceRefError) as caught:
        EvidenceRef.from_json(text)
    assert caught.value.reason_code == "record_invalid"


def test_error_is_rooted_in_the_openmed_taxonomy() -> None:
    from openmed.core.errors import OpenMedError

    error = EvidenceRefError("digest_invalid", "digest")
    assert isinstance(error, OpenMedError)
    assert isinstance(error, ValueError)
    assert str(error) == "digest: digest_invalid"
