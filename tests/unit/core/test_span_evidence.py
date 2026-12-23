"""OpenMedSpan evidence is a list of EvidenceRef locators (span schema v2)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from openmed.core.labels import ID_NUM
from openmed.core.schemas import (
    CURRENT_SCHEMA_VERSION,
    EvidenceRef,
    EvidenceRefError,
    OpenMedSpan,
    build_schema_snapshot,
    compare_schema_drift,
    hmac_text_hash,
    load_all_schemas,
    load_schema,
    load_schema_snapshot,
    schema_fingerprint,
)
from openmed.core.schemas.span import (
    DETECTION_EVIDENCE_KEYS,
    DETECTION_METADATA_KEY,
    EVIDENCE_REFS_KEY,
    SPAN_EVIDENCE_MIGRATION_RULE,
    SPAN_SCHEMA_VERSION_V1,
    read_span_v1,
)

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_DIR = ROOT / "openmed/core/schemas/json"
SENTINEL = "synthetic-evidence-sentinel-5092"
SECRET = "synthetic-span-evidence-key"
TEXT_HASH = hmac_text_hash("MRN-1234", SECRET)
# Fingerprint of the 4.3 span schema, frozen as span_v1.schema.json.
SPAN_V1_FINGERPRINT = (
    "sha256:8a8dbf4cda1caaba56b90bd8817819fa4b16b08d0ab32c582c51081e36ced5e9"
)
BASE = {
    "doc_id": "synthetic-doc",
    "start": 10,
    "end": 18,
    "text_hash": TEXT_HASH,
    "entity_type": "medical_record_number",
    "canonical_label": ID_NUM,
}


def _locators() -> tuple[EvidenceRef, ...]:
    return (
        EvidenceRef.for_text_span(TEXT_HASH, 10, 18),
        EvidenceRef.for_text_span(
            hmac_text_hash("1234", SECRET), 14, 18, locator="doc_" + "a" * 16
        ),
    )


def _span(**overrides) -> OpenMedSpan:
    return OpenMedSpan(**{**BASE, **overrides})


def _v1_record(**overrides) -> dict:
    record = {
        "schema_version": 1,
        **BASE,
        "policy_label": "DIRECT_IDENTIFIER",
        "regulatory_tags": ["hipaa:id"],
        "score": 0.9,
        "detector": "rules:regex",
        "evidence": {"rule": "synthetic_rule", "patterns_version": "1"},
        "action": "keep",
        "replacement": None,
        "reversible_id": None,
        "section": None,
        "metadata": {},
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize(
    "evidence",
    [
        {"rule": SENTINEL},
        {EVIDENCE_REFS_KEY: [_locators()[0].to_dict()]},
        {},
    ],
    ids=["free_form", "refs_member", "empty_mapping"],
)
def test_mapping_evidence_raises_type_error_naming_the_migrate_rule(evidence):
    with pytest.raises(TypeError) as raised:
        _span(evidence=evidence)

    message = str(raised.value)
    assert SPAN_EVIDENCE_MIGRATION_RULE in message
    assert "openmed migrate" in message
    assert SENTINEL not in message
    assert TEXT_HASH not in message
    assert BASE["doc_id"] not in message


@pytest.mark.parametrize(
    "evidence",
    [
        [_locators()[0].to_dict()],
        ["text"],
        "text_span",
        b"bytes",
        42,
    ],
    ids=["dict_item", "string_item", "string", "bytes", "integer"],
)
def test_non_evidence_ref_values_are_rejected(evidence):
    with pytest.raises(TypeError, match="list of EvidenceRef") as raised:
        _span(evidence=evidence)

    assert SENTINEL not in str(raised.value)


def test_two_text_locators_round_trip_and_validate_against_the_schema():
    locators = _locators()
    span = _span(
        evidence=list(locators),
        metadata={DETECTION_METADATA_KEY: {"rule": "synthetic_rule"}},
    )
    payload = span.to_dict()

    assert span.evidence == locators
    assert isinstance(span.evidence, tuple)
    assert payload["schema_version"] == CURRENT_SCHEMA_VERSION == 2
    assert payload["evidence"] == [ref.to_dict() for ref in locators]
    Draft202012Validator(load_schema("span")).validate(payload)
    assert OpenMedSpan.from_dict(payload) == span
    assert OpenMedSpan.from_json(span.to_json()) == span
    assert OpenMedSpan.from_dict(payload).evidence == locators


def test_evidence_defaults_to_an_empty_tuple_and_refs_alias_matches():
    span = _span()

    assert span.evidence == ()
    assert span.to_dict()["evidence"] == []
    assert span.evidence_refs == ()
    with_refs = _span(evidence=_locators())
    assert with_refs.evidence_refs is with_refs.evidence


def test_detection_metadata_is_a_copy_of_the_documented_member():
    span = _span(metadata={DETECTION_METADATA_KEY: {"validator": "luhn"}})

    detection = span.detection
    detection["validator"] = "changed"
    assert span.detection == {"validator": "luhn"}
    assert _span().detection == {}
    assert DETECTION_EVIDENCE_KEYS == (
        "rule",
        "patterns_version",
        "custom_recognizer",
        "structure_valid",
        "validator",
        "sources",
        "threshold",
    )


def test_from_dict_rejects_stored_v1_spans_with_the_migrate_rule():
    with pytest.raises(TypeError) as mapping_error:
        OpenMedSpan.from_dict(_v1_record(evidence={"rule": SENTINEL}))
    with pytest.raises(ValueError) as version_error:
        OpenMedSpan.from_dict(_v1_record(evidence=[]))

    for error in (mapping_error, version_error):
        assert SPAN_EVIDENCE_MIGRATION_RULE in str(error.value)
        assert SENTINEL not in str(error.value)
        assert TEXT_HASH not in str(error.value)


def test_from_dict_rejects_invalid_locators_without_echoing_values():
    payload = _span(evidence=_locators()).to_dict()
    payload["evidence"][0]["digest"] = SENTINEL

    with pytest.raises(EvidenceRefError) as raised:
        OpenMedSpan.from_dict(payload)

    assert raised.value.reason_code == "digest_invalid"
    assert SENTINEL not in str(raised.value)


def test_missing_or_null_evidence_reads_as_no_locators():
    payload = _span().to_dict()
    payload["evidence"] = None
    assert OpenMedSpan.from_dict(payload).evidence == ()
    del payload["evidence"]
    assert OpenMedSpan.from_dict(payload).evidence == ()


def test_span_schema_v2_references_the_evidence_ref_schema():
    schema = json.loads((SCHEMA_DIR / "span.schema.json").read_text())
    evidence_ref = json.loads((SCHEMA_DIR / "evidence_ref.schema.json").read_text())
    body = {
        key: value
        for key, value in evidence_ref.items()
        if key not in {"$id", "$schema", "title", "description", "schema_version"}
    }

    assert schema["schema_version"] == 2
    assert schema["properties"]["schema_version"]["const"] == 2
    evidence = schema["properties"]["evidence"]
    assert evidence["type"] == "array"
    assert evidence["items"] == {"$ref": "#/$defs/evidence_ref"}
    assert "deprecated" not in evidence
    assert schema["$defs"]["evidence_ref"] == body
    assert schema["$id"] == "https://openmed.dev/schemas/v2/span.schema.json"


def test_schema_rejects_mapping_evidence_and_text_bearing_locators():
    validator = Draft202012Validator(load_schema("span"))
    payload = _span(evidence=_locators()).to_dict()

    mapping = copy.deepcopy(payload)
    mapping["evidence"] = {"rule": "synthetic_rule"}
    assert list(validator.iter_errors(mapping))
    with_text = copy.deepcopy(payload)
    with_text["evidence"][0]["text"] = SENTINEL
    assert list(validator.iter_errors(with_text))
    no_location = copy.deepcopy(payload)
    del no_location["evidence"][0]["location"]
    assert list(validator.iter_errors(no_location))


def test_frozen_v1_schema_is_the_4_3_span_schema():
    v1 = json.loads((SCHEMA_DIR / "span_v1.schema.json").read_text())

    assert schema_fingerprint(v1) == SPAN_V1_FINGERPRINT
    assert v1["schema_version"] == SPAN_SCHEMA_VERSION_V1
    assert v1["properties"]["evidence"]["type"] == "object"
    assert v1["$id"] == "https://openmed.dev/schemas/v1/span.schema.json"


def test_fingerprint_snapshot_pins_span_v2_and_catches_unrecorded_edits():
    schemas = load_all_schemas()
    snapshot = load_schema_snapshot()

    assert snapshot["span"]["schema_version"] == 2
    assert snapshot["span"]["fingerprint"] == schema_fingerprint(schemas["span"])
    changed = copy.deepcopy(schemas["span"])
    changed["properties"]["evidence"]["maxItems"] = 8
    drift = compare_schema_drift("span", changed)
    assert drift.fingerprint != drift.snapshot_fingerprint
    assert build_schema_snapshot({**schemas, "span": changed}) != snapshot


def test_read_span_v1_reads_a_stored_4x_span_without_upgrading_it():
    record = _v1_record(policy_label=None)
    record_copy = copy.deepcopy(record)

    read = read_span_v1(record)

    assert record == record_copy
    assert read["schema_version"] == 1
    assert read["evidence"] == {"rule": "synthetic_rule", "patterns_version": "1"}
    assert read["policy_label"] == "DIRECT_IDENTIFIER"
    Draft202012Validator(
        json.loads((SCHEMA_DIR / "span_v1.schema.json").read_text())
    ).validate(read)
    read["evidence"]["rule"] = "changed"
    assert record["evidence"]["rule"] == "synthetic_rule"


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"schema_version": 2}, ValueError),
        ({"evidence": [SENTINEL]}, TypeError),
        ({"metadata": [SENTINEL]}, TypeError),
        ({"text_hash": SENTINEL}, ValueError),
        ({"start": SENTINEL}, ValueError),
        ({"canonical_label": "NOT_CANONICAL"}, ValueError),
        ({"regulatory_tags": SENTINEL}, ValueError),
    ],
    ids=[
        "v2_record",
        "list_evidence",
        "list_metadata",
        "bad_hash",
        "bad_offset",
        "bad_label",
        "bad_tags",
    ],
)
def test_read_span_v1_rejects_invalid_records_without_echoing_values(overrides, error):
    with pytest.raises(error) as raised:
        read_span_v1(_v1_record(**overrides))

    assert SENTINEL not in str(raised.value)
