"""Tests for PHI-safe multimodal abstention records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from openmed.multimodal.abstention import (
    AbstentionReason,
    AbstentionRecord,
    AbstentionStage,
)
from openmed.multimodal.schemas import export_multimodal_schema

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = ROOT / "openmed/core/schemas/json/abstention_record.schema.json"
SCHEMA_ID = "https://openmed.life/schemas/abstention_record.schema.json"
GOLDEN_PATH = ROOT / "tests/fixtures/multimodal/abstention_v1.json"

VALID_RECORDS = (
    (AbstentionStage.PREFLIGHT, AbstentionReason.UNSUPPORTED_MEDIA),
    (AbstentionStage.PREFLIGHT, AbstentionReason.RESOURCE_LIMIT),
    (AbstentionStage.PREFLIGHT, AbstentionReason.PROVIDER_UNAVAILABLE),
    (AbstentionStage.DECODE, AbstentionReason.MALFORMED_MEDIA),
    (AbstentionStage.DECODE, AbstentionReason.RESOURCE_LIMIT),
    (AbstentionStage.DECODE, AbstentionReason.LOW_QUALITY),
    (AbstentionStage.INFERENCE, AbstentionReason.RESOURCE_LIMIT),
    (AbstentionStage.INFERENCE, AbstentionReason.LOW_QUALITY),
    (AbstentionStage.INFERENCE, AbstentionReason.PHI_UNCERTAINTY),
    (AbstentionStage.INFERENCE, AbstentionReason.SPEAKER_UNCERTAINTY),
    (AbstentionStage.INFERENCE, AbstentionReason.TEMPORAL_INSTABILITY),
    (AbstentionStage.INFERENCE, AbstentionReason.PROVIDER_UNAVAILABLE),
    (AbstentionStage.POST_PROCESS, AbstentionReason.RESOURCE_LIMIT),
    (AbstentionStage.POST_PROCESS, AbstentionReason.LOW_QUALITY),
    (AbstentionStage.POST_PROCESS, AbstentionReason.PHI_UNCERTAINTY),
    (AbstentionStage.POST_PROCESS, AbstentionReason.SPEAKER_UNCERTAINTY),
    (AbstentionStage.POST_PROCESS, AbstentionReason.TEMPORAL_INSTABILITY),
)

V1_RECORDS = VALID_RECORDS
NEW_CODE_STAGES = {
    AbstentionReason.CONSENT_UNAVAILABLE: (AbstentionStage.PREFLIGHT,),
    AbstentionReason.CONSENT_WITHDRAWN: tuple(AbstentionStage),
    AbstentionReason.CAPTURE_INTERRUPTED: (
        AbstentionStage.DECODE,
        AbstentionStage.INFERENCE,
        AbstentionStage.POST_PROCESS,
    ),
    AbstentionReason.LANGUAGE_UNSUPPORTED: (
        AbstentionStage.PREFLIGHT,
        AbstentionStage.INFERENCE,
        AbstentionStage.POST_PROCESS,
    ),
    AbstentionReason.LANGUAGE_UNCERTAIN: (
        AbstentionStage.INFERENCE,
        AbstentionStage.POST_PROCESS,
    ),
    AbstentionReason.POLICY_REFUSED: (
        AbstentionStage.PREFLIGHT,
        AbstentionStage.INFERENCE,
        AbstentionStage.POST_PROCESS,
    ),
}
VALID_RECORDS += tuple(
    (stage, reason) for reason, stages in NEW_CODE_STAGES.items() for stage in stages
)

INVALID_RECORDS = tuple(
    (stage, reason)
    for stage in AbstentionStage
    for reason in AbstentionReason
    if (stage, reason) not in VALID_RECORDS
)


def test_abstention_contract_is_available_from_public_multimodal_api() -> None:
    from openmed.multimodal import (
        ABSTENTION_SCHEMA_VERSION,
        AbstentionValidationError,
    )
    from openmed.multimodal import (
        AbstentionReason as PublicReason,
    )
    from openmed.multimodal import (
        AbstentionRecord as PublicRecord,
    )
    from openmed.multimodal import (
        AbstentionStage as PublicStage,
    )

    assert ABSTENTION_SCHEMA_VERSION == 1
    assert PublicReason is AbstentionReason
    assert PublicRecord is AbstentionRecord
    assert PublicStage is AbstentionStage
    assert issubclass(AbstentionValidationError, ValueError)


def test_every_stage_and_reason_round_trips(subtests) -> None:
    for stage, reason in VALID_RECORDS:
        with subtests.test(stage=stage, reason=reason):
            record = AbstentionRecord(stage=stage, reason=reason)

            assert AbstentionRecord.from_json(record.to_json()) == record


def test_json_is_deterministic_and_metadata_only() -> None:
    record = AbstentionRecord(
        stage=AbstentionStage.PREFLIGHT,
        reason=AbstentionReason.UNSUPPORTED_MEDIA,
    )

    assert record.to_json() == (
        '{"schema_version":1,"stage":"preflight","reason":"unsupported_media"}'
    )
    assert set(json.loads(record.to_json())) == {
        "schema_version",
        "stage",
        "reason",
    }


def test_invalid_stage_reason_combinations_fail_closed(subtests) -> None:
    for stage, reason in INVALID_RECORDS:
        with subtests.test(stage=stage, reason=reason):
            with pytest.raises(ValueError, match="reason is not valid for stage"):
                AbstentionRecord(stage=stage, reason=reason)


def test_invalid_payloads_do_not_echo_submitted_content(subtests) -> None:
    for payload in (
        {
            "schema_version": 1,
            "stage": "secret-stage-raw-ocr-text",
            "reason": "unsupported_media",
        },
        {
            "schema_version": 1,
            "stage": "preflight",
            "reason": "secret-reason-dicom-value",
        },
        {
            "schema_version": 1,
            "stage": "preflight",
            "reason": "unsupported_media",
            "transcript": "secret-transcript",
        },
    ):
        with subtests.test(payload=payload):
            submitted = json.dumps(payload)

            with pytest.raises(ValueError) as exc_info:
                AbstentionRecord.from_json(submitted)

            assert "secret" not in str(exc_info.value)
            assert "raw-ocr-text" not in str(exc_info.value)
            assert "dicom-value" not in str(exc_info.value)
            assert "secret-transcript" not in str(exc_info.value)


def test_malformed_or_incomplete_payloads_fail_closed(subtests) -> None:
    for payload in (
        "not-json",
        "[]",
        '{"schema_version":1,"stage":"preflight","stage":"decode",'
        '"reason":"unsupported_media"}',
        '{"schema_version":2,"stage":"preflight","reason":"unsupported_media"}',
        '{"schema_version":1,"stage":"preflight"}',
    ):
        with subtests.test(payload=payload):
            with pytest.raises(ValueError):
                AbstentionRecord.from_json(payload)


@pytest.mark.parametrize(("stage", "reason"), V1_RECORDS)
def test_all_legacy_records_are_byte_identical(stage, reason) -> None:
    golden = (
        '{"schema_version":1,"stage":"'
        + stage.value
        + '","reason":"'
        + reason.value
        + '"}'
    )
    assert AbstentionRecord(stage, reason).to_json().encode() == golden.encode()
    assert AbstentionRecord.from_json(golden).to_json() == golden


@pytest.mark.parametrize("reason", NEW_CODE_STAGES)
def test_new_codes_use_v2_and_have_no_content_fields(reason) -> None:
    record = AbstentionRecord(NEW_CODE_STAGES[reason][0], reason)
    assert record.schema_version == 2
    assert record.to_dict() == {
        "schema_version": 2,
        "stage": record.stage.value,
        "reason": reason.value,
    }
    for field in ("message", "transcript", "language", "consent", "path"):
        payload = record.to_dict() | {field: "SYNTHETIC_PRIVATE_SENTINEL"}
        with pytest.raises(ValueError) as caught:
            AbstentionRecord.from_dict(payload)
        assert "SYNTHETIC_PRIVATE_SENTINEL" not in str(caught.value)


@pytest.mark.parametrize(("stage", "reason"), VALID_RECORDS)
@pytest.mark.parametrize("version", [None, True, 0, 1, 2, 3, "2"])
def test_wire_versions_must_match_reason(stage, reason, version) -> None:
    payload = {"stage": stage.value, "reason": reason.value, "schema_version": version}
    required = 2 if reason in NEW_CODE_STAGES else 1
    if type(version) is int and version == required:
        assert AbstentionRecord.from_dict(payload).schema_version == required
    else:
        with pytest.raises(ValueError, match="schema_version is unsupported"):
            AbstentionRecord.from_dict(payload)


@pytest.fixture(scope="module")
def schema_validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def test_packaged_json_schema_matches_the_exporter() -> None:
    packaged = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    # Packaged schemas are published under openmed.life, so only $id differs.
    exported = export_multimodal_schema("abstention_record")
    assert packaged == exported | {"$id": SCHEMA_ID}


@pytest.mark.parametrize("version", [None, True, False, 0, 1, 2, 3, "1", "2"])
@pytest.mark.parametrize("reason", AbstentionReason)
@pytest.mark.parametrize("stage", AbstentionStage)
def test_json_schema_accepts_exactly_the_python_records(
    schema_validator, stage, reason, version
) -> None:
    payload = {"schema_version": version, "stage": stage.value, "reason": reason.value}
    try:
        record = AbstentionRecord.from_dict(payload)
    except ValueError:
        accepted = False
    else:
        accepted = True
        assert record.to_dict() == payload

    assert schema_validator.is_valid(payload) is accepted


def test_json_schema_accepts_every_golden_record(schema_validator) -> None:
    records = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["abstention_records"]

    assert records
    for record in records:
        schema_validator.validate(json.loads(record))


@pytest.mark.parametrize(
    "change",
    [
        {"message": "synthetic free text"},
        {"schema_version": 1},
        {"schema_version": True},
    ],
    ids=["extra-field", "wrong-version", "boolean-version"],
)
def test_json_schema_rejects_changed_records(schema_validator, change) -> None:
    record = AbstentionRecord(
        AbstentionStage.PREFLIGHT, AbstentionReason.CONSENT_UNAVAILABLE
    ).to_dict()
    schema_validator.validate(record)

    assert not schema_validator.is_valid(record | change)
