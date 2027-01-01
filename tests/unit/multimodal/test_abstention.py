"""Tests for PHI-safe multimodal abstention records.

Run ``python -m tests.unit.multimodal.test_abstention --write`` from the
repository root to regenerate ``tests/fixtures/multimodal/abstention_v3.json``
from the stage tables declared below.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from openmed.multimodal.abstention import (
    ABSTENTION_LATEST_SCHEMA_VERSION,
    GENERATIVE_ABSTENTION_REASONS,
    AbstentionReason,
    AbstentionRecord,
    AbstentionStage,
)

V3_FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures/multimodal/abstention_v3.json"
)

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
GENERATIVE_STAGES = (AbstentionStage.INFERENCE, AbstentionStage.POST_PROCESS)
GENERATIVE_CODE_STAGES = {
    AbstentionReason.INSUFFICIENT_EVIDENCE: GENERATIVE_STAGES,
    AbstentionReason.UNSUPPORTED_CLAIM: GENERATIVE_STAGES,
    AbstentionReason.SCHEMA_INCOMPLETE: GENERATIVE_STAGES,
    AbstentionReason.SCHEMA_VIOLATION: GENERATIVE_STAGES,
    AbstentionReason.CONTEXT_EXCEEDED: GENERATIVE_STAGES,
    AbstentionReason.PROVIDER_UNQUALIFIED: GENERATIVE_STAGES,
}
GENERATIVE_RECORDS = tuple(
    (stage, reason)
    for reason, stages in GENERATIVE_CODE_STAGES.items()
    for stage in stages
)
REFUSED_GENERATIVE_RECORDS = tuple(
    (stage, reason)
    for reason in GENERATIVE_CODE_STAGES
    for stage in (AbstentionStage.PREFLIGHT, AbstentionStage.DECODE)
)
VALID_RECORDS += GENERATIVE_RECORDS

INVALID_RECORDS = tuple(
    (stage, reason)
    for stage in AbstentionStage
    for reason in AbstentionReason
    if (stage, reason) not in VALID_RECORDS
)

NEWER_THAN_READER = "schema_version is newer than reader supports"
# Shared refusal codes in ``abstention_v3.json`` and the fixed Python messages
# they stand for. OpenMedKit's ``MultimodalAbstentionRecordError`` raw values
# are the same codes.
REFUSAL_MESSAGES = {
    "payload_invalid": ("payload is not valid JSON", "payload must be an object"),
    "fields_invalid": ("payload fields are invalid",),
    "schema_version_unsupported": ("schema_version is unsupported",),
    "schema_version_newer_than_reader": (NEWER_THAN_READER,),
    "stage_unsupported": ("stage is unsupported",),
    "reason_unsupported": ("reason is unsupported",),
    "reason_not_valid_for_stage": ("reason is not valid for stage",),
}


def _required_version(reason: AbstentionReason) -> int:
    if reason in GENERATIVE_CODE_STAGES:
        return 3
    return 2 if reason in NEW_CODE_STAGES else 1


def _wire(version: object, stage: str, reason: str) -> str:
    return json.dumps(
        {"schema_version": version, "stage": stage, "reason": reason},
        separators=(",", ":"),
    )


def _record_case(stage: AbstentionStage, reason: AbstentionReason, reader: int):
    version = _required_version(reason)
    return {
        "id": f"r{reader}/{stage.value}/{reason.value}",
        "reader_schema_version": reader,
        "wire": _wire(version, stage.value, reason.value),
        "schema_version": version,
        "stage": stage.value,
        "reason": reason.value,
    }


def _refusal_case(case_id: str, wire: str, reader: int, error: str):
    return {
        "id": case_id,
        "reader_schema_version": reader,
        "wire": wire,
        "error": error,
    }


def _build_v3_fixture() -> dict[str, object]:
    """Derive the shared v3 vectors from the tables declared in this module."""

    valid = set(VALID_RECORDS)
    records = [_record_case(stage, reason, 3) for stage, reason in VALID_RECORDS]
    records += [
        _record_case(stage, reason, 2)
        for stage, reason in VALID_RECORDS
        if _required_version(reason) <= 2
    ]
    records += [
        _record_case(stage, reason, 1)
        for stage, reason in VALID_RECORDS
        if _required_version(reason) == 1
    ]
    refusals = [
        _refusal_case(
            f"stage/{stage.value}/{reason.value}",
            _wire(_required_version(reason), stage.value, reason.value),
            3,
            "reason_not_valid_for_stage",
        )
        for stage in AbstentionStage
        for reason in AbstentionReason
        if (stage, reason) not in valid
    ]
    for reason in GENERATIVE_CODE_STAGES:
        for version in (1, 2):
            refusals.append(
                _refusal_case(
                    f"relabelled/v{version}/{reason.value}",
                    _wire(version, "inference", reason.value),
                    3,
                    "schema_version_unsupported",
                )
            )
    for stage, reason in GENERATIVE_RECORDS:
        refusals.append(
            _refusal_case(
                f"reader2/{stage.value}/{reason.value}",
                _wire(3, stage.value, reason.value),
                2,
                "schema_version_newer_than_reader",
            )
        )
    for reason in GENERATIVE_CODE_STAGES:
        refusals.append(
            _refusal_case(
                f"reader2/relabelled/{reason.value}",
                _wire(2, "inference", reason.value),
                2,
                "schema_version_newer_than_reader",
            )
        )
    refusals += [
        _refusal_case(
            "reader1/consent_unavailable",
            _wire(2, "preflight", "consent_unavailable"),
            1,
            "schema_version_newer_than_reader",
        ),
        _refusal_case(
            "reader1/schema_violation",
            _wire(3, "inference", "schema_violation"),
            1,
            "schema_version_newer_than_reader",
        ),
        _refusal_case(
            "reader3/future_version",
            _wire(4, "inference", "low_quality"),
            3,
            "schema_version_newer_than_reader",
        ),
        _refusal_case(
            "reader2/future_code",
            _wire(3, "inference", "synthetic_future_code"),
            2,
            "schema_version_newer_than_reader",
        ),
        _refusal_case(
            "unknown_reason",
            _wire(3, "inference", "synthetic_future_code"),
            3,
            "reason_unsupported",
        ),
        _refusal_case(
            "unknown_stage",
            _wire(3, "synthetic_stage", "schema_violation"),
            3,
            "stage_unsupported",
        ),
        _refusal_case(
            "boolean_version",
            _wire(True, "inference", "low_quality"),
            3,
            "schema_version_unsupported",
        ),
        _refusal_case(
            "string_version",
            _wire("3", "inference", "schema_violation"),
            3,
            "schema_version_unsupported",
        ),
        _refusal_case(
            "float_version",
            _wire(3.0, "inference", "schema_violation"),
            3,
            "schema_version_unsupported",
        ),
        _refusal_case(
            "duplicate_stage",
            '{"schema_version":3,"stage":"inference","stage":"decode",'
            '"reason":"schema_violation"}',
            3,
            "fields_invalid",
        ),
        _refusal_case(
            "null_version",
            _wire(None, "inference", "schema_violation"),
            3,
            "schema_version_unsupported",
        ),
        _refusal_case(
            "extra_field",
            '{"schema_version":3,"stage":"inference",'
            '"reason":"schema_violation","message":"SYNTHETIC_SENTINEL"}',
            3,
            "fields_invalid",
        ),
        _refusal_case(
            "missing_reason",
            '{"schema_version":3,"stage":"inference"}',
            3,
            "fields_invalid",
        ),
        _refusal_case("array_payload", "[]", 3, "payload_invalid"),
        _refusal_case("not_json", "not-json", 3, "payload_invalid"),
    ]
    return {
        "schema": "openmed.multimodal.abstention_vectors",
        "version": 3,
        "synthetic": True,
        "latest_schema_version": 3,
        "stages": [stage.value for stage in AbstentionStage],
        "reasons": [
            {
                "reason": reason.value,
                "schema_version": _required_version(reason),
                "stages": [
                    stage.value for stage in AbstentionStage if (stage, reason) in valid
                ],
            }
            for reason in AbstentionReason
        ],
        "records": records,
        "refusals": refusals,
    }


def _render_v3_fixture() -> str:
    return json.dumps(_build_v3_fixture(), indent=2, ensure_ascii=True) + "\n"


def test_abstention_contract_is_available_from_public_multimodal_api() -> None:
    from openmed.multimodal import (
        ABSTENTION_LATEST_SCHEMA_VERSION as PublicLatest,
    )
    from openmed.multimodal import (
        ABSTENTION_SCHEMA_VERSION,
        AbstentionValidationError,
    )
    from openmed.multimodal import (
        GENERATIVE_ABSTENTION_REASONS as PublicGenerative,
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
    assert PublicLatest == ABSTENTION_LATEST_SCHEMA_VERSION == 3
    assert PublicGenerative is GENERATIVE_ABSTENTION_REASONS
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
@pytest.mark.parametrize("version", [None, True, 0, 1, 2, 3, 4, "2"])
def test_wire_versions_must_match_reason(stage, reason, version) -> None:
    payload = {"stage": stage.value, "reason": reason.value, "schema_version": version}
    required = _required_version(reason)
    if type(version) is int and version == required:
        assert AbstentionRecord.from_dict(payload).schema_version == required
    elif type(version) is int and version > ABSTENTION_LATEST_SCHEMA_VERSION:
        with pytest.raises(ValueError, match=NEWER_THAN_READER):
            AbstentionRecord.from_dict(payload)
    else:
        with pytest.raises(ValueError, match="schema_version is unsupported"):
            AbstentionRecord.from_dict(payload)


def test_generative_vocabulary_is_exactly_the_issued_codes() -> None:
    assert GENERATIVE_ABSTENTION_REASONS == frozenset(GENERATIVE_CODE_STAGES)
    assert {reason.value for reason in GENERATIVE_ABSTENTION_REASONS} == {
        "insufficient_evidence",
        "unsupported_claim",
        "schema_incomplete",
        "schema_violation",
        "context_exceeded",
        "provider_unqualified",
    }
    assert {reason.schema_version for reason in AbstentionReason} == {1, 2, 3}
    assert all(reason.schema_version == 3 for reason in GENERATIVE_ABSTENTION_REASONS)


@pytest.mark.parametrize(
    ("stage", "reason"),
    GENERATIVE_RECORDS,
    ids=[f"{stage.value}-{reason.value}" for stage, reason in GENERATIVE_RECORDS],
)
def test_generative_codes_serialize_with_v3_and_round_trip(stage, reason) -> None:
    record = AbstentionRecord(stage, reason)
    golden = _wire(3, stage.value, reason.value)

    assert record.schema_version == 3
    assert record.to_json().encode() == golden.encode()
    assert record.to_dict() == {
        "schema_version": 3,
        "stage": stage.value,
        "reason": reason.value,
    }
    assert AbstentionRecord.from_json(golden) == record
    assert AbstentionRecord.from_json(golden.encode()) == record
    assert AbstentionRecord.from_dict(record.to_dict()) == record
    assert AbstentionRecord(stage, reason, schema_version=3) == record


@pytest.mark.parametrize(
    ("stage", "reason"),
    REFUSED_GENERATIVE_RECORDS,
    ids=[
        f"{stage.value}-{reason.value}" for stage, reason in REFUSED_GENERATIVE_RECORDS
    ],
)
def test_generative_codes_are_refused_at_preflight_and_decode(stage, reason) -> None:
    with pytest.raises(ValueError, match="reason is not valid for stage"):
        AbstentionRecord(stage, reason)
    with pytest.raises(ValueError, match="reason is not valid for stage"):
        AbstentionRecord.from_json(_wire(3, stage.value, reason.value))


@pytest.mark.parametrize(
    "reason",
    tuple(GENERATIVE_CODE_STAGES),
    ids=[reason.value for reason in GENERATIVE_CODE_STAGES],
)
def test_generative_codes_have_no_content_fields(reason) -> None:
    record = AbstentionRecord(AbstentionStage.INFERENCE, reason)
    for field in ("message", "claim", "prompt", "output", "schema_path"):
        payload = record.to_dict() | {field: "SYNTHETIC_PRIVATE_SENTINEL"}
        with pytest.raises(ValueError) as caught:
            AbstentionRecord.from_dict(payload)
        assert "SYNTHETIC_PRIVATE_SENTINEL" not in str(caught.value)


@pytest.mark.parametrize(
    ("stage", "reason"),
    GENERATIVE_RECORDS,
    ids=[f"{stage.value}-{reason.value}" for stage, reason in GENERATIVE_RECORDS],
)
@pytest.mark.parametrize("claimed", [3, 2, 1], ids=["v3", "relabelled-v2", "v1"])
def test_v2_reader_refuses_v3_codes_with_fixed_error(stage, reason, claimed) -> None:
    wire = _wire(claimed, stage.value, reason.value)

    with pytest.raises(ValueError) as caught:
        AbstentionRecord.from_json(wire, max_schema_version=2)

    assert str(caught.value) == NEWER_THAN_READER
    assert caught.value.__cause__ is None
    with pytest.raises(ValueError) as caught_dict:
        AbstentionRecord.from_dict(json.loads(wire), max_schema_version=2)
    assert str(caught_dict.value) == NEWER_THAN_READER


@pytest.mark.parametrize(
    ("stage", "reason"),
    tuple(pair for pair in VALID_RECORDS if _required_version(pair[1]) <= 2),
    ids=[
        f"{stage.value}-{reason.value}"
        for stage, reason in VALID_RECORDS
        if _required_version(reason) <= 2
    ],
)
def test_v2_reader_still_reads_v1_and_v2_records(stage, reason) -> None:
    record = AbstentionRecord(stage, reason)

    assert AbstentionRecord.from_json(record.to_json(), max_schema_version=2) == record
    if record.schema_version == 2:
        with pytest.raises(ValueError, match=NEWER_THAN_READER):
            AbstentionRecord.from_json(record.to_json(), max_schema_version=1)
    else:
        assert AbstentionRecord.from_json(record.to_json(), max_schema_version=1) == (
            record
        )


def test_newer_version_refusal_does_not_echo_submitted_content() -> None:
    for wire in (
        _wire(9, "inference", "SYNTHETIC_PRIVATE_SENTINEL"),
        _wire(3, "SYNTHETIC_PRIVATE_SENTINEL", "schema_violation"),
    ):
        with pytest.raises(ValueError) as caught:
            AbstentionRecord.from_json(wire, max_schema_version=2)
        assert str(caught.value) == NEWER_THAN_READER
        assert "SYNTHETIC_PRIVATE_SENTINEL" not in repr(caught.value)


@pytest.mark.parametrize(
    "reader",
    [0, 4, -1, True, False, "3", None, 2.0],
    ids=["zero", "four", "negative", "true", "false", "string", "none", "float"],
)
def test_reader_version_must_be_a_known_schema_version(reader) -> None:
    payload = _wire(1, "preflight", "unsupported_media")
    with pytest.raises(ValueError, match="max_schema_version is unsupported"):
        AbstentionRecord.from_json(payload, max_schema_version=reader)
    with pytest.raises(ValueError, match="max_schema_version is unsupported"):
        AbstentionRecord.from_dict(json.loads(payload), max_schema_version=reader)


def test_v3_fixture_is_current() -> None:
    assert V3_FIXTURE.read_text(encoding="utf-8") == _render_v3_fixture()


def test_v3_fixture_covers_every_stage_and_reason_pair() -> None:
    fixture = json.loads(V3_FIXTURE.read_text(encoding="utf-8"))
    accepted = {
        (row["stage"], row["reason"])
        for row in fixture["records"]
        if row["reader_schema_version"] == 3
    }
    refused = {
        tuple(json.loads(row["wire"])[key] for key in ("stage", "reason"))
        for row in fixture["refusals"]
        if row["id"].startswith("stage/")
    }

    assert fixture["synthetic"] is True
    assert fixture["latest_schema_version"] == ABSTENTION_LATEST_SCHEMA_VERSION
    assert accepted.isdisjoint(refused)
    assert accepted | refused == {
        (stage.value, reason.value)
        for stage in AbstentionStage
        for reason in AbstentionReason
    }
    assert len({row["id"] for row in fixture["records"]}) == len(fixture["records"])
    assert len({row["id"] for row in fixture["refusals"]}) == len(fixture["refusals"])


def test_v3_fixture_records_replay_byte_for_byte(subtests) -> None:
    fixture = json.loads(V3_FIXTURE.read_text(encoding="utf-8"))
    for row in fixture["records"]:
        with subtests.test(case=row["id"]):
            record = AbstentionRecord.from_json(
                row["wire"], max_schema_version=row["reader_schema_version"]
            )
            assert record.schema_version == row["schema_version"]
            assert record.stage.value == row["stage"]
            assert record.reason.value == row["reason"]
            assert record.to_json().encode() == row["wire"].encode()


def test_v3_fixture_refusals_raise_the_shared_codes(subtests) -> None:
    fixture = json.loads(V3_FIXTURE.read_text(encoding="utf-8"))
    for row in fixture["refusals"]:
        with subtests.test(case=row["id"]):
            with pytest.raises(ValueError) as caught:
                AbstentionRecord.from_json(
                    row["wire"], max_schema_version=row["reader_schema_version"]
                )
            assert str(caught.value) in REFUSAL_MESSAGES[row["error"]]
            assert "SYNTHETIC" not in str(caught.value)


if __name__ == "__main__":  # pragma: no cover - fixture maintenance entry point
    if sys.argv[1:] == ["--write"]:
        V3_FIXTURE.write_text(_render_v3_fixture(), encoding="utf-8")
    else:
        sys.stdout.write(_render_v3_fixture())
