"""Migrating pre-5.0 decision results to the receipted 2.0.0 document (#5164).

A 4.x result has no receipt and none can be issued for a past decision, so the
migration adds a ``not_recorded`` marker, reports the record as lossy and the
verifier never treats the marker as valid. All fixtures are synthetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from openmed.cli.main import main
from openmed.core.record_migrations import default_registry
from openmed.core.schemas import load_packaged_schema
from openmed.core.schemas.policy_receipt import (
    RECEIPT_NOT_RECORDED,
    VERIFICATION_REASON_CODES,
    PolicyReceiptError,
    is_not_recorded_receipt,
    not_recorded_receipt,
    verify_policy_receipt,
)
from openmed.structured.decision import (
    DECISION_RESULT_SCHEMA_VERSION,
    DecisionError,
    decide,
    decision_policy_receipt,
    decision_result_schema,
    migrate_decision_result,
)

pytestmark = pytest.mark.usefixtures("acknowledged_clinician_review")

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "migrations" / "decision_result"
DECISION_RESULT_SCHEMA = "openmed/core/schemas/json/decision_result.schema.json"
SECRET = b"synthetic-decision-migration-key-5164"
MARKER = {"receipt_type": "decision", "status": "not_recorded"}
# Values of the 4.x fixtures that must never reach a migrate report.
VALUE_CANARIES = (
    "assistive review evidence",
    "openmed.deterministic.fixed_option.v1",
    "openmed/deterministic-fixed-option",
    "Medium",
    "0.9318181818181818",
    "clinical_use_requires_review",
)


def _fixture(name: str, side: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name / f"{side}.json").read_text(encoding="utf-8"))


def _legacy_result() -> dict[str, Any]:
    return _fixture("1.2.0-to-2.0.0", "before")


def test_decision_migration_marks_a_4x_result_not_recorded_and_lossy() -> None:
    record = _legacy_result()
    original = json.loads(json.dumps(record))

    result = default_registry().migrate_record(record)

    assert record == original
    assert result.record == _fixture("1.2.0-to-2.0.0", "after")
    assert result.record["receipt"] == MARKER
    assert result.record["schema_version"] == DECISION_RESULT_SCHEMA_VERSION
    report = result.report
    assert (report.schema_id, report.source_version, report.target_version) == (
        "decision_result",
        "1.2.0",
        "2.0.0",
    )
    assert report.lossy is True
    assert report.added == ("/receipt",)
    assert report.dropped == ()
    rendered = json.dumps(report.to_dict(), sort_keys=True)
    for canary in VALUE_CANARIES:
        assert canary not in rendered


def test_decision_migration_output_validates_against_the_bumped_schema() -> None:
    migrated = default_registry().migrate_record(_legacy_result()).record

    Draft202012Validator(decision_result_schema()).validate(migrated)
    Draft202012Validator(load_packaged_schema(DECISION_RESULT_SCHEMA)).validate(
        migrated
    )
    # A service never answers with the marker, so its contract refuses it.
    issued = Draft202012Validator(decision_result_schema(allow_not_recorded=False))
    assert not issued.is_valid(migrated)
    # The legacy record itself is not a 2.0.0 document.
    assert not Draft202012Validator(decision_result_schema()).is_valid(_legacy_result())


def test_decision_migration_chains_every_4x_version_to_2_0_0() -> None:
    oldest = _fixture("1.0.0-to-1.1.0", "before")

    result = default_registry().migrate_record(oldest)

    assert result.report.source_version == "1.0.0"
    assert [step.to_version for step in result.report.steps] == [
        "1.1.0",
        "1.2.0",
        "2.0.0",
    ]
    assert result.report.lossy is True
    assert result.record["receipt"] == MARKER
    Draft202012Validator(decision_result_schema()).validate(result.record)
    current = default_registry().migrate_record(result.record)
    assert current.report.status == "current"


def test_decision_migration_check_cli_reports_lossy_without_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "stored-decision.json"
    path.write_text(json.dumps(_legacy_result()), encoding="utf-8")
    before = path.read_bytes()

    code = main(["migrate", "check", str(path), "--json"])
    json_out = capsys.readouterr().out
    human_code = main(["migrate", "check", str(path)])
    human_out = capsys.readouterr().out

    assert code == human_code == 0
    data = json.loads(json_out)["data"]
    assert data["status"] == "migratable"
    assert data["schema_id"] == "decision_result"
    assert (data["source_version"], data["target_version"]) == ("1.2.0", "2.0.0")
    assert data["lossy"] is True
    assert data["added"] == ["/receipt"]
    assert data["changed"] == ["/schema_version"]
    assert data["dropped"] == []
    assert data["written"] is False
    assert "(decision_result 1.2.0 -> 2.0.0, lossy)" in human_out
    assert path.read_bytes() == before
    for text in (json_out, human_out):
        for canary in VALUE_CANARIES:
            assert canary not in text
        assert str(tmp_path) not in text


def test_decision_migration_marker_never_verifies() -> None:
    marker = not_recorded_receipt("decision")

    assert marker == MARKER
    assert is_not_recorded_receipt(marker)
    assert RECEIPT_NOT_RECORDED in VERIFICATION_REASON_CODES
    for candidate in (marker, json.dumps(marker), json.dumps(marker).encode()):
        outcome = verify_policy_receipt(candidate, SECRET)
        assert outcome.valid is False
        assert not outcome
        assert outcome.reason_code == RECEIPT_NOT_RECORDED
        assert outcome.key_id is None
        assert outcome.receipt_digest is None

    migrated = default_registry().migrate_record(_legacy_result()).record
    assert verify_policy_receipt(migrated["receipt"], SECRET).reason_code == (
        RECEIPT_NOT_RECORDED
    )


@pytest.mark.parametrize(
    "candidate",
    [
        {**MARKER, "signature": None},
        {**MARKER, "digests": {}},
        {"status": "not_recorded"},
        {**MARKER, "status": "recorded"},
        {**MARKER, "receipt_type": "Decision"},
        "not json",
        ["not_recorded"],
    ],
    ids=[
        "signature_member",
        "digest_member",
        "no_type",
        "other_status",
        "bad_type",
        "text",
        "list",
    ],
)
def test_decision_migration_marker_lookalikes_are_invalid_receipts(
    candidate: Any,
) -> None:
    assert not is_not_recorded_receipt(candidate)
    outcome = verify_policy_receipt(candidate, SECRET)
    assert outcome.valid is False
    assert outcome.reason_code == "receipt_invalid"


def test_decision_migration_marker_rejects_malformed_receipt_types() -> None:
    with pytest.raises(PolicyReceiptError) as caught:
        not_recorded_receipt("Synthetic Type")

    assert caught.value.reason_code == "token_invalid"
    assert "Synthetic" not in str(caught.value)


def test_decision_migration_keeps_an_issued_receipt() -> None:
    issued = decide(
        {
            "mode": "fixed_choice",
            "input_text": "Synthetic marker ZX-5164 needs urgent review.",
            "options": ["urgent", "routine"],
        }
    ).to_dict()
    issued["future_metadata"] = {"synthetic": True}

    migrated = migrate_decision_result(issued, target_version="2.0.0")

    assert migrated["receipt"] == issued["receipt"]
    assert migrated["extensions"] == {"future_metadata": {"synthetic": True}}
    assert "future_metadata" not in migrated
    Draft202012Validator(decision_result_schema()).validate(migrated)
    assert decision_policy_receipt(migrated).decision == migrated["state"]
    with pytest.raises(DecisionError, match="major"):
        migrate_decision_result(issued, target_version="1.2.0")
    current = default_registry().migrate_record(migrated)
    assert current.report.status == "current"
