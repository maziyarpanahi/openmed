"""Shared EvidenceRef vectors that the native kits replay."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from openmed.core.schemas.evidence_ref import EvidenceRef, EvidenceRefError
from openmed.core.schemas.span import hmac_text_hash

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "parity" / "generate_evidence_ref_vectors.py"
FIXTURE = ROOT / "tests" / "fixtures" / "parity" / "evidence_ref_v1.json"

SPEC = importlib.util.spec_from_file_location("generate_evidence_ref_vectors", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
generator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = generator
SPEC.loader.exec_module(generator)

VECTORS: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
MATERIAL = VECTORS["test_keys"][0]["material"]
LEGACY_SPAN_FIELDS = {
    "action",
    "canonical_label",
    "detector",
    "doc_id",
    "end",
    "entity_type",
    "evidence",
    "metadata",
    "policy_label",
    "regulatory_tags",
    "replacement",
    "reversible_id",
    "schema_version",
    "score",
    "section",
    "start",
    "text_hash",
}


def _ids(group: str) -> list[str]:
    return [case["id"] for case in VECTORS[group]]


def _case(group: str, case_id: str) -> dict[str, Any]:
    return next(case for case in VECTORS[group] if case["id"] == case_id)


def test_fixture_is_current_and_synthetic() -> None:
    assert generator.check(FIXTURE) == []
    assert VECTORS["schema"] == "openmed.evidence_ref_vectors"
    assert VECTORS["version"] == 1
    assert VECTORS["synthetic_only"] is True
    assert VECTORS["test_keys"][0]["test_only"] is True
    for group in ("valid", "invalid", "text_locators", "legacy_spans"):
        ids = _ids(group)
        assert ids and len(ids) == len(set(ids)), group


def test_stale_fixture_is_reported_by_code(tmp_path: Path) -> None:
    stale = tmp_path / "evidence_ref_v1.json"
    stale.write_text("{}\n", encoding="utf-8")

    assert generator.check(stale) == ["fixture_stale path=evidence_ref_v1.json"]
    assert generator.check(tmp_path / "missing.json") == [
        "fixture_missing path=missing.json"
    ]


@pytest.mark.parametrize("case_id", _ids("valid"))
def test_valid_vectors_round_trip_byte_identically(case_id: str) -> None:
    case = _case("valid", case_id)
    ref = EvidenceRef.from_json(case["json"])

    assert ref.to_json() == case["json"]
    assert ref.ref_digest == case["ref_digest"]


@pytest.mark.parametrize("case_id", _ids("invalid"))
def test_invalid_vectors_fail_with_the_recorded_reason(case_id: str) -> None:
    case = _case("invalid", case_id)

    with pytest.raises(EvidenceRefError) as raised:
        EvidenceRef.from_json(case["json"])

    assert raised.value.reason_code == case["reason_code"]
    assert raised.value.field == case["field"]
    assert "SYNTHETIC-SURFACE-TEXT" not in str(raised.value)


@pytest.mark.parametrize("case_id", _ids("text_locators"))
def test_text_locators_use_the_keyed_text_hash(case_id: str) -> None:
    case = _case("text_locators", case_id)
    covered = case["text"][case["start"] : case["end"]]
    ref = EvidenceRef.for_text_span(
        hmac_text_hash(covered, MATERIAL),
        case["start"],
        case["end"],
        evidence_type=case["evidence_type"],
        locator=case["locator"],
    )

    assert ref.to_json() == case["expected"]
    assert covered not in case["expected"]


@pytest.mark.parametrize("case_id", _ids("legacy_spans"))
def test_legacy_spans_are_stored_4x_records(case_id: str) -> None:
    case = _case("legacy_spans", case_id)
    span = case["span"]

    assert set(span) == LEGACY_SPAN_FIELDS
    assert span["schema_version"] == 1
    assert isinstance(span["evidence"], dict)
    assert case["expected_evidence"] == []
    assert case["expected_note"] == "legacy_mapping"
