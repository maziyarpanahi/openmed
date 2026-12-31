"""Shared grounded-generation envelope vectors for the OpenMedKit parsers.

``tests/fixtures/parity/grounded_generation_v1.json`` is what the Swift and
Kotlin parsers replay. These tests prove every vector is what the Python
reference produces: valid envelopes parse and re-encode to the recorded
canonical JSON and digest, invalid envelopes fail with the recorded reason
code, and the recorded UTF-16 and UTF-8 offsets match the synthetic source.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from openmed.clinical.grounded_generation import (
    GROUNDED_GENERATION_ERROR_CODES,
    GROUNDED_GENERATION_SCHEMA_VERSION,
    MAX_CLAIMS,
    MAX_EVIDENCE_PER_CLAIM,
    SUPPORT_STATES,
    VERIFICATION_MODES,
    WITHHELD_REASONS,
    GroundedGeneration,
    GroundedGenerationError,
    GroundingSource,
    text_span_evidence,
)
from openmed.core.portable_bundle import MAX_SAFE_INTEGER

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "parity" / "generate_grounded_generation_vectors.py"
FIXTURE = ROOT / "tests" / "fixtures" / "parity" / "grounded_generation_v1.json"

SPEC = importlib.util.spec_from_file_location(
    "generate_grounded_generation_vectors", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
generator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = generator
SPEC.loader.exec_module(generator)

VECTORS: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
VALID = VECTORS["valid"]
INVALID = VECTORS["invalid"]
SPAN_BUILDS = VECTORS["span_builds"]
CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _case_id(case: dict[str, Any]) -> str:
    return case["id"]


def _utf16(text: str, offset: int) -> int:
    return len(text[:offset].encode("utf-16-le")) // 2


def _utf8(text: str, offset: int) -> int:
    return len(text[:offset].encode("utf-8"))


def test_fixture_is_what_the_python_reference_generates() -> None:
    assert generator.check(FIXTURE) == []


def test_header_pins_the_python_vocabularies() -> None:
    assert VECTORS["schema"] == "openmed.grounded_generation_vectors"
    assert VECTORS["version"] == 1
    assert VECTORS["synthetic_only"] is True
    assert VECTORS["offset_unit"] == "unicode_scalar"
    assert VECTORS["envelope_schema_version"] == GROUNDED_GENERATION_SCHEMA_VERSION
    assert VECTORS["error_codes"] == sorted(GROUNDED_GENERATION_ERROR_CODES)
    assert VECTORS["withheld_reasons"] == list(WITHHELD_REASONS)
    assert VECTORS["support_states"] == list(SUPPORT_STATES)
    assert VECTORS["verification_modes"] == list(VERIFICATION_MODES)
    assert VECTORS["limits"] == {
        "max_claims": MAX_CLAIMS,
        "max_evidence_per_claim": MAX_EVIDENCE_PER_CLAIM,
        "max_safe_integer": MAX_SAFE_INTEGER,
    }


def test_case_ids_are_unique_across_groups_and_schema_safe() -> None:
    ids = [case["id"] for group in (VALID, INVALID, SPAN_BUILDS) for case in group]
    assert len(ids) == len(set(ids))
    assert all(CASE_ID.fullmatch(case_id) for case_id in ids)


def test_vectors_cover_the_cases_the_kits_must_handle() -> None:
    codes = {case["code"] for case in INVALID}
    # Every reason a parser can raise is exercised; the adapter, builder and
    # claim-text codes cannot come from parsing the value-free form.
    parse_only = GROUNDED_GENERATION_ERROR_CODES - {
        "adapter_input_invalid",
        "claim_digest_mismatch",
        "claim_text_invalid",
        "envelope_invalid",
        "reference_mismatch",
        "reference_unknown",
        "regulatory_tier_missing",
        "request_mismatch",
        "task_not_supported",
    }
    assert codes == parse_only
    assert any(not case["expected"]["released"] for case in VALID)
    assert any(case["expected"]["source_kind"] == "image" for case in VALID)
    texts = [case["source_text"] for case in VALID if case["source_text"]]
    assert any(any(ord(char) > 0xFFFF for char in text) for text in texts)
    assert any(case["input_json"] != case["canonical_json"] for case in VALID)


@pytest.mark.parametrize("case", VALID, ids=_case_id)
def test_valid_envelope_parses_and_reencodes_the_canonical_json(
    case: dict[str, Any],
) -> None:
    envelope = GroundedGeneration.from_json(case["input_json"])
    expected = case["expected"]

    assert envelope.to_json() == case["canonical_json"]
    assert envelope.envelope_digest == case["envelope_digest"]
    digest = hashlib.sha256(case["canonical_json"].encode("utf-8")).hexdigest()
    assert case["envelope_digest"] == f"sha256:{digest}"
    assert GroundedGeneration.from_json(case["canonical_json"]) == envelope
    assert envelope.capability == expected["capability"]
    assert envelope.regulatory_tier.value == expected["regulatory_tier"]
    assert envelope.verification == expected["verification"]
    assert envelope.notice is not None
    assert envelope.notice.notice_id == expected["notice_id"]
    assert envelope.source.kind == expected["source_kind"]
    assert envelope.source.length == expected["source_length"]
    assert envelope.released is expected["released"]
    assert dict(envelope.withheld) == expected["withheld"]
    assert envelope.withheld_total == expected["withheld_total"]
    abstention = envelope.abstention
    assert (abstention and abstention.to_dict()) == expected["abstention"]
    assert len(envelope.claims) == expected["claim_count"]
    assert envelope.review_required is True
    for claim, row in zip(envelope.claims, expected["claims"], strict=True):
        assert claim.text is None
        assert claim.claim_digest == row["claim_digest"]
        assert claim.support == row["support"]
        assert claim.claim_class == row["claim_class"]
        for item, ref_row in zip(claim.evidence, row["evidence"], strict=True):
            assert item.ref.kind == ref_row["kind"]
            if item.box is not None:
                assert list(item.box) == ref_row["box"]
                continue
            assert (item.start, item.end) == (ref_row["start"], ref_row["end"])


@pytest.mark.parametrize(
    "case", [case for case in VALID if case["source_text"] is not None], ids=_case_id
)
def test_recorded_offsets_match_the_synthetic_source(case: dict[str, Any]) -> None:
    text = case["source_text"]
    assert (
        GroundingSource.for_text(text).to_dict()
        == json.loads(case["canonical_json"])["source"]
    )
    for row in case["expected"]["claims"]:
        for ref_row in row["evidence"]:
            start, end = ref_row["start"], ref_row["end"]
            assert ref_row["text"] == text[start:end]
            assert ref_row["utf16_start"] == _utf16(text, start)
            assert ref_row["utf16_end"] == _utf16(text, end)
            assert ref_row["utf8_start"] == _utf8(text, start)
            assert ref_row["utf8_end"] == _utf8(text, end)


@pytest.mark.parametrize(
    "case", [case for case in VALID if case["build"] is not None], ids=_case_id
)
def test_build_block_rebuilds_the_same_envelope(case: dict[str, Any]) -> None:
    rebuilt = generator._build(case["build"])

    assert rebuilt.to_json() == case["canonical_json"]
    claims = [claim["text"] for claim in case["build"]["claims"]]
    for claim, text in zip(rebuilt.claims, claims, strict=True):
        assert claim.text == text
        assert text not in repr(claim)
    # The value-free JSON never carries claim or source text.
    for text in claims + [case["source_text"] or ""]:
        if text:
            assert text not in case["canonical_json"]
            assert text not in case["input_json"]


@pytest.mark.parametrize("case", INVALID, ids=_case_id)
def test_invalid_envelope_fails_with_the_recorded_code(case: dict[str, Any]) -> None:
    with pytest.raises(GroundedGenerationError) as caught:
        GroundedGeneration.from_json(case["input_json"])

    assert caught.value.reason_code == case["code"]
    assert case["code"] in GROUNDED_GENERATION_ERROR_CODES
    message = str(caught.value)
    assert "sha256:" not in message
    assert "src_" not in message


@pytest.mark.parametrize("case", SPAN_BUILDS, ids=_case_id)
def test_span_build_matches_the_recorded_reference(case: dict[str, Any]) -> None:
    text, start, end = case["source_text"], case["start"], case["end"]
    if "code" in case:
        with pytest.raises(GroundedGenerationError) as caught:
            text_span_evidence(text, start, end)
        assert caught.value.reason_code == case["code"]
        return
    evidence = text_span_evidence(text, start, end)
    expected = case["expected"]
    covered = text[start:end].encode("utf-8")

    assert evidence.ref.to_json() == expected["ref_json"]
    assert expected["digest"] == f"sha256:{hashlib.sha256(covered).hexdigest()}"
    source_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert expected["source_digest"] == f"sha256:{source_digest}"
    assert expected["locator"] == f"src_{source_digest}"
    assert expected["source_length"] == len(text)
    assert expected["text"] == text[start:end]
    assert expected["utf16_start"] == _utf16(text, start)
    assert expected["utf16_end"] == _utf16(text, end)
    assert expected["utf8_start"] == _utf8(text, start)
    assert expected["utf8_end"] == _utf8(text, end)
