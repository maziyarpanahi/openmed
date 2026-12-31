"""Synthetic offline tests for resolving model-quoted evidence to offsets."""

from __future__ import annotations

import unicodedata

import pytest

from openmed.clinical.grounded_generation import (
    QUOTE_AMBIGUOUS,
    QUOTE_NOT_FOUND,
    QUOTE_RESOLUTION_CODES,
    QUOTE_WITHHELD_REASONS,
    WITHHELD_REASONS,
    GroundedClaim,
    GroundedEvidence,
    GroundedGeneration,
    GroundedGenerationError,
    GroundingSource,
    locator_for_digest,
    resolve_quoted_evidence,
)
from openmed.core.decoding import is_grapheme_boundary
from openmed.core.decoding.quotes import resolve_quote_span
from openmed.core.schemas.evidence_ref import EvidenceRef, sha256_digest
from openmed.mlx.maple import MapleResponseError, MapleSpan, parse_maple_task_response

SENTINEL = "SYNTHETIC-SENTINEL-Wren-2208"


def _offsets(ref: EvidenceRef) -> tuple[int, int]:
    return ref.location["start"], ref.location["end"]


def test_quote_occurring_twice_without_hint_is_ambiguous():
    quote = "aspirin daily"
    twice = "aspirin daily then aspirin daily"

    assert resolve_quoted_evidence(twice, quote) == QUOTE_AMBIGUOUS
    assert resolve_quote_span(twice, quote) == QUOTE_AMBIGUOUS
    assert QUOTE_AMBIGUOUS in QUOTE_RESOLUTION_CODES
    assert QUOTE_WITHHELD_REASONS[QUOTE_AMBIGUOUS] == "quote_ambiguous"
    assert set(QUOTE_WITHHELD_REASONS.values()) <= set(WITHHELD_REASONS)


def test_hint_breaks_ties_by_nearest_start_and_equal_distance_abstains():
    source = "aspirin then aspirin then aspirin"

    first = resolve_quoted_evidence(source, "aspirin", hint=0)
    last = resolve_quoted_evidence(source, "aspirin", hint=len(source))
    middle = resolve_quoted_evidence(source, "aspirin", hint=14)

    assert _offsets(first) == (0, 7)
    assert _offsets(last) == (26, 33)
    assert _offsets(middle) == (13, 20)
    assert resolve_quote_span("ab ab", "ab", hint=1) == (0, 2)
    # Starts 0 and 4 are both 2 away from the hint: a tie is not guessed.
    assert resolve_quote_span("ab..ab", "ab", hint=2) == QUOTE_AMBIGUOUS


def test_unique_exact_quote_resolves_to_value_free_reference():
    source = f"Synthetic note. {SENTINEL} takes aspirin daily."
    quote = "aspirin daily"

    ref = resolve_quoted_evidence(source, quote)

    start, end = _offsets(ref)
    assert source[start:end] == quote
    assert ref.kind == "text_span" and ref.evidence_type == "text"
    assert ref.digest == sha256_digest(quote.encode("utf-8"))
    assert ref.locator == locator_for_digest(GroundingSource.for_text(source).digest)
    assert SENTINEL not in ref.to_json() and quote not in ref.to_json()
    envelope = GroundedGeneration(
        capability="generate_text",
        regulatory_tier="assistive_review",
        source=GroundingSource.for_text(source),
        claims=(
            GroundedClaim(text="Aspirin daily.", evidence=(GroundedEvidence(ref),)),
        ),
    )
    assert envelope.claims[0].evidence[0].start == start


def test_normalization_only_difference_resolves_to_original_offsets():
    decomposed = "Caf\u0065\u0301 visit noted. Pre\u0301sence confirmed."
    composed_quote = unicodedata.normalize("NFC", "Pre\u0301sence confirmed")
    assert composed_quote not in decomposed

    ref = resolve_quoted_evidence(decomposed, composed_quote)

    start, end = _offsets(ref)
    assert decomposed[start:end] == "Pre\u0301sence confirmed"
    assert end - start == len(composed_quote) + 1

    composed_source = unicodedata.normalize("NFC", decomposed)
    decomposed_quote = "Caf\u0065\u0301 visit"
    start, end = _offsets(resolve_quoted_evidence(composed_source, decomposed_quote))
    assert composed_source[start:end] == "Caf\u00e9 visit"


@pytest.mark.parametrize(
    ("source", "quote", "expected"),
    [
        pytest.param("Patient A\u0301da called.", "A", "A\u0301", id="combining-mark"),
        pytest.param(
            "Seen by \U0001f469\u200d\u2695\ufe0f today.",
            "\U0001f469",
            "\U0001f469\u200d\u2695\ufe0f",
            id="emoji-zwj",
        ),
        pytest.param(
            "Flag \U0001f1e8\U0001f1e6 shown.",
            "\U0001f1e8",
            "\U0001f1e8\U0001f1e6",
            id="regional-indicator",
        ),
        pytest.param(
            "Wave \U0001f44b\U0001f3fd hello.",
            "\U0001f44b",
            "\U0001f44b\U0001f3fd",
            id="emoji-modifier",
        ),
        pytest.param("संक्षिप्त नोट", "क्ष", "क्षि", id="devanagari-conjunct"),
    ],
)
def test_combining_mark_and_emoji_sequences_are_never_split(source, quote, expected):
    ref = resolve_quoted_evidence(source, quote)

    start, end = _offsets(ref)
    assert is_grapheme_boundary(start, source) and is_grapheme_boundary(end, source)
    assert source[start:end] == expected


@pytest.mark.parametrize(
    ("source", "quote"),
    [
        pytest.param("aspirin daily", "Aspirin daily", id="case-is-not-folded"),
        pytest.param("aspirin  daily", "aspirin daily", id="whitespace-not-fuzzy"),
        pytest.param("aspirin daily", "aspirn daily", id="typo-not-fuzzy"),
        pytest.param("aspirin daily", "   ", id="blank-quote"),
        pytest.param("aspirin daily", "", id="empty-quote"),
        pytest.param("", "aspirin", id="empty-source"),
    ],
)
def test_unmatched_quotes_are_not_found(source, quote):
    assert resolve_quoted_evidence(source, quote) == QUOTE_NOT_FOUND
    assert QUOTE_WITHHELD_REASONS[QUOTE_NOT_FOUND] == "quote_not_found"


def test_excluded_ranges_skip_claimed_occurrences():
    source = "aspirin then aspirin"

    assert resolve_quote_span(source, "aspirin", exclude=[(0, 7)]) == (13, 20)
    assert resolve_quote_span(source, "aspirin", exclude=[(0, 20)]) == QUOTE_NOT_FOUND


def test_invalid_inputs_raise_value_free_errors():
    with pytest.raises(GroundedGenerationError) as caught:
        resolve_quoted_evidence(SENTINEL, b"bytes")
    assert caught.value.reason_code == "source_invalid"
    assert SENTINEL not in str(caught.value)
    with pytest.raises(GroundedGenerationError):
        resolve_quoted_evidence(SENTINEL, "S", hint=-1)
    with pytest.raises(TypeError) as raw:
        resolve_quote_span(SENTINEL, "S", exclude=[SENTINEL])
    assert SENTINEL not in str(raw.value)


def test_maple_parser_uses_shared_resolution_for_normalized_quotes():
    source = "Pre\u0301sence of cough noted."
    response = (
        '{"answer":"Cough is noted.","uncertainties":[],'
        '"evidence":[{"text":"'
        + unicodedata.normalize("NFC", "Pre\u0301sence")
        + '"}]}'
    )

    result = parse_maple_task_response("reasoning", response, source)

    assert result.evidence == (MapleSpan(0, 9, "EVIDENCE"),)


def test_maple_parser_keeps_document_order_and_ambiguous_repair_contract():
    ordered = parse_maple_task_response(
        "entities",
        '{"spans":['
        '{"label":"MEDICATION","text":"aspirin"},'
        '{"label":"MEDICATION","text":"aspirin"}'
        "]}",
        "aspirin then aspirin",
    )
    assert ordered.entities == (
        MapleSpan(0, 7, "MEDICATION"),
        MapleSpan(13, 20, "MEDICATION"),
    )
    with pytest.raises(MapleResponseError) as caught:
        parse_maple_task_response(
            "entities",
            '{"spans":[{"start":99,"end":100,"label":"MEDICATION","text":"aspirin"}]}',
            "aspirin then aspirin",
        )
    assert caught.value.code == "unmatched_span"
