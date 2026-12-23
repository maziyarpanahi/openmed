"""Interop adapter spans carry EvidenceRef locators and detection metadata."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from openmed.core.schemas import OpenMedSpan, hmac_text_hash, load_schema
from openmed.core.schemas.span import (
    DETECTION_METADATA_KEY,
    SpanEvidenceError,
    is_span_text_locator,
)
from openmed.interop._pii import canonical_redaction

KEY = "synthetic-interop-key"
SOURCE_TEXT = "Patient Rowan Example called 555-0100 from ward 7B."
SURFACES = (
    ("Rowan Example", "NAME", ["model:synthetic", "rules:name"], 0.7),
    ("555-0100", "PHONE", ["safety_sweep"], 0.5),
    ("ward 7B", "LOCATION", "synthetic-detector", None),
)


def _result() -> SimpleNamespace:
    entities = []
    redacted = SOURCE_TEXT
    for index, (surface, label, sources, threshold) in enumerate(SURFACES):
        start = SOURCE_TEXT.index(surface)
        entity = {
            "label": label,
            "start": start,
            "end": start + len(surface),
            "confidence": 0.9,
            "redacted_text": f"[PHI_{index}]",
            "sources": sources,
        }
        if threshold is not None:
            entity["threshold"] = threshold
        entities.append(SimpleNamespace(**entity))
    for entity in reversed(entities):
        redacted = (
            redacted[: entity.start] + entity.redacted_text + redacted[entity.end :]
        )
    return SimpleNamespace(deidentified_text=redacted, pii_entities=entities)


def _spans() -> tuple[OpenMedSpan, ...]:
    return canonical_redaction(
        _result(),
        source_text=SOURCE_TEXT,
        doc_id="synthetic-interop-doc",
        hash_secret=KEY,
    ).spans


def test_every_adapter_span_validates_against_the_span_schema():
    validator = Draft202012Validator(load_schema("span"))

    spans = _spans()

    assert len(spans) == len(SURFACES)
    for span in spans:
        payload = span.to_dict()
        validator.validate(payload)
        assert payload["schema_version"] == 2
        assert OpenMedSpan.from_dict(payload) == span


def test_each_span_carries_exactly_its_own_text_locator():
    for span in _spans():
        (locator,) = span.evidence
        assert is_span_text_locator(span, locator)
        assert locator.location == {"start": span.start, "end": span.end}
        assert span.text_hash == hmac_text_hash(SOURCE_TEXT[span.start : span.end], KEY)


def test_sources_and_thresholds_keep_their_values_under_detection():
    spans = _spans()

    assert [span.metadata[DETECTION_METADATA_KEY] for span in spans] == [
        {"sources": ["model:synthetic", "rules:name"], "threshold": 0.7},
        {"sources": ["safety_sweep"], "threshold": 0.5},
        {"sources": ["synthetic-detector"]},
    ]
    assert [span.detector for span in spans] == [
        "model:synthetic",
        "safety_sweep",
        "synthetic-detector",
    ]
    assert all(span.metadata["adapter"] == "openmed" for span in spans)


def test_locators_and_detection_never_contain_surface_text():
    for span in _spans():
        rendered = json.dumps(
            [span.to_dict()["evidence"], span.metadata[DETECTION_METADATA_KEY]]
        )
        for surface, *_ in SURFACES:
            assert surface not in rendered


def test_empty_entity_range_has_no_locator():
    result = SimpleNamespace(
        deidentified_text=SOURCE_TEXT,
        pii_entities=[SimpleNamespace(label="NAME", start=8, end=8, sources=())],
    )

    (span,) = canonical_redaction(
        result, source_text=SOURCE_TEXT, doc_id="synthetic", hash_secret=KEY
    ).spans

    assert span.evidence == ()
    assert DETECTION_METADATA_KEY not in span.metadata


def test_supplied_v2_spans_round_trip_and_mapping_evidence_is_refused():
    spans = _spans()
    supplied = SimpleNamespace(
        deidentified_text="redacted",
        spans=[span.to_dict() for span in spans],
    )

    assert (
        canonical_redaction(
            supplied, source_text=SOURCE_TEXT, doc_id="synthetic", hash_secret=KEY
        ).spans
        == spans
    )

    stale = spans[0].to_dict()
    stale["evidence"] = {"sources": ["model:synthetic"], "threshold": 0.7}
    with pytest.raises(SpanEvidenceError):
        canonical_redaction(
            SimpleNamespace(deidentified_text="redacted", spans=[stale]),
            source_text=SOURCE_TEXT,
            doc_id="synthetic",
            hash_secret=KEY,
        )
