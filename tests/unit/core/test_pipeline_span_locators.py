"""Core pipeline spans carry one EvidenceRef text locator for their own range."""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from openmed.core.custom_recognizer import CustomRecognizer
from openmed.core.document_stream import deidentify_document_stream
from openmed.core.labels import ID_NUM
from openmed.core.pipeline import Pipeline
from openmed.core.schemas import EvidenceRef, OpenMedSpan, hmac_text_hash
from openmed.core.schemas.span import (
    DETECTION_METADATA_KEY,
    SPAN_TEXT_EVIDENCE_TYPE,
    is_span_text_locator,
    relocate_span,
    span_text_locator,
)
from openmed.core.streaming import StreamingDeidentifier
from openmed.processing.outputs import EntityPrediction, PredictionResult

SECRET = "synthetic-locator-key"
NAME = "Rowan Example"
EMAIL = "rowan.example@example.test"
MRN = "MRN 40011234"
WARD = "Ward Synthetic"
# Combining accent and repeated spaces make normalized and original offsets
# differ, so the locator must follow the remapping to original text.
TEXT = f"Café  note: {NAME} emailed {EMAIL}; {WARD} chart {MRN}."
SURFACES = (NAME, EMAIL, MRN, WARD)


def _name_detector(text: str, **kwargs) -> PredictionResult:
    entities = []
    if NAME in text:
        start = text.index(NAME)
        entities.append(
            EntityPrediction(
                text=NAME,
                label="NAME",
                start=start,
                end=start + len(NAME),
                confidence=0.97,
            )
        )
    return PredictionResult(
        text=text,
        entities=entities,
        model_name=kwargs.get("model_name", "stub"),
        timestamp=datetime.now().isoformat(),
    )


def _pipeline() -> Pipeline:
    return Pipeline(
        model_detector=_name_detector,
        use_safety_sweep=True,
        hmac_secret=SECRET,
        custom_recognizer={"deny_terms": [{"term": WARD, "label": "LOCATION"}]},
    )


def _assert_one_own_locator(span: OpenMedSpan) -> None:
    assert len(span.evidence) == 1
    (ref,) = span.evidence
    assert ref.kind == "text_span"
    assert ref.evidence_type == SPAN_TEXT_EVIDENCE_TYPE
    assert ref.location == {"start": span.start, "end": span.end}
    assert ref.digest == span.text_hash
    assert is_span_text_locator(span, ref)


def test_every_pipeline_span_carries_exactly_its_own_text_locator():
    result = _pipeline().run(TEXT, method="mask")

    assert len(result.spans) == 4
    assert {span.detector for span in result.spans} >= {
        "custom:deny",
        "rules:mrn_regex",
        "rules:regex",
    }
    for span in result.spans:
        _assert_one_own_locator(span)
        assert span.text_hash == hmac_text_hash(TEXT[span.start : span.end], SECRET)
        assert span.metadata["normalized_start"] != span.start
    for stage in result.stage_results:
        for span in stage.spans:
            _assert_one_own_locator(span)


def test_safety_sweep_spans_keep_rule_and_patterns_version_in_detection():
    result = _pipeline().run(TEXT, method="mask")

    swept = [span for span in result.spans if span.detector.startswith("rules:")]
    assert len(swept) == 2
    for span in swept:
        detection = span.metadata[DETECTION_METADATA_KEY]
        assert set(detection) >= {"rule", "patterns_version"}
        assert detection["rule"]["entity_type"]
        assert detection["patterns_version"]
        assert span.detection == detection
    model_span = next(
        span for span in result.spans if span.detector.startswith("model")
    )
    assert DETECTION_METADATA_KEY not in model_span.metadata
    deny_span = next(span for span in result.spans if span.detector == "custom:deny")
    assert "custom_recognizer" in deny_span.metadata[DETECTION_METADATA_KEY]


def test_locators_and_detection_never_contain_fixture_surfaces():
    result = _pipeline().run(TEXT, method="mask")
    spans = [span for stage in result.stage_results for span in stage.spans]
    spans.extend(result.spans)

    for span in spans:
        rendered = json.dumps(
            [span.to_dict()["evidence"], span.metadata.get(DETECTION_METADATA_KEY)],
            ensure_ascii=False,
        )
        for surface in SURFACES:
            assert surface not in rendered
    assert spans


def test_custom_recognizer_spans_carry_their_own_locator():
    recognizer = CustomRecognizer(deny_terms=[{"term": WARD, "label": "LOCATION"}])

    spans = recognizer.detect_spans(TEXT, doc_id="synthetic-doc", hmac_secret=SECRET)

    assert len(spans) == 1
    _assert_one_own_locator(spans[0])
    assert WARD not in json.dumps(spans[0].to_dict()["evidence"])


def test_streamed_spans_keep_locators_on_global_offsets():
    text = (
        "Email jane.patient@example.com about MRN 4111111111111111 and "
        "call 555-123-4567."
    )
    streamer = StreamingDeidentifier(
        pipeline=Pipeline(
            model_detector=_name_detector, use_safety_sweep=True, hmac_secret=SECRET
        ),
        max_buffer=48,
        method="mask",
    )
    for start in range(0, len(text), 7):
        list(streamer.feed(text[start : start + 7]))
    list(streamer.flush())

    assert streamer.spans
    for span in streamer.spans:
        _assert_one_own_locator(span)
        assert span.text_hash == hmac_text_hash(text[span.start : span.end], SECRET)


def test_document_stream_spans_keep_locators_on_global_offsets():
    text = f"Patient {NAME} emailed {EMAIL} today. " * 12

    result = deidentify_document_stream(
        text,
        window_chars=120,
        overlap_chars=40,
        pipeline=Pipeline(
            model_detector=_name_detector, use_safety_sweep=True, hmac_secret=SECRET
        ),
        method="mask",
    )

    assert len(result.spans) >= 12
    for span in result.spans:
        _assert_one_own_locator(span)
        assert span.text_hash == hmac_text_hash(text[span.start : span.end], SECRET)


def test_span_text_locator_is_empty_for_an_empty_range():
    digest = hmac_text_hash("x", SECRET)

    assert span_text_locator(3, 3, digest) == ()
    (ref,) = span_text_locator(3, 4, digest)
    assert ref == EvidenceRef.for_text_span(digest, 3, 4)


def test_relocate_span_moves_only_the_own_locator():
    digest = hmac_text_hash("MRN-0000", SECRET)
    other = EvidenceRef.for_text_span(hmac_text_hash("0000", SECRET), 14, 18)
    document = EvidenceRef.for_json("synthetic_document", {"page": 1})
    span = OpenMedSpan(
        doc_id="synthetic-doc",
        start=10,
        end=18,
        text_hash=digest,
        entity_type="medical_record_number",
        canonical_label=ID_NUM,
        evidence=(*span_text_locator(10, 18, digest), other, document),
    )
    new_digest = hmac_text_hash("MRN-0000 ", SECRET)

    moved = relocate_span(span, start=110, end=118)
    rehashed = relocate_span(span, start=0, end=9, text_hash=new_digest)

    assert moved.evidence == (*span_text_locator(110, 118, digest), other, document)
    assert rehashed.text_hash == new_digest
    assert rehashed.evidence[0] == span_text_locator(0, 9, new_digest)[0]
    assert rehashed.evidence[1:] == (other, document)
    empty = relocate_span(span, start=5, end=5)
    assert empty.evidence == (other, document)


@pytest.mark.parametrize("surface", SURFACES, ids=["name", "email", "mrn", "ward"])
def test_span_json_omits_surfaces(surface):
    result = _pipeline().run(TEXT, method="mask")

    assert surface not in json.dumps([span.to_dict() for span in result.spans])
