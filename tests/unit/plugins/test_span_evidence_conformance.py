"""Detector plugins and the conformance kit use EvidenceRef span locators."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime

import pytest

from openmed.core import detector_plugins
from openmed.core.detector_plugins import (
    DetectorSpec,
    detect_indian_identifiers,
    register_detector,
)
from openmed.core.pipeline import Pipeline
from openmed.core.schemas import EvidenceRef, OpenMedSpan, hmac_text_hash
from openmed.core.schemas.span import (
    DETECTION_METADATA_KEY,
    SPAN_EVIDENCE_MAPPING,
    SpanEvidenceError,
    is_span_text_locator,
    span_text_locator,
)
from openmed.plugins.conformance import (
    REASON_INVALID_SPAN_EVIDENCE,
    check_plugin_conformance,
    main,
)
from openmed.processing.outputs import PredictionResult

PAN = "OMDBR7117R"
GSTIN = "06OMDBX7342DTZM"
INDIAN_TEXT = f"पैन नंबर {PAN}; GSTIN {GSTIN}."
PIPELINE_KEY = "synthetic-plugin-pipeline-key"
PLUGIN_KEY = "synthetic-plugin-key"
MARKER = "OPENMED_SYNTHETIC_PERSON"


@pytest.fixture(autouse=True)
def reset_detector_plugins():
    detector_plugins._reset_detector_registry_for_tests()
    yield
    detector_plugins._reset_detector_registry_for_tests()


def _empty_prediction(text: str, **kwargs) -> PredictionResult:
    return PredictionResult(
        text=text,
        entities=[],
        model_name=kwargs.get("model_name", "stub"),
        timestamp=datetime.now().isoformat(),
    )


def _assert_own_locator_only(span: OpenMedSpan) -> None:
    assert len(span.evidence) == 1
    assert is_span_text_locator(span, span.evidence[0])
    assert span.evidence[0].location == {"start": span.start, "end": span.end}


def test_builtin_detector_spans_carry_one_locator_and_validator_detection():
    spans = detect_indian_identifiers(INDIAN_TEXT, lang="hi")

    assert len(spans) == 2
    for span in spans:
        _assert_own_locator_only(span)
        detection = span.metadata[DETECTION_METADATA_KEY]
        assert detection["structure_valid"] is True
        assert detection["validator"] == span.metadata["validator"]
        assert detection["validator"] != "none"
        rendered = json.dumps([span.to_dict()["evidence"], detection])
        assert PAN not in rendered
        assert GSTIN not in rendered


def test_pipeline_rekeys_builtin_detector_locators():
    result = Pipeline(
        model_detector=_empty_prediction,
        lang="hi",
        use_safety_sweep=False,
        hmac_secret=PIPELINE_KEY,
    ).run(INDIAN_TEXT, method="mask")

    builtin = [
        span
        for span in result.stage("deterministic_detectors").spans
        if span.detector.startswith("builtin")
    ]
    assert len(builtin) == 2
    for span in builtin:
        _assert_own_locator_only(span)
        surface = INDIAN_TEXT[span.start : span.end]
        assert span.text_hash == hmac_text_hash(surface, PIPELINE_KEY)
        assert span.metadata[DETECTION_METADATA_KEY]["structure_valid"] is True


def _plugin_span(text: str, evidence) -> OpenMedSpan:
    start = text.index(MARKER)
    end = start + len(MARKER)
    return OpenMedSpan(
        doc_id="plugin-placeholder",
        start=start,
        end=end,
        text_hash=hmac_text_hash(MARKER, PLUGIN_KEY),
        entity_type="PERSON",
        canonical_label="PERSON",
        score=0.99,
        detector="local",
        evidence=evidence(start, end),
        metadata={DETECTION_METADATA_KEY: {"rule": "synthetic_marker"}},
    )


@pytest.mark.parametrize(
    "evidence",
    [
        lambda start, end: (),
        lambda start, end: span_text_locator(
            start, end, hmac_text_hash(MARKER, PLUGIN_KEY)
        ),
        lambda start, end: (
            *span_text_locator(start, end, hmac_text_hash(MARKER, PLUGIN_KEY)),
            EvidenceRef.for_text_span(hmac_text_hash("X", PLUGIN_KEY), 0, 1),
        ),
    ],
    ids=["no_locator", "own_locator", "extra_text_locator"],
)
def test_pipeline_gives_plugin_spans_a_pipeline_keyed_own_locator(evidence):
    document = EvidenceRef.for_json("synthetic_rule_pack", {"version": 1})

    def detect(text: str, **kwargs):
        del kwargs
        return (
            _plugin_span(text, lambda start, end: (*evidence(start, end), document)),
        )

    register_detector(
        DetectorSpec(name="marker", stage="fast_pii", languages=("en",), detect=detect)
    )
    text = f"Synthetic   fixture {MARKER}"

    result = Pipeline(
        model_detector=_empty_prediction,
        use_safety_sweep=False,
        hmac_secret=PIPELINE_KEY,
    ).run(text, method="mask")

    (plugin_span,) = result.stage("fast_pii_model").spans
    assert plugin_span.text_hash == hmac_text_hash(MARKER, PIPELINE_KEY)
    assert plugin_span.evidence == (
        *span_text_locator(plugin_span.start, plugin_span.end, plugin_span.text_hash),
        document,
    )
    # Emitted spans are rebuilt from the arbitrated entities and carry their
    # own locator on original-text offsets.
    (span,) = result.spans
    _assert_own_locator_only(span)
    assert span.text_hash == hmac_text_hash(MARKER, PIPELINE_KEY)
    assert span.metadata[DETECTION_METADATA_KEY] == {"rule": "synthetic_marker"}
    assert result.redacted_text == "Synthetic   fixture [PERSON]"


class _Recognizer:
    def __init__(self, recognize) -> None:
        self._recognize = recognize
        self.metadata = {
            "plugin_id": "synthetic-evidence-plugin",
            "component_id": "recognizer",
            "kind": "recognizer",
            "sdk_version": "1.0.0",
            "license": "Apache-2.0",
            "network_egress": False,
            "labels": ("PERSON",),
            "languages": ("en",),
        }

    def recognize(self, text: str, **kwargs):
        del kwargs
        return self._recognize(text)


def _probe_span(text: str, **overrides) -> OpenMedSpan:
    start = text.index(MARKER)
    end = start + len(MARKER)
    fields = {
        "doc_id": "synthetic-evidence-plugin",
        "start": start,
        "end": end,
        "text_hash": hmac_text_hash(MARKER, PLUGIN_KEY),
        "entity_type": "person",
        "canonical_label": "PERSON",
        "score": 1.0,
    }
    fields.update(overrides)
    return OpenMedSpan(**fields)


def _bypassed(text: str) -> tuple[OpenMedSpan, ...]:
    span = _probe_span(text)
    object.__setattr__(span, "evidence", {"rule": "synthetic"})
    return (span,)


def _unkeyed(text: str) -> tuple[OpenMedSpan, ...]:
    start = text.index(MARKER)
    digest = "sha256:" + hashlib.sha256(MARKER.encode("utf-8")).hexdigest()
    return (
        _probe_span(
            text,
            evidence=(EvidenceRef.for_text_span(digest, start, start + len(MARKER)),),
        ),
    )


def _out_of_bounds(text: str) -> tuple[OpenMedSpan, ...]:
    digest = hmac_text_hash(MARKER, PLUGIN_KEY)
    return (
        _probe_span(
            text,
            evidence=(EvidenceRef.for_text_span(digest, 0, len(text) + 5),),
        ),
    )


@pytest.mark.parametrize(
    ("recognize", "detail"),
    [
        (
            lambda text: (_probe_span(text, evidence={"rule": "synthetic"}),),
            SPAN_EVIDENCE_MAPPING,
        ),
        (_bypassed, "span_evidence_invalid"),
        (_unkeyed, "unkeyed_text_digest"),
        (_out_of_bounds, "locator_out_of_bounds"),
    ],
    ids=["mapping", "bypassed", "unkeyed_digest", "out_of_bounds"],
)
def test_conformance_reports_invalid_span_evidence_with_a_stable_reason(
    recognize, detail
):
    report = check_plugin_conformance((_Recognizer(recognize),))

    assert not report.passed
    (failure,) = report.failures
    assert failure.reason == REASON_INVALID_SPAN_EVIDENCE == "invalid_span_evidence"
    assert f"({detail})" in failure.message
    assert MARKER not in failure.format()
    assert failure.component_id == "synthetic-evidence-plugin:recognizer"


def test_conformance_accepts_locators_and_digest_references():
    def recognize(text: str):
        start = text.index(MARKER)
        digest = hmac_text_hash(MARKER, PLUGIN_KEY)
        return (
            _probe_span(
                text,
                evidence=(
                    *span_text_locator(start, start + len(MARKER), digest),
                    EvidenceRef.for_json("synthetic_rule_pack", {"version": 1}),
                ),
                metadata={DETECTION_METADATA_KEY: {"rule": "synthetic_marker"}},
            ),
        )

    assert check_plugin_conformance((_Recognizer(recognize),)).passed


def test_mapping_evidence_raises_a_typed_value_free_error():
    with pytest.raises(SpanEvidenceError) as raised:
        _probe_span(f"x {MARKER}", evidence={"rule": MARKER})

    assert isinstance(raised.value, TypeError)
    assert raised.value.reason_code == SPAN_EVIDENCE_MAPPING
    assert MARKER not in str(raised.value)


def test_conformance_cli_prints_the_reason_code(monkeypatch, capsys):
    import sys
    import types

    module = types.ModuleType("synthetic_mapping_evidence_plugin")
    module.plugin_components = lambda: (
        _Recognizer(lambda text: (_probe_span(text, evidence={"rule": "x"}),)),
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)

    assert main([f"{module.__name__}:plugin_components"]) == 1
    output = capsys.readouterr().out
    assert "- invalid_span_evidence: " in output
    assert "span_evidence_mapping" in output
    assert MARKER not in output
