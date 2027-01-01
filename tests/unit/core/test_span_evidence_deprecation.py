"""Typed span evidence and the 4.3 deprecation of free-form evidence keys."""

import dataclasses
import json
import warnings
from pathlib import Path

import pytest

from openmed.core.schemas import span as span_module
from openmed.core.schemas.evidence_ref import EvidenceRef, EvidenceRefError
from openmed.core.schemas.span import (
    EVIDENCE_REFS_KEY,
    FREE_FORM_EVIDENCE_WARNING_CODE,
    OpenMedSpan,
    schema_fingerprint,
)

TEXT_HASH = "hmac-sha256:" + "0" * 64
SENTINEL = "synthetic-evidence-sentinel-5261"
BASE = {
    "doc_id": "example",
    "start": 0,
    "end": 1,
    "text_hash": TEXT_HASH,
    "entity_type": "PERSON",
    "canonical_label": "PERSON",
}


@pytest.fixture(autouse=True)
def _fresh_warning_state(monkeypatch):
    # The warning is once per process; every test starts before it fired.
    monkeypatch.setattr(span_module, "_free_form_evidence_warned", False)


def _refs():
    return (
        EvidenceRef.for_text_span(TEXT_HASH, 0, 1, locator="doc_" + "a" * 16),
        EvidenceRef.for_json("round_manifest", {"round": 3}),
    )


def _deprecations(caught):
    return [item for item in caught if item.category is DeprecationWarning]


def _span(**overrides):
    return OpenMedSpan(**{**BASE, **overrides})


def test_free_form_evidence_round_trips_under_deprecated_schema():
    root = Path(__file__).resolve().parents[3]
    schemas = root / "openmed/core/schemas/json"
    schema = json.loads((schemas / "span.schema.json").read_text())
    evidence = schema["properties"]["evidence"]
    assert evidence["deprecated"] is True
    assert evidence["type"] == "object"
    assert "refs" in evidence["description"]
    pins = json.loads((schemas / "schema-fingerprints.json").read_text())
    assert pins["span"]["fingerprint"] == schema_fingerprint(schema)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        span = _span(evidence={"legacy": {"rank": 1}})
    assert OpenMedSpan.from_json(span.to_json()).evidence == span.evidence
    assert span.evidence_refs == ()


def test_typed_refs_round_trip_without_warning():
    refs = _refs()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        span = _span(evidence=list(refs))
        from_tuple = _span(evidence=refs)
        restored = OpenMedSpan.from_json(span.to_json())
        mapping_form = _span(
            evidence={EVIDENCE_REFS_KEY: [ref.to_dict() for ref in refs]}
        )
        empty = _span(evidence=[])

    assert _deprecations(caught) == []
    assert span.evidence == from_tuple.evidence == mapping_form.evidence
    assert set(span.evidence) == {EVIDENCE_REFS_KEY}
    assert span.to_dict()["evidence"] == {
        EVIDENCE_REFS_KEY: [ref.to_dict() for ref in refs]
    }
    assert span.evidence_refs == refs
    assert restored.evidence_refs == refs
    assert mapping_form.evidence_refs == refs
    assert empty.evidence == {}
    assert empty.evidence_refs == ()


def test_free_form_producer_warns_once_at_its_own_call_site():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = _span(evidence={"rule": SENTINEL})
        _span(evidence={"validator": SENTINEL})
        dataclasses.replace(first, action="redact")

    deprecations = _deprecations(caught)
    assert len(deprecations) == 1
    message = str(deprecations[0].message)
    assert message.startswith(f"[{FREE_FORM_EVIDENCE_WARNING_CODE}]")
    assert "5.0" in message
    assert SENTINEL not in message
    assert deprecations[0].filename == __file__
    # Existing producers keep working: the free-form keys are preserved.
    assert first.evidence == {"rule": SENTINEL}


def test_reading_stored_spans_never_warns_or_uses_up_the_warning():
    stored = json.dumps({**BASE, "evidence": {"legacy": SENTINEL}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        OpenMedSpan.from_json(stored)
        OpenMedSpan.from_dict(json.loads(stored))
    assert _deprecations(caught) == []
    assert span_module._free_form_evidence_warned is False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _span(evidence={"legacy": SENTINEL})
    assert len(_deprecations(caught)) == 1


def test_openmed_detectors_do_not_use_up_the_warning():
    # A span built inside the openmed package, as the builtin detectors and
    # the plugin conformance fixture do, keeps its 4.x keys silently.
    namespace = {
        "__name__": "openmed.core.synthetic_detector",
        "OpenMedSpan": OpenMedSpan,
        "BASE": BASE,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec("built = OpenMedSpan(**BASE, evidence={'rule': 'synthetic'})", namespace)
    assert _deprecations(caught) == []
    assert namespace["built"].evidence == {"rule": "synthetic"}
    assert span_module._free_form_evidence_warned is False


def test_mixed_and_malformed_refs_are_free_form_and_fail_typed_reads():
    ref = _refs()[0].to_dict()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mixed = _span(evidence={EVIDENCE_REFS_KEY: [ref], "rule": "x"})
    assert len(_deprecations(caught)) == 1
    assert mixed.evidence_refs == (EvidenceRef.from_dict(ref),)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        bad_entry = _span(evidence={EVIDENCE_REFS_KEY: [{"digest": SENTINEL}]})
        bad_container = _span(evidence={EVIDENCE_REFS_KEY: SENTINEL})

    with pytest.raises(EvidenceRefError) as entry_error:
        bad_entry.evidence_refs
    assert SENTINEL not in str(entry_error.value)
    with pytest.raises(EvidenceRefError) as container_error:
        bad_container.evidence_refs
    assert container_error.value.reason_code == "evidence_refs_invalid"
    assert SENTINEL not in str(container_error.value)


@pytest.mark.parametrize("evidence", [["not-a-ref"], "refs", b"refs", 3])
def test_evidence_must_be_a_mapping_or_refs(evidence):
    with pytest.raises(TypeError, match="mapping or a list of EvidenceRef"):
        _span(evidence=evidence)
