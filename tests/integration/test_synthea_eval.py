"""Score a synthetic Synthea note with the de-identification metrics."""

import base64
import json
from pathlib import Path

import pytest

from openmed.eval.metrics import EvalSpan, compute_exact_span_f1, compute_leakage_rate
from openmed.eval.synthea import load_synthea_fixtures


@pytest.mark.integration
def test_synthea_fixture_scores_a_missed_phone_number(tmp_path: Path) -> None:
    subject = "urn:uuid:00000000-0000-4000-8000-000000000001"
    phone = "202-555-0101"
    note = f"Noé Example can be reached at {phone}."
    patient = {
        "resourceType": "Patient",
        "id": subject.removeprefix("urn:uuid:"),
        "name": [{"given": ["Noé"], "family": "Example"}],
        "telecom": [{"system": "phone", "value": phone}],
    }
    attachment = {
        "contentType": "text/plain; charset=utf-8",
        "data": base64.b64encode(note.encode()).decode("ascii"),
    }
    document = {
        "resourceType": "DocumentReference",
        "status": "current",
        "subject": {"reference": subject},
        "content": [{"attachment": attachment}],
    }
    bundle = {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [{"fullUrl": subject, "resource": patient}, {"resource": document}],
    }
    (tmp_path / "bundle.json").write_text(json.dumps(bundle), encoding="utf-8")

    (fixture,) = load_synthea_fixtures(tmp_path).fixtures
    name_span = EvalSpan(0, len("Noé Example"), "PERSON")
    start = note.index(phone)
    phone_span = EvalSpan(start, start + len(phone), "PHONE")
    gold = fixture.gold_spans
    assert compute_exact_span_f1(gold, [name_span, phone_span]).f1 == 1.0
    assert compute_exact_span_f1(gold, [name_span]).recall == 0.5
    leakage = compute_leakage_rate(gold, [name_span], source_text=fixture.text)
    assert leakage.leaked_chars_by_label["PHONE"] == len(phone)
