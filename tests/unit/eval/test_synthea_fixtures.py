"""Offline evaluation fixtures built from hand-written FHIR bundles."""

import base64
import json
import socket
from pathlib import Path
from unittest.mock import patch

import pytest

from openmed.eval.synthea import load_synthea_fixtures


def _note(text: str) -> dict:
    return {
        "resourceType": "DocumentReference",
        "content": [{"attachment": {"data": base64.b64encode(text.encode()).decode()}}],
    }


def _write_bundle(path: Path, *documents: dict) -> None:
    patient = {
        "resourceType": "Patient",
        "id": "p1",
        "name": [{"given": ["Ana", "Lou"], "family": "Example"}],
        "birthDate": "1980-04-05",
        "telecom": [{"system": "phone", "value": "555-0102"}],
        "identifier": [{"value": "TEST.01"}],
        "address": [{"line": ["12 Demo St"]}],
    }
    entries = [{"resource": resource} for resource in (patient, *documents)]
    path.write_text(json.dumps({"resourceType": "Bundle", "entry": entries}))


def test_exact_spans_use_character_offsets_and_include_repeated_values(tmp_path):
    text = "📋 Ana Example (1980-04-05) 555-0102. Call 555-0102. TESTx01."
    _write_bundle(tmp_path / "private.json", _note(text))
    result = load_synthea_fixtures(tmp_path)
    (fixture,) = result.fixtures

    assert fixture.text == text
    assert [(s.label, text[s.start : s.end]) for s in fixture.gold_spans] == [
        ("PERSON", "Ana Example"),
        ("DATE_OF_BIRTH", "1980-04-05"),
        ("PHONE", "555-0102"),
        ("PHONE", "555-0102"),
    ]
    assert result.unmatched_identifiers == 2
    assert result.no_notes == 0
    assert "private" not in fixture.fixture_id
    assert "Ana Example" not in repr(result)


def test_synthea_history_uses_first_given_name_even_with_a_middle_name(tmp_path):
    text = "Ana is a returning patient. Analysis for Ana Lou Example."
    _write_bundle(tmp_path / "patient.json", _note(text))
    result = load_synthea_fixtures(tmp_path)
    (fixture,) = result.fixtures
    assert [s.text for s in fixture.gold_spans] == ["Ana", "Ana Lou Example"]
    assert result.unmatched_identifiers == 4


def test_count_missing_identifiers_across_notes_per_bundle(tmp_path):
    _write_bundle(tmp_path / "b.json", _note("No identifiers here."))
    _write_bundle(tmp_path / "a.json", _note("TEST.01"), _note("12 Demo St"))
    result = load_synthea_fixtures(tmp_path)
    assert [f.text for f in result.fixtures] == [
        "TEST.01",
        "12 Demo St",
        "No identifiers here.",
    ]
    assert [s.label for f in result.fixtures for s in f.gold_spans] == [
        "ID_NUM",
        "STREET_ADDRESS",
    ]
    assert result.unmatched_identifiers == 8
    assert len({f.fixture_id for f in result.fixtures}) == 3
    assert result == load_synthea_fixtures(tmp_path)


def test_no_notes_and_external_attachments_stay_offline(tmp_path):
    _write_bundle(tmp_path / "empty.json")
    external = {
        "resourceType": "DocumentReference",
        "content": [{"attachment": {"url": "https://example.invalid/note"}}],
    }
    _write_bundle(tmp_path / "external.json", external)
    with patch.object(socket.socket, "connect", side_effect=AssertionError):
        result = load_synthea_fixtures(tmp_path)
    assert result.fixtures == ()
    assert result.reason == "no_notes"
    assert result.no_notes == 2


def test_only_use_plain_text_for_the_bundle_patient(tmp_path):
    foreign = _note("A different patient's note")
    foreign["subject"] = {"reference": "Patient/p2"}
    pdf = _note("Not a text attachment")
    pdf["content"][0]["attachment"]["contentType"] = "application/pdf"
    local = _note("Ana Example")
    local["subject"] = {"reference": "Patient/p1"}
    _write_bundle(tmp_path / "patient.json", foreign, pdf, local)
    _write_bundle(tmp_path / "empty.json")
    result = load_synthea_fixtures(tmp_path)
    assert [fixture.text for fixture in result.fixtures] == ["Ana Example"]
    assert result.no_notes == 1
    assert result.reason is None


def test_never_mix_identifiers_from_different_patients(tmp_path):
    _write_bundle(tmp_path / "mixed.json", {"resourceType": "Patient", "id": "p2"})
    with pytest.raises(ValueError, match="one patient"):
        load_synthea_fixtures(tmp_path)


def test_non_patient_exports_do_not_count_as_missing_notes(tmp_path):
    (tmp_path / "practitioners.json").write_text('{"resourceType":"Bundle"}')
    result = load_synthea_fixtures(tmp_path)
    assert result.reason == "no_patients"
    assert result.no_notes == 0


@pytest.mark.parametrize("data", ["!!!", "/w=="])
def test_bad_encoding_does_not_disclose_note_or_path(tmp_path, data):
    bad = _note("")
    bad["content"][0]["attachment"]["data"] = data
    _write_bundle(tmp_path / "private.json", bad)
    with pytest.raises(ValueError, match="attachment") as exc:
        load_synthea_fixtures(tmp_path)
    assert data not in str(exc.value)
    assert "private" not in str(exc.value)
