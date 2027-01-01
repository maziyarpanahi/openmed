"""Synthetic medspaCy rule files and the built-in cue pack registry."""

import json

import pytest

from openmed.clinical.lexicons import context_cues
from openmed.interop.medspacy_rules import load_medspacy_rules


def test_context_file_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(context_cues, "_LEXICONS", context_cues._LEXICONS.copy())
    rows = [
        ("no", "NEGATED_EXISTENCE", "FORWARD"),
        ("no change", "NEGATED_EXISTENCE", "PSEUDO"),
        ("prior", "HISTORICAL", "FORWARD"),
        ("if", "HYPOTHETICAL", "FORWARD"),
        ("now", "RECENT", "FORWARD"),
        ("perhaps", "POSSIBLE_EXISTENCE", "BACKWARD"),
        ("but", "NEGATED_EXISTENCE", "TERMINATE"),
        ("no", "NEGATED_EXISTENCE", "FORWARD"),
    ]
    rules = [
        dict(literal=text, category=category, direction=direction, pattern=None)
        for text, category, direction in rows
    ]
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"context_rules": rules}), encoding="utf-8")
    pack, losses = load_medspacy_rules(path, language="zz")
    assert not losses
    assert pack == context_cues.ClinicalCueLexicon(
        language="zz",
        negation=("no",),
        pseudo_negation=("no change",),
        historical=("prior",),
        hypothetical=("if",),
        recent=("now",),
        uncertainty=("perhaps",),
        backward=("perhaps",),
        scope_terminators=("but",),
        conjunction_terminators=(),
    )
    assert "zz" not in context_cues.available_clinical_cue_languages()
    assert context_cues.register_clinical_cue_lexicon(pack) == pack
    assert context_cues.get_clinical_cue_lexicon("zz") == pack


def test_skipped_rules_have_value_free_counts(tmp_path):
    base = dict(literal="private", category="NEGATED_EXISTENCE", direction="FORWARD")
    rules = [
        dict(base, pattern=[{"LOWER": "private"}]),
        dict(base, pattern="private"),
        dict(base, category="FAMILY", pattern=[{}]),
        dict(base, max_scope=3),
        dict(base, category="private"),
        dict(base, on_match="unavailable.module.callback"),
        dict(base, direction="private"),
        dict(base, literal=" "),
        None,
        dict(literal="déjà", category="historical"),
    ]
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(rules), encoding="utf-8")
    pack, losses = load_medspacy_rules(path)
    assert pack.historical == pack.backward == ("déjà",)
    assert not pack.negation
    assert losses == {
        "pattern": 3,
        "restricted_scope": 1,
        "family": 1,
        "unknown_category": 1,
        "callback": 1,
        "unknown_direction": 1,
        "invalid_rule": 2,
    }


@pytest.mark.parametrize(
    "payload", ["{", "null", '{"context_rules": {}}', '{"target_rules": []}']
)
def test_invalid_input_has_controlled_error(tmp_path, payload):
    path = tmp_path / "private.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="ConText") as exc:
        load_medspacy_rules(path)
    assert "private" not in str(exc.value)
