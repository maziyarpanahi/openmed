"""Reconcile analyzer predictions, published spans and ConText controls."""

import pytest

from tests.fixtures.clinical.spacy_pipeline import ner as ner

pytestmark = pytest.mark.integration


def test_evaluation_detects_changed_prediction(monkeypatch, subtests):
    pytest.importorskip("medspacy", exc_type=ImportError)
    from examples._spacy_evaluation import _measure
    from examples._spacy_scores import Totals
    from openmed.interop import _spacy_ner
    from tests.fixtures.clinical.spacy_pipeline import pipeline

    original = _spacy_ner.candidates

    def corrupt(text, result):
        items = original(text, result)
        if change == "drop":
            return []
        items[0][change] = {"score": 0.7, "start": 1, "label": "OTHER"}[change]
        return items

    monkeypatch.setattr(_spacy_ner, "candidates", corrupt)
    from contextlib import nullcontext

    for change in ("score", "label", "start", "drop"):
        with subtests.test(change=change):
            nlp, calls = pipeline(monkeypatch)
            warning = (
                pytest.warns(UserWarning, match="structural_rejections")
                if change == "start"
                else nullcontext()
            )
            with warning, pytest.raises(RuntimeError, match="Analyzer"):
                _measure(
                    nlp, dict(text="asthma", mentions=[]), Totals(), [], True, None
                )
            assert calls == [1]


def test_context_disagreement_cannot_cancel_in_totals(monkeypatch):
    pytest.importorskip("medspacy", exc_type=ImportError)
    from examples import _spacy_evaluation as evaluation
    from examples._spacy_scores import Totals

    monkeypatch.setenv("OPENMED_OFFLINE", "1")
    nlp = evaluation.make_pipeline("disease_detection_superclinical", None, True)
    original = evaluation._targets

    def swapped(doc, context):
        rows = original(doc, context)
        if context and doc._.openmed_ner is not None:
            for item in rows:
                item["is_negated"] = not item["is_negated"]
        return rows

    monkeypatch.setattr(evaluation, "_targets", swapped)
    row = dict(
        text="No asthma. Has asthma.",
        mentions=[
            dict(start=start, end=start + 6, label="DISEASE", is_negated=False)
            for start in [3, 15]
        ],
    )
    with pytest.raises(RuntimeError, match="ConText"):
        evaluation.gold_context(nlp, row, Totals())


def test_rejected_items_stay_out_of_replay(ner, subtests):
    pytest.importorskip("medspacy", exc_type=ImportError)
    from types import SimpleNamespace

    from examples._spacy_evaluation import _measure
    from examples._spacy_scores import Totals
    from openmed.core.results import AnalyzeResult

    ner.nlp.add_pipe("sentencizer")
    ner.nlp.add_pipe("openmed_ner")
    ner.nlp.add_pipe("medspacy_context")
    note = " asthma and fever."
    good = dict(text="asthma", start=0, end=6, label="DISEASE", confidence=0.9)
    other = dict(text="fever", start=11, end=16, label="DISEASE", confidence=0.4)
    predictions = [
        SimpleNamespace(**dict(other, start=None)),
        SimpleNamespace(**dict(other, label="UNKNOWN")),
        SimpleNamespace(**dict(other, confidence=2)),
        SimpleNamespace(**other, metadata={"span_valid": False}),
        SimpleNamespace(**good),
    ]
    ner.result = AnalyzeResult(note.strip(), predictions, "", "")
    row = dict(text=note, mentions=[dict(start=1, end=7, label="DISEASE")], split="dev")
    totals = Totals()
    with pytest.warns(UserWarning, match="structural_rejections=4"):
        _measure(ner.nlp, row, totals, [0, 0.6], False, None)
    result = totals.summary()
    counts = result["outcomes"]
    assert counts["invalid_span"] == 2
    assert counts["invalid_label"] == counts["invalid_score"] == counts["accepted"] == 1
    for stage in ("raw", "projected", "raw@0", "replay@0", "replay@0.6"):
        with subtests.test(stage=stage):
            scores = result["stages"][stage]["micro"]
            assert scores["tp"] == 1 and scores["fp"] == scores["fn"] == 0


def test_graph_must_cover_exact_targets(monkeypatch):
    pytest.importorskip("medspacy", exc_type=ImportError)
    from examples._spacy_evaluation import _targets, make_pipeline

    monkeypatch.setenv("OPENMED_OFFLINE", "1")
    nlp = make_pipeline("disease_detection_superclinical", None, True)
    doc = nlp.make_doc("No asthma.")
    nlp.get_pipe("sentencizer")(doc)
    nlp.get_pipe("medspacy_context")(doc)
    assert _targets(doc, True) == []
    doc.ents = [doc.char_span(3, 9, label="DISEASE")]
    with pytest.raises(RuntimeError, match="target mismatch"):
        _targets(doc, True)
    doc._.context_graph.targets = [doc.char_span(3, 9, label="OTHER")]
    with pytest.raises(RuntimeError, match="target mismatch"):
        _targets(doc, True)


def test_registry_replay_even_with_different_reference(monkeypatch):
    pytest.importorskip("medspacy", exc_type=ImportError)
    from examples._spacy_evaluation import make_pipeline
    from examples._spacy_operating_points import comparison_policies, score_replays
    from examples._spacy_scores import Totals

    monkeypatch.setenv("OPENMED_OFFLINE", "1")
    model = "disease_detection_superclinical"
    policies = comparison_policies(model, make_pipeline)
    assert policies == {"registry": 0.6, "explicit": 0.6}
    nlp = make_pipeline(model, 0.8, False)
    mention = dict(start=0, end=6, label="DISEASE")
    raw = [dict(mention, score=0.7, index=0)]
    totals = Totals()
    score_replays(
        nlp,
        dict(text="asthma", mentions=[mention]),
        raw,
        [],
        [0.6, 0.8],
        policies,
        totals,
    )
    scores = totals.summary()["stages"]
    assert scores["registry@0.6"] == scores["explicit@0.6"]
    assert scores["registry@0.6"]["micro"]["tp"] == 1
    assert scores["replay@0.8"]["micro"]["fn"] == 1
