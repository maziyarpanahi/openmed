"""Offline controls for clinical mention and context scoring."""

import pytest

from examples import evaluate_spacy_ner as evaluation


def test_literal_labels_and_empty_counts():
    gold = dict(start=0, end=5, label="CARE_PLAN")
    prediction = dict(gold, label="LAB_INTERPRETATION", score=0.7)
    result = evaluation.score_document([gold], [prediction], 0.7)
    assert result["micro"] == {"tp": 0, "fp": 1, "fn": 1}
    assert len(result) == 3
    result = evaluation.score_document(
        [gold], [dict(prediction, label="CARE_PLAN")] * 2, 0.7
    )
    assert result["micro"] == {"tp": 1, "fp": 1, "fn": 0}
    miss = evaluation.summarize_counts(
        evaluation.score_document([gold], [prediction], 0.71)["micro"]
    )
    assert miss["precision"] is None and miss["recall"] == miss["f1"] == 0
    empty = evaluation.summarize_counts({})
    assert all(empty[name] is None for name in ("precision", "recall", "f1"))


def test_context_mistake_penalizes_joint():
    gold = dict(start=0, end=5, label="DISEASE", is_negated=True, is_family=True)
    result = evaluation.score_attributes([gold], [dict(gold, is_negated=False)])
    assert result["joint"]["fn"] == result["joint"]["fp"] == 1
    assert result["is_negated"]["fn"] == 1 and result["is_family"]["tp"] == 1
    missing = evaluation.score_attributes([gold], [])
    assert missing["joint"]["fn"] == 1 and missing["is_negated"]["unmatched"] == 1
    assert missing["is_negated"]["fn"] == 0


def test_pooling_separates_documents_and_coverage():
    from examples._spacy_scores import Totals

    item = dict(start=1, end=3, label="DISEASE")
    totals = Totals()
    totals.add("raw", evaluation.score_document([item], []))
    totals.add("raw", evaluation.score_document([], [item]))
    totals.observe(
        dict(
            counts={},
            changed_boundaries=0,
            coverage=dict(
                state="incomplete",
                suppressed_sentences=1,
                truncated_chunks=None,
                unchecked_chunks=None,
            ),
        )
    )
    result = totals.summary()
    assert result["stages"]["raw"]["micro"]["f1"] == 0
    assert result["coverage"]["truncated_chunks_unknown_documents"] == 1
    assert result["coverage"]["suppressed_sentences_affected_documents"] == 1


def test_explicit_operating_point(subtests):
    for cutoff, bound in [(0.30, 0.50), (0.70, 0.70)]:
        with subtests.test(cutoff=cutoff, bound=bound):
            from types import SimpleNamespace

            from examples._spacy_scores import operating_point

            pipe = SimpleNamespace(
                model="disease_detection_superclinical",
                selection_cutoff=cutoff,
                cutoff_source="explicit",
                native_floor=0.5,
            )
            info, grid = operating_point(pipe, [0.10])
            assert info["cutoff_source"] == "explicit"
            assert info["known_lower_bound"] == bound
            assert grid == sorted([0.10, 0.60, cutoff])
            pipe.cutoff_source = "registry"
            assert operating_point(pipe, None)[1] == []


def test_context_missing_flags_and_unknowns():
    item = dict(start=0, end=1, label="DISEASE")
    results = evaluation.score_attributes([item], [item])
    assert results["joint"]["excluded"] == 1 and not results["joint"]["tp"]
    gold = dict(item, is_family=True, is_negated=True)
    result = evaluation.score_attributes([gold], [dict(item, is_family=False)])
    assert result["is_family"]["fn"] == result["is_negated"]["unsupported"] == 1
    assert result["joint"]["fp"] == result["joint"]["fn"] == 1


def test_model_reports_are_independent(monkeypatch, tmp_path, subtests):
    from hashlib import sha256
    from types import SimpleNamespace

    from examples import _spacy_evaluation as runner

    graph = tmp_path / "model.onnx"
    graph.write_bytes(b"first")
    classifier = SimpleNamespace(model=SimpleNamespace(model_path=graph))

    def pipeline(model, cutoff, context):
        pipe = SimpleNamespace(
            model=model,
            _cache=(None, SimpleNamespace(_pipelines={1: classifier})),
            selection_cutoff=cutoff,
            cutoff_source="explicit",
            native_floor=None,
        )
        return SimpleNamespace(get_pipe=lambda name: pipe)

    def controlled(nlp, text):
        pipe = nlp.get_pipe("openmed_ner")
        label = {"a": "DISEASE", "b": "DRUG"}[pipe.model]
        raw = [
            dict(start=0, end=6, label=label, score=0.8),
            dict(start=7, end=12, label=label, score=0.6),
        ]
        accepted = [m for m in raw if m["score"] >= pipe.selection_cutoff]
        records = [
            dict(
                m,
                projected_start=m["start"],
                projected_end=m["end"],
                outcome="accepted" if m in accepted else "below_threshold",
            )
            for m in raw
        ]
        coverage = dict(
            state="complete",
            suppressed_sentences=0,
            truncated_chunks=0,
            unchecked_chunks=0,
        )
        counts = dict(accepted=len(accepted), below_threshold=len(raw) - len(accepted))
        report = dict(
            total=len(raw), counts=counts, changed_boundaries=0, coverage=coverage
        )
        attrs = SimpleNamespace(openmed_ner=records, openmed_ner_report=report)
        return SimpleNamespace(_=attrs, ents=accepted), raw

    monkeypatch.setattr(runner, "version", lambda _: "control")
    monkeypatch.setattr(runner, "make_pipeline", pipeline)
    monkeypatch.setattr(runner, "observed_document", controlled)
    monkeypatch.setattr(runner, "gold_context", lambda *args: None)
    monkeypatch.setattr(runner, "_targets", lambda doc, context: doc.ents)
    gold = [
        dict(start=0, end=6, label="DISEASE"),
        dict(start=7, end=12, label="DISEASE"),
    ]
    rows = [dict(text="asthma fever", mentions=gold, split="heldout")]

    def run(model, cutoff):
        args = SimpleNamespace(
            ncbi_test=None,
            model_dir=None,
            model_name=model,
            reference_threshold=cutoff,
            thresholds=None,
        )
        report = runner.evaluate(args, rows, "fixture")
        assert report["model_reference"] == sha256(model.encode()).hexdigest()
        assert report["checkpoint_sha256"] == sha256(graph.read_bytes()).hexdigest()
        assert report["versions"]["tokenizers"] == "control"
        assert report["versions"]["onnxruntime"] == "control"
        assert report["cutoff"] == cutoff
        return report["splits"]["heldout"]

    first = run("a", 0.5)
    graph.write_bytes(b"second")
    assert run("a", 0.5) == first
    second = run("b", 0.7)
    for stage in ("raw", "projected"):
        with subtests.test(stage=stage):
            a, b = first["stages"][stage], second["stages"][stage]
            drug = sha256(b"DRUG").hexdigest()
            assert a["DISEASE"]["tp"] == 2 and drug not in a
            assert b["DISEASE"]["fn"] == 2 and b[drug]["fp"] == 1
            assert b["micro"]["tp"] == 0
    assert first["outcomes"]["below_threshold"] == 0
    assert second["outcomes"]["below_threshold"] == 1
