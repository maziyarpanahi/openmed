"""Downstream context and optional real-weight acceptance tests."""

import os

import pytest

pytestmark = pytest.mark.integration


def test_context_sees_survivors(monkeypatch, subtests):
    for text, limit, expected in [
        ("___ has pneumonia. No asthma.", 512, ["asthma"]),
        ("___ has pneumonia.", 512, []),
        ("No asthma or pneumonia.", 5, ["asthma"]),
        ("No sign of asthma.", 5, []),
        ("___ pneumonia and asthma.", 5, []),
    ]:
        with subtests.test(text=text, limit=limit, expected=expected):
            pytest.importorskip("medspacy", exc_type=ImportError)
            from openmed.core.errors import ConfigurationError
            from tests.fixtures.clinical.spacy_pipeline import pipeline

            nlp, calls = pipeline(monkeypatch, limit)
            context = nlp.add_pipe("medspacy_context")
            with pytest.warns(UserWarning, match="incomplete"):
                doc = nlp.get_pipe("openmed_ner")(nlp.make_doc(text))
            before = doc._.openmed_ner_report.copy()
            nlp.get_pipe("sentencizer")(doc)
            context(doc)
            assert doc._.openmed_ner_report == before
            assert before["status"] == "partial" and before["total"] == len(expected)
            assert len(doc._.context_graph.targets) == len(expected)
            assert [e.text for e in doc.ents] == expected
            assert all(e._.is_negated for e in doc.ents)
            with pytest.raises(ConfigurationError):
                nlp.get_pipe("openmed_ner")(doc)
            assert calls == [1]


def test_gold_context(monkeypatch, subtests):
    pytest.importorskip("medspacy", exc_type=ImportError)
    monkeypatch.setenv("OPENMED_OFFLINE", "1")
    from examples._spacy_evaluation import gold_context, make_pipeline
    from examples._spacy_scores import Totals
    from examples.evaluate_spacy_ner import load_fixture

    nlp = make_pipeline("disease_detection_superclinical", None, True)
    control = make_pipeline("disease_detection_superclinical", 0, True)
    totals = Totals()
    for row in load_fixture():
        with subtests.test(template=row["template"]):
            gold_context(nlp, row, totals, control)
    stages = totals.summary()["stages"]
    assert stages["direct"] == stages["injected"]
    assert stages["direct"]["is_negated"]["tp"] > 0
    assert stages["direct"]["is_family"]["tp"] > 0


@pytest.mark.slow
def test_int8_context(monkeypatch, record_testsuite_property, subtests):
    pytest.importorskip("medspacy", exc_type=ImportError)
    pytest.importorskip("onnxruntime", exc_type=ImportError)
    model = os.environ.get("OPENMED_NER_MODEL_DIR")
    if not model:
        pytest.skip("Set OPENMED_NER_MODEL_DIR to run offline inference.")
    from tokenizers import Tokenizer

    from examples._spacy_evaluation import make_pipeline
    from examples.evaluate_spacy_ner import load_fixture
    from openmed.core import config
    from openmed.core.config import OpenMedConfig

    monkeypatch.setattr(
        config,
        "_config",
        OpenMedConfig(
            local_only=True,
            backend="onnx",
            device="cpu",
            onnx_variant="int8",
            onnx_intra_op_num_threads=2,
        ),
    )
    nlp = make_pipeline(model, 0.60, True)
    for row in [r for r in load_fixture() if r["split"] == "stress"][:3]:
        with subtests.test(template=row["template"]):
            text = row["text"]
            if text.startswith("___"):
                with pytest.warns(UserWarning, match="incomplete"):
                    doc = nlp(text)
                assert doc._.openmed_ner_report["coverage"]["suppressed_sentences"] == 1
            else:
                tokenizer = Tokenizer.from_file(model + "/tokenizer.json")
                tokenizer.no_truncation()
                tokenizer.no_padding()
                doc = nlp(text)
                import json
                from pathlib import Path

                positions = json.loads((Path(model) / "config.json").read_text())[
                    "max_position_embeddings"
                ]
                assert len(tokenizer.encode(text).ids) > positions
                assert doc._.openmed_ner_report["coverage"]["truncated_chunks"] == 0
            assert doc._.context_graph is not None
            assert len(doc.ents) == doc._.openmed_ner_report["counts"]["accepted"]
            assert len(doc._.openmed_ner) == doc._.openmed_ner_report["total"]

            # Record detections without making a particular recall an acceptance gate.
            actual = {(e.start_char, e.end_char, e.label_) for e in doc.ents}
            returned = {
                (r["start"], r["end"], r["label"])
                for r in doc._.openmed_ner
                if r["outcome"] == "accepted"
            }
            assert actual == returned
            expected = [(m["start"], m["end"], m["label"]) for m in row["mentions"]]
            record_testsuite_property(
                row["template"] + "_total", len(doc._.openmed_ner)
            )
            record_testsuite_property(row["template"] + "_accepted", len(actual))
            for index, key in enumerate(expected):
                record_testsuite_property(
                    row["template"] + "_hit_" + str(index), int(key in actual)
                )


def test_context_at_and_beyond_token_budget(monkeypatch, subtests):
    pytest.importorskip("medspacy", exc_type=ImportError)
    from tests.fixtures.clinical.spacy_pipeline import pipeline

    nlp, calls = pipeline(monkeypatch, limit=5)
    nlp.add_pipe("medspacy_context")
    exact = nlp("No more asthma.")
    with pytest.warns(UserWarning, match="incomplete"):
        over = nlp("No sign of asthma.")
    assert calls == [1, 1]
    assert [span.text for span in exact._.context_graph.targets] == ["asthma"]
    assert exact.ents[0]._.is_negated
    assert not over.ents and not over._.context_graph.targets
    for doc, lost in ((exact, 0), (over, 1)):
        with subtests.test(lost=lost):
            report = doc._.openmed_ner_report
            assert report["coverage"]["truncated_chunks"] == lost
            assert report["total"] == sum(report["counts"].values()) == 1 - lost
            assert report["counts"]["accepted"] == len(doc.ents)


def test_incomplete_and_unverified_batches(monkeypatch):
    pytest.importorskip("medspacy", exc_type=ImportError)
    from openmed.core.errors import InferenceError
    from openmed.interop import _spacy_ner
    from tests.fixtures.clinical.spacy_pipeline import pipeline

    text = "First. Second. Third. Fourth. Fifth. Sixth. No asthma."
    nlp, calls = pipeline(monkeypatch, 5)
    nlp.add_pipe("medspacy_context")
    with pytest.warns(UserWarning, match="incomplete"):
        doc = nlp(text)
    assert calls == [2]
    assert doc._.openmed_ner_report["coverage"]["truncated_chunks"] == 1
    assert [e.text for e in doc._.context_graph.targets] == ["asthma"]
    assert doc.ents[0]._.is_negated

    nlp, calls = pipeline(monkeypatch, 5, missing_row=True)
    nlp.add_pipe("medspacy_context")
    doc = nlp.make_doc(text)
    with pytest.raises(InferenceError):
        nlp(doc)
    assert calls == [2]
    assert doc._.openmed_ner_report is None and doc._.context_graph is None

    nlp, calls = pipeline(monkeypatch)
    nlp.add_pipe("medspacy_context")
    monkeypatch.setattr(_spacy_ner, "_chunk_policy", lambda _: None)
    with pytest.warns(UserWarning, match="unknown"):
        doc = nlp("No asthma.")
    assert doc._.openmed_ner_report["coverage"]["unchecked_chunks"] == 1
    assert doc._.openmed_ner_report["status"] == "unverified"
    assert [e.text for e in doc._.context_graph.targets] == ["asthma"]
    assert doc.ents[0]._.is_negated
