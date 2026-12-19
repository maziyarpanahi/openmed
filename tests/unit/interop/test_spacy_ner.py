"""Clinical NER behavior on synthetic notes."""

import pytest

from openmed.core.errors import InferenceError
from openmed.core.results import AnalyzeResult, EntityPrediction
from tests.fixtures.clinical.spacy_pipeline import ner as ner


def test_projection_accounting(ner):
    source = "asthma and asthma."
    predictions = [
        EntityPrediction("asthma", "Disease", 0.6, 11, 17),
        EntityPrediction("asthma", "X", 0.599, 0, 6),
        EntityPrediction("asth", "X", 0.9, 0, 4),
        EntityPrediction("incorrect", "X", 1, 0, 6),
        EntityPrediction("asthma", "UNKNOWN", 1, 0, 6),
        EntityPrediction("asthma", "X", float("nan"), 0, 6),
        EntityPrediction("asthma", "X", 0, 0, 6),
    ]
    ner.result = AnalyzeResult(source, predictions, "", "")
    ner.nlp.add_pipe("openmed_ner")
    with pytest.warns(UserWarning, match="unknown") as caught:
        doc = ner.nlp("\t " + source + "\n")
    assert len(caught) == 1 and "asthma" not in str(caught[0].message)
    assert [(s.start_char, s.end_char, s.label_) for s in doc.ents] == [
        (13, 19, "Disease")
    ]
    assert [r["outcome"] for r in doc._.openmed_ner] == [
        "accepted",
        "below_threshold",
        "unaligned",
        "invalid_span",
        "invalid_label",
        "invalid_score",
        "zero_score",
    ]
    assert doc._.openmed_ner[0]["source_start"] == 11
    assert doc._.openmed_ner[0]["start"] == 13
    assert not doc._.openmed_ner[0]["boundary_changed"]
    report = doc._.openmed_ner_report
    assert sum(report["counts"].values()) == report["total"] == 7
    assert report["status"] == "unverified"
    assert predictions[0].start == 11


def test_bad_result(ner, subtests):
    pipe = ner.nlp.add_pipe("openmed_ner")
    for result in [
        None,
        AnalyzeResult("other", [], "", ""),
        AnalyzeResult("asthma", None, "", ""),
    ]:
        with subtests.test(result=result):
            ner.result = result
            doc = ner.nlp.make_doc("asthma")
            with pytest.raises(InferenceError):
                pipe(doc)
            assert doc._.openmed_ner is None and not doc.ents


def test_blank_and_placement(ner):
    pipe = ner.nlp.add_pipe("openmed_ner")
    doc = pipe(ner.nlp.make_doc(" "))
    assert doc._.openmed_ner_report["status"] == "blank"
    assert not ner.loads and not ner.calls


def test_misaligned_prediction(monkeypatch, subtests):
    for alignment, expected, changed in [
        ("strict", "rejected", 0),
        ("contract", "rejected", 0),
        ("expand", "ok", 1),
    ]:
        with subtests.test(alignment=alignment, expected=expected, changed=changed):
            from openmed.core.config import get_config
            from tests.fixtures.clinical.spacy_pipeline import pipeline

            monkeypatch.setattr(get_config(), "use_medical_tokenizer", False)
            nlp, _ = pipeline(monkeypatch, alignment_mode=alignment)
            with pytest.warns(UserWarning):
                doc = nlp("preasthma")
            assert doc._.openmed_ner_report["status"] == expected
            assert doc._.openmed_ner_report["changed_boundaries"] == changed
            assert doc._.openmed_ner[0]["start"] == 3
            assert [e.text for e in doc.ents] == (["preasthma"] if changed else [])


def test_zero_and_unicode_at_zero_cutoff(ner):
    text = "cafe\u0301  asthma"
    ner.result = AnalyzeResult(
        text,
        [
            EntityPrediction(text[:5], "X", 0.1, 0, 5),
            EntityPrediction("asthma", "X", 0, 7, 13),
        ],
        "",
        "",
    )
    ner.nlp.add_pipe("openmed_ner", config={"confidence_threshold": 0})
    with pytest.warns(UserWarning):
        doc = ner.nlp(text)
    assert doc.ents[0].end_char == 5 and len(doc.ents) == 1
    assert doc._.openmed_ner_report["counts"]["zero_score"] == 1


def test_suffix_collision(ner, monkeypatch):
    from openmed.core.config import get_config

    monkeypatch.setattr(get_config(), "use_medical_tokenizer", False)
    source = "pneumonia"
    ner.result = AnalyzeResult(
        source,
        [
            EntityPrediction(source[1:], "X", 1, 1, 9),
            EntityPrediction(source[3:], "Y", 0.9, 3, 9),
        ],
        "",
        "",
    )
    ner.nlp.add_pipe("openmed_ner", config={"alignment_mode": "expand"})
    with pytest.warns(UserWarning, match="changed_boundaries=1"):
        doc = ner.nlp(source)
    assert [e.label_ for e in doc.ents] == ["X"]
    assert all(r["boundary_changed"] for r in doc._.openmed_ner)
    assert doc._.openmed_ner_report["counts"]["prediction_overlap"] == 1


def test_backend_availability_and_native_policy(monkeypatch, subtests):
    import traceback

    spacy = pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.core import backends, models
    from openmed.core.config import OpenMedConfig
    from openmed.core.errors import ConfigurationError, MissingExtraError
    from openmed.interop import _spacy_ner

    config = OpenMedConfig(local_only=True)
    monkeypatch.setattr(_spacy_ner, "get_config", lambda: config)
    nlp = spacy.blank("en")
    pipe = nlp.add_pipe("openmed_ner")
    doc = nlp.make_doc("asthma")
    before = doc.to_bytes()
    probes = []

    def unavailable(*args, **kwargs):
        probes.append(True)
        raise failure("BACKEND_CANARY")

    monkeypatch.setattr(backends, "get_backend", unavailable)
    for failure, expected in [
        (RuntimeError, MissingExtraError),
        (ValueError, ConfigurationError),
    ]:
        with subtests.test(failure=failure.__name__):
            with pytest.raises(expected) as caught:
                pipe(doc)
            error = caught.value
            assert "BACKEND_CANARY" not in "".join(traceback.format_exception(error))
            assert not error.details
            assert pipe._cache is None and doc.to_bytes() == before
    assert len(probes) == 2

    native = "org/gliner-model"
    monkeypatch.setattr(models, "ModelLoader", lambda settings: settings)
    config.backend = "hf"
    assert _spacy_ner._make_loader(config, native) is config
    config.backend = "onnx"
    with pytest.raises(ConfigurationError, match="Native"):
        _spacy_ner._make_loader(config, native)
    assert len(probes) == 2


def test_ner_protects_existing_before_selection(ner):
    from openmed.core.results import AnalyzeResult, EntityPrediction

    text = "heart failure"
    ner.result = AnalyzeResult(
        text,
        [
            EntityPrediction(text, "COMBINED", 1, 0, len(text)),
            EntityPrediction("failure", "NEW", 0.7, 6, 13),
        ],
        "",
        "",
    )

    nlp = ner.nlp
    pipe = nlp.add_pipe("openmed_ner")
    nlp.add_pipe("openmed_deid")
    doc = nlp.make_doc("heart failure")
    doc.ents = [doc.char_span(0, 5, label="OLD")]
    with pytest.warns(UserWarning):
        pipe(doc)
    assert [e.label_ for e in doc.ents] == ["OLD", "NEW"]
    assert doc._.openmed_ner_report["counts"]["existing_overlap"] == 1
