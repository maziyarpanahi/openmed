"""Clinical input coverage and failure boundaries."""

from types import SimpleNamespace

import pytest

from openmed.core.errors import InferenceError, ModelLoadError
from openmed.core.results import AnalyzeResult
from tests.fixtures.clinical.spacy_pipeline import ner as ner


def test_suppression(monkeypatch, subtests):
    for note, affected, total in [
        ("___ has pneumonia. No asthma.", 1, 1),
        ("___ has pneumonia.", 1, 0),
        ("__ has pneumonia. No asthma.", 0, 2),
        ("  PlAcEhOlDeR ___ pneumonia. ___ asthma. ", 2, 0),
        ("No asthma.", 0, 1),
        ("No findings.", 0, 0),
    ]:
        with subtests.test(note=note, affected=affected, total=total):
            import warnings

            from tests.fixtures.clinical.spacy_pipeline import pipeline

            nlp, calls = pipeline(monkeypatch)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                doc = nlp(note)
            assert len(calls) == 1
            report = doc._.openmed_ner_report
            assert report["total"] == report["counts"]["accepted"] == total
            assert report["coverage"] == dict(
                state="incomplete" if affected else "no_known_gap",
                suppressed_sentences=affected,
                truncated_chunks=0,
                unchecked_chunks=0,
            )
            assert report["status"] == (
                "partial" if affected else "ok" if total else "empty"
            )
            assert len([w for w in caught if "openmed_ner" in str(w.message)]) == bool(
                affected
            )


def test_suppression_tracks_actual_sentences(monkeypatch, subtests):
    from openmed import _PLACEHOLDER_SEGMENT_PATTERN
    from openmed.processing.sentences import segment_text
    from tests.fixtures.clinical.spacy_pipeline import pipeline

    nlp, _ = pipeline(monkeypatch)
    for text in ("PlAcEhOlDeR pneumonia. No asthma.", "!!! No asthma."):
        with subtests.test(text=text):
            sentences = segment_text(text)
            gaps = sum(
                bool(_PLACEHOLDER_SEGMENT_PATTERN.search(s.text.strip()))
                for s in sentences
            )
            assert gaps > 0
            with pytest.warns(UserWarning, match="incomplete"):
                doc = nlp(text)
            assert doc._.openmed_ner_report["coverage"]["suppressed_sentences"] == gaps
            assert [e.text for e in doc.ents] == ["asthma"]
            clean = nlp("No asthma.")
            assert clean._.openmed_ner_report["coverage"]["suppressed_sentences"] == 0
            assert clean._.openmed_ner_report["status"] == "ok"


def test_truncation(monkeypatch, subtests):
    for note, suppressed, accepted in [
        ("No sign of asthma.", 0, 0),
        ("___ asthma and pneumonia.", 1, 0),
        ("asthma and no pneumonia.", 0, 1),
        ("First. Second. Third. Fourth. Fifth. Sixth. No asthma.", 0, 1),
    ]:
        with subtests.test(note=note, suppressed=suppressed, accepted=accepted):
            from tests.fixtures.clinical.spacy_pipeline import pipeline

            nlp, calls = pipeline(monkeypatch, limit=5)
            assert (
                nlp("No more asthma.")._.openmed_ner_report["coverage"][
                    "truncated_chunks"
                ]
                == 0
            )
            with pytest.warns(UserWarning, match="incomplete"):
                doc = nlp(note)
            assert calls == [1, 2 if note.count(".") > 6 else 1]
            assert len(doc.ents) == accepted
            assert doc._.openmed_ner_report["coverage"] == dict(
                state="incomplete",
                suppressed_sentences=suppressed,
                truncated_chunks=1,
                unchecked_chunks=0,
            )


def test_real_validator(monkeypatch, subtests):
    for text, option, code in [
        ("-" * 101, None, "suspicious_content"),
        ("!!@@##$$%%^^&&**" * 5, None, "suspicious_content"),
        ("a" + "\x01" * 10, None, "suspicious_content"),
        ("asthma", "OPENMED_SERVICE_MAX_TEXT_LENGTH", "max_chars"),
        ("asthma", "OPENMED_MAX_TEXT_BYTES", "max_bytes"),
    ]:
        with subtests.test(text=text, option=option, code=code):
            with monkeypatch.context() as local:
                from openmed.utils.gateway import InputValidationError
                from tests.fixtures.clinical.spacy_pipeline import pipeline

                nlp, calls = pipeline(monkeypatch)
                if option:
                    local.setenv(option, "2")
                doc = nlp.make_doc(text)
                with pytest.raises(InputValidationError) as caught:
                    nlp.get_pipe("openmed_ner")(doc)
                assert caught.value.code == code and not calls
                assert doc._.openmed_ner is None and not doc.ents


@pytest.mark.parametrize(
    "phase,error", [("load", ModelLoadError), ("execute", InferenceError)]
)
def test_phase_error(ner, monkeypatch, phase, error):
    import openmed

    def fail(*a, **k):
        raise OSError("CANARY")

    monkeypatch.setattr(ner.api, "_load_analyzer", lambda: openmed.analyze_text)
    monkeypatch.setattr(
        ner.api,
        "_make_loader",
        lambda config, *a: SimpleNamespace(
            config=config,
            create_pipeline=fail
            if phase == "load"
            else lambda *a, **k: SimplePipeline(),
            get_max_sequence_length=lambda *a, **k: 512,
        ),
    )

    class SimplePipeline:
        __call__ = fail

    pipe = ner.nlp.add_pipe("openmed_ner")
    doc = ner.nlp.make_doc("asthma")
    with pytest.raises(error) as exc:
        pipe(doc)
    assert "CANARY" not in str(exc.value) and not exc.value.details
    assert doc._.openmed_ner_report is None


def test_chunk_policy_and_incomplete_batch():
    pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.core.backends import OnnxTokenClassificationPipeline
    from openmed.interop._spacy_ner_coverage import _AnalysisLoader, _chunk_policy

    unknown = SimpleNamespace(tokenizer=SimpleNamespace(model_max_length=4))
    assert _chunk_policy(unknown) is None
    assert _chunk_policy(object.__new__(OnnxTokenClassificationPipeline)) == "windowed"
    fields = dict(sentence_count=1, sentence_detection=True)
    result = AnalyzeResult("asthma", [], "", "", metadata=fields)
    loader = SimpleNamespace(create_pipeline=lambda: lambda batch: [[]])
    view = _AnalysisLoader(loader, _chunk_policy)
    assert view.coverage(result)["unchecked_chunks"] is None
    with pytest.raises(InferenceError):
        view.create_pipeline()(["a", "b"])
    report = view.coverage(result)
    assert report["state"] == "unknown" and report["unchecked_chunks"] == 2
    fields.update(sentence_count=2)
    assert view.coverage(result)["suppressed_sentences"] is None
    fields.update(sentence_detection=False)
    assert view.coverage(result)["suppressed_sentences"] == 0


def test_single_chunk_analyzer_conventions(subtests):
    pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.interop._spacy_ner_records import validate_batch

    for response in ([], [[]], [{}], [[{}]], [{}, {}]):
        with subtests.test(response=response):
            validate_batch(response, 1)
