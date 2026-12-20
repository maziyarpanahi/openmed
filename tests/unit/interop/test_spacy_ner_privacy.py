"""Failure boundaries for clinical analysis and sentence segmentation."""

import gc
import logging
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openmed.core.errors import ConfigurationError, InferenceError
from openmed.core.results import AnalyzeResult, EntityPrediction
from tests.fixtures.clinical.spacy_pipeline import masked_text, pipeline
from tests.fixtures.clinical.spacy_pipeline import ner as ner


def test_direct_settings(subtests):
    pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.interop.spacy_component import OpenMedNerConfig

    for overwrite, mode in [("false", "strict"), (False, "bad")]:
        with subtests.test(mode=mode), pytest.raises(ConfigurationError):
            OpenMedNerConfig("custom", 0.5, overwrite, mode)


def test_invalid_local_metadata(tmp_path):
    spacy = pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.interop import spacy_component

    (tmp_path / "config.json").write_text("[]")
    nlp = spacy.blank("en")
    with pytest.raises(ConfigurationError) as caught:
        nlp.add_pipe(
            "openmed_ner",
            config={"model_name": str(tmp_path), "confidence_threshold": 0.6},
        )
    assert str(tmp_path) not in str(caught.value)
    assert spacy_component.Language.has_factory("openmed_ner")


def _inject_classifier(monkeypatch, predict):
    from openmed.interop import _spacy_ner

    class Classifier:
        openmed_max_length = 512

        def __call__(self, inputs, **kwargs):
            return predict(inputs)

    monkeypatch.setattr(
        _spacy_ner,
        "_make_loader",
        lambda config, *_: SimpleNamespace(
            config=config, create_pipeline=lambda *a, **k: Classifier()
        ),
    )


@pytest.mark.parametrize("fail", [False, True])
def test_sentence_processor_lifetime(monkeypatch, fail):
    nlp, _ = pipeline(monkeypatch)
    from openmed.interop._spacy_ner_privacy import _LocalSentences
    from openmed.processing.sentences import _get_segmenter

    processors = []
    segment = _LocalSentences.segment

    def require_local(**options):
        if options.get("segmenter") is None:
            pytest.fail("English NER must supply its own sentence processor")
        return _get_segmenter(**options)

    def reject_offsets(*args, **kwargs):
        pytest.fail("English NER must locate sentences itself")

    def observe(self, text):
        processors.append(weakref.ref(self))
        return segment(self, text)

    monkeypatch.setattr("openmed.processing.sentences._get_segmenter", require_local)
    monkeypatch.setattr("pysbd.Segmenter.segment", reject_offsets)
    monkeypatch.setattr("pysbd.Segmenter.sentences_with_char_spans", reject_offsets)
    monkeypatch.setattr(_LocalSentences, "segment", observe)
    note = "Patient has asthma."
    if fail:
        _inject_classifier(monkeypatch, Mock(side_effect=OSError))
        with pytest.raises(InferenceError):
            nlp(note)
    else:
        assert nlp(note).ents[0].text == "asthma"
    assert len(processors) == (1 if fail else 2)
    gc.collect()
    assert all(ref() is None for ref in processors)


def test_loader_diagnostics_are_scoped(monkeypatch, caplog):
    nlp, _ = pipeline(monkeypatch)
    from openmed.interop import _spacy_ner

    logger = logging.getLogger("openmed.core.models")
    original = _spacy_ner._make_loader

    def load(*args):
        logger.info("Loading model MODEL_CANARY")
        with ThreadPoolExecutor(1) as other:
            other.submit(logger.info, "other thread").result()
        return original(*args)

    monkeypatch.setattr(_spacy_ner, "_make_loader", load)
    with caplog.at_level(logging.INFO, logger=logger.name):
        nlp("No asthma.")
        logger.info("after processing")
    assert "MODEL_CANARY" not in caplog.text
    assert "other thread" in caplog.text and "after processing" in caplog.text


def test_malformed_single_chunk_is_not_empty(monkeypatch, subtests):
    for bad in (None, [None], [[], []], [None, {}], [[None]]):
        with subtests.test(response=bad):
            nlp, _ = pipeline(monkeypatch)
            _inject_classifier(monkeypatch, lambda inputs, value=bad: value)
            doc = nlp.make_doc("asthma")
            with pytest.raises(InferenceError):
                nlp(doc)
            assert not doc.ents and doc._.openmed_ner_report is None


@pytest.mark.parametrize("pii_first", [True, False])
def test_pii_mask_survives_clinical_overlap(ner, monkeypatch, pii_first, subtests):
    import spacy

    from openmed.interop import spacy_component

    def detect(note, **options):
        return AnalyzeResult(note, [name], "", "")

    monkeypatch.setattr(spacy_component, "_load_extract_pii", lambda: detect)
    for mode, merge, overwrite, person, suffix, projected in [
        ("expand", False, False, "Jane Roe", "", ["Jane Roe"]),
        ("expand", True, False, "Jane Roe", "", ["Jane Roe"]),
        ("expand", True, True, "Jane Roe", "", ["Jane Roe"]),
        ("strict", True, True, "Jane", "Roe", []),
        ("contract", True, True, "Jane Roe", "X", ["Jane"]),
    ]:
        with subtests.test(mode=mode, merge=merge, overwrite=overwrite):
            text = person + suffix + " syndrome."
            name = EntityPrediction(person, "NAME", 0.98, 0, len(person))
            start = text.rfind(" ", 0, text.index(" syndrome")) + 1
            disease = EntityPrediction(
                text[start:-1], "DISEASE", 0.97, start, len(text) - 1
            )
            ner.result = AnalyzeResult(text, [disease], "", "")
            nlp = spacy.blank("en")
            nlp.add_pipe("openmed_ner", config={"overwrite_ents": overwrite})
            config = {"merge_ents": merge, "alignment_mode": mode}
            nlp.add_pipe("openmed_deid", first=pii_first or None, config=config)
            with pytest.warns(UserWarning, match="unknown"):
                doc = nlp(text)
            assert doc.text == text
            assert [s.text for s in doc.spans["openmed_pii"]] == projected
            assert [(s.start, s.end, s.label, s.score) for s in doc._.openmed_pii] == [
                (0, len(person), "NAME", 0.98)
            ]
            assert masked_text(doc) == "[PERSON]" + suffix + " syndrome."
            if mode == "contract":
                # Only Jane survives projection. It no longer intersects RoeX syndrome.
                assert [s.label_ for s in doc.ents] == ["NAME", "DISEASE"]
            elif pii_first and merge:
                assert doc.ents[0].label_ == ("DISEASE" if overwrite else "NAME")


def test_ner_offsets_include_leading_spaces(monkeypatch):
    nlp, _ = pipeline(monkeypatch)
    doc = nlp("  Jane Roe has asthma.  ")
    (mention,) = doc.ents
    assert (mention.text, mention.start_char, mention.end_char) == ("asthma", 15, 21)


@pytest.mark.parametrize("pii_first", [True, False])
def test_ner_preserves_pii_coordinates(ner, monkeypatch, pii_first):
    from openmed.interop import spacy_component

    def detect(note, **options):
        start = note.index("Jane Roe")
        name = EntityPrediction("Jane Roe", "NAME", 0.98, start, start + 8)
        return AnalyzeResult(note, [name], "", "")

    monkeypatch.setattr(spacy_component, "_load_extract_pii", lambda: detect)
    text = "Jane Roe has asthma."
    disease = EntityPrediction("asthma", "DISEASE", 0.97, 13, 19)
    ner.result = AnalyzeResult(text, [disease], "", "")
    ner.nlp.add_pipe("openmed_ner")
    ner.nlp.add_pipe("openmed_deid", first=pii_first or None)
    with pytest.warns(UserWarning, match="unknown"):
        doc = ner.nlp(text)
    assert doc.text == text
    assert [s.text for s in doc.spans["openmed_pii"]] == ["Jane Roe"]
    assert [s.start_char for s in doc.ents] == [13]
    assert masked_text(doc) == "[PERSON] has asthma."
