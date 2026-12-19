"""Synthetic word classifier used with the actual OpenMed analyzer."""

import re
from types import SimpleNamespace

import pytest


def pipeline(monkeypatch, limit=512, *, missing_row=False, **options):
    """Build a blank English pipeline with a deterministic local token budget."""
    spacy = pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.interop import _spacy_ner

    calls = []

    class Classifier:
        openmed_max_length = limit

        def tokenizer(self, text, **kwargs):
            return {"input_ids": [0, *text.split(), 1]}

        def __call__(self, inputs, **kwargs):
            calls.append(len(inputs))
            rows = [self.entities(text) for text in inputs]
            return rows[:-1] if missing_row else rows

        def entities(self, text):
            tokens = list(re.finditer(r"\S+", text))
            end = tokens[min(limit - 2, len(tokens)) - 1].end()
            return [
                dict(
                    entity_group="DISEASE",
                    word=m[0],
                    score=0.95,
                    start=m.start(),
                    end=m.end(),
                )
                for m in re.finditer("asthma|pneumonia", text[:end])
            ]

    monkeypatch.setenv("OPENMED_OFFLINE", "1")
    monkeypatch.setattr(
        _spacy_ner,
        "_make_loader",
        lambda config, *a: SimpleNamespace(
            config=config, create_pipeline=lambda *a, **k: Classifier()
        ),
    )
    monkeypatch.setattr(_spacy_ner, "_chunk_policy", lambda pipe: limit)
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    nlp.add_pipe("openmed_ner", config=options)
    return nlp, calls


@pytest.fixture
def ner(monkeypatch):
    spacy = pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.interop import _spacy_ner, spacy_component  # noqa: F401

    monkeypatch.setenv("OPENMED_OFFLINE", "1")
    state = SimpleNamespace(calls=[], loads=[], nlp=spacy.blank("en"), api=_spacy_ner)

    def load(config, model):
        state.loads.append(model)
        return SimpleNamespace(config=config)

    def analyze(text, **kwargs):
        assert kwargs["confidence_threshold"] == 0.0
        state.calls.append(text)
        return state.result

    monkeypatch.setattr(_spacy_ner, "_make_loader", load)
    monkeypatch.setattr(_spacy_ner, "_load_analyzer", lambda: analyze)
    return state


def masked_text(doc):
    """Mask a synthetic document using its supplied raw PII annotations."""
    from openmed.core.pii import _build_deidentification_result
    from openmed.core.results import AnalyzeResult, EntityPrediction

    text = doc.text
    raw = [
        EntityPrediction(text[s.start : s.end], s.label, s.score, s.start, s.end)
        for s in doc._.openmed_pii
    ]
    result = _build_deidentification_result(
        text,
        AnalyzeResult(text, raw, "", ""),
        effective_method="mask",
        keep_year=False,
        date_shift_days=None,
        keep_mapping=False,
        lang="en",
        consistent=False,
        seed=None,
        locale=None,
    )
    return result.deidentified_text
