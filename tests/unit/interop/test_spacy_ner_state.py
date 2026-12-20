"""Entity conflicts, prior annotations and publication rollback."""

import pytest

from openmed.core.errors import InferenceError
from openmed.core.results import AnalyzeResult, EntityPrediction
from tests.fixtures.clinical.spacy_pipeline import ner as ner


@pytest.mark.parametrize("overwrite", [False, True])
def test_conflict_order_and_ids(ner, overwrite):
    from spacy.tokens import Doc, Span

    pipe = ner.nlp.add_pipe("openmed_ner", config={"overwrite_ents": overwrite})
    doc = ner.nlp.make_doc("old heart failure here now")
    doc.set_ents(
        [Span(doc, 0, 2, label="OLD", kb_id="link", span_id="source")],
        blocked=[doc[3:4]],
        default="unmodified",
    )
    ner.result = AnalyzeResult(
        doc.text,
        [
            EntityPrediction("heart failure", "X", 0.8, 4, 17),
            EntityPrediction("failure", "Y", 0.9, 10, 17),
            EntityPrediction("here", "Z", 0.9, 18, 22),
            EntityPrediction("failure", "T", 0.9, 10, 17),
        ],
        "",
        "",
    )
    with pytest.warns(UserWarning):
        pipe(doc)
    assert [s.label_ for s in doc.ents] == (["X"] if overwrite else ["OLD", "Y"])
    assert [r["outcome"] for r in doc._.openmed_ner] == (
        ["accepted", "prediction_overlap", "blocked", "prediction_overlap"]
        if overwrite
        else ["existing_overlap", "accepted", "blocked", "prediction_overlap"]
    )
    assert doc._.openmed_ner_report["replaced_entities"] == int(overwrite)
    assert doc[0].ent_kb_id_ == ("" if overwrite else "link")
    assert doc[0].ent_id_ == ("" if overwrite else "source")
    assert doc[3].ent_iob_ == "B" and not doc[3].ent_type and not doc[4].ent_iob_
    restored = Doc(doc.vocab).from_bytes(doc.to_bytes())
    assert restored._.openmed_ner_report == doc._.openmed_ner_report
    assert restored._.openmed_ner == doc._.openmed_ner


@pytest.mark.parametrize("overwrite", [True, False])
def test_malformed_iob(ner, overwrite, subtests):
    from openmed.core.errors import InputError

    pipe = ner.nlp.add_pipe("openmed_ner", config={"overwrite_ents": overwrite})
    for first, kind, inside in [
        (2, 0, 1),
        (0, 0, 1),
        (3, 0, 1),
        (3, 2, 1),
        (3, 1, 0),
        (1, 1, 1),
    ]:
        with subtests.test(first=first, kind=kind, inside=inside):
            doc = ner.nlp.make_doc("CANARY asthma")
            cols = ["ENT_IOB", "ENT_TYPE", "ENT_ID", "ENT_KB_ID"]
            rows = doc.to_array(cols)
            rows[0, :2] = first, kind
            rows[1, :2] = 1, inside
            doc.from_array(cols, rows)
            with pytest.raises(InputError) as err:
                pipe(doc)
            assert "CANARY" not in str(err.value)
            assert (
                (rows == doc.to_array(cols)).all() and not ner.loads and not ner.calls
            )


@pytest.mark.parametrize("fail_at", ["openmed_ner", "openmed_ner_report"])
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_atomic_publication(ner, monkeypatch, fail_at, error):
    from spacy.tokens.underscore import Underscore

    pipe = ner.nlp.add_pipe("openmed_ner")
    doc = ner.nlp.make_doc("asthma")
    doc._.openmed_ner_report = {"prior": True}
    before = doc.user_data.copy()
    ner.result = AnalyzeResult(
        doc.text, [EntityPrediction("asthma", "X", 1, 0, 6)], "", ""
    )
    original = Underscore.__setattr__

    def fail(self, key, value):
        original(self, key, value)
        if key == fail_at:
            raise error()

    with monkeypatch.context() as patch:
        patch.setattr(Underscore, "__setattr__", fail)
        with (
            pytest.warns(UserWarning),
            pytest.raises(InferenceError if error is RuntimeError else error),
        ):
            pipe(doc)
    assert not doc.ents and not doc[0].ent_iob_ and doc.user_data == before
    with pytest.warns(UserWarning):
        assert pipe(doc).ents[0].label_ == "X"


def test_coverage_warning_as_error(monkeypatch, subtests):
    import warnings

    from tests.fixtures.clinical.spacy_pipeline import pipeline

    nlp, _ = pipeline(monkeypatch)
    for note in ("___ pneumonia. No asthma.", "___ pneumonia."):
        with subtests.test(note=note):
            doc = nlp.make_doc(note)
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                with pytest.raises(UserWarning):
                    nlp(doc)
            assert (
                not doc.ents
                and doc._.openmed_ner is None
                and doc._.openmed_ner_report is None
            )


def test_filtered_and_reprocessed(monkeypatch):
    from tests.fixtures.clinical.spacy_pipeline import pipeline

    nlp, _ = pipeline(monkeypatch, confidence_threshold=0.96)
    doc = nlp("No asthma.")
    assert doc._.openmed_ner_report["status"] == "filtered"
    assert not doc.ents
    nlp, _ = pipeline(monkeypatch)
    fresh = nlp("asthma")
    assert fresh._.openmed_ner_report["status"] == "ok"
    assert nlp(fresh)._.openmed_ner_report["counts"]["existing_overlap"] == 1


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_rollback_immediately_after_entity_write(ner, error):
    from spacy.tokens import Doc

    class FailingDoc(Doc):
        fail = True

        def set_ents(self, *args, **kwargs):
            super().set_ents(*args, **kwargs)
            if self.fail:
                raise error()

    pipe = ner.nlp.add_pipe("openmed_ner")
    doc = FailingDoc(ner.nlp.vocab, words=["asthma"], spaces=[False])
    ner.result = AnalyzeResult(
        doc.text, [EntityPrediction("asthma", "X", 1, 0, 6)], "", ""
    )
    prior = doc.to_bytes()
    with (
        pytest.warns(UserWarning),
        pytest.raises(InferenceError if error is RuntimeError else error),
    ):
        pipe(doc)
    assert doc.to_bytes() == prior
    doc.fail = False
    with pytest.warns(UserWarning):
        assert pipe(doc).ents[0].label_ == "X"


def test_changed_loser_is_not_a_boundary_warning(monkeypatch):
    import warnings

    from openmed.core.config import get_config
    from tests.fixtures.clinical.spacy_pipeline import pipeline

    monkeypatch.setattr(get_config(), "use_medical_tokenizer", False)
    nlp, _ = pipeline(monkeypatch, alignment_mode="expand")
    doc = nlp.make_doc("preasthma")
    doc.ents = [doc.char_span(0, len(doc.text), label="OLD")]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        nlp(doc)
    assert doc._.openmed_ner[0]["outcome"] == "existing_overlap"
    assert doc._.openmed_ner[0]["start"] == 3
    assert doc._.openmed_ner[0]["boundary_changed"]
    assert doc._.openmed_ner_report["changed_boundaries"] == 0
    assert doc.ents[0].label_ == "OLD"
