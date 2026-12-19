"""Backend and sentence policies used by the clinical component."""

import sys
from types import SimpleNamespace

import pytest

from openmed.core.results import AnalyzeResult
from tests.fixtures.clinical.spacy_pipeline import ner as ner


def test_integrity_warning_redacts_checkpoint(ner, tmp_path, monkeypatch, caplog):
    from openmed.core.model_integrity import prepare_model_reference

    path = tmp_path / "CHECKPOINT_CANARY"
    path.mkdir()
    original = ner.api._make_loader

    def load(*args):
        prepare_model_reference(
            str(path), registry_info=None, cache_dir=tmp_path, local_only=True
        )
        return original(*args)

    monkeypatch.setattr(ner.api, "_make_loader", load)
    ner.nlp.add_pipe("openmed_ner")
    ner.result = AnalyzeResult("asthma", [], "", "")
    with pytest.warns(UserWarning):
        ner.nlp("asthma")
    assert "Clinical model integrity could not be verified." in caplog.text
    assert str(path) not in caplog.text and "CHECKPOINT_CANARY" not in caplog.text
    assert all(str(path) not in repr(record.args) for record in caplog.records)


def test_runtime_policy_dispatch(monkeypatch):
    pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.interop._spacy_ner_coverage import _chunk_policy

    class MLX:
        max_length = 31

    class HF:
        tokenizer = SimpleNamespace(model_max_length=32)
        _preprocess_params = {}

    monkeypatch.setitem(
        sys.modules,
        "openmed.mlx.inference",
        SimpleNamespace(MLXTokenClassificationPipeline=MLX),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers.pipelines.token_classification",
        SimpleNamespace(TokenClassificationPipeline=HF),
    )
    runtime = SimpleNamespace(__version__="5.22.1")
    monkeypatch.setitem(sys.modules, "transformers", runtime)
    assert _chunk_policy(MLX()) == 31
    pipe = HF()
    assert _chunk_policy(pipe) == 32
    pipe._preprocess_params = {"tokenizer_params": {"return_overflowing_tokens": True}}
    assert _chunk_policy(pipe) == "windowed"
    pipe._preprocess_params = {"is_split_into_words": True}
    assert _chunk_policy(pipe) is None
    pipe._preprocess_params = {}
    runtime.__version__ = "unknown"
    assert _chunk_policy(pipe) is None


def test_private_segmentation_matches_default(subtests):
    pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.interop._spacy_ner_privacy import _LocalSentences
    from openmed.processing.sentences import segment_text

    for note in (
        "No asthma. No asthma. No asthma.",
        "Dr. Roe saw A. Smith.\nDose 0.25 mg. No fever.",
        "Repeated!  Repeated!\nRepeated!",
        "He said “No fever.” Then left.",
        "Symptoms (e.g. cough). No asthma.",
        "First.\n\n Second... Third.",
        "无发热。无咳嗽。",
    ):
        with subtests.test(note=note):
            assert segment_text(note, segmenter=_LocalSentences()) == segment_text(note)


@pytest.mark.integration
@pytest.mark.slow
def test_isolated_registration_and_offline_failure(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("spacy", exc_type=ImportError)
    code = """
import socket
import spacy
from spacy.tokens import Doc
from openmed.interop import _spacy_ner, spacy_component
from openmed.core.errors import ConfigurationError, ModelLoadError, MissingExtraError, InferenceError
from openmed.core.offline import OfflineModeError

nlp = spacy.blank("en")
Doc.set_extension("openmed_ner_report", default={})
try:
    nlp.add_pipe("openmed_ner")
except ConfigurationError:
    assert not Doc.has_extension("openmed_ner")
    assert Doc.get_extension("openmed_ner_report")[0] == {}
else:
    raise AssertionError("extension collision")
Doc.remove_extension("openmed_ner_report")
attempts = []
def poison(*args, **kwargs):
    attempts.append(True)
    raise AssertionError("network attempt")
socket.create_connection = poison
pipe = nlp.add_pipe("openmed_ner", config={"model_name":"offline/absent", "confidence_threshold":0.5})
doc = nlp.make_doc("asthma")
try:
    pipe(doc)
except (MissingExtraError, ModelLoadError, OfflineModeError):
    pass
else:
    raise AssertionError("empty cache")
assert socket.create_connection is poison and not attempts
assert doc._.openmed_ner is None and doc._.openmed_ner_report is None
blocked = []
def analyze(*args, **kwargs):
    try:
        socket.create_connection(("127.0.0.1", 0))
    except OfflineModeError:
        blocked.append(True)
        raise
_spacy_ner._make_loader = lambda *args: object()
_spacy_ner._load_analyzer = lambda: analyze
try:
    pipe(doc)
except InferenceError:
    assert blocked == [True] and socket.create_connection is poison and not attempts
    assert doc._.openmed_ner is None and doc._.openmed_ner_report is None
else:
    raise AssertionError("guard did not stop inference")
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        cwd=tmp_path,
        env={
            **os.environ,
            "OPENMED_OFFLINE": "1",
            "PYTHONPATH": str(Path.cwd()),
            "HF_HOME": str(tmp_path),
            "OPENMED_CACHE_DIR": str(tmp_path),
        },
    )


def test_missing_metadata_preserves_mentions(ner, subtests):
    from openmed.core.results import EntityPrediction

    ner.nlp.add_pipe("openmed_ner")
    entity = EntityPrediction("asthma", "DISEASE", 1, 0, 6)
    for fields in ({}, {"metadata": ["invalid"]}, {"metadata": None}):
        with subtests.test(fields=fields):
            ner.result = SimpleNamespace(text="asthma", entities=[entity], **fields)
            with pytest.warns(UserWarning, match="coverage=unknown") as caught:
                doc = ner.nlp("asthma")
            assert len(caught) == 1 and [e.text for e in doc.ents] == ["asthma"]
            report = doc._.openmed_ner_report
            assert report["status"] == "unverified"
            assert report["coverage"]["suppressed_sentences"] is None


def test_structural_loss_with_verified_coverage(monkeypatch):
    from openmed.core.config import get_config
    from tests.fixtures.clinical.spacy_pipeline import pipeline

    monkeypatch.setattr(get_config(), "use_medical_tokenizer", False)
    nlp, _ = pipeline(monkeypatch)
    with pytest.warns(UserWarning, match="structural_rejections=1") as caught:
        doc = nlp("preasthma and pneumonia.")
    report = doc._.openmed_ner_report
    assert report["coverage"]["state"] == "no_known_gap"
    assert report["status"] == "partial" and len(caught) == 1
    assert [r["outcome"] for r in doc._.openmed_ner] == ["unaligned", "accepted"]
    assert [e.text for e in doc.ents] == ["pneumonia"]
