"""Loader lifecycle, worker isolation and offline consent."""

import pytest

from openmed.core.errors import ConfigurationError, ModelLoadError
from openmed.core.results import AnalyzeResult
from tests.fixtures.clinical.spacy_pipeline import ner as ner


def test_worker_cache_and_pickle(ner, monkeypatch):
    import pickle

    from openmed.core.config import OpenMedConfig

    config = OpenMedConfig(local_only=True, hf_token="TOKEN_CANARY")
    monkeypatch.setattr(ner.api, "get_config", lambda: config)
    pipe = ner.nlp.add_pipe("openmed_ner")
    ner.result = AnalyzeResult("asthma", [], "", "")
    with pytest.warns(UserWarning):
        pipe(ner.nlp.make_doc("asthma"))
        pipe(ner.nlp.make_doc("asthma"))
    assert len(ner.loads) == 1
    data = pickle.dumps(pipe)
    assert b"TOKEN_CANARY" not in data
    with pytest.warns(UserWarning):
        pickle.loads(data)(ner.nlp.make_doc("asthma"))
        config.backend = "onnx"
        pipe(ner.nlp.make_doc("asthma"))
    assert len(ner.loads) == 3
    config.backend = "remote"
    with pytest.raises(ConfigurationError):
        pipe(ner.nlp.make_doc(""))


def test_no_offline_consent_after_cache(ner, monkeypatch):
    from openmed.core.config import OpenMedConfig

    config = OpenMedConfig()
    config.local_only = False
    monkeypatch.setattr(ner.api, "get_config", lambda: config)
    pipe = ner.nlp.add_pipe("openmed_ner")
    ner.result = AnalyzeResult("asthma", [], "", "")
    with pytest.warns(UserWarning):
        pipe(ner.nlp.make_doc("asthma"))
    monkeypatch.delenv("OPENMED_OFFLINE")
    with pytest.raises(ConfigurationError, match="local_only"):
        pipe(ner.nlp.make_doc("asthma"))
    assert not config.local_only and len(ner.calls) == 1


@pytest.mark.slow
@pytest.mark.integration
def test_spawned_workers(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("spacy", exc_type=ImportError)
    script = tmp_path / "workers.py"
    script.write_text("""
import multiprocessing as mp
import spacy
import os
from openmed.interop import _spacy_ner
from openmed.core.results import AnalyzeResult, EntityPrediction
def analyze(text, **options):
    return AnalyzeResult(text, [EntityPrediction(text,"X",1,0,len(text))],"","")
_spacy_ner._load_analyzer = lambda: analyze
_spacy_ner._make_loader = lambda *_: lambda: None
if __name__ == "__main__":
    mp.set_start_method("spawn",force=True)
    nlp=spacy.blank("en")
    nlp.add_pipe("openmed_ner")
    assert nlp("warm").ents
    docs=list(nlp.pipe(["one","two","three"],n_process=2,batch_size=1))
    assert [doc.ents[0].text for doc in docs]==["one","two","three"]
    assert all(doc._.openmed_ner_report["total"]==1 for doc in docs)
""")
    subprocess.run(
        [sys.executable, str(script)],
        check=True,
        env={**os.environ, "OPENMED_OFFLINE": "1", "PYTHONPATH": str(Path.cwd())},
    )


def test_retry_and_parallel_documents(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tests.fixtures.clinical.spacy_pipeline import pipeline

    nlp, calls = pipeline(monkeypatch)
    from openmed.interop import _spacy_ner

    original = _spacy_ner._make_loader
    with monkeypatch.context() as patch:

        def unavailable(*args):
            raise OSError()

        patch.setattr(_spacy_ner, "_make_loader", unavailable)
        with pytest.raises(ModelLoadError):
            nlp("asthma")
    assert _spacy_ner._make_loader is original
    with ThreadPoolExecutor(2) as executor:
        docs = list(executor.map(nlp, ["pneumonia", "asthma"]))
    assert [doc.ents[0].text for doc in docs] == ["pneumonia", "asthma"]
    assert docs[0]._.openmed_ner is not docs[1]._.openmed_ner
    assert calls == [1, 1]


def test_offline_guard_and_pid_change(ner, monkeypatch):
    import socket

    from openmed.core.offline import OfflineModeError

    pipe = ner.nlp.add_pipe("openmed_ner")

    def guarded(text, **options):
        with pytest.raises(OfflineModeError):
            socket.create_connection(("127.0.0.1", 0))
        return AnalyzeResult(text, [], "", "")

    monkeypatch.setattr(ner.api, "_load_analyzer", lambda: guarded)
    original = socket.create_connection
    with pytest.warns(UserWarning):
        ner.nlp("first")
        pipe._pid = -1
        ner.nlp("next")
    assert socket.create_connection is original and len(ner.loads) == 2


def test_public_error_boundary(ner, monkeypatch, subtests):
    import asyncio
    import traceback
    from concurrent.futures import CancelledError

    from openmed.core.errors import InferenceError, InputError, MissingExtraError
    from openmed.core.offline import OfflineModelUnavailableError
    from openmed.utils.gateway import InputValidationError

    note, path, token = "NOTE_CANARY", "/private/PATH_CANARY", "TOKEN_CANARY"
    private = f"{note} {path} {token}"
    pipe = ner.nlp.add_pipe("openmed_ner")
    doc = ner.nlp.make_doc(note)
    doc.ents = [doc.char_span(0, len(note), label="OLD")]
    before = doc.to_bytes()

    def fail(*args, **kwargs):
        raise fault

    monkeypatch.setattr(ner.api, "_load_analyzer", lambda: fail)
    for fault, expected in [
        (MissingExtraError(private, package=path), MissingExtraError),
        (OfflineModelUnavailableError(private, model_name=path), ModelLoadError),
        (ConfigurationError(private, details={"token": token}), ConfigurationError),
        (InputValidationError(private, code=token), InputError),
        (InputValidationError(private, code="max_chars"), InputValidationError),
        (RuntimeError(private), InferenceError),
        (OSError(private), InferenceError),
        (CancelledError(), CancelledError),
        (asyncio.CancelledError(), asyncio.CancelledError),
        (KeyboardInterrupt(), KeyboardInterrupt),
    ]:
        with subtests.test(error=type(fault).__name__, expected=expected.__name__):
            with pytest.raises(expected) as caught:
                pipe(doc)
            error = caught.value
            assert type(error) is expected
            assert doc.to_bytes() == before
            if isinstance(
                fault, (CancelledError, asyncio.CancelledError, KeyboardInterrupt)
            ):
                assert error is fault
                continue
            assert error is not fault and not error.details
            assert getattr(error, "model_name", None) is None
            assert error.code == (
                "max_chars" if expected is InputValidationError else expected.code
            )
            public = repr(error.to_dict()) + "".join(traceback.format_exception(error))
            assert all(value not in public for value in (note, path, token))
