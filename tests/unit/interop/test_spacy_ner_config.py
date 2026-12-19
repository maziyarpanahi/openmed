"""Factory validation, checkpoint identity and score selection."""

from types import SimpleNamespace

import pytest

from openmed.core.errors import ConfigurationError
from openmed.core.results import AnalyzeResult, EntityPrediction
from tests.fixtures.clinical.spacy_pipeline import ner as ner


def test_local_cutoff_and_identity(ner, tmp_path, monkeypatch):
    key = "disease_detection_superclinical"
    pipe = ner.nlp.add_pipe("openmed_ner")
    monkeypatch.chdir(tmp_path)
    (tmp_path / key).mkdir()
    with pytest.raises(ConfigurationError):
        pipe(ner.nlp.make_doc("asthma"))
    with pytest.raises(ConfigurationError, match="confidence_threshold"):
        ner.nlp.add_pipe("openmed_ner", name="collision")
    assert not ner.loads


def test_broken_recommendation_requires_override(ner, monkeypatch, subtests):
    import spacy

    for value in [None, True, "0.60", -1, float("nan")]:
        with subtests.test(value=value):
            nlp = spacy.blank("en")
            from openmed.interop import _spacy_ner_config

            info = SimpleNamespace(model_id="org/fixture", recommended_confidence=value)
            monkeypatch.setattr(_spacy_ner_config, "get_model_info", lambda _: info)
            with pytest.raises(ConfigurationError, match="confidence_threshold"):
                nlp.add_pipe("openmed_ner")
            pipe = nlp.add_pipe("openmed_ner", config={"confidence_threshold": 0})
            assert pipe.selection_cutoff == 0 and not ner.loads


def test_native_floor_and_explicit_selection(ner, subtests):
    import spacy

    for cutoff in (0.3, 0.7):
        with subtests.test(cutoff=cutoff):
            nlp = spacy.blank("en")
            pipe = nlp.add_pipe(
                "openmed_ner",
                config={
                    "model_name": "org/gliner-model",
                    "confidence_threshold": cutoff,
                },
            )
            assert pipe.native_floor == 0.5
            ner.result = AnalyzeResult(
                "asthma", [EntityPrediction("asthma", "DISEASE", 0.55, 0, 6)], "", ""
            )
            with pytest.warns(UserWarning):
                assert bool(nlp("asthma").ents) == (cutoff < 0.55)


def test_ner_invalid_options(subtests):
    spacy = pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.interop import spacy_component

    nlp = spacy.blank("en")
    defaults = nlp.get_factory_meta("openmed_ner").default_config
    for key, value in [
        ("model_name", " "),
        ("overwrite_ents", 1),
        ("alignment_mode", "loose"),
        *(
            ("confidence_threshold", x)
            for x in [True, "0.5", -0.01, 1.01, float("inf"), float("nan"), 10**400]
        ),
    ]:
        with subtests.test(key=key, value=value):
            config = {**defaults, key: value}
            with pytest.raises(ConfigurationError):
                spacy_component.make_openmed_ner(nlp, "test", **config)
            for validate in (True, False):
                with subtests.test(key=key, validate=validate):
                    with pytest.raises(ValueError):
                        nlp.add_pipe("openmed_ner", config=config, validate=validate)


def test_ner_reload(monkeypatch, tmp_path):
    spacy = pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.core import model_registry
    from openmed.interop import spacy_component

    nlp = spacy.blank("en")
    nlp.add_pipe("openmed_deid")
    nlp.add_pipe("openmed_ner")
    nlp.add_pipe("openmed_ner", name="fixed", config={"confidence_threshold": 0.4})
    nlp.to_disk(tmp_path)
    info = model_registry.get_model_info("disease_detection_superclinical")
    from dataclasses import replace

    monkeypatch.setitem(
        model_registry.OPENMED_MODELS,
        "disease_detection_superclinical",
        replace(info, recommended_confidence=0.73),
    )
    restored = spacy.load(tmp_path)
    assert restored.get_pipe("openmed_ner").selection_cutoff == 0.73
    assert restored.get_pipe("fixed").selection_cutoff == 0.4
    assert isinstance(
        restored.get_pipe("openmed_deid"), spacy_component.OpenMedDeidComponent
    )


def test_direct_model_validation(subtests):
    pytest.importorskip("spacy", exc_type=ImportError)
    from openmed.interop.spacy_component import OpenMedNerConfig

    for name in (None, 42, "", "  "):
        with subtests.test(name=name), pytest.raises(ConfigurationError):
            OpenMedNerConfig(name, 0.6, False, "strict")


def test_config_text_rejects_coercion(ner, subtests):
    import spacy

    ner.nlp.add_pipe("openmed_ner")
    raw = ner.nlp.config.to_str()
    assert "confidence_threshold = null" in raw
    for invalid in ("true", '"0.6"'):
        with subtests.test(invalid=invalid):
            changed = raw.replace(
                "confidence_threshold = null", f"confidence_threshold = {invalid}"
            )
            with pytest.raises(ValueError):
                spacy.util.load_model_from_config(
                    spacy.util.load_config_from_str(changed)
                )
