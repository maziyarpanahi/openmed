"""Offline clinical mention recognition for spaCy."""

import os
import threading
from copy import deepcopy
from typing import Any

from spacy.language import Language
from spacy.tokens import Doc

from openmed.core.config import get_config
from openmed.core.errors import ConfigurationError
from openmed.core.offline import is_local_only, network_blocked_if_offline
from openmed.ner.indexing import SPAN_MODEL_FAMILIES, resolve_model_record

from ._spacy_ner_config import OpenMedNerConfig, _cutoff, _register_extensions, _resolve
from ._spacy_ner_coverage import _AnalysisLoader, _chunk_policy, sanitized
from ._spacy_ner_privacy import _LocalSentences, private_diagnostics
from ._spacy_ner_projection import _validate_existing_iob, project
from ._spacy_ner_records import analysis_observer, candidates


def _load_analyzer():
    from openmed import analyze_text

    return analyze_text


def _make_loader(config, resolved_model):
    from openmed.core.backends import get_backend
    from openmed.core.errors import MissingExtraError
    from openmed.core.models import ModelLoader

    record = resolve_model_record(resolved_model)
    if record and record.family in SPAN_MODEL_FAMILIES:
        if config.backend not in (None, "hf"):
            raise ConfigurationError("Native models require the default backend.")
    else:
        try:
            get_backend(config.backend, config=config)
        except RuntimeError:
            raise MissingExtraError("Install the local backend extra.") from None
        except ValueError:
            raise ConfigurationError("Invalid local backend.") from None
    return ModelLoader(config)


class OpenMedNerComponent:
    """Attach clinical mentions for subsequent context processing.

    Args:
        config: Validated clinical model and projection settings.

    Raises:
        ConfigurationError: Checkpoint metadata or selection settings are invalid.
    """

    def __init__(self, config: OpenMedNerConfig):
        if not isinstance(config, OpenMedNerConfig):
            raise ConfigurationError("Expected clinical NER settings.")
        self.config = config
        self.model, info = _resolve(config.model_name, get_config().default_org)
        self.cutoff_source = "explicit"
        value = config.confidence_threshold
        if value is None:
            self.cutoff_source = "registry"
            value = getattr(info, "recommended_confidence", None)
        self.selection_cutoff = _cutoff(value)
        try:
            record = resolve_model_record(self.model)
        except (ValueError, OSError):
            raise ConfigurationError("Invalid local checkpoint metadata.") from None
        self.native_floor = (
            0.5 if record and record.family in SPAN_MODEL_FAMILIES else None
        )
        self._reset()

    def _reset(self):
        self._lock = threading.Lock()
        self._cache = None
        self._pid = os.getpid()
        _register_extensions()

    def __getstate__(self):
        return dict(
            config=self.config,
            model=self.model,
            cutoff_source=self.cutoff_source,
            selection_cutoff=self.selection_cutoff,
            native_floor=self.native_floor,
        )

    def __setstate__(self, state):
        vars(self).update(state)
        self._reset()

    def __call__(self, doc: Doc) -> Doc:
        """Analyze a document using only local model artifacts."""
        with sanitized():
            if self._pid != os.getpid():
                self._reset()
            with self._lock:
                self._process(doc)
        return doc

    def _process(self, doc):
        snapshot = deepcopy(get_config())
        if self._cache is not None and (
            not is_local_only(snapshot) or snapshot.backend != self._cache[0].backend
        ):
            self._cache = None
        if snapshot.backend == "remote":
            raise ConfigurationError("Clinical NER requires a local backend.")
        if Doc.has_extension("context_graph") and doc._.context_graph is not None:
            raise ConfigurationError("Run clinical NER before ConText.")
        _validate_existing_iob(doc)
        if not doc.text.strip():
            project(
                doc,
                [],
                self.config,
                self.selection_cutoff,
                dict(
                    state="not_applicable",
                    suppressed_sentences=0,
                    truncated_chunks=0,
                    unchecked_chunks=0,
                ),
            )
            return
        if _resolve(self.config.model_name, snapshot.default_org)[0] != self.model:
            raise ConfigurationError(
                "Reconstruct clinical NER after model resolution changes."
            )
        if not is_local_only(snapshot):
            raise ConfigurationError("Enable OPENMED_OFFLINE=1 or local_only=True.")
        snapshot.local_only = True
        with private_diagnostics(), network_blocked_if_offline(snapshot):
            if self._cache is None or self._cache[0] != snapshot:
                self._cache = None
                with sanitized(loading=True):
                    self._cache = deepcopy(snapshot), _make_loader(snapshot, self.model)
            view = _AnalysisLoader(self._cache[1], _chunk_policy)
            result = _load_analyzer()(
                doc.text,
                model_name=self.model,
                loader=view,
                confidence_threshold=0.0,
                output_format="dict",
                include_confidence=True,
                group_entities=False,
                cache_results=False,
                assert_context=False,
                sentence_segmenter=_LocalSentences(),
            )
        if (observe := analysis_observer.get()) is not None:
            observe(result)
        records = candidates(doc.text, result)
        project(doc, records, self.config, self.selection_cutoff, view.coverage(result))


@Language.factory(
    "openmed_ner",
    default_config={
        "model_name": "disease_detection_superclinical",
        "confidence_threshold": None,
        "overwrite_ents": False,
        "alignment_mode": "strict",
    },
)
def make_openmed_ner(
    nlp: Language,
    name: str,
    model_name: Any,
    confidence_threshold: Any,
    overwrite_ents: Any,
    alignment_mode: Any,
) -> OpenMedNerComponent:
    """Create a local clinical recognizer for a spaCy pipeline.

    Args:
        nlp: Owning spaCy pipeline.
        name: Component instance name.
        model_name: Registry key, model ID or local checkpoint.
        confidence_threshold: Numeric cutoff or None for the registry default.
        overwrite_ents: Replace existing entities overlapped by winners.
        alignment_mode: One of strict, contract or expand.

    Returns:
        A recognizer that initializes its loader at first nonblank input.

    Raises:
        ConfigurationError: Invalid settings or missing required cutoff.
    """
    return OpenMedNerComponent(
        OpenMedNerConfig(
            model_name, confidence_threshold, overwrite_ents, alignment_mode
        )
    )
