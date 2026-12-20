"""Observe actual inference batches without retaining text or predictions."""

import sys
from collections.abc import Mapping
from concurrent.futures import CancelledError
from contextlib import contextmanager

from openmed.core.errors import (
    ConfigurationError,
    InferenceError,
    InputError,
    MissingExtraError,
    ModelLoadError,
)
from openmed.core.offline import OfflineModeError
from openmed.utils.gateway import InputValidationError

from ._spacy_ner_privacy import _LocalSentences
from ._spacy_ner_records import validate_batch

_TEXT_CODES = {
    "text_required",
    "text_type",
    "invalid_encoding",
    "empty_text",
    "min_chars",
    "max_chars",
    "max_bytes",
    "suspicious_content",
}


@contextmanager
def sanitized(*, loading=False):
    """Replace upstream payloads with controlled errors at each phase."""
    try:
        yield
    except (CancelledError, Warning):
        raise
    except ConfigurationError:
        raise ConfigurationError(
            "Check the local clinical model and backend. Enable OPENMED_OFFLINE=1 or local_only=True and run before ConText."
        ) from None
    except InputError as exc:
        if isinstance(exc, InputValidationError) and exc.code in _TEXT_CODES:
            raise InputValidationError(
                "Clinical input rejected.", code=exc.code
            ) from None
        raise InputError(
            "Invalid clinical input or inconsistent entity annotations."
        ) from None
    except MissingExtraError:
        raise MissingExtraError(
            "Install the selected local backend extra for OpenMed."
        ) from None
    except Exception as exc:
        if isinstance(exc, ModelLoadError) or (
            loading and isinstance(exc, (OfflineModeError, OSError))
        ):
            raise ModelLoadError("Local clinical model unavailable.") from None
        raise InferenceError("Clinical NER inference failed.") from None


def _chunk_policy(pipe):
    """Return a verified single-window limit, windowed policy or unknown."""
    from openmed.core.backends import OnnxTokenClassificationPipeline

    if type(pipe) is OnnxTokenClassificationPipeline:
        return "windowed"
    mlx = sys.modules.get("openmed.mlx.inference")
    if type(pipe) is getattr(mlx, "MLXTokenClassificationPipeline", None):
        return pipe.max_length
    hf = sys.modules.get("transformers.pipelines.token_classification")
    if type(pipe) is getattr(hf, "TokenClassificationPipeline", None):
        import transformers

        params = pipe._preprocess_params
        if (
            transformers.__version__ != "5.22.1"
            or params.get("is_split_into_words")
            or "preprocess" in vars(pipe)
        ):
            return None
        if params.get("tokenizer_params", {}).get("return_overflowing_tokens"):
            return "windowed"
        return pipe.tokenizer.model_max_length
    return None


def _suppressed(result):
    from openmed import _PLACEHOLDER_SEGMENT_PATTERN
    from openmed.processing.sentences import segment_text

    metadata = getattr(result, "metadata", None)
    if not isinstance(metadata, Mapping):
        return None, False
    if metadata.get("sentence_detection") is False:
        return 0, False
    if metadata.get("sentence_detection") is not True:
        return None, False
    try:
        parts = segment_text(
            result.text,
            language="en",
            clean=False,
            backend="auto",
            segmenter=_LocalSentences(),
        )
        texts = [p.text.strip() for p in parts if p.text and p.text.strip()]
        count = metadata.get("sentence_count")
        if type(count) is int and len(texts) == count:
            return sum(
                bool(_PLACEHOLDER_SEGMENT_PATTERN.search(t)) for t in texts
            ), True
    except (CancelledError, Warning, InputError):
        raise
    except Exception:
        pass
    return None, False


class _ObservedPipeline:
    def __init__(self, pipe, observer):
        self.pipe = pipe
        self.observer = observer

    def __getattr__(self, name):
        return getattr(self.pipe, name)

    def __call__(self, inputs, **options):
        batch = [inputs] if isinstance(inputs, str) else inputs
        for text in batch:
            self.observer.observe(self.pipe, text)
        result = self.pipe(inputs, **options)
        validate_batch(result, len(batch))
        return result


class _AnalysisLoader:
    """Per-call view of a cached loader with separate initialization handling."""

    def __init__(self, loader, policy):
        self.loader = loader
        self.policy = policy
        self.checked = self.truncated = self.unchecked = 0

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def create_pipeline(self, *args, **kwargs):
        with sanitized(loading=True):
            pipe = self.loader.create_pipeline(*args, **kwargs)
        return _ObservedPipeline(pipe, self)

    def observe(self, pipe, text):
        try:
            limit = self.policy(pipe)
            if limit == "windowed":
                self.checked += 1
                return
            if type(limit) is int and 0 < limit < 1_000_000:
                ids = pipe.tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                    padding=False,
                    verbose=False,
                )["input_ids"]
                self.truncated += int(len(ids) > limit)
                self.checked += 1
                return
        except (
            CancelledError,
            Warning,
            InputError,
            ConfigurationError,
            MissingExtraError,
            ModelLoadError,
            InferenceError,
        ):
            raise
        except Exception:
            pass
        self.unchecked += 1

    def coverage(self, result):
        suppressed, verified = _suppressed(result)
        observed = self.checked + self.unchecked
        state = "no_known_gap"
        if suppressed or self.truncated:
            state = "incomplete"
        elif not verified or not observed or self.unchecked:
            state = "unknown"
        return dict(
            state=state,
            suppressed_sentences=suppressed,
            truncated_chunks=self.truncated if observed else None,
            unchecked_chunks=self.unchecked if observed else None,
        )
