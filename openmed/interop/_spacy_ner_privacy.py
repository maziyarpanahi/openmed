"""Call-local sentence offsets and scoped SDK diagnostics for clinical NER."""

import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar

from openmed.core.errors import InferenceError


class _LocalSentences:
    """Use automatic language routing and recover sentence offsets per call."""

    def segment(self, text):
        from openmed.processing import sentences

        if sentences.is_indic_text(text) or sentences._uses_chinese_segmenter(
            text, "en"
        ):
            return sentences.segment_text(text)

        from pysbd import Segmenter

        # Use a fresh boundary processor for each call. Resolve offsets by
        # matching each sentence literally after the previous one.
        processor = Segmenter(language="en", clean=False, char_span=True).processor(
            text
        )
        spans = []
        cursor = 0
        for sentence in processor.process():
            if not sentence:
                continue
            start = text.find(sentence, cursor)
            if start < 0:
                raise InferenceError("Unverifiable sentence offsets.")
            cursor = start + len(sentence)
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            spans.append(sentences.SentenceSpan(text[start:cursor], start, cursor))
        return spans


# The SDK logs checkpoint locations on cache hits and exception text on failure.
# Scope suppression to this call, including concurrent calls on separate pipes.
_quiet = ContextVar("openmed_ner_quiet", default=False)
_lock = threading.RLock()
_users = 0
_sources = (
    "openmed",
    "openmed.core.model_integrity",
    "openmed.core.models",
    "openmed.core.backends",
    "openmed.mlx.inference",
    "openmed.processing.tokenization",
    "openmed.processing.outputs",
)


def _allow_diagnostic(record):
    if not _quiet.get():
        return True
    # Parent logger filters do not see records propagated by child loggers.
    # Preserve the integrity warning without forwarding checkpoint identifiers.
    if (
        record.name == "openmed.core.model_integrity"
        and record.levelno >= logging.WARNING
    ):
        record.msg = "Clinical model integrity could not be verified."
        record.args = ()
        record.exc_info = record.exc_text = record.stack_info = None
        return True
    return False


@contextmanager
def private_diagnostics():
    """Hide SDK payloads while preserving unrelated threads and logger levels."""
    global _users
    with _lock:
        if not _users:
            for name in _sources:
                logging.getLogger(name).addFilter(_allow_diagnostic)
        _users += 1
    token = _quiet.set(True)
    try:
        yield
    finally:
        _quiet.reset(token)
        with _lock:
            _users -= 1
            if not _users:
                for name in _sources:
                    logging.getLogger(name).removeFilter(_allow_diagnostic)
