"""Validate analyzer items and retain only serializable annotation fields."""

from collections.abc import Mapping
from contextvars import ContextVar

from openmed.core.errors import InferenceError

# An offline evaluator can observe a single invocation before conversion.
# No observer or prediction is stored on the pipeline or in worker state.
analysis_observer = ContextVar("openmed_ner_analysis_observer", default=None)


def validate_batch(result, size):
    """Require one prediction group per input before SDK normalization."""
    # The analyzer also accepts a flat list (including []) for one input.
    rows = result
    if (
        size == 1
        and isinstance(result, list)
        and all(isinstance(x, dict) for x in result)
    ):
        rows = [result]
    if (
        not isinstance(rows, list)
        or len(rows) != size
        or any(
            not isinstance(row, list) or not all(isinstance(x, dict) for x in row)
            for row in rows
        )
    ):
        raise InferenceError("Incomplete prediction batch.")


def _candidate(item, index, source, shift):
    start, end = getattr(item, "start", None), getattr(item, "end", None)
    label = getattr(item, "label", None)
    score = getattr(item, "confidence", None)
    meta = getattr(item, "metadata", None)
    bounds = type(start) is int and type(end) is int and 0 <= start < end <= len(source)
    valid_label = (
        isinstance(label, str) and label.strip() and label.strip().upper() != "UNKNOWN"
    )
    valid_score = type(score) in (int, float) and 0 <= score <= 1
    record = dict(
        index=index,
        label=label if valid_label else None,
        source_start=start if bounds else None,
        source_end=end if bounds else None,
        start=start + shift if bounds else None,
        end=end + shift if bounds else None,
        score=float(score) if valid_score else None,
        projected_start=None,
        projected_end=None,
        boundary_changed=False,
        outcome=None,
    )
    if (
        not bounds
        or not source[start:end].strip()
        or getattr(item, "text", None) != source[start:end]
        or (
            meta is not None
            and (
                not isinstance(meta, Mapping)
                or meta.get("span_valid", True) is not True
            )
        )
    ):
        record["outcome"] = "invalid_span"
    elif not valid_label:
        record["outcome"] = "invalid_label"
    elif not valid_score:
        record["outcome"] = "invalid_score"
    elif not score:
        record["outcome"] = "zero_score"
    return record


def candidates(text, result):
    """Validate the shared coordinate system before handling individual items."""
    source = result.text
    if not isinstance(result.entities, list) or source not in (text, text.strip()):
        raise InferenceError("Invalid clinical analyzer result.")
    shift = 0 if source == text else len(text) - len(text.lstrip())
    return [
        _candidate(item, i, source, shift) for i, item in enumerate(result.entities)
    ]
