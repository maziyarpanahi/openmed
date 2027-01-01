"""Direct-identifier span-recall delta gate for quantized generative variants.

A quantized generative model (for example a 4-bit or 2-bit MLX build of Maple)
can drop identifiers that its reference build finds. This module compares the
validated PII spans of a quantized variant with those of its reference on the
same synthetic documents and gates the per-label recall loss on G1 and G2
labels.

The gate needs offsets and labels only. Span text, source documents, prompts
and model output are never read, so evidence carries labels, counts, offsets
and limits and nothing that could identify a person. Producing the quantized
variants and running them is out of scope; callers supply the predictions.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Final, Mapping, Sequence

from openmed.core.labels import is_recognized_label, normalize_label
from openmed.eval.quant_delta import (
    G1_G2_LABELS,
    INT2_RECALL_DELTA_LIMIT,
    INT4_RECALL_DELTA_LIMIT,
    INT8_RECALL_DELTA_LIMIT,
    QuantRecallDeltaResult,
)

MATCH_COVER: Final = "cover"
MATCH_EXACT: Final = "exact"
MATCH_MODES: Final = (MATCH_COVER, MATCH_EXACT)

PRECISION_INT8: Final = "int8"
PRECISION_INT4: Final = "int4"
PRECISION_INT2: Final = "int2"
PRECISION_FULL: Final = "full"
PRECISION_UNKNOWN: Final = "unknown"

GENERATIVE_RECALL_DELTA_LIMITS: Final[Mapping[str, float]] = {
    PRECISION_INT8: INT8_RECALL_DELTA_LIMIT,
    PRECISION_INT4: INT4_RECALL_DELTA_LIMIT,
    PRECISION_INT2: INT2_RECALL_DELTA_LIMIT,
}
"""Per-precision limits; the 2-bit limit is never looser than the int4 one."""

REASON_RECALL_DELTA_EXCEEDED: Final = "recall_delta_exceeds_limit"
REASON_MISSING_EVIDENCE: Final = "missing_evidence"
REASON_DOCUMENT_SET_MISMATCH: Final = "document_set_mismatch"
REASON_UNMAPPED_LABELS: Final = "unmapped_labels"
REASON_UNKNOWN_FORMAT: Final = "unknown_format"

TRUTH_REFERENCE: Final = "reference"
TRUTH_GOLD: Final = "gold"

_LABEL_TOKEN: Final = re.compile(r"[A-Z][A-Z0-9_/-]{0,63}")
_QUANT_BIT_PATTERNS: Final = (
    re.compile(r"(?<![0-9])([0-9]{1,2})-?bits?(?![a-z0-9])"),
    re.compile(r"(?<![a-z0-9])u?int([0-9]{1,2})(?![0-9])"),
    re.compile(r"(?<![a-z0-9])(?:q|w|nf|fp|mxfp)([0-9]{1,2})(?![0-9])"),
)
_FULL_PRECISION_TOKEN: Final = re.compile(
    r"(?<![a-z0-9])(?:bf16|bfloat16|float16|float32|f16|f32|fp16|fp32)(?![0-9])"
)


@dataclass(frozen=True)
class GenerativeSpanRecallDeltaResult:
    """Value-free evidence from one generative span-recall delta check.

    Attributes:
        format: Variant format the caller declared, such as ``mlx-4bit``.
        quantized: False only for floating-point formats, which are not
            gated. Unknown formats count as quantized and fail closed.
        passed: True only when no reason code applies.
        reasons: Sorted reason codes explaining a failure.
        precision: Resolved precision class (``int8``, ``int4``, ``int2``,
            ``full`` or ``unknown``).
        limit: Recall-delta limit applied to every gated label.
        match: Span matching rule, ``cover`` or ``exact``.
        truth: ``reference`` when the reference spans are the truth set, or
            ``gold`` when caller-supplied gold spans are.
        max_delta: Largest per-label recall delta, or ``None`` without
            evidence.
        per_label_delta: Recall loss per gated canonical label.
        per_label_counts: Truth support and spans found by each variant.
        offending_labels: Labels whose delta meets or exceeds the limit.
        labels_evaluated: Gated labels with at least one truth span.
        unmapped_labels: Labels that resolve to no canonical label, with span
            counts per source. Never dropped silently.
        ungated_labels: Canonical labels outside the gated set, with span
            counts per source.
        documents_evaluated: Documents present in every input.
        document_mismatch_count: Documents missing from at least one input.
        source: Evidence origin marker.
    """

    format: str
    quantized: bool
    passed: bool
    reasons: tuple[str, ...] = ()
    precision: str = PRECISION_UNKNOWN
    limit: float | None = None
    match: str = MATCH_COVER
    truth: str = TRUTH_REFERENCE
    max_delta: float | None = None
    per_label_delta: Mapping[str, float] = field(default_factory=dict)
    per_label_counts: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    offending_labels: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    labels_evaluated: tuple[str, ...] = ()
    unmapped_labels: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    ungated_labels: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    documents_evaluated: int = 0
    document_mismatch_count: int = 0
    source: str = "computed_from_spans"

    @property
    def blocking_format(self) -> str | None:
        """Return the format when this result blocks a release."""

        return None if self.passed else self.format

    def as_quant_recall_delta(self) -> QuantRecallDeltaResult:
        """Return the evidence in the shape the existing release gates read."""

        return QuantRecallDeltaResult(
            format=self.format,
            quantized=self.quantized,
            passed=self.passed,
            limit=self.limit,
            max_delta=self.max_delta,
            per_label_delta=dict(self.per_label_delta),
            offending_labels={
                label: dict(details) for label, details in self.offending_labels.items()
            },
            labels_evaluated=self.labels_evaluated,
            source="generative_span_recall",
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable, value-free payload."""

        return {
            "format": self.format,
            "quantized": self.quantized,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "precision": self.precision,
            "limit": self.limit,
            "match": self.match,
            "truth": self.truth,
            "max_delta": self.max_delta,
            "per_label_delta": dict(self.per_label_delta),
            "per_label_counts": {
                label: dict(counts) for label, counts in self.per_label_counts.items()
            },
            "offending_labels": {
                label: dict(details) for label, details in self.offending_labels.items()
            },
            "labels_evaluated": list(self.labels_evaluated),
            "unmapped_labels": {
                label: dict(counts) for label, counts in self.unmapped_labels.items()
            },
            "ungated_labels": {
                label: dict(counts) for label, counts in self.ungated_labels.items()
            },
            "documents_evaluated": self.documents_evaluated,
            "document_mismatch_count": self.document_mismatch_count,
            "source": self.source,
        }


def classify_generative_format(format_name: str) -> str:
    """Resolve a generative variant format to a precision class.

    The narrowest quantized bit width named in the format wins, so
    ``onnx-q4f16`` is ``int4`` and ``mlx-2bit`` is ``int2``. Widths of five to
    eight bits use the stricter ``int8`` limit, three and four bits ``int4``,
    and one or two bits ``int2``.

    Args:
        format_name: Declared format, for example ``mlx-4bit``, ``onnx-int8``,
            ``webgpu-q4f16`` or ``fp16``.

    Returns:
        ``int8``, ``int4``, ``int2``, ``full`` for floating-point formats, or
        ``unknown`` when no precision token is present.
    """

    normalized = str(format_name).strip().lower().replace("_", "-")
    widths = [
        int(match.group(1))
        for pattern in _QUANT_BIT_PATTERNS
        for match in pattern.finditer(normalized)
    ]
    quantized = [width for width in widths if 0 < width < 16]
    if quantized:
        narrowest = min(quantized)
        if narrowest <= 2:
            return PRECISION_INT2
        if narrowest <= 4:
            return PRECISION_INT4
        return PRECISION_INT8
    if any(width >= 16 for width in widths) or _FULL_PRECISION_TOKEN.search(normalized):
        return PRECISION_FULL
    return PRECISION_UNKNOWN


def evaluate_generative_span_recall_delta(
    *,
    format_name: str,
    reference_spans: Mapping[str, Any] | Sequence[Any],
    quantized_spans: Mapping[str, Any] | Sequence[Any],
    gold_spans: Mapping[str, Any] | Sequence[Any] | None = None,
    labels: Sequence[str] | None = None,
    label_map: Mapping[str, str] | None = None,
    match: str = MATCH_COVER,
    fail_on_unmapped: bool = True,
) -> GenerativeSpanRecallDeltaResult:
    """Gate a quantized generative variant on direct-identifier recall loss.

    Each input maps a document id to that document's validated spans. A
    document value may be a ``MapleTaskResult`` (its ``entities`` are used), or
    a sequence of ``MapleSpan`` objects, ``{"start", "end", "label"}``
    mappings or ``(start, end, label)`` tuples. A plain sequence of documents
    is keyed by position. Span text is never read.

    Without ``gold_spans`` the reference spans are the truth set, so the delta
    for a label is the share of reference spans the quantized variant missed.
    With ``gold_spans`` both variants are scored against gold and the delta is
    the reference recall minus the quantized recall, floored at zero.

    Labels are mapped to the canonical taxonomy with
    :func:`openmed.core.labels.normalize_label` after any ``label_map``
    override. Labels that resolve to no canonical label are reported in
    ``unmapped_labels``; with ``fail_on_unmapped`` (the default) they also fail
    the gate, so every model label needs an explicit mapping decision.

    A format fails when any gated label's delta meets or exceeds the format
    limit, when there is no gated truth span, when the document sets differ, or
    when the format names no recognised precision. Floating-point formats are
    not gated and pass.

    Args:
        format_name: Declared variant format, resolved with
            :func:`classify_generative_format`.
        reference_spans: Validated spans from the reference build.
        quantized_spans: Validated spans from the quantized build.
        gold_spans: Optional gold spans for the same documents.
        labels: Canonical labels to gate. Defaults to the G1 and G2 labels.
        label_map: Optional model-label to canonical-label overrides, matched
            case-insensitively before ``normalize_label``.
        match: ``cover`` counts a truth span as found when spans of the same
            canonical label cover every character of it; ``exact`` needs
            identical offsets and label.
        fail_on_unmapped: Fail the gate when any input carries an unmapped
            label.

    Returns:
        A :class:`GenerativeSpanRecallDeltaResult`.

    Raises:
        ValueError: If ``match`` is unknown, ``label_map`` names an unknown
            canonical label, or a span has invalid offsets or label type.
        TypeError: If an input is not a mapping or sequence of documents.
    """

    if match not in MATCH_MODES:
        raise ValueError("match must be 'cover' or 'exact'")
    overrides = _label_overrides(label_map)
    gated = frozenset(
        normalize_label(str(label)) for label in (labels or sorted(G1_G2_LABELS))
    )
    precision = classify_generative_format(format_name)
    truth_name = TRUTH_GOLD if gold_spans is not None else TRUTH_REFERENCE

    if precision == PRECISION_FULL:
        return GenerativeSpanRecallDeltaResult(
            format=format_name,
            quantized=False,
            passed=True,
            precision=precision,
            match=match,
            truth=truth_name,
            source="not_applicable",
        )

    sources: dict[str, dict[str, tuple[tuple[int, int, str], ...]]] = {
        TRUTH_REFERENCE: _documents(reference_spans, "reference_spans"),
        "quantized": _documents(quantized_spans, "quantized_spans"),
    }
    if gold_spans is not None:
        sources[TRUTH_GOLD] = _documents(gold_spans, "gold_spans")

    document_sets = [set(documents) for documents in sources.values()]
    shared = set.intersection(*document_sets)
    mismatch_count = len(set.union(*document_sets) - shared)

    unmapped: dict[str, dict[str, int]] = {}
    ungated: dict[str, dict[str, int]] = {}
    mapped: dict[str, dict[str, dict[str, list[tuple[int, int]]]]] = {}
    for source_name, documents in sources.items():
        per_document: dict[str, dict[str, list[tuple[int, int]]]] = {}
        for document_id in sorted(shared):
            by_label: dict[str, list[tuple[int, int]]] = {}
            for start, end, raw_label in documents[document_id]:
                canonical = _canonical_label(raw_label, overrides)
                if canonical is None:
                    _bump(unmapped, _report_label(raw_label), source_name)
                    continue
                if canonical not in gated:
                    _bump(ungated, canonical, source_name)
                    continue
                by_label.setdefault(canonical, []).append((start, end))
            per_document[document_id] = by_label
        mapped[source_name] = per_document

    per_label_counts: dict[str, dict[str, int]] = {}
    for document_id in sorted(shared):
        truth_by_label = mapped[truth_name][document_id]
        for label, truth_offsets in truth_by_label.items():
            counts = per_label_counts.setdefault(
                label, {"support": 0, "reference_found": 0, "quantized_found": 0}
            )
            unique_truth = sorted(set(truth_offsets))
            counts["support"] += len(unique_truth)
            for variant, key in (
                (TRUTH_REFERENCE, "reference_found"),
                ("quantized", "quantized_found"),
            ):
                predicted = mapped[variant][document_id].get(label, [])
                counts[key] += _found(unique_truth, predicted, match)

    limit = GENERATIVE_RECALL_DELTA_LIMITS.get(precision)
    per_label_delta = {
        label: max(counts["reference_found"] - counts["quantized_found"], 0)
        / counts["support"]
        for label, counts in sorted(per_label_counts.items())
    }
    max_delta = max(per_label_delta.values()) if per_label_delta else None
    offending: dict[str, dict[str, float]] = {}
    if limit is not None:
        offending = {
            label: {"delta": delta, "limit": limit}
            for label, delta in per_label_delta.items()
            if delta >= limit
        }

    reasons: set[str] = set()
    if precision == PRECISION_UNKNOWN:
        reasons.add(REASON_UNKNOWN_FORMAT)
    if mismatch_count:
        reasons.add(REASON_DOCUMENT_SET_MISMATCH)
    if not per_label_delta:
        reasons.add(REASON_MISSING_EVIDENCE)
    if offending:
        reasons.add(REASON_RECALL_DELTA_EXCEEDED)
    if unmapped and fail_on_unmapped:
        reasons.add(REASON_UNMAPPED_LABELS)

    return GenerativeSpanRecallDeltaResult(
        format=format_name,
        quantized=True,
        passed=not reasons,
        reasons=tuple(sorted(reasons)),
        precision=precision,
        limit=limit,
        match=match,
        truth=truth_name,
        max_delta=max_delta,
        per_label_delta=per_label_delta,
        per_label_counts={
            label: dict(counts) for label, counts in sorted(per_label_counts.items())
        },
        offending_labels=offending,
        labels_evaluated=tuple(per_label_delta),
        unmapped_labels={label: unmapped[label] for label in sorted(unmapped)},
        ungated_labels={label: ungated[label] for label in sorted(ungated)},
        documents_evaluated=len(shared),
        document_mismatch_count=mismatch_count,
    )


def _documents(
    value: Mapping[str, Any] | Sequence[Any], field_name: str
) -> dict[str, tuple[tuple[int, int, str], ...]]:
    if isinstance(value, Mapping):
        items = [(str(key), item) for key, item in value.items()]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = [(str(index), item) for index, item in enumerate(value)]
    else:
        raise TypeError(f"{field_name} must be a mapping or sequence of documents")
    documents: dict[str, tuple[tuple[int, int, str], ...]] = {}
    for position, (document_id, document) in enumerate(items):
        documents[document_id] = _document_spans(document, field_name, position)
    return documents


def _document_spans(
    document: Any, field_name: str, position: int
) -> tuple[tuple[int, int, str], ...]:
    spans = getattr(document, "entities", document)
    if isinstance(spans, (str, bytes)) or not isinstance(spans, Sequence):
        raise TypeError(
            f"{field_name} document {position} must hold a sequence of spans"
        )
    unique = {
        _span(span, field_name, position, index) for index, span in enumerate(spans)
    }
    return tuple(sorted(unique))


def _span(
    span: Any, field_name: str, position: int, index: int
) -> tuple[int, int, str]:
    if isinstance(span, Mapping):
        start = span.get("start")
        end = span.get("end")
        label = (
            span.get("label")
            or span.get("canonical_label")
            or span.get("entity_type")
            or span.get("entity_group")
            or span.get("entity")
        )
    elif isinstance(span, (tuple, list)) and len(span) == 3:
        start, end, label = span
    else:
        start = getattr(span, "start", None)
        end = getattr(span, "end", None)
        label = getattr(span, "label", None)
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int)
        or not isinstance(end, int)
        or start < 0
        or end <= start
    ):
        raise ValueError(
            f"{field_name} document {position} span {index} has invalid offsets"
        )
    if not isinstance(label, str) or not label.strip():
        raise ValueError(
            f"{field_name} document {position} span {index} has no string label"
        )
    return start, end, label


def _label_overrides(label_map: Mapping[str, str] | None) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for raw, canonical in (label_map or {}).items():
        if not isinstance(canonical, str) or not is_recognized_label(canonical):
            raise ValueError("label_map values must be canonical labels")
        overrides[str(raw).strip().upper()] = normalize_label(canonical)
    return overrides


def _canonical_label(raw_label: str, overrides: Mapping[str, str]) -> str | None:
    override = overrides.get(raw_label.strip().upper())
    if override is not None:
        return override
    if is_recognized_label(raw_label):
        return normalize_label(raw_label)
    return None


def _report_label(raw_label: str) -> str:
    """Return a printable label token, or a digest when it is not one."""

    token = raw_label.strip().upper()
    if _LABEL_TOKEN.fullmatch(token):
        return token
    digest = hashlib.sha256(raw_label.encode("utf-8")).hexdigest()[:12]
    return f"sha256:{digest}"


def _bump(counts: dict[str, dict[str, int]], label: str, source_name: str) -> None:
    entry = counts.setdefault(label, {})
    entry[source_name] = entry.get(source_name, 0) + 1


def _found(
    truth: Sequence[tuple[int, int]],
    predicted: Sequence[tuple[int, int]],
    match: str,
) -> int:
    if match == MATCH_EXACT:
        predicted_set = set(predicted)
        return sum(1 for span in truth if span in predicted_set)
    merged = _merge_intervals(predicted)
    return sum(
        1
        for start, end in truth
        if any(left <= start and end <= right for left, right in merged)
    )


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


__all__ = [
    "GENERATIVE_RECALL_DELTA_LIMITS",
    "MATCH_COVER",
    "MATCH_EXACT",
    "MATCH_MODES",
    "PRECISION_FULL",
    "PRECISION_INT2",
    "PRECISION_INT4",
    "PRECISION_INT8",
    "PRECISION_UNKNOWN",
    "REASON_DOCUMENT_SET_MISMATCH",
    "REASON_MISSING_EVIDENCE",
    "REASON_RECALL_DELTA_EXCEEDED",
    "REASON_UNKNOWN_FORMAT",
    "REASON_UNMAPPED_LABELS",
    "TRUTH_GOLD",
    "TRUTH_REFERENCE",
    "GenerativeSpanRecallDeltaResult",
    "classify_generative_format",
    "evaluate_generative_span_recall_delta",
]
