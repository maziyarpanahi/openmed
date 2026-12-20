"""Spark NLP-compatible annotation shape for OpenMed spans.

Spark NLP pipelines exchange annotations as structs with ``annotatorType``,
``begin``, ``end``, ``result``, ``metadata`` and ``embeddings``. This module
reads and writes that shape so OpenMed spans can enter an existing Spark NLP
pipeline and Spark NLP chunks can come back as OpenMed entities.

The compatibility level is ``wire_compatible``: field names, types and offset
semantics match the Spark NLP annotation struct, but no Spark NLP code is used
and nothing from PySpark or Spark NLP is imported. Build a ``Row`` from
:meth:`SparkAnnotation.to_dict` when a DataFrame is needed.

Offsets differ between the two sides. OpenMed spans are half-open Unicode code
point offsets. Spark NLP computes ``begin`` and ``end`` on the JVM, where string
indices are UTF-16 code units, and ``end`` is inclusive. Conversions use the
annotation interchange boundary maps, and an offset that falls between the two
halves of a surrogate pair is rejected rather than rounded. Empty spans cannot
be expressed with an inclusive end and are rejected.

A ``chunk`` annotation's ``result`` is the chunk's surface text, as in Spark
NLP. Annotations therefore carry source text in memory, exactly like the
DataFrame they belong to; error messages and details never include it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

from openmed.core.errors import InputError
from openmed.core.pii import PIIEntity
from openmed.eval.annotation.interchange import (
    CoordinateConvention,
    _coordinate_boundaries,
)
from openmed.interop._pii import value

__all__ = [
    "CHUNK_ANNOTATOR_TYPE",
    "SPARK_NLP_COMPATIBILITY",
    "SparkAnnotation",
    "SparkAnnotationError",
    "from_spark_annotations",
    "to_spark_annotations",
]

SPARK_NLP_COMPATIBILITY: Final = "wire_compatible"
CHUNK_ANNOTATOR_TYPE: Final = "chunk"

_WIRE_FIELDS: Final = (
    "annotatorType",
    "begin",
    "end",
    "result",
    "metadata",
    "embeddings",
)


class SparkAnnotationError(InputError):
    """Raised when a span or Spark NLP annotation cannot be converted.

    Messages and details name the failed rule and offsets only, never text.
    """

    reason = "spark_annotation_rejected"


@dataclass(frozen=True)
class SparkAnnotation:
    """One annotation in the Spark NLP struct shape.

    Attributes:
        annotator_type: Spark NLP annotator type, for example ``"chunk"``.
        begin: First UTF-16 code unit of the annotation.
        end: Last UTF-16 code unit of the annotation, inclusive.
        result: Annotation result; the surface text for ``chunk`` annotations.
        metadata: String-to-string metadata, coerced from the given values.
        embeddings: Optional finite float vector; empty when absent.
    """

    annotator_type: str
    begin: int
    end: int
    result: str
    metadata: Mapping[str, str] = field(default_factory=dict)
    embeddings: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.annotator_type, str) or not self.annotator_type:
            raise SparkAnnotationError("annotatorType must be a non-empty string")
        for name in ("begin", "end"):
            offset = getattr(self, name)
            if type(offset) is not int or offset < 0:
                raise SparkAnnotationError(f"{name} must be a non-negative integer")
        if self.end < self.begin:
            raise SparkAnnotationError(
                "empty annotations cannot be represented",
                details={"begin": self.begin, "end": self.end},
            )
        if not isinstance(self.result, str):
            raise SparkAnnotationError("result must be a string")
        object.__setattr__(
            self, "metadata", MappingProxyType(_string_metadata(self.metadata))
        )
        object.__setattr__(self, "embeddings", _embeddings(self.embeddings))

    def to_dict(self) -> dict[str, Any]:
        """Return the annotation with Spark NLP field names.

        Returns:
            A dictionary ordered as the Spark NLP annotation struct.
        """

        return {
            "annotatorType": self.annotator_type,
            "begin": self.begin,
            "end": self.end,
            "result": self.result,
            "metadata": dict(self.metadata),
            "embeddings": list(self.embeddings),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SparkAnnotation":
        """Parse a Spark NLP annotation struct, rejecting missing or extra fields.

        Args:
            payload: Mapping with exactly the Spark NLP annotation fields, such
                as ``Row.asDict()`` of an annotation column element.

        Returns:
            The validated annotation.

        Raises:
            SparkAnnotationError: If a field is missing, unknown or invalid.
        """

        if not isinstance(payload, Mapping) or set(payload) != set(_WIRE_FIELDS):
            raise SparkAnnotationError(
                "annotation must have exactly the Spark NLP annotation fields"
            )
        embeddings = payload["embeddings"]
        if embeddings is None:
            embeddings = ()
        return cls(
            annotator_type=payload["annotatorType"],
            begin=payload["begin"],
            end=payload["end"],
            result=payload["result"],
            metadata=payload["metadata"] or {},
            embeddings=embeddings,
        )


def to_spark_annotations(
    spans: Iterable[Any],
    text: str,
    annotator_type: str = CHUNK_ANNOTATOR_TYPE,
) -> list[SparkAnnotation]:
    """Convert OpenMed spans over ``text`` to Spark NLP annotations.

    Each span may be an :class:`~openmed.core.schemas.OpenMedSpan`, a
    :class:`~openmed.core.pii.PIIEntity` or a mapping. Spans need half-open
    code point ``start`` and ``end`` offsets and a label in ``entity_type``,
    ``label`` or ``canonical_label``. ``confidence`` (or ``score``) and
    ``sentence`` are optional.

    Args:
        spans: Spans to convert, in output order.
        text: Source text the span offsets refer to.
        annotator_type: Spark NLP annotator type to declare.

    Returns:
        One annotation per span with inclusive UTF-16 offsets and metadata
        ``entity``, optional ``confidence``, ``sentence`` (default ``"0"``)
        and ``chunk`` (the span's position).

    Raises:
        SparkAnnotationError: If a span is empty, lies outside ``text`` or has
            no label.
    """

    utf16 = _boundaries(text)[CoordinateConvention.UTF16_CODE_UNIT]
    annotations = []
    for index, span in enumerate(spans):
        start = _span_offset(span, "start")
        end = _span_offset(span, "end")
        if not 0 <= start <= end <= len(text):
            raise SparkAnnotationError(
                "span offsets lie outside the text",
                details={"start": start, "end": end, "span_index": index},
            )
        if start == end:
            raise SparkAnnotationError(
                "an empty span cannot be represented as a Spark NLP annotation",
                details={"start": start, "end": end, "span_index": index},
            )
        label = value(span, ("entity_type", "label", "canonical_label"))
        if not isinstance(label, str) or not label:
            raise SparkAnnotationError(
                "span has no entity label", details={"span_index": index}
            )
        metadata = {"entity": label}
        confidence = value(span, ("confidence", "score"))
        if confidence is not None:
            metadata["confidence"] = str(float(confidence))
        metadata["sentence"] = str(value(span, "sentence", 0))
        metadata["chunk"] = str(index)
        annotations.append(
            SparkAnnotation(
                annotator_type=annotator_type,
                begin=utf16[start],
                end=utf16[end] - 1,
                result=text[start:end],
                metadata=metadata,
            )
        )
    return annotations


def from_spark_annotations(
    annotations: Iterable[Any],
    text: str,
) -> list[PIIEntity]:
    """Convert Spark NLP annotations over ``text`` to OpenMed entities.

    Each annotation may be a :class:`SparkAnnotation`, a mapping with the Spark
    NLP field names, or a PySpark ``Row`` (anything with ``asDict()``).

    Args:
        annotations: Annotations to convert, in output order.
        text: Source text the annotation offsets refer to.

    Returns:
        Entities with half-open code point offsets, the ``entity`` metadata
        value as label, and the annotation metadata. A missing ``confidence``
        becomes ``1.0`` so threshold filters keep the entity.

    Raises:
        SparkAnnotationError: If an offset lies outside ``text`` or splits a
            surrogate pair, a ``chunk`` result differs from the text at its
            offsets, or the ``entity`` or ``confidence`` metadata is invalid.
    """

    boundaries = _boundaries(text)
    units_to_points = {
        unit: point
        for point, unit in enumerate(boundaries[CoordinateConvention.UTF16_CODE_UNIT])
    }
    total_units = boundaries[CoordinateConvention.UTF16_CODE_UNIT][-1]
    entities = []
    for index, raw in enumerate(annotations):
        annotation = _coerce_annotation(raw)
        details = {
            "begin": annotation.begin,
            "end": annotation.end,
            "annotation_index": index,
        }
        if annotation.end + 1 > total_units:
            raise SparkAnnotationError(
                "annotation offsets lie outside the text", details=details
            )
        start = units_to_points.get(annotation.begin)
        end = units_to_points.get(annotation.end + 1)
        if start is None or end is None:
            raise SparkAnnotationError(
                "annotation offsets split a surrogate pair", details=details
            )
        surface = text[start:end]
        if (
            annotation.annotator_type == CHUNK_ANNOTATOR_TYPE
            and annotation.result != surface
        ):
            raise SparkAnnotationError(
                "chunk result does not match the text at its offsets",
                details=details,
            )
        label = annotation.metadata.get("entity")
        if not label:
            raise SparkAnnotationError(
                "annotation metadata has no entity label", details=details
            )
        entities.append(
            PIIEntity(
                text=surface,
                label=label,
                confidence=_confidence(annotation.metadata, details),
                start=start,
                end=end,
                metadata=dict(annotation.metadata),
            )
        )
    return entities


def _boundaries(text: str) -> dict[CoordinateConvention, tuple[int, ...]]:
    if not isinstance(text, str):
        raise SparkAnnotationError("text must be a string")
    return _coordinate_boundaries(text)


def _span_offset(span: Any, name: str) -> int:
    offset = value(span, name)
    if type(offset) is not int:
        raise SparkAnnotationError(f"span {name} must be an integer")
    return offset


def _coerce_annotation(raw: Any) -> SparkAnnotation:
    if isinstance(raw, SparkAnnotation):
        return raw
    as_dict = getattr(raw, "asDict", None)
    if callable(as_dict):
        raw = as_dict(recursive=True)
    return SparkAnnotation.from_dict(raw)


def _string_metadata(metadata: Any) -> dict[str, str]:
    if not isinstance(metadata, Mapping):
        raise SparkAnnotationError("metadata must be a mapping")
    coerced = {}
    for key, item in metadata.items():
        if not isinstance(key, str) or item is None:
            raise SparkAnnotationError("metadata needs string keys and non-null values")
        coerced[key] = item if isinstance(item, str) else str(item)
    return coerced


def _embeddings(raw: Any) -> tuple[float, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        raise SparkAnnotationError("embeddings must be a sequence of numbers")
    vector = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise SparkAnnotationError("embeddings must be a sequence of numbers")
        number = float(item)
        if not math.isfinite(number):
            raise SparkAnnotationError("embeddings must be finite")
        vector.append(number)
    return tuple(vector)


def _confidence(metadata: Mapping[str, str], details: dict[str, int]) -> float:
    raw = metadata.get("confidence")
    if raw is None:
        return 1.0
    try:
        confidence = float(raw)
    except ValueError:
        confidence = math.nan
    if not 0.0 <= confidence <= 1.0:
        raise SparkAnnotationError(
            "confidence metadata must be a number from 0 to 1", details=details
        )
    return confidence
