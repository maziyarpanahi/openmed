"""Spark NLP annotation shape and UTF-16 offset conversion."""

from __future__ import annotations

import ast
import pickle
from pathlib import Path

import pytest

from openmed.core.errors import InputError, OpenMedError
from openmed.core.pii import PIIEntity
from openmed.interop.spark_nlp_compat import (
    SPARK_NLP_COMPATIBILITY,
    SparkAnnotation,
    SparkAnnotationError,
    from_spark_annotations,
    to_spark_annotations,
)

ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / "openmed" / "interop" / "spark_nlp_compat.py"

# Synthetic text: the emoji and the CJK supplement ideograph are each one code
# point but two UTF-16 code units, so Spark and Python offsets diverge after them.
TEXT = "Seen \U0001f600 today: Jane Roe, MRN 4471. Note \U00020bb7 by Dr Kay."


def _span(surface: str, label: str, **extra):
    start = TEXT.index(surface)
    return {"start": start, "end": start + len(surface), "label": label, **extra}


def _utf16_length(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2


def test_round_trip_after_astral_characters_preserves_code_point_offsets() -> None:
    spans = [
        _span("Jane Roe", "NAME", confidence=0.97),
        _span("4471", "ID_NUM", confidence=0.5),
        _span("Dr Kay", "NAME"),
    ]

    annotations = to_spark_annotations(spans, TEXT)
    restored = from_spark_annotations(annotations, TEXT)

    assert [(e.start, e.end) for e in restored] == [
        (s["start"], s["end"]) for s in spans
    ]
    assert [e.label for e in restored] == ["NAME", "ID_NUM", "NAME"]
    assert [e.text for e in restored] == ["Jane Roe", "4471", "Dr Kay"]
    assert all(isinstance(e, PIIEntity) for e in restored)
    assert restored[0].confidence == pytest.approx(0.97)


def test_spark_offsets_are_inclusive_utf16_code_units() -> None:
    span = _span("Jane Roe", "NAME")

    (annotation,) = to_spark_annotations([span], TEXT)

    prefix_units = _utf16_length(TEXT[: span["start"]])
    assert prefix_units == span["start"] + 1  # one astral character precedes it
    assert annotation.begin == prefix_units
    assert annotation.end == annotation.begin + _utf16_length("Jane Roe") - 1
    assert annotation.result == "Jane Roe"
    assert annotation.annotator_type == "chunk"


def test_entity_containing_astral_character_counts_both_code_units() -> None:
    text = "Ward \U0001f3e5 West"
    (annotation,) = to_spark_annotations(
        [{"start": 5, "end": 11, "label": "LOCATION"}], text
    )

    assert annotation.end == annotation.begin + _utf16_length("\U0001f3e5 West") - 1
    assert from_spark_annotations([annotation], text)[0].end == 11


def test_metadata_values_are_all_strings() -> None:
    spans = [
        _span("Jane Roe", "NAME", confidence=0.97, sentence=1),
        _span("4471", "ID_NUM"),
    ]

    annotations = to_spark_annotations(spans, TEXT)

    for annotation in annotations:
        assert all(
            isinstance(key, str) and isinstance(item, str)
            for key, item in annotation.metadata.items()
        )
    assert dict(annotations[0].metadata) == {
        "entity": "NAME",
        "confidence": "0.97",
        "sentence": "1",
        "chunk": "0",
    }
    assert dict(annotations[1].metadata) == {
        "entity": "ID_NUM",
        "sentence": "0",
        "chunk": "1",
    }
    coerced = SparkAnnotation("chunk", 0, 3, "Seen", metadata={"confidence": 0.5})
    assert dict(coerced.metadata) == {"confidence": "0.5"}


def test_accepts_pii_entities_and_openmed_spans() -> None:
    from openmed.core.schemas import OpenMedSpan

    start = TEXT.index("Jane Roe")
    entity = PIIEntity(
        text="Jane Roe", label="NAME", confidence=0.9, start=start, end=start + 8
    )
    span = OpenMedSpan(
        doc_id="doc-1",
        start=start,
        end=start + 8,
        text_hash="hmac-sha256:" + "0" * 64,
        entity_type="NAME",
        canonical_label="PERSON",
        score=0.8,
    )

    from_entity, from_span = to_spark_annotations([entity, span], TEXT)

    assert (from_entity.begin, from_entity.end) == (from_span.begin, from_span.end)
    assert from_entity.metadata["confidence"] == "0.9"
    assert from_span.metadata["entity"] == "NAME"
    assert from_span.metadata["confidence"] == "0.8"


def test_wire_dict_matches_spark_field_names_and_parses_back() -> None:
    (annotation,) = to_spark_annotations([_span("4471", "ID_NUM")], TEXT)

    wire = annotation.to_dict()

    assert list(wire) == [
        "annotatorType",
        "begin",
        "end",
        "result",
        "metadata",
        "embeddings",
    ]
    assert wire["embeddings"] == []
    assert SparkAnnotation.from_dict(wire) == annotation
    (entity,) = from_spark_annotations([wire], TEXT)
    assert entity.text == "4471"
    assert SPARK_NLP_COMPATIBILITY == "wire_compatible"


def test_accepts_row_like_objects_with_as_dict() -> None:
    (annotation,) = to_spark_annotations([_span("Dr Kay", "NAME")], TEXT)

    class Row:
        def asDict(self, recursive: bool = False):  # noqa: N802 - PySpark name
            return annotation.to_dict()

    assert from_spark_annotations([Row()], TEXT)[0].label == "NAME"


def test_embeddings_are_optional_and_kept_on_the_annotation() -> None:
    annotation = SparkAnnotation(
        "chunk", 0, 3, "Seen", metadata={"entity": "OTHER"}, embeddings=[0.25, 1]
    )

    assert annotation.embeddings == (0.25, 1.0)
    assert annotation.to_dict()["embeddings"] == [0.25, 1.0]
    assert SparkAnnotation("chunk", 0, 3, "Seen").embeddings == ()
    with pytest.raises(SparkAnnotationError):
        SparkAnnotation("chunk", 0, 3, "Seen", embeddings=[float("nan")])


def test_empty_span_is_rejected_with_a_clear_error() -> None:
    start = TEXT.index("Jane")

    with pytest.raises(SparkAnnotationError, match="empty span"):
        to_spark_annotations([{"start": start, "end": start, "label": "NAME"}], TEXT)
    with pytest.raises(SparkAnnotationError, match="empty"):
        SparkAnnotation("chunk", 5, 4, "")


def test_offsets_that_split_a_surrogate_pair_are_rejected() -> None:
    emoji_units = _utf16_length(TEXT[: TEXT.index("\U0001f600")])
    inside_pair = {
        "annotatorType": "chunk",
        "begin": emoji_units + 1,
        "end": emoji_units + 3,
        "result": "x",
        "metadata": {"entity": "OTHER"},
        "embeddings": [],
    }

    with pytest.raises(SparkAnnotationError, match="surrogate pair"):
        from_spark_annotations([inside_pair], TEXT)
    ending_inside = dict(inside_pair, begin=0, end=emoji_units)
    with pytest.raises(SparkAnnotationError, match="surrogate pair"):
        from_spark_annotations([ending_inside], TEXT)


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 3), (0, len(TEXT) + 1)],
)
def test_span_offsets_outside_the_text_are_rejected(start: int, end: int) -> None:
    with pytest.raises(SparkAnnotationError, match="outside the text"):
        to_spark_annotations([{"start": start, "end": end, "label": "NAME"}], TEXT)


def test_annotation_past_the_end_of_the_text_is_rejected() -> None:
    total = _utf16_length(TEXT)
    annotation = SparkAnnotation("chunk", total - 1, total, "x", {"entity": "NAME"})

    with pytest.raises(SparkAnnotationError, match="outside the text"):
        from_spark_annotations([annotation], TEXT)


def test_chunk_result_must_match_the_text_at_its_offsets() -> None:
    # A Python code point offset passed through unconverted lands one unit
    # early after the emoji, which the result check catches.
    span = _span("Jane Roe", "NAME")
    shifted = SparkAnnotation(
        "chunk",
        span["start"],
        span["start"] + 7,
        "Jane Roe",
        {"entity": "NAME"},
    )

    with pytest.raises(SparkAnnotationError, match="does not match") as excinfo:
        from_spark_annotations([shifted], TEXT)
    assert "Jane" not in str(excinfo.value)
    assert "Jane" not in repr(excinfo.value.details)


def test_non_chunk_annotations_keep_their_own_result() -> None:
    (annotation,) = to_spark_annotations(
        [_span("Jane Roe", "NAME")], TEXT, annotator_type="named_entity"
    )
    tagged = SparkAnnotation(
        "named_entity",
        annotation.begin,
        annotation.end,
        "B-NAME",
        {"entity": "NAME"},
    )

    assert annotation.annotator_type == "named_entity"
    assert from_spark_annotations([tagged], TEXT)[0].text == "Jane Roe"


def test_annotation_without_entity_label_is_rejected() -> None:
    (annotation,) = to_spark_annotations([_span("4471", "ID_NUM")], TEXT)
    unlabeled = SparkAnnotation(
        annotation.annotator_type, annotation.begin, annotation.end, "4471"
    )

    with pytest.raises(SparkAnnotationError, match="entity"):
        from_spark_annotations([unlabeled], TEXT)
    with pytest.raises(SparkAnnotationError, match="label"):
        to_spark_annotations([{"start": 0, "end": 4}], TEXT)


@pytest.mark.parametrize("raw", ["high", "1.5", "nan"])
def test_invalid_confidence_is_rejected(raw: str) -> None:
    (annotation,) = to_spark_annotations([_span("4471", "ID_NUM")], TEXT)
    bad = SparkAnnotation(
        "chunk",
        annotation.begin,
        annotation.end,
        "4471",
        {"entity": "ID_NUM", "confidence": raw},
    )

    with pytest.raises(SparkAnnotationError, match="confidence"):
        from_spark_annotations([bad], TEXT)


def test_missing_confidence_defaults_to_one() -> None:
    (annotation,) = to_spark_annotations([_span("4471", "ID_NUM")], TEXT)

    assert from_spark_annotations([annotation], TEXT)[0].confidence == 1.0


@pytest.mark.parametrize(
    "payload",
    [
        {"annotatorType": "chunk", "begin": 0, "end": 3, "result": "Seen"},
        {
            "annotatorType": "chunk",
            "begin": True,
            "end": 3,
            "result": "Seen",
            "metadata": {},
            "embeddings": [],
        },
        {
            "annotatorType": "",
            "begin": 0,
            "end": 3,
            "result": "Seen",
            "metadata": {},
            "embeddings": [],
        },
        {
            "annotatorType": "chunk",
            "begin": 0,
            "end": 3,
            "result": "Seen",
            "metadata": {},
            "embeddings": [],
            "extra": 1,
        },
    ],
)
def test_malformed_wire_payloads_are_rejected(payload) -> None:
    with pytest.raises(SparkAnnotationError):
        SparkAnnotation.from_dict(payload)


def test_error_is_rooted_and_value_free() -> None:
    error = SparkAnnotationError("annotation offsets split a surrogate pair")

    assert isinstance(error, InputError)
    assert isinstance(error, OpenMedError)
    assert isinstance(error, ValueError)
    assert error.reason == "spark_annotation_rejected"
    assert pickle.loads(pickle.dumps(error)).args == error.args


def test_module_imports_no_spark_packages() -> None:
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert not imported & {"pyspark", "sparknlp", "py4j"}
