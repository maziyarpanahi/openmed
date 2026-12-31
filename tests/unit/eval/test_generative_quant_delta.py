"""Generative quantized-variant span-recall delta gate (offline, synthetic)."""

from __future__ import annotations

import json

import pytest

from openmed.eval.generative_quant_delta import (
    GENERATIVE_RECALL_DELTA_LIMITS,
    PRECISION_FULL,
    PRECISION_INT2,
    PRECISION_INT4,
    PRECISION_INT8,
    PRECISION_UNKNOWN,
    REASON_DOCUMENT_SET_MISMATCH,
    REASON_MISSING_EVIDENCE,
    REASON_RECALL_DELTA_EXCEEDED,
    REASON_UNKNOWN_FORMAT,
    REASON_UNMAPPED_LABELS,
    classify_generative_format,
    evaluate_generative_span_recall_delta,
)
from openmed.eval.quant_delta import (
    INT2_RECALL_DELTA_LIMIT,
    INT4_RECALL_DELTA_LIMIT,
    INT8_RECALL_DELTA_LIMIT,
    QuantRecallDeltaResult,
)
from openmed.mlx.maple import MapleSpan, MapleTask, parse_maple_task_response

_SENTINEL_SURFACE = "Zed Quux Sentinel"


def _documents(count: int, label: str = "NAME") -> dict[str, list[dict]]:
    """Return ``count`` synthetic documents with one span each."""

    return {
        f"doc-{index:03d}": [{"start": 10, "end": 18, "label": label}]
        for index in range(count)
    }


def test_missing_one_g1_identifier_fails_when_delta_exceeds_limit() -> None:
    reference = _documents(10)
    quantized = {key: list(spans) for key, spans in reference.items()}
    quantized["doc-004"] = []

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans=quantized,
    )

    assert result.passed is False
    assert result.reasons == (REASON_RECALL_DELTA_EXCEEDED,)
    assert result.limit == INT4_RECALL_DELTA_LIMIT
    assert result.per_label_delta == {"PERSON": pytest.approx(0.1)}
    assert result.offending_labels["PERSON"]["limit"] == INT4_RECALL_DELTA_LIMIT
    assert result.per_label_counts["PERSON"] == {
        "support": 10,
        "reference_found": 10,
        "quantized_found": 9,
    }
    assert result.blocking_format == "mlx-4bit"


def test_identical_spans_pass_with_zero_delta() -> None:
    reference = _documents(5)

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-8bit",
        reference_spans=reference,
        quantized_spans=reference,
    )

    assert result.passed is True
    assert result.reasons == ()
    assert result.max_delta == 0.0
    assert result.limit == INT8_RECALL_DELTA_LIMIT
    assert result.labels_evaluated == ("PERSON",)
    assert result.blocking_format is None


def test_delta_equal_to_limit_blocks() -> None:
    reference = _documents(200)
    quantized = {key: list(spans) for key, spans in reference.items()}
    quantized["doc-123"] = []

    result = evaluate_generative_span_recall_delta(
        format_name="onnx-int8",
        reference_spans=reference,
        quantized_spans=quantized,
    )

    assert result.per_label_delta["PERSON"] == INT8_RECALL_DELTA_LIMIT
    assert result.passed is False


def test_small_loss_under_int4_limit_passes() -> None:
    reference = _documents(200)
    quantized = {key: list(spans) for key, spans in reference.items()}
    quantized["doc-123"] = []

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans=quantized,
    )

    assert result.per_label_delta["PERSON"] == pytest.approx(0.005)
    assert result.passed is True


def test_two_bit_limit_is_no_looser_than_int4() -> None:
    assert INT2_RECALL_DELTA_LIMIT <= INT4_RECALL_DELTA_LIMIT
    assert GENERATIVE_RECALL_DELTA_LIMITS[PRECISION_INT2] == INT2_RECALL_DELTA_LIMIT

    reference = _documents(100)
    quantized = {key: list(spans) for key, spans in reference.items()}
    quantized["doc-050"] = []
    result = evaluate_generative_span_recall_delta(
        format_name="mlx-2bit",
        reference_spans=reference,
        quantized_spans=quantized,
    )

    assert result.precision == PRECISION_INT2
    assert result.limit == INT2_RECALL_DELTA_LIMIT
    assert result.passed is False


@pytest.mark.parametrize(
    ("format_name", "expected"),
    [
        ("mlx-4bit", PRECISION_INT4),
        ("maple-preview-4bit-mlx", PRECISION_INT4),
        ("mlx-8bit", PRECISION_INT8),
        ("onnx-int8", PRECISION_INT8),
        ("onnx_uint8", PRECISION_INT8),
        ("webgpu-q4f16", PRECISION_INT4),
        ("onnx-q4", PRECISION_INT4),
        ("gguf-q4_k_m", PRECISION_INT4),
        ("mlx-6bit", PRECISION_INT8),
        ("mlx-3bit", PRECISION_INT4),
        ("mlx-2bit", PRECISION_INT2),
        ("int2", PRECISION_INT2),
        ("fp16", PRECISION_FULL),
        ("bf16", PRECISION_FULL),
        ("mlx-fp32", PRECISION_FULL),
        ("webgpu", PRECISION_UNKNOWN),
        ("mlx", PRECISION_UNKNOWN),
        ("qwen2-mlx", PRECISION_UNKNOWN),
    ],
    ids=lambda value: str(value),
)
def test_classify_generative_format(format_name: str, expected: str) -> None:
    assert classify_generative_format(format_name) == expected


def test_unknown_format_fails_closed() -> None:
    reference = _documents(3)

    result = evaluate_generative_span_recall_delta(
        format_name="webgpu",
        reference_spans=reference,
        quantized_spans=reference,
    )

    assert result.passed is False
    assert result.quantized is True
    assert REASON_UNKNOWN_FORMAT in result.reasons
    assert result.limit is None


def test_full_precision_format_is_not_gated() -> None:
    result = evaluate_generative_span_recall_delta(
        format_name="mlx-fp16",
        reference_spans=_documents(3),
        quantized_spans={},
    )

    assert result.quantized is False
    assert result.passed is True
    assert result.source == "not_applicable"


def test_unmapped_labels_are_reported_and_fail_by_default() -> None:
    reference = {
        "doc-a": [
            {"start": 0, "end": 8, "label": "NAME"},
            {"start": 20, "end": 32, "label": "ACCOUNT"},
        ],
    }
    quantized = {
        "doc-a": [
            {"start": 0, "end": 8, "label": "NAME"},
            {"start": 40, "end": 44, "label": "OTHER_PII"},
        ],
    }

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans=quantized,
    )

    assert result.passed is False
    assert result.reasons == (REASON_UNMAPPED_LABELS,)
    assert result.unmapped_labels == {
        "ACCOUNT": {"reference": 1},
        "OTHER_PII": {"quantized": 1},
    }
    assert result.per_label_delta == {"PERSON": 0.0}


def test_unmapped_labels_stay_reported_when_not_failing() -> None:
    reference = {"doc-a": [(0, 8, "NAME"), (20, 32, "ACCOUNT")]}

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans={"doc-a": [(0, 8, "NAME")]},
        fail_on_unmapped=False,
    )

    assert result.passed is True
    assert result.unmapped_labels == {"ACCOUNT": {"reference": 1}}


def test_label_map_gates_an_otherwise_unmapped_label() -> None:
    reference = {"doc-a": [(0, 8, "NAME"), (20, 32, "ACCOUNT")]}

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans={"doc-a": [(0, 8, "NAME")]},
        label_map={"account": "ACCOUNT_NUMBER"},
    )

    assert result.unmapped_labels == {}
    assert result.per_label_delta["ACCOUNT_NUMBER"] == 1.0
    assert result.reasons == (REASON_RECALL_DELTA_EXCEEDED,)


def test_label_map_rejects_non_canonical_targets() -> None:
    with pytest.raises(ValueError, match="canonical labels"):
        evaluate_generative_span_recall_delta(
            format_name="mlx-4bit",
            reference_spans={},
            quantized_spans={},
            label_map={"ACCOUNT": "NOT_A_REAL_LABEL"},
        )


def test_canonical_labels_outside_gate_are_reported_not_gated() -> None:
    reference = {"doc-a": [(0, 8, "NAME"), (12, 25, "IP_ADDRESS")]}
    quantized = {"doc-a": [(0, 8, "NAME")]}

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans=quantized,
    )

    assert result.passed is True
    assert result.ungated_labels == {"IP_ADDRESS": {"reference": 1}}
    assert "IP_ADDRESS" not in result.per_label_delta


def test_inputs_need_offsets_and_labels_only_and_evidence_has_no_text() -> None:
    reference = {
        "doc-a": [
            {"start": 0, "end": 17, "label": "NAME", "text": _SENTINEL_SURFACE},
            MapleSpan(start=30, end=40, label="DATE"),
        ],
    }
    quantized = {"doc-a": [MapleSpan(start=30, end=40, label="DATE")]}

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans=quantized,
    )

    payload = json.dumps(result.to_dict(), sort_keys=True)
    assert _SENTINEL_SURFACE not in payload
    assert "Zed" not in payload
    assert result.per_label_delta == {"DATE": 0.0, "PERSON": 1.0}


def test_non_token_labels_are_reported_as_digests() -> None:
    reference = {"doc-a": [(0, 8, "NAME"), (10, 27, _SENTINEL_SURFACE)]}

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans={"doc-a": [(0, 8, "NAME")]},
    )

    (reported,) = result.unmapped_labels
    assert reported.startswith("sha256:")
    assert _SENTINEL_SURFACE not in json.dumps(result.to_dict())


def test_document_set_mismatch_fails() -> None:
    reference = _documents(3)
    quantized = {"doc-000": reference["doc-000"], "doc-001": reference["doc-001"]}

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans=quantized,
    )

    assert result.passed is False
    assert REASON_DOCUMENT_SET_MISMATCH in result.reasons
    assert result.document_mismatch_count == 1
    assert result.documents_evaluated == 2


def test_no_gated_truth_spans_fails_closed() -> None:
    reference = {"doc-a": [(0, 8, "ORGANIZATION")]}

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans=reference,
    )

    assert result.passed is False
    assert result.reasons == (REASON_MISSING_EVIDENCE,)
    assert result.max_delta is None


def test_cover_match_accepts_wider_or_split_spans_and_rejects_partial() -> None:
    reference = {"doc-a": [(10, 20, "NAME")], "doc-b": [(10, 20, "NAME")]}
    wider = {"doc-a": [(8, 22, "NAME")], "doc-b": [(10, 15, "NAME"), (15, 20, "NAME")]}
    partial = {"doc-a": [(10, 18, "NAME")], "doc-b": [(10, 20, "NAME")]}

    covered = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit", reference_spans=reference, quantized_spans=wider
    )
    leaked = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit", reference_spans=reference, quantized_spans=partial
    )

    assert covered.passed is True
    assert leaked.per_label_delta["PERSON"] == 0.5
    assert leaked.passed is False


def test_exact_match_requires_identical_offsets() -> None:
    reference = {"doc-a": [(10, 20, "NAME")]}

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans={"doc-a": [(8, 22, "NAME")]},
        match="exact",
    )

    assert result.match == "exact"
    assert result.per_label_delta["PERSON"] == 1.0
    assert result.passed is False


def test_same_offsets_with_another_label_count_as_missed() -> None:
    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans={"doc-a": [(10, 20, "NAME")]},
        quantized_spans={"doc-a": [(10, 20, "DATE")]},
    )

    assert result.per_label_delta["PERSON"] == 1.0
    assert result.passed is False


def test_gold_truth_compares_recall_of_both_variants() -> None:
    gold = {"doc-a": [(0, 8, "NAME"), (20, 30, "DATE")]}
    reference = {"doc-a": [(0, 8, "NAME")]}

    matching = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans=reference,
        gold_spans=gold,
    )
    regressed = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans={"doc-a": [(20, 30, "DATE")]},
        gold_spans=gold,
    )

    assert matching.truth == "gold"
    assert matching.passed is True
    assert matching.per_label_counts["DATE"] == {
        "support": 1,
        "reference_found": 0,
        "quantized_found": 0,
    }
    assert regressed.per_label_delta == {"DATE": 0.0, "PERSON": 1.0}
    assert regressed.passed is False


def test_maple_task_results_are_accepted_directly() -> None:
    source = "Seen by Dr Zed Quux on 2031-04-05; call 555-0100 for results."
    reference_response = json.dumps(
        {
            "spans": [
                {"label": "NAME", "text": "Zed Quux"},
                {"label": "DATE", "text": "2031-04-05"},
                {"label": "PHONE", "text": "555-0100"},
            ]
        }
    )
    quantized_response = json.dumps(
        {
            "spans": [
                {"label": "NAME", "text": "Zed Quux"},
                {"label": "DATE", "text": "2031-04-05"},
            ]
        }
    )
    reference = parse_maple_task_response(MapleTask.PII, reference_response, source)
    quantized = parse_maple_task_response(MapleTask.PII, quantized_response, source)

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-2bit",
        reference_spans={"doc-a": reference},
        quantized_spans={"doc-a": quantized},
    )

    assert result.passed is False
    assert result.offending_labels == {
        "PHONE": {"delta": 1.0, "limit": INT2_RECALL_DELTA_LIMIT}
    }
    assert "Zed" not in json.dumps(result.to_dict())


def test_sequence_inputs_are_keyed_by_position() -> None:
    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=[[(0, 8, "NAME")], [(4, 9, "EMAIL")]],
        quantized_spans=[[(0, 8, "NAME")], [(4, 9, "EMAIL")]],
    )

    assert result.documents_evaluated == 2
    assert result.passed is True


@pytest.mark.parametrize(
    "span",
    [
        {"start": -1, "end": 4, "label": "NAME"},
        {"start": 5, "end": 5, "label": "NAME"},
        {"start": True, "end": 4, "label": "NAME"},
        {"start": "0", "end": 4, "label": "NAME"},
    ],
    ids=["negative", "empty", "bool", "string"],
)
def test_invalid_offsets_raise_value_free_errors(span: dict) -> None:
    labelled = dict(span, text=_SENTINEL_SURFACE)
    with pytest.raises(ValueError) as excinfo:
        evaluate_generative_span_recall_delta(
            format_name="mlx-4bit",
            reference_spans={"doc-a": [labelled]},
            quantized_spans={"doc-a": []},
        )
    message = str(excinfo.value)
    assert "invalid offsets" in message
    assert _SENTINEL_SURFACE not in message
    assert "doc-a" not in message


def test_missing_label_raises() -> None:
    with pytest.raises(ValueError, match="no string label"):
        evaluate_generative_span_recall_delta(
            format_name="mlx-4bit",
            reference_spans={"doc-a": [{"start": 0, "end": 4}]},
            quantized_spans={"doc-a": []},
        )


def test_unknown_match_mode_and_bad_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="match"):
        evaluate_generative_span_recall_delta(
            format_name="mlx-4bit",
            reference_spans={},
            quantized_spans={},
            match="overlap",
        )
    with pytest.raises(TypeError, match="reference_spans"):
        evaluate_generative_span_recall_delta(
            format_name="mlx-4bit",
            reference_spans="not documents",
            quantized_spans={},
        )


def test_as_quant_recall_delta_keeps_release_gate_shape() -> None:
    reference = _documents(10)
    quantized = {key: list(spans) for key, spans in reference.items()}
    quantized["doc-001"] = []

    result = evaluate_generative_span_recall_delta(
        format_name="mlx-4bit",
        reference_spans=reference,
        quantized_spans=quantized,
    )
    legacy = result.as_quant_recall_delta()

    assert isinstance(legacy, QuantRecallDeltaResult)
    assert legacy.passed is False
    assert legacy.blocking_format == "mlx-4bit"
    assert legacy.limit == INT4_RECALL_DELTA_LIMIT
    assert legacy.source == "generative_span_recall"
    assert legacy.per_label_delta == result.per_label_delta
