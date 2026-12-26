"""Offline decision quantization-delta gate tests with synthetic fixtures."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from openmed.eval.quant_delta import (
    INT4_DECISION_SCORE_DELTA_LIMIT,
    INT8_DECISION_SCORE_DELTA_LIMIT,
    evaluate_decision_quant_delta,
)
from openmed.eval.release_gates import GateCheck
from openmed.structured.decision import (
    DecisionMode,
    DecisionRequest,
    DecisionResult,
    EncoderDecisionBackend,
    decide,
)

OPTIONS = ("urgent", "routine")
TEXTS = (
    "Synthetic note one is clearly urgent.",
    "Synthetic note two is likely routine.",
    "Synthetic note three is clearly routine.",
)


def _backend(shift: float = 0.0, flip_on: str | None = None) -> EncoderDecisionBackend:
    def scorer(text: str, options: tuple[str, ...], mode: DecisionMode):
        top = 0.92 if "clearly" in text else 0.74
        top = max(0.0, min(1.0, top - shift))
        winner = 0 if "urgent" in text else 1
        if flip_on is not None and flip_on in text:
            winner = 1 - winner
        scores = [1 - top, 1 - top]
        scores[winner] = top
        return scores

    return EncoderDecisionBackend(
        backend_id="synthetic.encoder.v1",
        model_id="synthetic/encoder",
        revision="0.0.0",
        license_id="Apache-2.0",
        scorer=scorer,
    )


def _run(backend: EncoderDecisionBackend) -> dict[str, DecisionResult]:
    return {
        f"req-{index}": decide(
            DecisionRequest(mode="fixed_choice", input_text=text, options=OPTIONS),
            backend=backend,
        )
        for index, text in enumerate(TEXTS)
    }


def test_identical_results_pass() -> None:
    reference = _run(_backend())
    check = evaluate_decision_quant_delta(
        format_name="onnx-int8", reference=reference, quantized=_run(_backend())
    )
    assert isinstance(check, GateCheck)
    assert check.passed
    assert check.blocking_format is None
    assert check.details["state_flips"] == 0
    assert check.details["choice_changes"] == 0
    assert check.details["abstention_changes"] == 0
    assert check.details["max_score_delta"] == 0.0


def test_score_delta_under_limit_passes() -> None:
    reference = _run(_backend())
    shift = INT8_DECISION_SCORE_DELTA_LIMIT / 2
    check = evaluate_decision_quant_delta(
        format_name="int8", reference=reference, quantized=_run(_backend(shift))
    )
    assert check.passed
    assert 0.0 < check.details["max_score_delta"] <= INT8_DECISION_SCORE_DELTA_LIMIT


def test_score_delta_over_limit_fails() -> None:
    reference = _run(_backend())
    shift = INT8_DECISION_SCORE_DELTA_LIMIT * 2
    check = evaluate_decision_quant_delta(
        format_name="onnx-int8", reference=reference, quantized=_run(_backend(shift))
    )
    assert not check.passed
    assert check.reason == "score_delta_exceeds_limit"
    assert check.blocking_format == "onnx-int8"


def test_int4_limit_is_looser_than_int8() -> None:
    assert INT4_DECISION_SCORE_DELTA_LIMIT > INT8_DECISION_SCORE_DELTA_LIMIT
    reference = _run(_backend())
    shift = (INT8_DECISION_SCORE_DELTA_LIMIT + INT4_DECISION_SCORE_DELTA_LIMIT) / 2
    quantized = _run(_backend(shift))
    assert evaluate_decision_quant_delta(
        format_name="gguf-int4", reference=reference, quantized=quantized
    ).passed
    assert not evaluate_decision_quant_delta(
        format_name="onnx-int8", reference=reference, quantized=quantized
    ).passed


def test_one_choice_change_fails_gate() -> None:
    reference = _run(_backend())
    quantized = _run(_backend(flip_on="note one"))
    check = evaluate_decision_quant_delta(
        format_name="onnx-int8", reference=reference, quantized=quantized
    )
    assert not check.passed
    assert check.details["choice_changes"] == 1
    assert "choice_change" in check.reason


def test_one_state_flip_fails_gate() -> None:
    reference = _run(_backend())
    quantized = dict(reference)
    abstained = decide(
        DecisionRequest(mode="fixed_choice", input_text=TEXTS[0], options=OPTIONS),
        backend=_backend(shift=0.45),
    )
    assert abstained.state.value == "abstained"
    assert reference["req-0"].state.value == "success"
    quantized["req-0"] = abstained
    check = evaluate_decision_quant_delta(
        format_name="int4", reference=reference, quantized=quantized
    )
    assert not check.passed
    assert check.details["state_flips"] == 1
    assert "state_flip" in check.reason


def test_abstention_change_is_counted_and_fails() -> None:
    reference = _run(_backend())
    quantized = dict(reference)
    quantized["req-1"] = decide(
        DecisionRequest(mode="fixed_choice", input_text=TEXTS[1], options=OPTIONS),
        backend=_backend(shift=0.3),
    )
    check = evaluate_decision_quant_delta(
        format_name="int8", reference=reference, quantized=quantized
    )
    assert not check.passed
    assert check.details["abstention_changes"] == 1
    assert "abstention_change" in check.reason


def test_mismatched_request_sets_are_refused() -> None:
    reference = _run(_backend())
    quantized = dict(reference)
    del quantized["req-2"]
    check = evaluate_decision_quant_delta(
        format_name="int8", reference=reference, quantized=quantized
    )
    assert not check.passed
    assert check.reason == "request_set_mismatch"
    assert check.details["missing_from_quantized"] == 1
    assert check.blocking_format == "int8"

    renamed = {f"other-{key}": value for key, value in reference.items()}
    assert (
        evaluate_decision_quant_delta(
            format_name="int8", reference=reference, quantized=renamed
        ).reason
        == "request_set_mismatch"
    )


def test_empty_request_sets_are_refused() -> None:
    check = evaluate_decision_quant_delta(
        format_name="int8", reference={}, quantized={}
    )
    assert not check.passed
    assert check.reason == "request_set_mismatch"


def test_missing_score_fails() -> None:
    reference = _run(_backend())
    quantized = dict(reference)
    quantized["req-0"] = replace(reference["req-0"], confidence=None)
    check = evaluate_decision_quant_delta(
        format_name="int8", reference=reference, quantized=quantized
    )
    assert not check.passed
    assert "score_missing" in check.reason


def test_non_quantized_format_is_not_applicable() -> None:
    reference = _run(_backend())
    check = evaluate_decision_quant_delta(
        format_name="onnx-fp32", reference=reference, quantized=_run(_backend(0.3))
    )
    assert check.passed
    assert check.reason == "not applicable"


def test_check_round_trips_and_leaks_no_input_text() -> None:
    reference = _run(_backend())
    check = evaluate_decision_quant_delta(
        format_name="int8", reference=reference, quantized=_run(_backend(0.001))
    )
    payload = check.to_dict()
    assert GateCheck.from_dict(payload).passed == check.passed
    rendered = json.dumps(payload)
    for text in TEXTS:
        assert text not in rendered
    assert "urgent" not in rendered


@pytest.mark.parametrize("format_name", ["int8", "onnx-int4", "4bit"])
def test_gate_name_is_stable(format_name: str) -> None:
    reference = _run(_backend())
    check = evaluate_decision_quant_delta(
        format_name=format_name, reference=reference, quantized=reference
    )
    assert check.gate == "decision_quant_delta"
