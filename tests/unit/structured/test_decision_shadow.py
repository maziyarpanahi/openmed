"""Challenger decision backends scored in shadow beside the serving champion."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from openmed.structured.decision import (
    DEFAULT_CALIBRATION_ID,
    DEFAULT_CALIBRATION_PROFILE,
    DecisionAccessPolicy,
    DecisionBackendIdentity,
    DecisionBackendKind,
    DecisionBackendOutput,
    DecisionError,
    DecisionMode,
    DecisionRequest,
    DecisionResult,
    DecisionState,
    decide,
)
from openmed.structured.decision_shadow import (
    DECISION_SHADOW_RECORD_TYPE,
    SHADOW_BUSY_CODE,
    SHADOW_ERROR_CODE,
    SHADOW_TIMEOUT_CODE,
    DecisionShadowOutcome,
    DecisionShadowRecord,
    ShadowDecisionRunner,
)

INPUT_SENTINEL = "Synthetic shadow sentinel input about a routine follow-up."
INSTRUCTION_SENTINEL = "Synthetic shadow sentinel instruction wording."
DESCRIPTION_SENTINEL = "Synthetic shadow sentinel description."
OPTION_SENTINELS = ("sentinel_alpha_option", "sentinel_beta_option")
SECOND_KEY = b"synthetic-shadow-key-two-0000000"
DIGEST_KEY = b"synthetic-shadow-key-one-0000000"

Scorer = Callable[[DecisionRequest], DecisionBackendOutput]


def _identity(backend_id: str, kind: DecisionBackendKind) -> DecisionBackendIdentity:
    return DecisionBackendIdentity(
        backend_id=backend_id,
        kind=kind,
        runtime="python",
        model_id=f"synthetic/{backend_id}",
        revision="1.0.0",
        license_id="Apache-2.0",
    )


class _ScriptedBackend:
    """Request-aware fake backend driven by a scoring function."""

    def __init__(self, backend_id: str, scorer: Scorer, kind=None) -> None:
        self.identity = _identity(backend_id, kind or DecisionBackendKind.ENCODER)
        self._scorer = scorer
        self.calls = 0

    def score(self, request: DecisionRequest) -> DecisionBackendOutput:
        self.calls += 1
        return self._scorer(request)


def _scores(top_first: bool) -> Scorer:
    """Score options or levels with the first (or last) one clearly on top."""

    def scorer(request: DecisionRequest) -> DecisionBackendOutput:
        count = len(request.options or request.levels)
        if request.mode is DecisionMode.SCALAR_SCORE and not request.levels:
            return DecisionBackendOutput(
                scalar_score=0.2 if top_first else 0.9,
                confidence=0.95,
                calibration_id=request.calibration_id,
            )
        if request.mode is DecisionMode.MULTI_LABEL:
            values = [0.9 if top_first else 0.1] + [0.2] * (count - 2)
            values.append(0.1 if top_first else 0.95)
        else:
            values = [0.05] * count
            values[0 if top_first else count - 1] = 0.9
        return DecisionBackendOutput(
            option_scores=tuple(values), calibration_id=request.calibration_id
        )

    return scorer


def _raising(request: DecisionRequest) -> DecisionBackendOutput:
    raise RuntimeError(f"challenger exploded on {request.input_text}")


def _champion() -> _ScriptedBackend:
    return _ScriptedBackend("synthetic.champion", _scores(top_first=True))


def _agreeing() -> _ScriptedBackend:
    return _ScriptedBackend(
        "synthetic.challenger", _scores(top_first=True), DecisionBackendKind.SPECIALIST
    )


def _disagreeing() -> _ScriptedBackend:
    return _ScriptedBackend(
        "synthetic.challenger", _scores(top_first=False), DecisionBackendKind.SPECIALIST
    )


class _HangingBackend:
    """Challenger that blocks until released."""

    identity = _identity("synthetic.hanging", DecisionBackendKind.CROSS_ENCODER)

    def __init__(self) -> None:
        self.release = threading.Event()
        self.entered = threading.Event()

    def score(self, request: DecisionRequest) -> DecisionBackendOutput:
        self.entered.set()
        self.release.wait()
        return DecisionBackendOutput(
            option_scores=(0.9,) + (0.05,) * (len(request.options) - 1),
            calibration_id=request.calibration_id,
        )


def _single(mode: str = "fixed_choice", **overrides: Any) -> DecisionRequest:
    payload: dict[str, Any] = {
        "mode": mode,
        "input_text": INPUT_SENTINEL,
        "options": list(OPTION_SENTINELS) + ["sentinel_gamma_option"],
    }
    if mode == "boolean_choice":
        payload["options"] = list(OPTION_SENTINELS)
    payload.update(overrides)
    return DecisionRequest.from_dict(payload)


def _question_set() -> DecisionRequest:
    return DecisionRequest.from_dict(
        {
            "mode": "question_set",
            "input_text": INPUT_SENTINEL,
            "questions": [
                {
                    "question_id": "allergy_list",
                    "mode": "fixed_choice",
                    "options": list(OPTION_SENTINELS) + ["sentinel_gamma_option"],
                    "option_descriptions": [DESCRIPTION_SENTINEL, None, None],
                    "instructions": INSTRUCTION_SENTINEL,
                },
                {
                    "question_id": "plan_stated",
                    "mode": "boolean_choice",
                    "options": list(OPTION_SENTINELS),
                },
                {
                    "question_id": "severity",
                    "mode": "scalar_score",
                    "levels": ["sentinel_low", "sentinel_mid", "sentinel_high"],
                },
            ],
        }
    )


FIXTURES: dict[str, Callable[[], DecisionRequest]] = {
    "fixed_choice": _single,
    "boolean_choice": lambda: _single("boolean_choice"),
    "ordered_preference": lambda: _single("ordered_preference"),
    "multi_label": lambda: _single("multi_label"),
    "scalar_levels": lambda: DecisionRequest.from_dict(
        {
            "mode": "scalar_score",
            "input_text": INPUT_SENTINEL,
            "levels": ["sentinel_low", "sentinel_mid", "sentinel_high"],
        }
    ),
    "question_set": _question_set,
}
CHALLENGERS: dict[str, Callable[[], Any]] = {
    "agreeing": _agreeing,
    "disagreeing": _disagreeing,
    "raising": lambda: _ScriptedBackend("synthetic.raising", _raising),
}

pytestmark = pytest.mark.usefixtures("acknowledged_clinician_review")


def _runner(challenger: Any, **kwargs: Any) -> ShadowDecisionRunner:
    kwargs.setdefault("digest_key", DIGEST_KEY)
    return ShadowDecisionRunner(_champion(), challenger, **kwargs)


@pytest.mark.parametrize("challenger_name", sorted(CHALLENGERS))
@pytest.mark.parametrize("fixture_name", sorted(FIXTURES))
def test_returned_result_is_deeply_equal_with_and_without_a_challenger(
    fixture_name: str, challenger_name: str
) -> None:
    request = FIXTURES[fixture_name]()
    expected = decide(request, backend=_champion())

    comparison = _runner(CHALLENGERS[challenger_name]()).compare(request)

    assert comparison.result == expected
    assert comparison.result.to_dict() == expected.to_dict()
    assert _runner(CHALLENGERS[challenger_name]()).decide(request) == expected


def test_mapping_requests_decide_like_decide() -> None:
    payload = _single().to_dict()

    assert _runner(_disagreeing()).decide(payload) == decide(
        payload, backend=_champion()
    )


def test_agreeing_challenger_records_agreement_and_confidence_delta() -> None:
    comparison = _runner(_agreeing()).compare(_single(), request_ref="req-0001")
    record = comparison.record

    assert record.outcome is DecisionShadowOutcome.COMPARED
    assert record.failure_code is None
    assert record.agreement is True
    assert record.request_ref == "req-0001"
    (question,) = record.questions
    assert question.question_id == "decision"
    assert question.champion.state is DecisionState.SUCCESS
    assert question.champion.chosen_indices == (0,)
    assert question.challenger is not None
    assert question.challenger.chosen_indices == (0,)
    assert question.confidence_delta == pytest.approx(0.0)
    assert comparison.challenger_result is not None
    assert comparison.challenger_result.backend["backend_id"] == (
        "synthetic.challenger"
    )


def test_disagreeing_challenger_records_both_indices() -> None:
    record = _runner(_disagreeing()).compare(_single()).record

    assert record.outcome is DecisionShadowOutcome.COMPARED
    assert record.agreement is False
    (question,) = record.questions
    assert question.agreement is False
    assert question.champion.chosen_indices == (0,)
    assert question.challenger.chosen_indices == (2,)
    assert question.challenger.ranking_indices[0] == 2
    assert question.champion.option_scores == (0.9, 0.05, 0.05)
    assert record.champion_backend["backend_id"] == "synthetic.champion"
    assert record.challenger_backend["backend_id"] == "synthetic.challenger"
    assert record.challenger_backend["kind"] == "specialist"


def test_raising_challenger_records_a_failure_code_and_keeps_the_response() -> None:
    request = _single()
    comparison = _runner(_ScriptedBackend("synthetic.raising", _raising)).compare(
        request
    )

    assert comparison.result == decide(request, backend=_champion())
    assert comparison.record.outcome is DecisionShadowOutcome.CHALLENGER_FAILED
    assert comparison.record.failure_code == "backend_failure"
    assert comparison.record.agreement is None
    (question,) = comparison.record.questions
    assert question.agreement is None
    assert question.challenger.state is DecisionState.FAILURE
    assert "exploded" not in json.dumps(comparison.record.to_dict())


def test_timed_out_challenger_records_a_code_then_counts_busy() -> None:
    hanging = _HangingBackend()
    runner = _runner(hanging, timeout_ms=5)
    request = _single()
    expected = decide(request, backend=_champion())
    try:
        first = runner.compare(request)
        assert hanging.entered.wait(timeout=5)
        second = runner.compare(request)
    finally:
        hanging.release.set()

    assert first.result == expected
    assert first.record.outcome is DecisionShadowOutcome.CHALLENGER_TIMEOUT
    assert first.record.failure_code == SHADOW_TIMEOUT_CODE
    assert first.challenger_result is None
    assert first.record.questions[0].challenger is None
    # The hung challenger still holds the only slot: no second thread starts.
    assert second.result == expected
    assert second.record.outcome is DecisionShadowOutcome.CHALLENGER_BUSY
    assert second.record.failure_code == SHADOW_BUSY_CODE

    # Once released, the slot frees and shadowing resumes.
    for _ in range(500):
        third = runner.compare(request)
        if third.record.outcome is not DecisionShadowOutcome.CHALLENGER_BUSY:
            break
        time.sleep(0.01)
    assert third.record.outcome is DecisionShadowOutcome.COMPARED
    counts = runner.snapshot()
    assert counts["challenger_timeout"] == 1
    assert counts["challenger_busy"] >= 1
    assert counts["agreed"] == 1


def test_challenger_that_cannot_be_decided_records_an_error_code() -> None:
    # A non-profile calibration entry makes decide() raise inside the worker.
    runner = _runner(
        _agreeing(),
        challenger_calibration_profiles={DEFAULT_CALIBRATION_ID: object()},
    )
    request = _single()

    comparison = runner.compare(request)

    assert comparison.result == decide(request, backend=_champion())
    assert comparison.record.outcome is DecisionShadowOutcome.CHALLENGER_ERROR
    assert comparison.record.failure_code == SHADOW_ERROR_CODE
    assert runner.snapshot()["challenger_error"] == 1


def test_malformed_challenger_output_is_a_failure_not_a_response_change() -> None:
    malformed = _ScriptedBackend(
        "synthetic.malformed",
        lambda request: DecisionBackendOutput(
            option_scores=(0.5,), calibration_id=request.calibration_id
        ),
    )
    request = _single()

    comparison = _runner(malformed).compare(request)

    assert comparison.result == decide(request, backend=_champion())
    assert comparison.record.outcome is DecisionShadowOutcome.CHALLENGER_FAILED
    assert comparison.record.failure_code == "backend_contract_invalid"


def test_champion_errors_propagate_like_decide() -> None:
    runner = _runner(_agreeing(), calibration_profiles={DEFAULT_CALIBRATION_ID: 1})

    with pytest.raises(TypeError):
        decide(
            _single(),
            backend=_champion(),
            calibration_profiles={DEFAULT_CALIBRATION_ID: 1},
        )
    with pytest.raises(TypeError):
        runner.decide(_single())


def test_paired_records_contain_option_indices_and_digests_only() -> None:
    request = _question_set()
    record = _runner(_disagreeing()).compare(request, request_ref="case-7").record
    rendered = json.dumps(record.to_dict(), sort_keys=True)

    for sentinel in (
        INPUT_SENTINEL,
        INSTRUCTION_SENTINEL,
        DESCRIPTION_SENTINEL,
        *OPTION_SENTINELS,
        "sentinel_gamma_option",
        "sentinel_low",
        "sentinel_mid",
        "sentinel_high",
        "sentinel",
    ):
        assert sentinel not in rendered
    payload = record.to_dict()
    assert payload["record_type"] == DECISION_SHADOW_RECORD_TYPE
    assert payload["contains_source_text"] is False
    assert payload["contains_option_text"] is False
    assert payload["request_digest"].startswith("hmac-sha256:")
    question_ids = [item["question_id"] for item in payload["questions"]]
    assert question_ids == ["allergy_list", "plan_stated", "severity"]
    for item, question in zip(payload["questions"], request.questions, strict=True):
        assert (
            item["definition_digest"] == (question.safe_metadata()["definition_digest"])
        )
        for side in (item["champion"], item["challenger"]):
            assert all(type(value) is int for value in side["chosen_indices"])
            assert all(type(value) is int for value in side["ranking_indices"])
    assert set(payload) == {
        "record_type",
        "schema_version",
        "pair_id",
        "request_ref",
        "request_digest",
        "mode",
        "request_schema_version",
        "calibration_id",
        "champion_backend",
        "challenger_backend",
        "outcome",
        "failure_code",
        "agreement",
        "questions",
        "contains_source_text",
        "contains_option_text",
    }


def test_question_sets_pair_every_question_in_order() -> None:
    record = _runner(_disagreeing()).compare(_question_set()).record

    assert record.mode is DecisionMode.QUESTION_SET
    assert record.outcome is DecisionShadowOutcome.COMPARED
    assert record.agreement is False
    by_id = {item.question_id: item for item in record.questions}
    assert by_id["allergy_list"].champion.chosen_indices == (0,)
    assert by_id["allergy_list"].challenger.chosen_indices == (2,)
    assert by_id["severity"].champion.level_scores == (0.9, 0.05, 0.05)
    assert by_id["severity"].champion.scalar_score is not None
    assert by_id["severity"].agreement is False


def test_scalar_agreement_uses_the_declared_tolerance() -> None:
    def scalar(value: float) -> _ScriptedBackend:
        return _ScriptedBackend(
            f"synthetic.scalar.{int(value * 100)}",
            lambda request: DecisionBackendOutput(
                scalar_score=value,
                confidence=0.95,
                calibration_id=request.calibration_id,
            ),
        )

    request = DecisionRequest.from_dict(
        {"mode": "scalar_score", "input_text": INPUT_SENTINEL}
    )
    close = ShadowDecisionRunner(scalar(0.50), scalar(0.53), scalar_tolerance=0.05)
    far = ShadowDecisionRunner(scalar(0.50), scalar(0.53), scalar_tolerance=0.01)

    assert close.compare(request).record.agreement is True
    assert far.compare(request).record.agreement is False


def test_both_abstaining_counts_as_agreement() -> None:
    flat = lambda request: DecisionBackendOutput(  # noqa: E731
        option_scores=(0.4, 0.35, 0.25), calibration_id=request.calibration_id
    )
    runner = ShadowDecisionRunner(
        _ScriptedBackend("synthetic.flat_a", flat),
        _ScriptedBackend("synthetic.flat_b", flat),
    )

    record = runner.compare(_single()).record

    assert record.questions[0].champion.state is DecisionState.ABSTAINED
    assert record.questions[0].champion.chosen_indices == ()
    assert record.agreement is True


def test_challenger_inherits_the_callers_clinician_scope() -> None:
    record = _runner(_agreeing()).compare(_single()).record

    assert record.questions[0].champion.state is DecisionState.SUCCESS
    assert record.questions[0].challenger.state is DecisionState.SUCCESS


def test_request_digests_are_keyed() -> None:
    request = _single()
    one = _runner(_agreeing()).compare(request).record
    again = _runner(_agreeing()).compare(request).record
    other = _runner(_agreeing(), digest_key=SECOND_KEY).compare(request).record

    assert one.request_digest == again.request_digest
    assert one.request_digest != other.request_digest
    assert one.pair_id != again.pair_id


def test_sink_receives_records_and_its_errors_never_reach_the_caller() -> None:
    received: list[DecisionShadowRecord] = []
    runner = _runner(_agreeing(), sink=received.append)
    runner.compare(_single())

    def broken(record: DecisionShadowRecord) -> None:
        raise RuntimeError("sink failure")

    failing = _runner(_agreeing(), sink=broken)
    request = _single()

    assert failing.decide(request) == decide(request, backend=_champion())
    assert len(received) == 1
    assert received[0].outcome is DecisionShadowOutcome.COMPARED
    assert failing.snapshot()["sink_errors"] == 1


def test_shadow_scores_only_the_challenger_for_a_decided_result() -> None:
    champion = _champion()
    challenger = _disagreeing()
    runner = ShadowDecisionRunner(champion, challenger, digest_key=DIGEST_KEY)
    request = _single()
    result = decide(request, backend=champion)
    calls = champion.calls

    comparison = runner.shadow(request, result, request_ref="req-0002")

    assert comparison.result is result
    assert champion.calls == calls
    assert challenger.calls == 1
    assert comparison.record.agreement is False
    with pytest.raises(DecisionError):
        runner.shadow(_single("multi_label"), result)
    with pytest.raises(TypeError):
        runner.shadow(request, result.to_dict())  # type: ignore[arg-type]


def test_shadow_accepts_per_call_challenger_configuration() -> None:
    runner = ShadowDecisionRunner(_champion(), _agreeing(), digest_key=DIGEST_KEY)
    request = _single()
    result = decide(request, backend=_champion())

    denied = runner.shadow(
        request,
        result,
        challenger_policy=DecisionAccessPolicy(allowed_purposes=frozenset({"quality"})),
    )
    default = runner.shadow(request, result, challenger_policy=None)
    unavailable = runner.shadow(
        request,
        result,
        challenger_calibration_profiles={"site.other": DEFAULT_CALIBRATION_PROFILE},
    )

    assert denied.record.questions[0].challenger.state is DecisionState.DENIED
    assert denied.record.agreement is False
    assert default.record.agreement is True
    assert unavailable.record.questions[0].challenger.state is (
        DecisionState.UNSUPPORTED
    )
    with pytest.raises(TypeError):
        runner.shadow(request, result, challenger_policy="permissive")


def test_snapshot_counts_are_cumulative_and_value_free() -> None:
    runner = _runner(_disagreeing())
    runner.compare(_single())
    runner.compare(_single())

    counts = runner.snapshot()

    assert counts["shadowed"] == 2
    assert counts["disagreed"] == 2
    assert counts["agreed"] == 0
    assert all(type(value) is int for value in counts.values())


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"timeout_ms": 0}, DecisionError),
        ({"timeout_ms": True}, DecisionError),
        ({"max_in_flight": 0}, DecisionError),
        ({"scalar_tolerance": 1.5}, DecisionError),
        ({"scalar_tolerance": float("nan")}, DecisionError),
        ({"digest_key": b"short"}, DecisionError),
        ({"sink": "not-callable"}, TypeError),
    ],
    ids=[
        "zero-timeout",
        "bool-timeout",
        "zero-in-flight",
        "tolerance-range",
        "tolerance-nan",
        "short-key",
        "sink",
    ],
)
def test_invalid_runner_options_fail_closed(
    kwargs: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        ShadowDecisionRunner(_champion(), _agreeing(), **kwargs)


def test_backends_must_implement_the_protocol() -> None:
    champion = _champion()
    with pytest.raises(TypeError):
        ShadowDecisionRunner(champion, object())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ShadowDecisionRunner(object(), champion)  # type: ignore[arg-type]
    with pytest.raises(DecisionError):
        ShadowDecisionRunner(champion, champion)


@pytest.mark.parametrize(
    "ref",
    ["", "has space", "x" * 129, "-leading"],
    ids=["empty", "space", "long", "dash"],
)
def test_request_refs_must_be_opaque_references(ref: str) -> None:
    with pytest.raises(DecisionError):
        _runner(_agreeing()).compare(_single(), request_ref=ref)


def test_default_champion_is_the_deterministic_backend() -> None:
    request = DecisionRequest.from_dict(
        {
            "mode": "fixed_choice",
            "input_text": "Synthetic review priority is urgent.",
            "options": ["urgent", "routine"],
        }
    )
    runner = ShadowDecisionRunner(None, _agreeing())

    result = runner.decide(request)

    assert isinstance(result, DecisionResult)
    assert result == decide(request)
