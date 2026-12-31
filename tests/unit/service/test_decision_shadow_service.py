"""Opt-in shadowing of a sampled share of /v1/decisions traffic."""

from __future__ import annotations

import json
import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient

from openmed.service.app import create_app
from openmed.service.decision_shadow import (
    DECISION_SHADOW_EVENTS,
    DECISION_SHADOW_QUEUE_SIZE_ENV_VAR,
    DECISION_SHADOW_SAMPLE_RATE_ENV_VAR,
    DecisionShadowSampler,
    DecisionShadowService,
    decision_shadow_from_env,
    parse_decision_shadow_queue_size,
    parse_decision_shadow_sample_rate,
)
from openmed.service.metrics import PrometheusMetricsRegistry
from openmed.service.system_one import protect_and_decide
from openmed.structured.decision import (
    DecisionBackendIdentity,
    DecisionBackendKind,
    DecisionBackendOutput,
    DecisionMode,
    DecisionRequest,
    decide,
)
from openmed.structured.decision_shadow import (
    DecisionShadowOutcome,
    DecisionShadowRecord,
    ShadowDecisionRunner,
)

pytestmark = pytest.mark.usefixtures("acknowledged_clinician_review")

LOOPBACK_BASE_URL = "http://127.0.0.1"
SERVED_MODEL = "openmed/deterministic-fixed-option"
PRIVATE_INPUT = "Synthetic shadow marker QX-5040 says the review is urgent."
PRIVATE_INSTRUCTIONS = "Is synthetic shadow marker QX-5040 urgent?"
KEY = b"synthetic-sampling-key-000000000"


@pytest.fixture(autouse=True)
def _service_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_SECURITY_PROFILE", "dev")
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    monkeypatch.delenv(DECISION_SHADOW_SAMPLE_RATE_ENV_VAR, raising=False)
    monkeypatch.delenv(DECISION_SHADOW_QUEUE_SIZE_ENV_VAR, raising=False)


class _Challenger:
    """Request-aware challenger that prefers the last option."""

    identity = DecisionBackendIdentity(
        backend_id="synthetic.shadow.challenger",
        kind=DecisionBackendKind.SPECIALIST,
        runtime="python",
        model_id="synthetic/shadow-challenger",
        revision="1.0.0",
        license_id="Apache-2.0",
    )

    def __init__(self) -> None:
        self.calls = 0
        self.release = threading.Event()
        self.release.set()
        self.entered = threading.Event()

    def score(self, request: DecisionRequest) -> DecisionBackendOutput:
        self.calls += 1
        self.entered.set()
        self.release.wait()
        if request.mode is DecisionMode.SCALAR_SCORE and not request.levels:
            return DecisionBackendOutput(
                scalar_score=0.5, confidence=0.9, calibration_id=request.calibration_id
            )
        count = len(request.options or request.levels)
        scores = [0.05] * count
        scores[-1] = 0.9
        return DecisionBackendOutput(
            option_scores=tuple(scores), calibration_id=request.calibration_id
        )


def _openmed_bodies() -> list[dict[str, Any]]:
    return [
        {
            "mode": "fixed_choice",
            "input_text": PRIVATE_INPUT,
            "options": ["urgent", "routine"],
        },
        {
            "mode": "multi_label",
            "input_text": PRIVATE_INPUT,
            "options": ["urgent", "routine", "review"],
        },
        {
            "mode": "question_set",
            "input_text": PRIVATE_INPUT,
            "questions": [
                {
                    "question_id": "priority",
                    "mode": "fixed_choice",
                    "options": ["urgent", "routine"],
                },
                {
                    "question_id": "severity",
                    "mode": "scalar_score",
                    "levels": ["low", "high"],
                },
            ],
        },
    ]


def _openai_body() -> dict[str, Any]:
    return {
        "model": SERVED_MODEL,
        "input": PRIVATE_INPUT,
        "questions": [
            {
                "type": "predicate",
                "name": "needs_review",
                "instructions": PRIVATE_INSTRUCTIONS,
            },
            {
                "type": "choice",
                "name": "priority",
                "choices": [{"value": "urgent"}, {"value": "routine"}],
            },
        ],
    }


def _post_all(client: TestClient) -> list[tuple[int, Any]]:
    responses = []
    for index, body in enumerate([*_openmed_bodies(), _openai_body()]):
        response = client.post(
            "/v1/decisions",
            json=body,
            headers={"X-Request-ID": f"shadow-req-{index}"},
        )
        responses.append((response.status_code, response.json()))
    return responses


def test_shadowing_off_constructs_no_challenger() -> None:
    def factory() -> Any:
        raise AssertionError("no challenger may be constructed")

    app = create_app(decision_shadow_challenger=factory)
    with TestClient(app, base_url=LOOPBACK_BASE_URL) as client:
        responses = _post_all(client)

    assert app.state.decision_shadow is None
    assert all(status == 200 for status, _ in responses)


def test_zero_rate_also_constructs_no_challenger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    monkeypatch.setenv(DECISION_SHADOW_SAMPLE_RATE_ENV_VAR, "0")

    app = create_app(decision_shadow_challenger=lambda: calls.append(1))

    assert app.state.decision_shadow is None
    assert calls == []


def test_responses_equal_those_with_shadowing_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TestClient(create_app(), base_url=LOOPBACK_BASE_URL) as client:
        expected = _post_all(client)

    challenger = _Challenger()
    records: list[DecisionShadowRecord] = []
    monkeypatch.setenv(DECISION_SHADOW_SAMPLE_RATE_ENV_VAR, "1")
    app = create_app(
        decision_shadow_challenger=lambda: challenger,
        decision_shadow_sink=records.append,
    )
    with TestClient(app, base_url=LOOPBACK_BASE_URL) as client:
        shadowed = _post_all(client)
        assert app.state.decision_shadow.wait_idle(10)

    assert shadowed == expected
    assert challenger.calls > 0
    counts = app.state.decision_shadow.snapshot()
    assert counts["sampled"] == len(expected)
    assert counts["agreed"] + counts["disagreed"] == len(expected)
    assert counts["disagreed"] >= 1
    assert counts["dropped"] == 0
    assert counts["challenger_failures"] == 0
    assert sorted(record.request_ref for record in records) == [
        f"shadow-req-{index}" for index in range(len(expected))
    ]
    # The challenger ran in the caller's clinician-review scope.
    assert any(
        question.challenger is not None and question.challenger.state.value == "success"
        for record in records
        for question in record.questions
    )
    rendered = json.dumps([record.to_dict() for record in records])
    for private in (PRIVATE_INPUT, PRIVATE_INSTRUCTIONS, "urgent", "routine"):
        assert private not in rendered


def test_response_returns_while_the_challenger_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    challenger = _Challenger()
    challenger.release.clear()
    monkeypatch.setenv(DECISION_SHADOW_SAMPLE_RATE_ENV_VAR, "1")
    body = _openmed_bodies()[0]
    expected = decide(DecisionRequest.from_dict(body)).to_dict()
    app = create_app(decision_shadow_challenger=lambda: challenger)
    with TestClient(app, base_url=LOOPBACK_BASE_URL) as client:
        try:
            response = client.post("/v1/decisions", json=body)
            assert response.status_code == 200
            assert response.json() == expected
            assert challenger.entered.wait(10)
            assert app.state.decision_shadow.outstanding() == 1
        finally:
            challenger.release.set()
        assert app.state.decision_shadow.wait_idle(10)


def test_full_queue_drops_work_and_counts_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    challenger = _Challenger()
    challenger.release.clear()
    monkeypatch.setenv(DECISION_SHADOW_SAMPLE_RATE_ENV_VAR, "1")
    monkeypatch.setenv(DECISION_SHADOW_QUEUE_SIZE_ENV_VAR, "1")
    monkeypatch.setenv("OPENMED_SERVICE_METRICS_ENABLED", "true")
    body = _openmed_bodies()[0]
    expected = decide(DecisionRequest.from_dict(body)).to_dict()
    app = create_app(decision_shadow_challenger=lambda: challenger)
    with TestClient(app, base_url=LOOPBACK_BASE_URL) as client:
        try:
            first = client.post("/v1/decisions", json=body)
            # The worker holds the first request; the second fills the queue.
            assert challenger.entered.wait(10)
            second = client.post("/v1/decisions", json=body)
            third = client.post("/v1/decisions", json=body)
        finally:
            challenger.release.set()
        assert app.state.decision_shadow.wait_idle(10)
        metrics = client.get("/metrics").text

    assert [item.json() for item in (first, second, third)] == [expected] * 3
    counts = app.state.decision_shadow.snapshot()
    assert counts["sampled"] == 3
    assert counts["dropped"] == 1
    assert counts["agreed"] + counts["disagreed"] == 2
    assert 'openmed_service_decision_shadow_total{event="dropped"} 1' in metrics
    assert 'openmed_service_decision_shadow_total{event="sampled"} 3' in metrics
    assert PRIVATE_INPUT not in metrics


def test_challenger_failures_are_counted_not_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Failing(_Challenger):
        def score(self, request: DecisionRequest) -> DecisionBackendOutput:
            raise RuntimeError(PRIVATE_INPUT)

    monkeypatch.setenv(DECISION_SHADOW_SAMPLE_RATE_ENV_VAR, "1")
    body = _openmed_bodies()[0]
    expected = decide(DecisionRequest.from_dict(body)).to_dict()
    app = create_app(decision_shadow_challenger=Failing)
    with TestClient(app, base_url=LOOPBACK_BASE_URL) as client:
        response = client.post("/v1/decisions", json=body)
        assert app.state.decision_shadow.wait_idle(10)

    assert response.json() == expected
    assert app.state.decision_shadow.snapshot()["challenger_failures"] == 1


def test_rate_above_zero_without_a_factory_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DECISION_SHADOW_SAMPLE_RATE_ENV_VAR, "0.25")

    with pytest.raises(ValueError, match=DECISION_SHADOW_SAMPLE_RATE_ENV_VAR):
        create_app()


def test_factory_must_return_a_decision_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DECISION_SHADOW_SAMPLE_RATE_ENV_VAR, "1")

    with pytest.raises(TypeError):
        create_app(decision_shadow_challenger=object)


@pytest.mark.parametrize(
    "raw", ["-0.1", "1.5", "nan", "inf", "sometimes"], ids=lambda raw: f"rate-{raw}"
)
def test_invalid_sample_rates_fail_without_echo(raw: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        parse_decision_shadow_sample_rate(raw)
    assert DECISION_SHADOW_SAMPLE_RATE_ENV_VAR in str(excinfo.value)
    assert raw not in str(excinfo.value)


@pytest.mark.parametrize(
    "raw", ["0", "1025", "1.5", "many"], ids=lambda raw: f"size-{raw}"
)
def test_invalid_queue_sizes_fail_without_echo(raw: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        parse_decision_shadow_queue_size(raw)
    assert DECISION_SHADOW_QUEUE_SIZE_ENV_VAR in str(excinfo.value)
    assert f" {raw}" not in str(excinfo.value).replace("1 to 1024", "")


def test_settings_defaults() -> None:
    assert parse_decision_shadow_sample_rate(None) == 0.0
    assert parse_decision_shadow_sample_rate("  ") == 0.0
    assert parse_decision_shadow_queue_size(None) == 32
    assert parse_decision_shadow_queue_size("8") == 8
    assert decision_shadow_from_env(challenger_factory=None, environ={}) is None


def test_sampling_uses_a_keyed_hash_of_the_request_id() -> None:
    ids = [f"req-{index:04d}" for index in range(256)]
    half = DecisionShadowSampler(0.5, KEY)
    other = DecisionShadowSampler(0.5, b"another-sampling-key-00000000000")
    selected = {item for item in ids if half.sampled(item)}

    assert selected == {item for item in ids if half.sampled(item)}
    assert 0 < len(selected) < len(ids)
    assert selected != {item for item in ids if other.sampled(item)}
    assert not any(DecisionShadowSampler(0.0, KEY).sampled(item) for item in ids)
    assert all(DecisionShadowSampler(1.0, KEY).sampled(item) for item in ids)
    with pytest.raises(ValueError):
        DecisionShadowSampler(0.5, b"short")
    with pytest.raises(ValueError):
        DecisionShadowSampler(True, KEY)


def _service(challenger: Any, **kwargs: Any) -> DecisionShadowService:
    runner = ShadowDecisionRunner(None, challenger)
    kwargs.setdefault("sample_rate", 1.0)
    kwargs.setdefault("key", KEY)
    return DecisionShadowService(runner, **kwargs)


def test_unsampled_and_id_less_requests_are_never_queued() -> None:
    challenger = _Challenger()
    service = _service(challenger, sample_rate=0.0)
    request = DecisionRequest.from_dict(_openmed_bodies()[0])
    try:
        assert service.submit("req-1", request, decide(request)) is False
        on = _service(challenger)
        assert on.submit(None, request, decide(request)) is False
        on.close()
    finally:
        service.close()

    assert service.snapshot()["sampled"] == 0
    assert challenger.calls == 0


def test_stop_discards_queued_work_and_refuses_new_work() -> None:
    challenger = _Challenger()
    challenger.release.clear()
    service = _service(challenger, queue_size=4)
    request = DecisionRequest.from_dict(_openmed_bodies()[0])
    result = decide(request)
    try:
        assert service.submit("req-1", request, result)
        assert challenger.entered.wait(10)
        assert service.submit("req-2", request, result)
        assert service.submit("req-3", request, result)
        assert service.stop() == 2
        assert service.submit("req-4", request, result) is False
        service.resume()
        assert service.submit("req-5", request, result)
    finally:
        challenger.release.set()
    assert service.wait_idle(10)
    service.close()

    counts = service.snapshot()
    assert counts["dropped"] == 2
    assert counts["sampled"] == 4
    assert counts["agreed"] + counts["disagreed"] == 2


def test_submit_never_raises() -> None:
    service = _service(_Challenger())
    try:
        assert service.submit(12, None, None) is False  # type: ignore[arg-type]
    finally:
        service.close()


def test_drain_stops_shadowing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DECISION_SHADOW_SAMPLE_RATE_ENV_VAR, "1")
    app = create_app(decision_shadow_challenger=_Challenger)
    request = DecisionRequest.from_dict(_openmed_bodies()[0])
    with TestClient(app, base_url=LOOPBACK_BASE_URL):
        pass

    assert app.state.decision_shadow.submit("req-1", request, decide(request)) is False
    app.state.decision_shadow.close()


def test_system_one_observer_receives_only_the_screened_request() -> None:
    seen: list[tuple[DecisionRequest, Any]] = []

    class Clean:
        def __init__(self, text: str) -> None:
            self.deidentified_text = "[SCREENED]"
            self.pii_entities: list[Any] = []
            self.metadata: dict[str, Any] = {}

    body = {
        "state": PRIVATE_INPUT,
        "questions": {
            "q_priority": {
                "type": "choice",
                "criteria": {"urgent": "Needs review soon", "routine": "Can wait"},
            }
        },
    }
    kwargs: dict[str, Any] = {
        "cleaner": Clean,
        "backend": _Challenger(),
        "policy": None,
        "profiles": None,
        "audit_key": KEY,
    }
    plain = protect_and_decide(body, **kwargs)
    observed = protect_and_decide(
        body, observer=lambda req, res: seen.append((req, res)), **kwargs
    )

    def broken(req: Any, res: Any) -> None:
        raise RuntimeError("observer failure")

    failing = protect_and_decide(body, observer=broken, **kwargs)

    for response in (observed, failing):
        assert response["answers"] == plain["answers"]
    ((request, result),) = seen
    assert request.input_text == "[SCREENED]"
    assert PRIVATE_INPUT not in json.dumps(request.to_dict())
    assert result.mode is DecisionMode.QUESTION_SET


def test_metrics_registry_keeps_only_controlled_events() -> None:
    registry = PrometheusMetricsRegistry()
    registry.record_decision_shadow("not-an-event")
    assert "openmed_service_decision_shadow_total" not in registry.render()
    for event in DECISION_SHADOW_EVENTS:
        registry.record_decision_shadow(event)
    rendered = registry.render()
    for event in DECISION_SHADOW_EVENTS:
        assert f'openmed_service_decision_shadow_total{{event="{event}"}} 1' in rendered


def test_runner_outcomes_map_onto_service_events() -> None:
    assert {outcome.value for outcome in DecisionShadowOutcome} == {
        "compared",
        "challenger_failed",
        "challenger_timeout",
        "challenger_error",
        "challenger_busy",
    }
