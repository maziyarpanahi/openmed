"""Unit tests for REST rate and concurrency throttling."""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.responses import Response

import openmed
from openmed.processing.outputs import PredictionResult
from openmed.service import runtime as service_runtime
from openmed.service.app import create_app
from openmed.service.throttle import (
    GLOBAL_THROTTLE_KEY,
    RateLimitBackend,
    RateLimitDecision,
    ReplicaDividedRateLimiter,
    ServiceThrottle,
    TokenBucketRateLimiter,
)

LOOPBACK_BASE_URL = "http://127.0.0.1"
# Bounds the wait for a model worker thread to start. A loaded runner can
# stall thread scheduling for most of a second; passing runs return at once.
_WORKER_START_WAIT_SECONDS = 5
# Bounds waits on the event loop itself: a request reaching the batch queue,
# a response after its worker is released, and in-flight work draining. Passing
# runs return within milliseconds, but a loaded shared runner can pause the loop
# for seconds, so this only stops a test that is genuinely stuck.
_LOOP_HANG_GUARD_SECONDS = 30
# One token per 100 s, so a slow runner cannot refill a one-token bucket
# between back-to-back requests.
_SLOW_REFILL_RATE_LIMIT_RPS = "0.01"

_SERVICE_ENV_VARS = (
    "OPENMED_SERVICE_PRELOAD_MODELS",
    "OPENMED_SERVICE_KEEP_ALIVE",
    "OPENMED_SERVICE_MAX_RESIDENT_MODELS",
    "OPENMED_SERVICE_MODEL_MEMORY_BUDGET_BYTES",
    "OPENMED_SERVICE_DEFAULT_MODEL_FOOTPRINT_BYTES",
    "OPENMED_SERVICE_MODEL_ADMISSION_WAIT_SECONDS",
    "OPENMED_SERVICE_MAX_TEXT_LENGTH",
    "OPENMED_SERVICE_CORS_ORIGINS",
    "OPENMED_SERVICE_TRUSTED_HOSTS",
    "OPENMED_SERVICE_BATCHING_ENABLED",
    "OPENMED_SERVICE_BATCH_MAX_SIZE",
    "OPENMED_SERVICE_BATCH_MAX_WAIT_MS",
    "OPENMED_SERVICE_BATCH_MAX_QUEUE_SIZE",
    "OPENMED_SERVICE_SHUTDOWN_DRAIN_SECONDS",
    "OPENMED_SERVICE_RATE_LIMIT_RPS",
    "OPENMED_SERVICE_RATE_LIMIT_BURST",
    "OPENMED_SERVICE_RATE_LIMIT_MAX_CONCURRENCY",
    "OPENMED_SERVICE_THROTTLE_KEY",
    "OPENMED_SERVICE_TRUSTED_PROXIES",
    "OPENMED_SERVICE_TRUSTED_PROXY_HOPS",
    "OPENMED_SERVICE_THROTTLE_MAX_TRACKED_KEYS",
    "OPENMED_SERVICE_CONCURRENCY_WAIT_SECONDS",
    "OPENMED_SERVICE_COALESCING_ENABLED",
    "OPENMED_SERVICE_METRICS_ENABLED",
    "OPENMED_SERVICE_RETRY_MAX_ATTEMPTS",
)


class FakeLoader:
    """Minimal model loader double for throttled service tests."""

    def __init__(self, config: Any):
        self.config = config

    def resolve_model_name(self, model_name: str) -> str:
        return model_name

    def create_pipeline(self, model_name: str, **_: Any) -> object:
        del model_name
        return object()

    def loaded_models(self) -> dict[str, dict[str, int]]:
        return {}


@pytest.fixture(autouse=True)
def clean_service_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    for env_var in _SERVICE_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)


@pytest.fixture(autouse=True)
def fake_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_runtime, "ModelLoader", FakeLoader)


def _prediction_result(text: str) -> PredictionResult:
    return PredictionResult(
        text=text,
        entities=[],
        model_name="disease_detection_superclinical",
        timestamp=datetime.now().isoformat(),
        processing_time=0.01,
    )


def _assert_error_payload(response, status_code: int, code: str) -> dict[str, Any]:
    assert response.status_code == status_code
    payload = response.json()
    assert payload["error"]["code"] == code
    assert "message" in payload["error"]
    assert "details" in payload["error"]
    return payload


def test_service_throttle_config_defaults_to_disabled() -> None:
    config = service_runtime.parse_service_throttle_config()

    assert config.enabled is False
    assert config.rate_limit_rps == 0.0
    assert config.rate_limit_burst == 0
    assert config.max_concurrency == 0
    assert config.key_by == "global"


def test_service_throttle_config_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_RPS", "2.5")
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_BURST", "4")
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_MAX_CONCURRENCY", "3")
    monkeypatch.setenv("OPENMED_SERVICE_CONCURRENCY_WAIT_SECONDS", "0.125")
    monkeypatch.setenv("OPENMED_SERVICE_THROTTLE_KEY", "xff")

    config = service_runtime.parse_service_throttle_config()

    assert config.rate_limit_enabled is True
    assert config.concurrency_enabled is True
    assert config.rate_limit_rps == 2.5
    assert config.rate_limit_burst == 4
    assert config.max_concurrency == 3
    assert config.concurrency_wait_seconds == 0.125
    assert config.key_by == "x-forwarded-for"


def test_rate_limit_returns_429_with_retry_after(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_RPS", _SLOW_REFILL_RATE_LIMIT_RPS)
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_BURST", "1")
    calls: list[str] = []

    def fake_analyze(text: str, **_: Any) -> PredictionResult:
        calls.append(text)
        return _prediction_result(text)

    monkeypatch.setattr(openmed, "analyze_text", fake_analyze)
    app = create_app()

    with TestClient(
        app,
        base_url=LOOPBACK_BASE_URL,
        raise_server_exceptions=False,
    ) as client:
        first = client.post("/analyze", json={"text": "first"})
        second = client.post("/analyze", json={"text": "second"})

    assert first.status_code == 200
    _assert_error_payload(second, 429, "rate_limited")
    assert int(second.headers["Retry-After"]) >= 1
    assert calls == ["first"]


def test_concurrency_limit_returns_503_after_bounded_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("OPENMED_SERVICE_CONCURRENCY_WAIT_SECONDS", "0.02")
    first_started = threading.Event()
    release_first = threading.Event()
    calls: list[str] = []
    calls_lock = threading.Lock()

    def fake_analyze(text: str, **_: Any) -> PredictionResult:
        with calls_lock:
            calls.append(text)
            call_index = len(calls)
        if call_index == 1:
            first_started.set()
            assert release_first.wait(timeout=2)
        return _prediction_result(text)

    monkeypatch.setattr(openmed, "analyze_text", fake_analyze)
    app = create_app()

    async def scenario():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=transport,
                base_url=LOOPBACK_BASE_URL,
            ) as client:
                first_task = asyncio.create_task(
                    client.post("/analyze", json={"text": "held"})
                )
                assert await asyncio.to_thread(
                    first_started.wait, _WORKER_START_WAIT_SECONDS
                )
                busy = await client.post("/analyze", json={"text": "queued"})
                release_first.set()
                first = await first_task
                return first, busy

    first, busy = asyncio.run(scenario())

    assert first.status_code == 200
    _assert_error_payload(busy, 503, "service_busy")
    assert calls == ["held"]


def test_batch_backpressure_returns_retry_after_before_model_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_BATCHING_ENABLED", "true")
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_SIZE", "8")
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_WAIT_MS", "100")
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_QUEUE_SIZE", "1")
    calls: list[str] = []
    calls_lock = threading.Lock()

    def fake_analyze(text: str, **_: Any) -> PredictionResult:
        with calls_lock:
            calls.append(text)
        return _prediction_result(text)

    monkeypatch.setattr(openmed, "analyze_text", fake_analyze)
    app = create_app()

    async def scenario():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=transport,
                base_url=LOOPBACK_BASE_URL,
            ) as client:
                first_task = asyncio.create_task(
                    client.post(
                        "/analyze",
                        json={"text": "held"},
                        headers={"x-openmed-priority": "bulk"},
                    )
                )
                await asyncio.sleep(0.02)
                shed = await client.post(
                    "/analyze",
                    json={"text": "shed"},
                    headers={"x-openmed-priority": "bulk"},
                )
                first = await first_task
                return first, shed

    first, shed = asyncio.run(scenario())

    assert first.status_code == 200
    payload = _assert_error_payload(shed, 503, "backpressure")
    assert int(shed.headers["Retry-After"]) >= 1
    assert payload["error"]["details"]["priority"] == "bulk"
    assert payload["error"]["details"]["queue_depth"] == 1
    assert payload["error"]["details"]["queue_capacity"] == 1
    assert calls == ["held"]


def test_probe_paths_do_not_consume_rate_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_RPS", _SLOW_REFILL_RATE_LIMIT_RPS)
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_BURST", "1")

    def fake_analyze(text: str, **_: Any) -> PredictionResult:
        return _prediction_result(text)

    monkeypatch.setattr(openmed, "analyze_text", fake_analyze)
    app = create_app()

    with TestClient(
        app,
        base_url=LOOPBACK_BASE_URL,
        raise_server_exceptions=False,
    ) as client:
        for _ in range(3):
            assert client.get("/health").status_code == 200
            assert client.get("/livez").status_code == 200
            assert client.get("/readyz").status_code == 200
        first = client.post("/analyze", json={"text": "first"})
        second = client.post("/analyze", json={"text": "second"})

    assert first.status_code == 200
    _assert_error_payload(second, 429, "rate_limited")


def test_throttle_middleware_is_noop_when_limits_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_analyze(text: str, **_: Any) -> PredictionResult:
        calls.append(text)
        return _prediction_result(text)

    monkeypatch.setattr(openmed, "analyze_text", fake_analyze)
    app = create_app()

    with TestClient(
        app,
        base_url=LOOPBACK_BASE_URL,
        raise_server_exceptions=False,
    ) as client:
        responses = [
            client.post("/analyze", json={"text": text})
            for text in ("one", "two", "three")
        ]
        assert client.app.state.throttle.enabled is False

    assert [response.status_code for response in responses] == [200, 200, 200]
    assert calls == ["one", "two", "three"]


def _orphaned_work(app) -> int:
    line = next(
        line
        for line in app.state.metrics.render().splitlines()
        if line.startswith("openmed_service_orphaned_work ")
    )
    return int(line.split()[1])


async def _wait_for_work_to_finish(app) -> None:
    async def wait():
        while app.state.inflight or _orphaned_work(app):
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), _LOOP_HANG_GUARD_SECONDS)


def _advance_loop_clock(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Make the running loop's pending timers due *seconds* early."""
    loop = asyncio.get_running_loop()
    clock = loop.time
    monkeypatch.setattr(loop, "time", lambda: clock() + seconds)


def _model_request(mode: str, text: str) -> tuple[str, dict[str, Any]]:
    if mode == "graphql":
        return "/graphql", {
            "query": "query($input: AnalyzeInput!) { analyze(input: $input) { modelName } }",
            "variables": {"input": {"text": text}},
        }
    return "/analyze", {"text": text}


@pytest.mark.parametrize("mode", ["rest", "batch", "graphql"])
@pytest.mark.parametrize("worker_fails", [False, True])
@pytest.mark.parametrize("limit", [0, 1])
def test_timeout_retains_capacity_until_model_work_finishes(
    monkeypatch: pytest.MonkeyPatch, caplog, mode: str, worker_fails: bool, limit: int
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_MAX_CONCURRENCY", str(limit))
    monkeypatch.setenv("OPENMED_SERVICE_CONCURRENCY_WAIT_SECONDS", "0.01")
    monkeypatch.setenv("OPENMED_SERVICE_METRICS_ENABLED", "true")
    monkeypatch.setenv("OPENMED_SERVICE_RETRY_MAX_ATTEMPTS", "1")
    if mode == "batch":
        monkeypatch.setenv("OPENMED_SERVICE_BATCHING_ENABLED", "true")
        monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_SIZE", "1")
        monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_WAIT_MS", "0")
    release = threading.Event()
    started = threading.Event()
    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "calls": 0}

    def model(text: str, **_: Any) -> PredictionResult:
        with lock:
            state["calls"] += 1
            index = state["calls"]
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            if index == 1:
                started.set()
                assert release.wait(5)
                if worker_fails:
                    raise RuntimeError("SYNTHETIC_PRIVATE_FAILURE")
            return _prediction_result(text)
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(openmed, "analyze_text", model)
    app = create_app()
    timeout_seconds = 30.0

    async def scenario():
        async with app.router.lifespan_context(app):
            # The timeout cannot elapse on its own: the loop clock jumps past it
            # once the worker holds the model. A loaded runner therefore cannot
            # time out (or, for batches, abandon) the request before work starts.
            app.state.runtime.config.timeout = timeout_seconds
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=transport, base_url=LOOPBACK_BASE_URL
            ) as client:
                path, body = _model_request(mode, "SYNTHETIC_PRIVATE_INPUT")
                try:
                    request = asyncio.create_task(client.post(path, json=body))
                    assert await asyncio.to_thread(
                        started.wait, _WORKER_START_WAIT_SECONDS
                    )
                    _advance_loop_clock(monkeypatch, timeout_seconds)
                    first = await request
                    assert started.is_set()
                    if mode == "graphql":
                        assert first.status_code == 200
                        assert (
                            first.json()["errors"][0]["extensions"]["code"]
                            == "OPENMED_RESOLVER_ERROR"
                        )
                    else:
                        payload = _assert_error_payload(first, 504, "timeout")
                        assert payload["error"]["details"] == {
                            "timeout_seconds": timeout_seconds
                        }
                    assert "SYNTHETIC_PRIVATE_INPUT" not in first.text
                    assert _orphaned_work(app) == 1
                    assert app.state.inflight == 1
                    if limit:
                        for _ in range(2):
                            busy = await client.post(path, json=body)
                            _assert_error_payload(busy, 503, "service_busy")
                    assert state == {"active": 1, "peak": 1, "calls": 1}
                finally:
                    release.set()
                    await _wait_for_work_to_finish(app)
                assert state["active"] == 0
                recovered = await client.post(path, json=body)
                assert recovered.status_code == 200
                if mode == "graphql":
                    assert "errors" not in recovered.json()
                await _wait_for_work_to_finish(app)

    asyncio.run(scenario())
    assert state == {"active": 0, "peak": 1, "calls": 2}
    assert "SYNTHETIC_PRIVATE_FAILURE" not in caplog.text


@pytest.mark.parametrize("mode", ["rest", "batch", "coalesced"])
def test_cancelled_http_wait_retains_running_work(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("OPENMED_SERVICE_METRICS_ENABLED", "true")
    if mode == "batch":
        monkeypatch.setenv("OPENMED_SERVICE_BATCHING_ENABLED", "true")
        monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_SIZE", "1")
        monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_WAIT_MS", "0")
    if mode == "coalesced":
        monkeypatch.setenv("OPENMED_SERVICE_COALESCING_ENABLED", "true")
    release = threading.Event()
    started = threading.Event()
    calls = []

    def model(text: str, **_: Any) -> PredictionResult:
        calls.append(text)
        started.set()
        assert release.wait(5)
        return _prediction_result(text)

    monkeypatch.setattr(openmed, "analyze_text", model)
    app = create_app()

    async def scenario():
        async with app.router.lifespan_context(app):
            app.state.runtime.config.timeout = 0
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=transport, base_url=LOOPBACK_BASE_URL
            ) as client:
                task = asyncio.create_task(
                    client.post("/analyze", json={"text": "synthetic"})
                )
                try:
                    assert await asyncio.to_thread(
                        started.wait, _WORKER_START_WAIT_SECONDS
                    )
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    assert _orphaned_work(app) == 1
                    assert app.state.inflight == 1
                    busy = await client.post("/analyze", json={"text": "synthetic"})
                    _assert_error_payload(busy, 503, "service_busy")
                    assert calls == ["synthetic"]
                finally:
                    release.set()
                    await _wait_for_work_to_finish(app)

    asyncio.run(scenario())


@pytest.mark.parametrize("limit", [1, 2])
def test_parallel_graphql_resolvers_obey_model_concurrency_bound(
    monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_MAX_CONCURRENCY", str(limit))
    monkeypatch.setenv("OPENMED_SERVICE_CONCURRENCY_WAIT_SECONDS", "0.01")
    monkeypatch.setenv("OPENMED_SERVICE_METRICS_ENABLED", "true")
    release = threading.Event()
    started = threading.Event()
    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "calls": 0}

    def model(text: str, **_: Any) -> PredictionResult:
        with lock:
            state["calls"] += 1
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            if state["active"] == limit:
                started.set()
        try:
            assert release.wait(5)
            return _prediction_result(text)
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(openmed, "analyze_text", model)
    app = create_app()

    async def scenario():
        async with app.router.lifespan_context(app):
            app.state.runtime.config.timeout = 0
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=transport, base_url=LOOPBACK_BASE_URL
            ) as client:
                request = asyncio.create_task(
                    client.post(
                        "/graphql",
                        json={
                            "query": """query($input: AnalyzeInput!) {
                            first: analyze(input: $input) { modelName }
                            second: analyze(input: $input) { modelName }
                        }""",
                            "variables": {"input": {"text": "synthetic"}},
                        },
                    )
                )
                try:
                    assert await asyncio.to_thread(
                        started.wait, _WORKER_START_WAIT_SECONDS
                    )
                    assert state["calls"] == limit
                    assert state["peak"] == limit
                    busy = await client.post("/analyze", json={"text": "synthetic"})
                    _assert_error_payload(busy, 503, "service_busy")
                finally:
                    release.set()
                    response = await asyncio.wait_for(request, _LOOP_HANG_GUARD_SECONDS)
                    await _wait_for_work_to_finish(app)
                assert response.status_code == 200
                if limit == 1:
                    assert len(response.json()["errors"]) == 1
                    assert (
                        response.json()["errors"][0]["extensions"]["code"]
                        == "OPENMED_RESOLVER_ERROR"
                    )
                else:
                    assert "errors" not in response.json()

    asyncio.run(scenario())
    assert state["active"] == 0


@pytest.mark.parametrize("cancel_wait", [False, True])
def test_abandoned_queued_batch_does_not_start_model_work(
    monkeypatch: pytest.MonkeyPatch, cancel_wait: bool
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("OPENMED_SERVICE_METRICS_ENABLED", "true")
    monkeypatch.setenv("OPENMED_SERVICE_BATCHING_ENABLED", "true")
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_SIZE", "8")
    # Only the request timeout or cancellation may end the queued wait. A one
    # second flush could win that race on a stalled runner and start the model;
    # abandoning the job cancels this timer.
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_WAIT_MS", "60000")
    calls = []

    def model(text: str, **_: Any) -> PredictionResult:
        calls.append(text)
        return _prediction_result(text)

    monkeypatch.setattr(openmed, "analyze_text", model)
    app = create_app()

    async def scenario():
        async with app.router.lifespan_context(app):
            app.state.runtime.config.timeout = 0 if cancel_wait else 0.1
            batcher = app.state.analyze_batcher
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=transport, base_url=LOOPBACK_BASE_URL
            ) as client:
                request = asyncio.create_task(
                    client.post("/analyze", json={"text": "abandoned"})
                )
                if cancel_wait:

                    async def wait_for_queue():
                        while not sum((await batcher.queue_depths()).values()):
                            # A request that finishes before it is queued would
                            # otherwise spin until the guard; show its response.
                            assert not request.done(), request.result()
                            await asyncio.sleep(0)

                    await asyncio.wait_for(wait_for_queue(), _LOOP_HANG_GUARD_SECONDS)
                    request.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await request
                else:
                    _assert_error_payload(await request, 504, "timeout")
                assert sum((await batcher.queue_depths()).values()) == 0
                await _wait_for_work_to_finish(app)
                assert calls == []
                batcher.max_wait_ms = 0
                app.state.runtime.config.timeout = 1
                recovered = await client.post("/analyze", json={"text": "recovered"})
                assert recovered.status_code == 200
                await _wait_for_work_to_finish(app)
                assert calls == ["recovered"]

    asyncio.run(scenario())


def test_parallel_graphql_fields_reuse_capacity_after_worker_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_MAX_CONCURRENCY", "1")
    # The second field queues until the first worker releases its slot, so this
    # budget only bounds a failure. A loaded runner can stall the first worker
    # past one second; a slot leaked until the response ends still fails here.
    monkeypatch.setenv("OPENMED_SERVICE_CONCURRENCY_WAIT_SECONDS", "10")
    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "calls": 0}

    def model(text: str, **_: Any) -> PredictionResult:
        with lock:
            state["active"] += 1
            state["calls"] += 1
            state["peak"] = max(state["peak"], state["active"])
        try:
            time.sleep(0.03)
            return _prediction_result(text)
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(openmed, "analyze_text", model)
    app = create_app()

    async def scenario():
        async with app.router.lifespan_context(app):
            app.state.runtime.config.timeout = 0
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=transport, base_url=LOOPBACK_BASE_URL
            ) as client:
                response = await client.post(
                    "/graphql",
                    json={
                        "query": """query($input: AnalyzeInput!) {
                            first: analyze(input: $input) { modelName }
                            second: analyze(input: $input) { modelName }
                        }""",
                        "variables": {"input": {"text": "synthetic"}},
                    },
                )
                assert response.status_code == 200
                assert "errors" not in response.json()
                assert response.json()["data"]["first"] is not None
                assert response.json()["data"]["second"] is not None
                assert app.state.inflight == 0

    asyncio.run(scenario())
    assert state == {"active": 0, "peak": 1, "calls": 2}


def test_cancelled_gate_wait_propagates_and_holds_no_permit() -> None:
    from openmed.service.throttle import ConcurrencyGate

    async def scenario() -> tuple[str, int]:
        gate = ConcurrencyGate(max_concurrency=1, wait_seconds=0.5)
        holder = await gate.acquire()
        assert holder is not None

        waiter = asyncio.create_task(gate.acquire())
        await asyncio.sleep(0)
        # Free the slot so the waiter's acquire completes in the same step
        # that delivers the cancellation.
        holder.release()
        waiter.cancel()
        (result,) = await asyncio.gather(waiter, return_exceptions=True)
        return type(result).__name__, gate.tracked_key_count

    outcome, tracked = asyncio.run(scenario())

    assert outcome == "CancelledError"
    assert tracked == 0


# ---------------------------------------------------------------------------
# Reconfiguring a token bucket in place
# ---------------------------------------------------------------------------


class _FakeClock:
    """Injected monotonic clock that only moves when a test advances it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _admitted(limiter: Any, key: str = "client", attempts: int = 200) -> int:
    """Count how many of *attempts* back-to-back requests are admitted."""
    return sum(1 for _ in range(attempts) if limiter.try_consume(key).allowed)


def test_reconfigure_credits_earned_tokens_at_the_old_rate() -> None:
    clock = _FakeClock()
    limiter = TokenBucketRateLimiter(
        requests_per_second=10.0, burst_size=10, clock=clock
    )
    assert _admitted(limiter) == 10

    clock.advance(0.5)  # earns 5 tokens at 10 requests per second
    limiter.reconfigure(requests_per_second=20.0, burst_size=20)

    # Crediting the half second at the new rate would admit 10.
    assert _admitted(limiter) == 5


def test_reconfigure_keeps_a_depleted_bucket_depleted() -> None:
    clock = _FakeClock()
    limiter = TokenBucketRateLimiter(
        requests_per_second=10.0, burst_size=10, clock=clock
    )
    assert _admitted(limiter) == 10

    limiter.reconfigure(requests_per_second=20.0, burst_size=20)
    decision = limiter.try_consume("client")

    # The bucket is not topped up to the larger burst; it refills at the new rate.
    assert decision.allowed is False
    assert decision.retry_after_seconds == pytest.approx(1 / 20)
    assert limiter.tracked_key_count == 1


def test_reconfigure_caps_a_balance_above_a_smaller_burst() -> None:
    clock = _FakeClock()
    limiter = TokenBucketRateLimiter(
        requests_per_second=20.0, burst_size=20, clock=clock
    )
    assert limiter.try_consume("client").allowed is True  # 19 of 20 tokens left

    limiter.reconfigure(requests_per_second=10.0, burst_size=10)

    assert _admitted(limiter) == 10


def test_reconfigure_leaves_other_keys_alone() -> None:
    clock = _FakeClock()
    limiter = TokenBucketRateLimiter(
        requests_per_second=10.0, burst_size=10, clock=clock
    )
    assert _admitted(limiter, "busy") == 10
    assert limiter.try_consume("quiet").allowed is True  # 9 of 10 tokens left

    limiter.reconfigure(requests_per_second=20.0, burst_size=20)

    assert _admitted(limiter, "busy") == 0
    assert _admitted(limiter, "quiet") == 9


def test_reconfigure_rejects_negative_limits() -> None:
    limiter = TokenBucketRateLimiter(requests_per_second=1.0, burst_size=1)

    with pytest.raises(ValueError, match="requests_per_second"):
        limiter.reconfigure(requests_per_second=-1.0, burst_size=1)
    with pytest.raises(ValueError, match="burst_size"):
        limiter.reconfigure(requests_per_second=1.0, burst_size=-1)


# ---------------------------------------------------------------------------
# Rate-limit backend protocol
# ---------------------------------------------------------------------------


def _throttled_request() -> Any:
    return SimpleNamespace(
        url=SimpleNamespace(path="/deidentify"),
        headers={},
        client=None,
        app=SimpleNamespace(state=SimpleNamespace(metrics=None)),
    )


def test_in_memory_limiter_satisfies_the_rate_limit_backend_protocol() -> None:
    in_memory = TokenBucketRateLimiter(requests_per_second=1.0, burst_size=1)

    assert isinstance(in_memory, RateLimitBackend)
    assert not isinstance(object(), RateLimitBackend)


def test_service_throttle_defaults_to_the_in_memory_backend() -> None:
    throttle = ServiceThrottle(
        service_runtime.ServiceThrottleConfig(rate_limit_rps=2.0, rate_limit_burst=3),
        error_response=lambda status, *_args, **_kwargs: Response(status_code=status),
    )

    assert isinstance(throttle.rate_limiter, TokenBucketRateLimiter)
    assert throttle.rate_limiter.requests_per_second == 2.0
    assert throttle.rate_limiter.burst_size == 3


def test_service_throttle_uses_an_injected_rate_limit_backend() -> None:
    class RejectingBackend:
        def __init__(self) -> None:
            self.keys: list[str] = []

        async def consume(self, key: str = GLOBAL_THROTTLE_KEY) -> RateLimitDecision:
            self.keys.append(key)
            return RateLimitDecision(allowed=False, retry_after_seconds=2.0)

    backend = RejectingBackend()
    throttle = ServiceThrottle(
        service_runtime.ServiceThrottleConfig(rate_limit_rps=1.0, rate_limit_burst=1),
        error_response=lambda status, *_args, **_kwargs: Response(status_code=status),
        rate_limit_backend=backend,
    )

    async def call_next(_request: Any) -> Response:
        raise AssertionError("a rejected request must not reach the handler")

    response = asyncio.run(throttle.dispatch(_throttled_request(), call_next))

    assert throttle.rate_limiter is backend
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "2"
    assert backend.keys == [GLOBAL_THROTTLE_KEY]


# ---------------------------------------------------------------------------
# Replica-divided mode
# ---------------------------------------------------------------------------


class _FakeReplicas:
    """Injected replica-count provider standing in for a membership view."""

    def __init__(self, count: Any) -> None:
        self.count = count

    def __call__(self) -> int:
        if isinstance(self.count, Exception):
            raise self.count
        return self.count


def _divided(
    replicas: _FakeReplicas,
    clock: _FakeClock,
    *,
    requests_per_second: float = 40.0,
    burst_size: int = 40,
) -> ReplicaDividedRateLimiter:
    return ReplicaDividedRateLimiter(
        cluster_requests_per_second=requests_per_second,
        cluster_burst_size=burst_size,
        replica_count=replicas,
        clock=clock,
    )


def test_divided_limiter_satisfies_the_rate_limit_backend_protocol() -> None:
    divided = _divided(_FakeReplicas(1), _FakeClock())

    assert isinstance(divided, RateLimitBackend)


def test_four_replicas_each_admit_a_quarter_of_the_cluster_rate() -> None:
    clock = _FakeClock()
    replicas = _FakeReplicas(4)
    cluster = [_divided(replicas, clock) for _ in range(4)]

    burst = [_admitted(limiter) for limiter in cluster]
    clock.advance(1.0)
    next_second = [_admitted(limiter) for limiter in cluster]

    assert [limiter.requests_per_second for limiter in cluster] == [10.0] * 4
    assert burst == [10, 10, 10, 10]
    assert next_second == [10, 10, 10, 10]
    assert sum(next_second) == 40


def test_share_doubles_when_the_replica_count_drops_to_two() -> None:
    clock = _FakeClock()
    replicas = _FakeReplicas(4)
    limiter = _divided(replicas, clock)
    assert _admitted(limiter) == 10

    replicas.count = 2
    limiter.refresh()
    clock.advance(1.0)

    assert _admitted(limiter) == 20
    assert limiter.replicas == 2
    assert limiter.requests_per_second == 20.0
    assert limiter.burst_size == 20


def test_idle_replica_applies_a_new_count_at_its_next_request() -> None:
    clock = _FakeClock()
    replicas = _FakeReplicas(4)
    limiter = _divided(replicas, clock)
    assert _admitted(limiter) == 10

    replicas.count = 2
    clock.advance(1.0)

    # The second that passed before the change was seen is credited at the old
    # rate; the doubled share applies from this request on.
    assert _admitted(limiter) == 10
    clock.advance(1.0)
    assert _admitted(limiter) == 20


def test_share_change_keeps_existing_buckets() -> None:
    clock = _FakeClock()
    replicas = _FakeReplicas(4)
    limiter = _divided(replicas, clock)
    assert _admitted(limiter) == 10

    replicas.count = 2
    decision = limiter.try_consume("client")

    # The drained bucket is not topped up to the larger burst; it refills at
    # the new rate of 20 requests per second.
    assert decision.allowed is False
    assert decision.retry_after_seconds == pytest.approx(1 / 20)
    assert limiter.tracked_key_count == 1


def test_tokens_earned_before_a_share_change_use_the_old_rate() -> None:
    clock = _FakeClock()
    replicas = _FakeReplicas(4)
    limiter = _divided(replicas, clock)
    assert _admitted(limiter) == 10

    clock.advance(0.5)  # earns 5 tokens at 10 requests per second
    replicas.count = 2

    # Crediting the half second at the new rate would admit 10.
    assert _admitted(limiter) == 5


def test_share_shrinks_when_replicas_join() -> None:
    clock = _FakeClock()
    replicas = _FakeReplicas(2)
    limiter = _divided(replicas, clock)
    assert limiter.try_consume("client").allowed is True  # 19 of 20 tokens left

    replicas.count = 4

    assert _admitted(limiter) == 10
    assert limiter.burst_size == 10


def test_single_replica_matches_the_in_memory_limiter() -> None:
    clock = _FakeClock()
    in_memory = TokenBucketRateLimiter(
        requests_per_second=5.0, burst_size=3, clock=clock
    )
    divided = _divided(_FakeReplicas(1), clock, requests_per_second=5.0, burst_size=3)

    expected: list[RateLimitDecision] = []
    actual: list[RateLimitDecision] = []
    for pause in (0.0, 0.0, 0.0, 0.0, 0.1, 0.3, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0):
        clock.advance(pause)
        expected.append(in_memory.try_consume("client"))
        actual.append(divided.try_consume("client"))

    assert actual == expected
    assert [decision.allowed for decision in actual].count(False) > 0
    assert (divided.requests_per_second, divided.burst_size) == (5.0, 3)


def test_burst_share_never_drops_below_one_token() -> None:
    clock = _FakeClock()
    limiter = _divided(_FakeReplicas(8), clock, requests_per_second=4.0, burst_size=2)

    assert limiter.burst_size == 1
    assert limiter.enabled is True
    assert _admitted(limiter) == 1


def test_disabled_cluster_budget_stays_disabled_in_divided_mode() -> None:
    limiter = _divided(
        _FakeReplicas(4), _FakeClock(), requests_per_second=0.0, burst_size=0
    )

    assert limiter.enabled is False
    assert _admitted(limiter, attempts=50) == 50


# Everything a provider can do other than return a positive integer.
_REPLICA_COUNT_FAULTS = [RuntimeError("membership down"), 0, -3, None, True, 4.0, "4"]


@pytest.mark.parametrize("fault", _REPLICA_COUNT_FAULTS)
def test_no_request_is_admitted_before_the_first_valid_count(fault: Any) -> None:
    clock = _FakeClock()
    limiter = _divided(_FakeReplicas(fault), clock)

    refusal = limiter.try_consume("client")
    clock.advance(60.0)

    # Refused, not given the whole budget of 40, however long the fault lasts.
    assert refusal == RateLimitDecision(allowed=False, retry_after_seconds=1.0)
    assert _admitted(limiter) == 0
    assert limiter.enabled is True
    assert limiter.replicas is None
    assert (limiter.requests_per_second, limiter.burst_size) == (0.0, 0)
    # One read when it was built, one for the refusal, and 200 more.
    assert limiter.replica_count_failures == 202


def test_first_valid_count_after_a_failed_start_sets_the_share() -> None:
    replicas = _FakeReplicas(RuntimeError("membership down"))
    limiter = _divided(replicas, _FakeClock())
    assert _admitted(limiter, attempts=5) == 0

    replicas.count = 4

    # The next request reads the count and gets this replica's share, not 40.
    assert _admitted(limiter) == 10
    assert limiter.replicas == 4
    assert limiter.requests_per_second == 10.0


def test_async_consume_is_refused_before_the_first_valid_count() -> None:
    replicas = _FakeReplicas(None)
    limiter = _divided(replicas, _FakeClock())

    refusal = asyncio.run(limiter.consume("client"))
    replicas.count = 4
    admitted = asyncio.run(limiter.consume("client"))

    assert refusal == RateLimitDecision(allowed=False, retry_after_seconds=1.0)
    assert admitted.allowed is True


# Either one at zero turns limiting off, even when the other is positive.
_ZERO_SETTINGS = [(0.0, 40), (40.0, 0), (0.0, 0)]


@pytest.mark.parametrize(("requests_per_second", "burst_size"), _ZERO_SETTINGS)
@pytest.mark.parametrize("fault", _REPLICA_COUNT_FAULTS)
def test_zero_rate_or_burst_needs_no_replica_count(
    fault: Any, requests_per_second: float, burst_size: int
) -> None:
    limiter = _divided(
        _FakeReplicas(fault),
        _FakeClock(),
        requests_per_second=requests_per_second,
        burst_size=burst_size,
    )

    # There is no limit to divide, so an unknown count refuses nothing.
    assert limiter.enabled is False
    assert limiter.replicas is None
    assert _admitted(limiter, attempts=50) == 50
    assert asyncio.run(limiter.consume("client")).allowed is True


@pytest.mark.parametrize(("requests_per_second", "burst_size"), _ZERO_SETTINGS)
@pytest.mark.parametrize("fault", _REPLICA_COUNT_FAULTS)
def test_zero_rate_or_burst_stays_disabled_after_a_later_fault(
    fault: Any, requests_per_second: float, burst_size: int
) -> None:
    replicas = _FakeReplicas(4)
    limiter = _divided(
        replicas,
        _FakeClock(),
        requests_per_second=requests_per_second,
        burst_size=burst_size,
    )
    assert _admitted(limiter, attempts=50) == 50

    replicas.count = fault

    assert limiter.enabled is False
    assert _admitted(limiter, attempts=50) == 50


@pytest.mark.parametrize("fault", _REPLICA_COUNT_FAULTS)
def test_replica_count_fault_after_start_keeps_the_last_share(fault: Any) -> None:
    clock = _FakeClock()
    replicas = _FakeReplicas(4)
    limiter = _divided(replicas, clock)
    assert _admitted(limiter) == 10
    assert limiter.replica_count_failures == 0

    replicas.count = fault
    clock.advance(1.0)

    # Limiting continues at the last known share instead of turning off.
    assert _admitted(limiter) == 10
    assert limiter.replicas == 4
    assert limiter.replica_count_failures == 200


def test_share_follows_the_count_again_after_a_later_fault() -> None:
    clock = _FakeClock()
    replicas = _FakeReplicas(4)
    limiter = _divided(replicas, clock)
    replicas.count = RuntimeError("membership down")
    assert _admitted(limiter) == 10
    failures = limiter.replica_count_failures

    replicas.count = 2
    limiter.refresh()
    clock.advance(1.0)

    assert _admitted(limiter) == 20
    assert limiter.replicas == 2
    assert limiter.replica_count_failures == failures


def test_stale_count_can_admit_more_than_the_cluster_budget() -> None:
    clock = _FakeClock()
    early = _FakeReplicas(2)
    first_two = [_divided(early, clock) for _ in range(2)]
    early.count = RuntimeError("membership down")
    # Two more replicas join, and only they can read the new count.
    late_two = [_divided(_FakeReplicas(4), clock) for _ in range(2)]

    # Documented limit: 20 + 20 + 10 + 10 for a cluster burst of 40.
    assert [_admitted(limiter) for limiter in first_two + late_two] == [20, 20, 10, 10]


def test_burst_floor_can_add_up_to_more_than_the_cluster_burst() -> None:
    clock = _FakeClock()
    replicas = _FakeReplicas(8)
    cluster = [
        _divided(replicas, clock, requests_per_second=4.0, burst_size=2)
        for _ in range(8)
    ]

    # Documented limit: one token each for a cluster burst of 2.
    assert [_admitted(limiter) for limiter in cluster] == [1] * 8


def test_divided_limiter_async_consume_uses_the_same_share() -> None:
    clock = _FakeClock()
    limiter = _divided(_FakeReplicas(4), clock)

    async def scenario() -> list[bool]:
        return [(await limiter.consume("client")).allowed for _ in range(11)]

    assert asyncio.run(scenario()) == [True] * 10 + [False]


def test_divided_limiter_rejects_a_negative_cluster_budget() -> None:
    replicas = _FakeReplicas(2)

    with pytest.raises(ValueError, match="cluster_requests_per_second"):
        ReplicaDividedRateLimiter(
            cluster_requests_per_second=-1.0,
            cluster_burst_size=1,
            replica_count=replicas,
        )
    with pytest.raises(ValueError, match="cluster_burst_size"):
        ReplicaDividedRateLimiter(
            cluster_requests_per_second=1.0,
            cluster_burst_size=-1,
            replica_count=replicas,
        )


def test_service_throttle_refuses_until_the_replica_count_is_known() -> None:
    replicas = _FakeReplicas(RuntimeError("membership down"))
    config = service_runtime.ServiceThrottleConfig(
        rate_limit_rps=4.0, rate_limit_burst=4
    )
    throttle = ServiceThrottle(
        config,
        error_response=lambda status, *_args, **_kwargs: Response(status_code=status),
        rate_limit_backend=ReplicaDividedRateLimiter(
            cluster_requests_per_second=config.rate_limit_rps,
            cluster_burst_size=config.rate_limit_burst,
            replica_count=replicas,
            clock=_FakeClock(),
        ),
    )
    handled = []

    async def call_next(request: Any) -> Response:
        handled.append(request)
        return Response(status_code=200)

    async def scenario() -> tuple[Response, Response]:
        before = await throttle.dispatch(_throttled_request(), call_next)
        assert handled == []
        replicas.count = 2
        return before, await throttle.dispatch(_throttled_request(), call_next)

    before, after = asyncio.run(scenario())

    assert before.status_code == 429
    assert before.headers["Retry-After"] == "1"
    assert after.status_code == 200
    assert len(handled) == 1


def test_service_throttle_shares_one_cluster_budget_across_replicas() -> None:
    clock = _FakeClock()
    replicas = _FakeReplicas(2)
    config = service_runtime.ServiceThrottleConfig(
        rate_limit_rps=4.0, rate_limit_burst=4
    )
    cluster = [
        ServiceThrottle(
            config,
            error_response=lambda status, *_args, **_kwargs: Response(
                status_code=status
            ),
            rate_limit_backend=ReplicaDividedRateLimiter(
                cluster_requests_per_second=config.rate_limit_rps,
                cluster_burst_size=config.rate_limit_burst,
                replica_count=replicas,
                clock=clock,
            ),
        )
        for _ in range(2)
    ]

    async def call_next(_request: Any) -> Response:
        return Response(status_code=200)

    async def scenario() -> list[int]:
        statuses = []
        for throttle in cluster:
            for _ in range(3):
                response = await throttle.dispatch(_throttled_request(), call_next)
                statuses.append(response.status_code)
        return statuses

    # Each replica admits its share of two, so the cluster admits four in total.
    assert asyncio.run(scenario()) == [200, 200, 429, 200, 200, 429]
