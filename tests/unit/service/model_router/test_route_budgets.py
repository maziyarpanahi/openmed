"""Enforce per-route request and token budgets with deny on exhaustion."""

from __future__ import annotations

import json
import logging
import math
import threading
from typing import Any, Optional

import pytest

from openmed.service.model_router import (
    BUDGET_EVENT_KINDS,
    ROUTE_DECISION_REASON_CODES,
    ROUTE_TABLE_REASON_CODES,
    BudgetDimension,
    BudgetEvent,
    BudgetUsage,
    ModelRoute,
    ModelRouteError,
    ProviderRegistry,
    ProviderSpec,
    RouteBudget,
    RouteBudgetLedger,
    RouteContext,
    RouteDecision,
    RouteOutcome,
    RouteTable,
)

SENTINEL = "SENTINEL-Jane-Roe-MRN-000123"
ENDPOINT = "http://127.0.0.1:8081/v1/chat/completions"

PROVIDERS = [
    {
        "provider_id": "local-summarizer",
        "api_shape": "openmed_local",
        "egress_class": "local_only",
    },
    {
        "provider_id": "loopback-chat",
        "api_shape": "openai_chat",
        "egress_class": "loopback",
        "endpoint": ENDPOINT,
    },
]


class FakeClock:
    """A clock the test advances by hand; nothing sleeps."""

    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class SpyProvider:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, provider: ProviderSpec, request: str) -> dict[str, Any]:
        self.calls += 1
        return {"text": "ok", "usage": {"total_tokens": 40}}


def _route(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "route_id": "proxy-summaries",
        "surface": "proxy",
        "tasks": ["summarize"],
        "models": ["summarizer"],
        "providers": ["loopback-chat"],
        "data_class": "redacted_text",
    }
    values.update(overrides)
    return values


def _table(*routes: dict[str, Any]) -> RouteTable:
    return RouteTable.from_mapping({"providers": PROVIDERS, "routes": list(routes)})


def _budgeted(**budget: Any) -> RouteTable:
    return _table(_route(budget={"window_seconds": 60, **budget}))


def _context(model: str = "summarizer") -> RouteContext:
    return RouteContext(
        surface="proxy", task="summarize", model=model, data_class="redacted_text"
    )


def _serve(
    table: RouteTable,
    ledger: RouteBudgetLedger,
    provider: SpyProvider,
    *,
    text: str = "redacted text",
    model: str = "summarizer",
) -> RouteDecision:
    """A minimal surface: resolve, admit, call, record usage."""

    decision = ledger.admit(table.resolve(_context(model)), input_chars=len(text))
    if not decision.allowed:
        return decision
    response = provider(table.provider(decision.provider_id), text)
    ledger.record_usage(decision, tokens=response["usage"]["total_tokens"])
    return decision


# -- table configuration ------------------------------------------------------


def test_route_budget_round_trips_and_changes_the_digest() -> None:
    plain = _table(_route())
    budgeted = _budgeted(max_requests=3, max_tokens=100)
    route = budgeted.routes[0]

    assert route.budget == RouteBudget(60.0, max_requests=3, max_tokens=100)
    assert route.to_safe_dict()["budget"] == {
        "window_seconds": 60.0,
        "max_requests": 3,
        "max_input_chars": None,
        "max_tokens": 100,
    }
    assert "budget" not in plain.routes[0].to_safe_dict()
    assert budgeted.digest != plain.digest
    assert _budgeted(max_requests=4, max_tokens=100).digest != budgeted.digest
    assert (
        RouteTable(
            ProviderRegistry.from_declarations(PROVIDERS),
            [ModelRoute.from_mapping(_route())],
        ).digest
        == plain.digest
    )


def test_resolution_ignores_the_budget() -> None:
    decision = _budgeted(max_requests=1).resolve(_context())

    assert decision.allowed
    assert decision.reason_code == "route_matched"


@pytest.mark.parametrize(
    ("budget", "reason_code"),
    [
        ({"max_requests": 1}, "invalid_value"),
        ({"window_seconds": 0, "max_requests": 1}, "invalid_value"),
        ({"window_seconds": -5, "max_requests": 1}, "invalid_value"),
        ({"window_seconds": math.inf, "max_requests": 1}, "invalid_budget"),
        ({"window_seconds": math.nan, "max_requests": 1}, "invalid_budget"),
        ({"window_seconds": True, "max_requests": 1}, "invalid_type"),
        ({"window_seconds": "60", "max_requests": 1}, "invalid_type"),
        ({"window_seconds": 60}, "invalid_value"),
        ({"window_seconds": 60, "max_requests": 0}, "invalid_value"),
        ({"window_seconds": 60, "max_requests": 1.5}, "invalid_type"),
        ({"window_seconds": 60, "max_requests": 1.0}, "invalid_budget"),
        ({"window_seconds": 60, "max_tokens": True}, "invalid_type"),
        ({"window_seconds": 60, "max_input_chars": -1}, "invalid_value"),
        ({"window_seconds": 60, "max_requests": 1, "burst": 2}, "unknown_field"),
        ("60/min", "invalid_type"),
    ],
    ids=[
        "no-window",
        "zero-window",
        "negative-window",
        "infinite-window",
        "nan-window",
        "bool-window",
        "string-window",
        "no-cap",
        "zero-cap",
        "float-cap",
        "integral-float-cap",
        "bool-cap",
        "negative-cap",
        "unknown-field",
        "string",
    ],
)
def test_malformed_budgets_fail_table_validation(budget: Any, reason_code: str) -> None:
    # The route-table schema refuses most values with a JSON pointer; the
    # budget itself catches what JSON Schema lets through (inf, NaN, 1.0).
    with pytest.raises(ModelRouteError) as excinfo:
        _table(_route(budget=budget))

    assert excinfo.value.reason_code == reason_code
    assert excinfo.value.reason_code in ROUTE_TABLE_REASON_CODES
    assert excinfo.value.pointer.startswith("/routes/0/budget")


@pytest.mark.parametrize(
    "budget",
    [
        {"max_requests": 1},
        {"window_seconds": 0, "max_requests": 1},
        {"window_seconds": math.inf, "max_requests": 1},
        {"window_seconds": True, "max_requests": 1},
        {"window_seconds": 60},
        {"window_seconds": 60, "max_requests": 1.0},
        {"window_seconds": 60, "max_tokens": True},
        {"window_seconds": 60, "max_requests": 1, "burst": 2},
        "60/min",
    ],
    ids=repr,
)
def test_route_budget_validates_on_its_own(budget: Any) -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        RouteBudget.from_mapping(budget)

    assert excinfo.value.reason_code == "invalid_budget"


def test_budget_is_part_of_the_route_table_file_format() -> None:
    table = RouteTable.from_toml(
        """
[[providers]]
provider_id = "loopback-chat"
api_shape = "openai_chat"
egress_class = "loopback"
endpoint = "http://127.0.0.1:8081/v1/chat/completions"

[[routes]]
route_id = "proxy-summaries"
surface = "proxy"
tasks = ["summarize"]
models = ["summarizer"]
providers = ["loopback-chat"]
data_class = "redacted_text"
budget = { window_seconds = 60, max_requests = 600, max_tokens = 400000 }
"""
    )

    assert table.routes[0].budget == RouteBudget(
        60.0, max_requests=600, max_tokens=400_000
    )


def test_model_route_refuses_a_non_budget_object() -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        ModelRoute(
            route_id="proxy-summaries",
            surface="proxy",
            tasks=("summarize",),
            models=("summarizer",),
            providers=("loopback-chat",),
            data_class="redacted_text",
            budget={"window_seconds": 60, "max_requests": 1},  # type: ignore[arg-type]
        )

    assert excinfo.value.reason_code == "invalid_budget"


# -- requests -----------------------------------------------------------------


def test_request_after_the_limit_is_denied_and_the_provider_is_not_called() -> None:
    table = _budgeted(max_requests=3)
    provider = SpyProvider()
    ledger = RouteBudgetLedger(table, clock=FakeClock())

    allowed = [_serve(table, ledger, provider) for _ in range(3)]
    denied = _serve(table, ledger, provider)

    assert all(decision.allowed for decision in allowed)
    assert provider.calls == 3
    assert denied.outcome is RouteOutcome.DENY
    assert denied.reason_code == "budget_exceeded"
    assert denied.reason_code in ROUTE_DECISION_REASON_CODES
    assert denied.route_id == "proxy-summaries"
    assert denied.provider_id is None and denied.egress_class is None
    assert denied.table_digest == table.digest
    assert ledger.usage("proxy-summaries") == BudgetUsage(
        route_id="proxy-summaries", requests=3, input_chars=39, tokens=120
    )


def test_windows_reset_under_the_injected_clock_without_sleeping() -> None:
    table = _budgeted(max_requests=2)
    clock = FakeClock(now=120.0)
    provider = SpyProvider()
    ledger = RouteBudgetLedger(table, clock=clock)

    first_window = [_serve(table, ledger, provider).allowed for _ in range(3)]
    clock.advance(59.0)
    still_first = _serve(table, ledger, provider).allowed
    clock.advance(1.0)
    second_window = [_serve(table, ledger, provider).allowed for _ in range(3)]
    clock.advance(600.0)
    later_window = _serve(table, ledger, provider).allowed

    assert first_window == [True, True, False]
    assert still_first is False
    assert second_window == [True, True, False]
    assert later_window is True
    assert provider.calls == 5


def test_route_without_budget_and_denied_decisions_pass_through() -> None:
    table = _table(
        _route(),
        _route(
            route_id="budgeted",
            models=["capped"],
            budget={"window_seconds": 60, "max_requests": 1},
        ),
    )
    ledger = RouteBudgetLedger(table, clock=FakeClock())
    plain = table.resolve(_context())
    denied = table.resolve(_context(model="unrouted"))

    assert all(ledger.admit(plain, input_chars=10) is plain for _ in range(50))
    assert ledger.admit(denied, input_chars=10) is denied
    assert ledger.usage("proxy-summaries") == BudgetUsage(route_id="proxy-summaries")
    assert ledger.usage("missing-route") == BudgetUsage(route_id="missing-route")


def test_routes_have_independent_counters() -> None:
    table = _table(
        _route(budget={"window_seconds": 60, "max_requests": 1}),
        _route(
            route_id="other-route",
            models=["other"],
            budget={"window_seconds": 60, "max_requests": 1},
        ),
    )
    provider = SpyProvider()
    ledger = RouteBudgetLedger(table, clock=FakeClock())

    assert _serve(table, ledger, provider).allowed
    assert not _serve(table, ledger, provider).allowed
    assert _serve(table, ledger, provider, model="other").allowed
    assert provider.calls == 2


# -- input characters and tokens ----------------------------------------------


def test_input_character_budget() -> None:
    table = _budgeted(max_input_chars=100)
    provider = SpyProvider()
    ledger = RouteBudgetLedger(table, clock=FakeClock())

    assert _serve(table, ledger, provider, text="x" * 60).allowed
    assert not _serve(table, ledger, provider, text="x" * 41).allowed
    assert _serve(table, ledger, provider, text="x" * 40).allowed
    assert not _serve(table, ledger, provider, text="x").allowed
    assert provider.calls == 2
    assert ledger.usage("proxy-summaries").input_chars == 100


def test_oversized_single_request_is_denied_in_a_fresh_window() -> None:
    table = _budgeted(max_input_chars=10)
    provider = SpyProvider()
    ledger = RouteBudgetLedger(table, clock=FakeClock())

    decision = _serve(table, ledger, provider, text="x" * 11)

    assert decision.reason_code == "budget_exceeded"
    assert provider.calls == 0
    assert ledger.usage("proxy-summaries").requests == 0


def test_token_budget_closes_the_route_once_reported_usage_reaches_the_cap() -> None:
    table = _budgeted(max_tokens=100)
    clock = FakeClock()
    provider = SpyProvider()
    ledger = RouteBudgetLedger(table, clock=clock)

    results = [_serve(table, ledger, provider).allowed for _ in range(4)]
    clock.advance(60)
    reset = _serve(table, ledger, provider).allowed

    # 40 tokens per call: 0, 40 and 80 are under the cap; 120 is not.
    assert results == [True, True, True, False]
    assert reset is True
    assert provider.calls == 4


def test_record_usage_validates_and_ignores_irrelevant_decisions() -> None:
    table = _budgeted(max_tokens=10)
    other = _budgeted(max_tokens=10, max_requests=5)
    ledger = RouteBudgetLedger(table, clock=FakeClock())
    decision = table.resolve(_context())

    ledger.record_usage(decision, tokens=None)
    ledger.record_usage(table.resolve(_context(model="unrouted")), tokens=50)
    ledger.record_usage(other.resolve(_context()), tokens=50)
    for bad in (-1, 1.5, True, "10"):
        with pytest.raises(ValueError):
            ledger.record_usage(decision, tokens=bad)  # type: ignore[arg-type]

    assert ledger.usage("proxy-summaries").tokens == 0
    ledger.record_usage(decision, tokens=10)
    assert ledger.admit(decision, input_chars=1).reason_code == "budget_exceeded"


@pytest.mark.parametrize("input_chars", [-1, 1.5, True, None, "10"], ids=repr)
def test_invalid_input_size_is_denied_without_counting(input_chars: Any) -> None:
    table = _budgeted(max_requests=5)
    ledger = RouteBudgetLedger(table, clock=FakeClock())

    decision = ledger.admit(table.resolve(_context()), input_chars=input_chars)

    assert decision.reason_code == "invalid_context"
    assert ledger.usage("proxy-summaries").requests == 0


def test_decision_from_another_table_is_denied() -> None:
    table = _budgeted(max_requests=5)
    other = _budgeted(max_requests=6)
    ledger = RouteBudgetLedger(table, clock=FakeClock())

    decision = ledger.admit(other.resolve(_context()), input_chars=1)
    unknown_route = ledger.admit(
        RouteDecision(
            outcome=RouteOutcome.ALLOW,
            reason_code="route_matched",
            table_digest=table.digest,
            route_id="missing-route",
            provider_id="loopback-chat",
        ),
        input_chars=1,
    )

    assert decision.reason_code == unknown_route.reason_code == "invalid_context"
    assert decision.allowed is unknown_route.allowed is False


def test_broken_clock_collapses_windows_and_never_raises() -> None:
    def broken() -> float:
        raise RuntimeError("clock unavailable")

    table = _budgeted(max_requests=1)
    for clock in (broken, lambda: math.nan, lambda: "noon"):
        ledger = RouteBudgetLedger(table, clock=clock)  # type: ignore[arg-type]
        assert ledger.admit(table.resolve(_context()), input_chars=1).allowed
        assert not ledger.admit(table.resolve(_context()), input_chars=1).allowed


# -- events -------------------------------------------------------------------


def test_budget_events_contain_counts_and_route_ids_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _budgeted(max_requests=1, max_input_chars=1_000)
    events: list[BudgetEvent] = []
    ledger = RouteBudgetLedger(table, clock=FakeClock(), on_event=events.append)
    provider = SpyProvider()

    with caplog.at_level(logging.DEBUG):
        _serve(table, ledger, provider, text=SENTINEL)
        denied = _serve(table, ledger, provider, text=SENTINEL)

    assert denied.reason_code == "budget_exceeded"
    (event,) = events
    assert event.to_safe_dict() == {
        "kind": "denied",
        "route_id": "proxy-summaries",
        "dimension": "requests",
        "limit": 1,
        "used": 1,
        "requested": 1,
    }
    assert event.kind in BUDGET_EVENT_KINDS
    assert event.dimension is BudgetDimension.REQUESTS
    assert all(
        isinstance(value, int) and not isinstance(value, bool)
        for key, value in event.to_safe_dict().items()
        if key not in {"kind", "route_id", "dimension"}
    )
    rendered = repr(event) + json.dumps(event.to_safe_dict()) + caplog.text
    rendered += json.dumps(denied.to_safe_dict())
    for secret in (SENTINEL, ENDPOINT, "127.0.0.1", 'summarizer"', 'summarize"'):
        assert secret not in rendered
    assert "route budget exceeded (route_id=proxy-summaries" in caplog.text


def test_event_sink_failure_never_changes_the_decision(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(event: BudgetEvent) -> None:
        raise OSError(SENTINEL)

    table = _budgeted(max_requests=1)
    ledger = RouteBudgetLedger(table, clock=FakeClock(), on_event=broken)
    decision = table.resolve(_context())

    with caplog.at_level(logging.WARNING):
        ledger.admit(decision, input_chars=1)
        denied = ledger.admit(decision, input_chars=1)

    assert denied.reason_code == "budget_exceeded"
    assert "route budget event not delivered" in caplog.text
    assert SENTINEL not in caplog.text


# -- concurrency and construction --------------------------------------------


def test_concurrent_admissions_never_exceed_the_cap() -> None:
    table = _budgeted(max_requests=25)
    ledger = RouteBudgetLedger(table, clock=FakeClock())
    decision = table.resolve(_context())
    start = threading.Barrier(8)
    admitted: list[bool] = []
    lock = threading.Lock()

    def worker() -> None:
        start.wait()
        for _ in range(20):
            result = ledger.admit(decision, input_chars=1).allowed
            with lock:
                admitted.append(result)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(admitted) == 160
    assert admitted.count(True) == 25
    assert ledger.usage("proxy-summaries").requests == 25


def test_ledger_rejects_bad_arguments() -> None:
    table = _budgeted(max_requests=1)

    with pytest.raises(TypeError):
        RouteBudgetLedger({"routes": []})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        RouteBudgetLedger(table, clock=60)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        RouteBudgetLedger(table, on_event="log")  # type: ignore[arg-type]
    assert RouteBudgetLedger(table).table is table


def test_non_decision_passes_through_unchanged() -> None:
    ledger = RouteBudgetLedger(_budgeted(max_requests=1), clock=FakeClock())
    value: Optional[Any] = {"outcome": "allow"}

    assert ledger.admit(value, input_chars=1) is value  # type: ignore[arg-type]
