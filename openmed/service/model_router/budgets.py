"""Enforce per-route request and token budgets with deny on exhaustion.

The service already throttles and limits by principal
(:mod:`openmed.service.throttle`, :mod:`openmed.service.limits`); nothing
capped how much one model route may send to its provider. A route may carry a
:class:`~openmed.service.model_router.routes.RouteBudget` with caps for
requests, redacted input characters and upstream-reported tokens per window.

:class:`RouteBudgetLedger` keeps the counters in process. Windows are fixed
slices of ``window_seconds`` on an injected clock (``time.monotonic`` by
default), so tests advance a fake clock instead of sleeping. A surface calls:

1. :meth:`RouteBudgetLedger.admit` with an allowed route decision and the
   redacted input size, before calling the provider. It returns the same
   decision when the call fits, and otherwise a deny decision with
   ``budget_exceeded``, so the provider is never called;
2. :meth:`RouteBudgetLedger.record_usage` with the tokens the upstream
   reported, after the call.

Every denial emits a value-free :class:`BudgetEvent` (route id, dimension,
limit, used and requested counts) to the optional event sink and the
``openmed.service.model_router.budgets`` logger. Principal throttling is
unchanged; budgets shared across replicas are later scale-out work.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, Optional

from openmed.service.model_router.routes import (
    RouteBudget,
    RouteDecision,
    RouteOutcome,
    RouteTable,
)

BUDGET_EVENT_KINDS: Final = frozenset({"denied"})
"""Kinds of :class:`BudgetEvent`."""

_LOGGER = logging.getLogger(__name__)

Clock = Callable[[], float]
"""Returns the current time in seconds; only differences and windows matter."""


class BudgetDimension(str, Enum):
    """What a route budget counts."""

    REQUESTS = "requests"
    INPUT_CHARS = "input_chars"
    TOKENS = "tokens"


@dataclass(frozen=True)
class BudgetEvent:
    """A value-free record of one budget decision.

    Attributes:
        kind: ``denied``.
        route_id: Route whose budget decided.
        dimension: Budget dimension that was exhausted.
        limit: The route's cap for that dimension.
        used: Amount already used in the current window.
        requested: Amount the denied call asked for (``1`` request, its input
            characters, or ``0`` tokens because tokens are counted after a
            call).
    """

    kind: str
    route_id: str
    dimension: BudgetDimension
    limit: int
    used: int
    requested: int

    def to_safe_dict(self) -> dict[str, Any]:
        """Return the event as a JSON-ready mapping of counts and ids."""

        return {
            "kind": self.kind,
            "route_id": self.route_id,
            "dimension": self.dimension.value,
            "limit": self.limit,
            "used": self.used,
            "requested": self.requested,
        }


@dataclass(frozen=True)
class BudgetUsage:
    """A route's usage in the current window.

    Attributes:
        route_id: Route id.
        requests: Admitted requests.
        input_chars: Admitted redacted input characters.
        tokens: Recorded upstream-reported tokens.
    """

    route_id: str
    requests: int = 0
    input_chars: int = 0
    tokens: int = 0


@dataclass
class _Counters:
    window: int
    requests: int = 0
    input_chars: int = 0
    tokens: int = 0


class RouteBudgetLedger:
    """In-process per-route budget counters on an injected clock.

    Args:
        table: Route table whose routes may carry budgets.
        clock: Returns the current time in seconds; ``time.monotonic`` by
            default. Inject a fake clock in tests.
        on_event: Optional callable that receives each :class:`BudgetEvent`.
            Its failures are logged value-free and never change a decision.

    Raises:
        TypeError: If ``table`` is not a :class:`RouteTable` or ``clock`` or
            ``on_event`` is not callable.
    """

    def __init__(
        self,
        table: RouteTable,
        *,
        clock: Clock = time.monotonic,
        on_event: Optional[Callable[[BudgetEvent], None]] = None,
    ) -> None:
        if not isinstance(table, RouteTable):
            raise TypeError("table must be a RouteTable")
        if not callable(clock):
            raise TypeError("clock must be callable")
        if on_event is not None and not callable(on_event):
            raise TypeError("on_event must be callable")
        self._table = table
        self._clock = clock
        self._on_event = on_event
        self._lock = threading.Lock()
        self._counters: dict[str, _Counters] = {}

    @property
    def table(self) -> RouteTable:
        """Return the route table the ledger enforces."""

        return self._table

    def admit(self, decision: RouteDecision, *, input_chars: int) -> RouteDecision:
        """Count one call against its route budget, or deny it.

        Call this before the provider. Admission never raises.

        Args:
            decision: Route decision from :attr:`table`.
            input_chars: Redacted input characters the provider would receive.

        Returns:
            ``decision`` unchanged when it is a denial, its route has no
            budget, or the call fits (the call is then counted). Otherwise a
            deny decision on the same route with ``budget_exceeded``, or
            ``invalid_context`` for a decision from another table or an
            input size that is not a non-negative integer.
        """

        if not isinstance(decision, RouteDecision) or not decision.allowed:
            return decision
        if decision.table_digest != self._table.digest:
            return self._deny(decision, "invalid_context")
        route = self._table.route(decision.route_id)
        if route is None:
            return self._deny(decision, "invalid_context")
        budget = route.budget
        if budget is None:
            return decision
        if not _is_count(input_chars):
            return self._deny(decision, "invalid_context")
        with self._lock:
            counters = self._current(route.route_id, budget)
            event = _exhausted(route.route_id, budget, counters, input_chars)
            if event is None:
                counters.requests += 1
                counters.input_chars += input_chars
        if event is None:
            return decision
        self._emit(event)
        return self._deny(decision, "budget_exceeded")

    def record_usage(self, decision: RouteDecision, *, tokens: Optional[int]) -> None:
        """Add upstream-reported tokens to the route's current window.

        Args:
            decision: The allowed decision the call was admitted with.
            tokens: Tokens the upstream reported, or ``None`` when it reported
                none.

        Raises:
            ValueError: If ``tokens`` is not ``None`` or a non-negative
                integer.
        """

        if tokens is None:
            return
        if not _is_count(tokens):
            raise ValueError("tokens must be a non-negative integer")
        if (
            not isinstance(decision, RouteDecision)
            or not decision.allowed
            or decision.table_digest != self._table.digest
        ):
            return
        route = self._table.route(decision.route_id)
        if route is None or route.budget is None:
            return
        with self._lock:
            self._current(route.route_id, route.budget).tokens += tokens

    def usage(self, route_id: str) -> BudgetUsage:
        """Return a route's usage in the current window.

        Args:
            route_id: Route id.

        Returns:
            The counts; all zero for a route without a budget or without
            calls in the current window.
        """

        route = self._table.route(route_id)
        if route is None or route.budget is None:
            return BudgetUsage(route_id=str(route_id))
        with self._lock:
            counters = self._current(route.route_id, route.budget)
            return BudgetUsage(
                route_id=route.route_id,
                requests=counters.requests,
                input_chars=counters.input_chars,
                tokens=counters.tokens,
            )

    def _current(self, route_id: str, budget: RouteBudget) -> _Counters:
        window = _window(self._clock, budget.window_seconds)
        counters = self._counters.get(route_id)
        if counters is None or counters.window != window:
            counters = _Counters(window=window)
            self._counters[route_id] = counters
        return counters

    def _deny(self, decision: RouteDecision, reason_code: str) -> RouteDecision:
        return RouteDecision(
            outcome=RouteOutcome.DENY,
            reason_code=reason_code,
            table_digest=decision.table_digest,
            route_id=decision.route_id,
        )

    def _emit(self, event: BudgetEvent) -> None:
        _LOGGER.warning(
            "route budget exceeded (route_id=%s, dimension=%s, limit=%d, used=%d, "
            "requested=%d)",
            event.route_id,
            event.dimension.value,
            event.limit,
            event.used,
            event.requested,
        )
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception as error:
            _LOGGER.warning(
                "route budget event not delivered (route_id=%s, error_type=%s)",
                event.route_id,
                type(error).__name__,
            )


def _exhausted(
    route_id: str, budget: RouteBudget, counters: _Counters, input_chars: int
) -> Optional[BudgetEvent]:
    checks = (
        (BudgetDimension.REQUESTS, budget.max_requests, counters.requests, 1),
        (
            BudgetDimension.INPUT_CHARS,
            budget.max_input_chars,
            counters.input_chars,
            input_chars,
        ),
        # Tokens are reported after a call, so the route closes once the
        # recorded tokens reach the cap.
        (BudgetDimension.TOKENS, budget.max_tokens, counters.tokens, 0),
    )
    for dimension, limit, used, requested in checks:
        if limit is None:
            continue
        over = used >= limit if dimension is BudgetDimension.TOKENS else False
        if over or used + requested > limit:
            return BudgetEvent(
                kind="denied",
                route_id=route_id,
                dimension=dimension,
                limit=limit,
                used=used,
                requested=requested,
            )
    return None


def _window(clock: Clock, window_seconds: float) -> int:
    try:
        value = float(clock())
    except Exception:
        value = math.nan
    if not math.isfinite(value):
        # A broken clock collapses every call into one window, which only
        # makes the budget stricter.
        return 0
    return math.floor(value / window_seconds)


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


__all__ = [
    "BUDGET_EVENT_KINDS",
    "BudgetDimension",
    "BudgetEvent",
    "BudgetUsage",
    "Clock",
    "RouteBudgetLedger",
]
