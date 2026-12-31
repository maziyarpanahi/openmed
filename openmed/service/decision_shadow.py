"""Shadow a sampled share of local decision traffic off the response path.

The service decides every request with its configured backend and returns
that result. When ``OPENMED_SERVICE_DECISION_SHADOW_SAMPLE_RATE`` is above 0, a
keyed hash of each request id selects a stable share of requests, and the
selected request and its already-returned result go onto a bounded queue. One
background worker scores the challenger through
:class:`openmed.structured.decision_shadow.ShadowDecisionRunner`. A full queue
drops the work and counts it instead of slowing the response.

Only counts leave this module: ``sampled``, ``agreed``, ``disagreed``,
``challenger_failures`` and ``dropped``. Paired records go to an optional
in-process sink; nothing is logged, persisted or sent anywhere. Verdicts and
promotion stay offline.
"""

from __future__ import annotations

import contextvars
import hashlib
import hmac
import math
import os
import queue
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from openmed.structured.decision import DecisionBackend, DecisionRequest, DecisionResult
from openmed.structured.decision_shadow import (
    DecisionShadowOutcome,
    ShadowDecisionRunner,
    ShadowSink,
)

DECISION_SHADOW_SAMPLE_RATE_ENV_VAR: Final = (
    "OPENMED_SERVICE_DECISION_SHADOW_SAMPLE_RATE"
)
DECISION_SHADOW_QUEUE_SIZE_ENV_VAR: Final = "OPENMED_SERVICE_DECISION_SHADOW_QUEUE_SIZE"
DEFAULT_DECISION_SHADOW_QUEUE_SIZE: Final = 32
MAX_DECISION_SHADOW_QUEUE_SIZE: Final = 1024
DECISION_SHADOW_EVENTS: Final = (
    "sampled",
    "agreed",
    "disagreed",
    "challenger_failures",
    "dropped",
)
_REQUEST_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_MIN_KEY_BYTES: Final = 16
_STOP: Final = object()
_FAILURE_OUTCOMES: Final = frozenset(
    {
        DecisionShadowOutcome.CHALLENGER_FAILED,
        DecisionShadowOutcome.CHALLENGER_TIMEOUT,
        DecisionShadowOutcome.CHALLENGER_ERROR,
    }
)

ChallengerFactory = Callable[[], DecisionBackend]


def parse_decision_shadow_sample_rate(raw_value: str | None) -> float:
    """Parse the share of decision requests scored in shadow.

    Args:
        raw_value: Raw ``OPENMED_SERVICE_DECISION_SHADOW_SAMPLE_RATE`` value.

    Returns:
        A finite fraction from 0 to 1. Unset or blank disables shadowing.

    Raises:
        ValueError: If the value is not a number from 0 to 1. The message
            names the variable and never repeats the value.
    """

    if raw_value is None or not raw_value.strip():
        return 0.0
    try:
        parsed = float(raw_value)
    except ValueError:
        parsed = math.nan
    if not math.isfinite(parsed) or not 0 <= parsed <= 1:
        raise ValueError(
            f"{DECISION_SHADOW_SAMPLE_RATE_ENV_VAR} must be a number from 0 to 1"
        )
    return parsed


def parse_decision_shadow_queue_size(raw_value: str | None) -> int:
    """Parse the bound on queued shadow decisions.

    Args:
        raw_value: Raw ``OPENMED_SERVICE_DECISION_SHADOW_QUEUE_SIZE`` value.

    Returns:
        An integer from 1 to 1024; 32 when unset or blank.

    Raises:
        ValueError: If the value is not an integer in range. The message names
            the variable and never repeats the value.
    """

    if raw_value is None or not raw_value.strip():
        return DEFAULT_DECISION_SHADOW_QUEUE_SIZE
    try:
        parsed = int(raw_value.strip())
    except ValueError:
        parsed = 0
    if not 1 <= parsed <= MAX_DECISION_SHADOW_QUEUE_SIZE:
        raise ValueError(
            f"{DECISION_SHADOW_QUEUE_SIZE_ENV_VAR} must be an integer from 1 to "
            f"{MAX_DECISION_SHADOW_QUEUE_SIZE}"
        )
    return parsed


class DecisionShadowSampler:
    """Select a stable share of request ids with a keyed hash.

    The same id is always selected or always skipped under one key. Without
    the key, a caller cannot choose ids that are, or are not, shadowed.

    Args:
        rate: Share of ids to select, from 0 to 1.
        key: HMAC key of at least 16 bytes.
    """

    def __init__(self, rate: float, key: bytes) -> None:
        if (
            isinstance(rate, bool)
            or not isinstance(rate, int | float)
            or not math.isfinite(rate)
            or not 0 <= rate <= 1
        ):
            raise ValueError("decision shadow rate must be between 0 and 1")
        if not isinstance(key, bytes) or len(key) < _MIN_KEY_BYTES:
            raise ValueError("decision shadow key must be at least 16 bytes")
        self._rate = float(rate)
        self._threshold = int(self._rate * 2**64)
        self._key = key

    @property
    def rate(self) -> float:
        """Return the configured share."""

        return self._rate

    def sampled(self, request_id: str) -> bool:
        """Return whether ``request_id`` is selected for shadowing."""

        if self._rate <= 0:
            return False
        if self._rate >= 1:
            return True
        digest = hmac.new(
            self._key, request_id.encode("utf-8"), hashlib.sha256
        ).digest()
        return int.from_bytes(digest[:8], "big") < self._threshold


@dataclass(slots=True)
class _Job:
    context: contextvars.Context
    request: DecisionRequest
    result: DecisionResult
    request_ref: str | None
    policy: Any
    profiles: Any


class DecisionShadowService:
    """Bounded, off-path shadow queue for one service process.

    :meth:`submit` never blocks and never raises: it samples, enqueues and
    returns. One daemon worker scores queued requests in the submitting
    request's context, so the challenger sees the same clinician-review scope
    as the champion did.

    Args:
        runner: Runner holding the challenger, its timeout and the record sink.
        sample_rate: Share of request ids to shadow, from 0 to 1.
        queue_size: Most requests waiting for the worker.
        key: Sampling key of at least 16 bytes; random per process when
            ``None``.
        metrics_provider: Returns the metrics registry, or ``None``, when an
            event is counted.
    """

    def __init__(
        self,
        runner: ShadowDecisionRunner,
        *,
        sample_rate: float,
        queue_size: int = DEFAULT_DECISION_SHADOW_QUEUE_SIZE,
        key: bytes | None = None,
        metrics_provider: Callable[[], Any] | None = None,
    ) -> None:
        if not isinstance(runner, ShadowDecisionRunner):
            raise TypeError("runner must be a ShadowDecisionRunner")
        if (
            type(queue_size) is not int
            or not 1 <= queue_size <= MAX_DECISION_SHADOW_QUEUE_SIZE
        ):
            raise ValueError(
                f"queue_size must be between 1 and {MAX_DECISION_SHADOW_QUEUE_SIZE}"
            )
        self._runner = runner
        self._sampler = DecisionShadowSampler(
            sample_rate, os.urandom(32) if key is None else key
        )
        self._metrics_provider = metrics_provider
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._counts = dict.fromkeys(DECISION_SHADOW_EVENTS, 0)
        self._outstanding = 0
        self._accepting = True
        self._worker = threading.Thread(
            target=self._run,
            name="openmed-decision-shadow-queue",
            daemon=True,
        )
        self._worker.start()

    @property
    def runner(self) -> ShadowDecisionRunner:
        """Return the runner that scores the challenger."""

        return self._runner

    @property
    def sample_rate(self) -> float:
        """Return the configured share of shadowed requests."""

        return self._sampler.rate

    def submit(
        self,
        request_id: str | None,
        request: DecisionRequest,
        result: DecisionResult,
        *,
        challenger_policy: Any = None,
        challenger_calibration_profiles: Any = None,
    ) -> bool:
        """Queue one decided request for shadowing when it is sampled.

        Args:
            request_id: The request's correlation id; requests without one are
                never sampled.
            request: The decided request.
            result: The result already returned to the caller.
            challenger_policy: Access policy for the challenger; the service's
                current decision policy.
            challenger_calibration_profiles: Calibration profiles for the
                challenger; the service's current profiles.

        Returns:
            True when the request was queued. Never raises.
        """

        try:
            if (
                not self._accepting
                or not isinstance(request_id, str)
                or not self._sampler.sampled(request_id)
            ):
                return False
            self._event("sampled")
            job = _Job(
                context=contextvars.copy_context(),
                request=request,
                result=result,
                request_ref=(
                    request_id
                    if _REQUEST_REF_RE.fullmatch(request_id) is not None
                    else None
                ),
                policy=challenger_policy,
                profiles=challenger_calibration_profiles,
            )
            with self._lock:
                self._outstanding += 1
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                self._settle()
                self._event("dropped")
                return False
            return True
        except Exception:
            return False

    def snapshot(self) -> dict[str, int]:
        """Return detached cumulative counts only."""

        with self._lock:
            return dict(self._counts)

    def outstanding(self) -> int:
        """Return how many queued or running shadow requests remain."""

        with self._lock:
            return self._outstanding

    def wait_idle(self, timeout: float) -> bool:
        """Wait until no shadow request is queued or running.

        Args:
            timeout: Most seconds to wait.

        Returns:
            True when the queue drained in time.
        """

        with self._idle:
            return self._idle.wait_for(lambda: self._outstanding == 0, timeout)

    def resume(self) -> None:
        """Accept new work again after :meth:`stop`."""

        if self._worker.is_alive():
            self._accepting = True

    def stop(self) -> int:
        """Stop accepting work and discard queued work.

        Discarded requests count as ``dropped``. A challenger already running
        finishes on its own daemon thread within its timeout. The worker stays
        idle until :meth:`resume` or :meth:`close`.

        Returns:
            The number of discarded requests.
        """

        self._accepting = False
        discarded = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is _STOP:
                self._queue.put_nowait(_STOP)
                break
            discarded += 1
            self._settle()
        for _ in range(discarded):
            self._event("dropped")
        return discarded

    def close(self, timeout: float = 1.0) -> None:
        """Stop, discard queued work and end the worker thread.

        Args:
            timeout: Most seconds to wait for the worker to exit.
        """

        self.stop()
        try:
            self._queue.put_nowait(_STOP)
        except queue.Full:
            pass
        self._worker.join(timeout)

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is _STOP:
                return
            try:
                comparison = job.context.run(
                    self._runner.shadow,
                    job.request,
                    job.result,
                    request_ref=job.request_ref,
                    challenger_policy=job.policy,
                    challenger_calibration_profiles=job.profiles,
                )
                outcome = comparison.record.outcome
                if outcome is DecisionShadowOutcome.COMPARED:
                    self._event(
                        "agreed" if comparison.record.agreement else "disagreed"
                    )
                elif outcome in _FAILURE_OUTCOMES:
                    self._event("challenger_failures")
                else:
                    self._event("dropped")
            except Exception:
                self._event("challenger_failures")
            finally:
                # Release the request text as soon as the job is done.
                job = None
                comparison = None
                self._settle()

    def _settle(self) -> None:
        with self._idle:
            self._outstanding = max(0, self._outstanding - 1)
            if self._outstanding == 0:
                self._idle.notify_all()

    def _event(self, name: str) -> None:
        with self._lock:
            self._counts[name] += 1
        provider = self._metrics_provider
        if provider is None:
            return
        try:
            metrics = provider()
            record = getattr(metrics, "record_decision_shadow", None)
            if callable(record):
                record(name)
        except Exception:
            return


def decision_shadow_from_env(
    *,
    challenger_factory: ChallengerFactory | None,
    sink: ShadowSink | None = None,
    metrics_provider: Callable[[], Any] | None = None,
    environ: Mapping[str, str] = os.environ,
) -> DecisionShadowService | None:
    """Build the service's decision shadow queue from its settings.

    With the sample rate unset or 0, returns ``None`` without calling
    ``challenger_factory``, so no challenger is constructed.

    Args:
        challenger_factory: Zero-argument callable that returns the challenger
            backend. Required when the sample rate is above 0.
        sink: Optional in-process callable that receives value-free records.
        metrics_provider: Returns the metrics registry, or ``None``.
        environ: Environment mapping to read.

    Returns:
        The running shadow queue, or ``None`` when shadowing is off.

    Raises:
        ValueError: If a setting is invalid, or the rate is above 0 without a
            challenger factory.
        TypeError: If the factory does not return a ``DecisionBackend``.
    """

    rate = parse_decision_shadow_sample_rate(
        environ.get(DECISION_SHADOW_SAMPLE_RATE_ENV_VAR)
    )
    queue_size = parse_decision_shadow_queue_size(
        environ.get(DECISION_SHADOW_QUEUE_SIZE_ENV_VAR)
    )
    if rate == 0:
        return None
    if challenger_factory is None or not callable(challenger_factory):
        raise ValueError(
            f"{DECISION_SHADOW_SAMPLE_RATE_ENV_VAR} above 0 requires a decision "
            "shadow challenger factory"
        )
    challenger = challenger_factory()
    if not isinstance(challenger, DecisionBackend):
        raise TypeError("decision shadow challenger must implement DecisionBackend")
    runner = ShadowDecisionRunner(None, challenger, sink=sink)
    return DecisionShadowService(
        runner,
        sample_rate=rate,
        queue_size=queue_size,
        metrics_provider=metrics_provider,
    )


__all__ = [
    "DECISION_SHADOW_EVENTS",
    "DECISION_SHADOW_QUEUE_SIZE_ENV_VAR",
    "DECISION_SHADOW_SAMPLE_RATE_ENV_VAR",
    "DEFAULT_DECISION_SHADOW_QUEUE_SIZE",
    "MAX_DECISION_SHADOW_QUEUE_SIZE",
    "ChallengerFactory",
    "DecisionShadowSampler",
    "DecisionShadowService",
    "decision_shadow_from_env",
    "parse_decision_shadow_queue_size",
    "parse_decision_shadow_sample_rate",
]
