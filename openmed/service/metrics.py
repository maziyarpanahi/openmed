"""Dependency-free Prometheus metrics for the OpenMed REST service."""

from __future__ import annotations

import math
import os
import re
import threading
from typing import Any, Mapping

from .operational import OperationalEvent

METRICS_ENABLED_ENV_VAR = "OPENMED_SERVICE_METRICS_ENABLED"
PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

REQUEST_TOTAL_NAME = "openmed_service_request_total"
REQUEST_DURATION_NAME = "openmed_service_request_duration_seconds"
INFLIGHT_NAME = "openmed_service_inflight_requests"
ORPHANED_WORK_NAME = "openmed_service_orphaned_work"
JOB_QUEUE_DEPTH_NAME = "openmed_service_job_queue_depth"
JOB_QUEUE_TEXT_BYTES_NAME = "openmed_service_job_queue_text_bytes"
MODEL_LOAD_NAME = "openmed_service_model_load_total"
MODEL_EVICTION_NAME = "openmed_service_model_eviction_total"
PAGED_KV_CACHE_OCCUPANCY_NAME = "openmed_service_mlx_paged_kv_cache_occupancy_pages"
PAGED_KV_CACHE_CAPACITY_NAME = "openmed_service_mlx_paged_kv_cache_capacity_pages"
PAGED_KV_CACHE_PEAK_NAME = "openmed_service_mlx_paged_kv_cache_peak_pages"
PAGED_KV_CACHE_EVICTION_NAME = "openmed_service_mlx_paged_kv_cache_eviction_total"
PAGED_KV_CACHE_BUDGET_BYTES_NAME = "openmed_service_mlx_paged_kv_cache_budget_bytes"
BATCH_QUEUE_DEPTH_NAME = "openmed_service_batch_queue_depth"
BATCH_QUEUE_WAIT_NAME = "openmed_service_batch_queue_wait_seconds"
BATCH_SHED_NAME = "openmed_service_batch_shed_total"
ADMISSION_QUEUE_DEPTH_NAME = "openmed_service_admission_queue_depth"
ADMISSION_QUEUE_SHEDDING_NAME = "openmed_service_admission_queue_shedding"
ADMISSION_QUEUE_WAIT_NAME = "openmed_service_admission_queue_wait_seconds"
ADMISSION_SHED_NAME = "openmed_service_admission_shed_total"
ADMISSION_QUEUE_LABELS = frozenset({"analyze", "batch", "pii_extract"})
UNKNOWN_ADMISSION_QUEUE_LABEL = "other"
GRAPHQL_REJECTION_NAME = "openmed_service_graphql_rejection_total"
# Mirrors ``openmed.service.graphql_limits.GraphQLLimitCategory`` so this module
# stays dependency-free; a unit test keeps the two vocabularies identical.
GRAPHQL_REJECTION_REASONS = frozenset(
    {
        "aliases",
        "batch",
        "deadline",
        "depth",
        "document_bytes",
        "fragment_cycles",
        "fragments",
        "nesting",
        "nodes",
        "operations",
        "selected_fields",
        "tokens",
        "variable_bytes",
        "variable_depth",
        "variables",
    }
)
UNKNOWN_GRAPHQL_REJECTION_REASON = "other"
PRINCIPAL_ADMISSION_INFLIGHT_NAME = "openmed_service_principal_admission_inflight"
PRINCIPAL_ADMISSION_QUEUED_NAME = "openmed_service_principal_admission_queued"
PRINCIPAL_ADMISSION_ACTIVE_NAME = (
    "openmed_service_principal_admission_active_principals"
)
PRINCIPAL_ADMISSION_REJECTED_NAME = "openmed_service_principal_admission_rejected_total"
PRINCIPAL_ADMISSION_REASON_LABELS = frozenset(
    {"global_limit", "namespace_limit", "principal_limit"}
)
PRINCIPAL_ADMISSION_TRANSPORT_LABELS = frozenset({"graphql", "grpc", "rest"})
CIRCUIT_BREAKER_CLOSED_NAME = "openmed_service_circuit_breaker_closed"
CIRCUIT_BREAKER_OPEN_NAME = "openmed_service_circuit_breaker_open"
CIRCUIT_BREAKER_HALF_OPEN_NAME = "openmed_service_circuit_breaker_half_open"
MODEL_RESIDENT_NAME = "openmed_service_model_resident_total"
MODEL_RESIDENT_BYTES_NAME = "openmed_service_model_resident_bytes"
MODEL_PENDING_LOAD_BYTES_NAME = "openmed_service_model_pending_load_bytes"
MODEL_LOAD_DURATION_NAME = "openmed_service_model_load_duration_seconds"
MODEL_REJECTION_NAME = "openmed_service_model_rejection_total"
SPECULATIVE_DECODE_NAME = "openmed_mlx_speculative_decode_total"
SPECULATIVE_DRAFT_TOKEN_NAME = "openmed_mlx_speculative_draft_token_total"
SPECULATIVE_ACCEPTED_TOKEN_NAME = "openmed_mlx_speculative_accepted_token_total"
SPECULATIVE_ROLLBACK_NAME = "openmed_mlx_speculative_rollback_total"
SPECULATIVE_FALLBACK_NAME = "openmed_mlx_speculative_fallback_total"
SPECULATIVE_ACCEPTANCE_RATE_NAME = "openmed_mlx_speculative_acceptance_rate"
SPECULATIVE_AVERAGE_DEPTH_NAME = "openmed_mlx_speculative_average_depth"
OPERATIONAL_TOTAL_NAME = "openmed_service_operational_total"
OPERATIONAL_DURATION_NAME = "openmed_service_operational_duration_seconds"
REQUEST_BODY_TIMEOUT_NAME = "openmed_service_request_body_timeout_total"
REQUEST_BODY_TIMEOUT_REASONS = frozenset({"deadline", "min_rate"})
UNKNOWN_REQUEST_BODY_TIMEOUT_REASON = "other"
CONNECTION_REJECTED_NAME = "openmed_service_connection_rejected_total"
DRAINING_NAME = "openmed_service_draining"
DRAIN_PARTICIPANT_TOTAL_NAME = "openmed_service_drain_participant_total"
DRAIN_UNFINISHED_NAME = "openmed_service_drain_unfinished"
_DRAIN_LABEL_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
_DECISION_SHADOW_EVENTS = frozenset(
    {"sampled", "agreed", "disagreed", "challenger_failures", "dropped"}
)

_ENABLED_VALUES = {"1", "true", "yes", "on", "enabled"}
_DISABLED_VALUES = {"0", "false", "no", "off", "disabled"}
_DEFAULT_DURATION_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    300.0,
)


def parse_metrics_enabled(raw_value: str | None) -> bool:
    """Parse the metrics endpoint feature flag."""
    if raw_value is None:
        return False

    normalized = raw_value.strip().lower()
    if not normalized:
        return False
    if normalized in _ENABLED_VALUES:
        return True
    if normalized in _DISABLED_VALUES:
        return False
    raise ValueError(
        f"{METRICS_ENABLED_ENV_VAR} must be a boolean value like 'true' or 'false'"
    )


def metrics_enabled_from_env() -> bool:
    """Return whether the optional Prometheus metrics endpoint is enabled."""
    return parse_metrics_enabled(os.getenv(METRICS_ENABLED_ENV_VAR))


class PrometheusMetricsRegistry:
    """Small in-process Prometheus text-exposition registry.

    The registry deliberately exposes only aggregate counters, gauges, and
    durations. Label values are restricted to static route templates and status
    codes supplied by the service middleware.
    """

    def __init__(self, duration_buckets: tuple[float, ...] | None = None) -> None:
        buckets = (
            _DEFAULT_DURATION_BUCKETS if duration_buckets is None else duration_buckets
        )
        self._duration_buckets = tuple(sorted(float(bucket) for bucket in buckets))
        self._request_total: dict[tuple[str, str], int] = {}
        self._duration_bucket_counts: dict[str, list[int]] = {}
        self._duration_count: dict[str, int] = {}
        self._duration_sum: dict[str, float] = {}
        self._shadow_counts: dict[str, int] = {}
        self._decision_shadow_counts: dict[str, int] = {}
        self._inflight_requests = 0
        self._orphaned_work = 0
        self._job_queue_depth = 0
        self._job_queue_text_bytes = 0
        self._model_load_total = 0
        self._model_eviction_total = 0
        self._paged_kv_cache_occupancy_pages = 0
        self._paged_kv_cache_capacity_pages = 0
        self._paged_kv_cache_peak_pages = 0
        self._paged_kv_cache_eviction_total = 0
        self._paged_kv_cache_budget_bytes = 0
        self._batch_queue_depth: dict[str, int] = {}
        self._batch_wait_bucket_counts: dict[str, list[int]] = {}
        self._batch_wait_count: dict[str, int] = {}
        self._batch_wait_sum: dict[str, float] = {}
        self._batch_shed_total: dict[str, int] = {}
        self._admission_queue_depth: dict[str, int] = {}
        self._admission_queue_shedding: dict[str, int] = {}
        self._admission_queue_wait: dict[str, float] = {}
        self._admission_shed_total: dict[str, int] = {}
        self._graphql_rejection_total: dict[str, int] = {}
        self._principal_admission_inflight = 0
        self._principal_admission_queued = 0
        self._principal_admission_active = 0
        self._principal_admission_rejected: dict[tuple[str, str], int] = {}
        self._circuit_breaker_state_counts = {
            "closed": 0,
            "open": 0,
            "half_open": 0,
        }
        self._model_resident_total = 0
        self._model_resident_bytes = 0
        self._model_pending_load_bytes = 0
        self._model_load_duration_count = 0
        self._model_load_duration_sum = 0.0
        self._model_rejection_total = 0
        self._speculative_decode_total = 0
        self._speculative_draft_tokens = 0
        self._speculative_accepted_tokens = 0
        self._speculative_rollbacks = 0
        self._speculative_fallbacks = 0
        self._operational_total: dict[tuple[str, str, str], int] = {}
        self._operational_duration_count: dict[tuple[str, str, str], int] = {}
        self._operational_duration_sum: dict[tuple[str, str, str], float] = {}
        self._request_body_timeout_total = dict.fromkeys(
            sorted(REQUEST_BODY_TIMEOUT_REASONS), 0
        )
        self._connection_rejected_total = 0
        self._draining = 0
        self._drain_participant_total: dict[tuple[str, str, str], int] = {}
        self._drain_unfinished: dict[str, int] = {}
        self._lock = threading.RLock()

    def request_started(self) -> None:
        """Increment the active request gauge."""
        with self._lock:
            self._inflight_requests += 1

    def orphaned_work_started(self) -> None:
        """Count one admitted request whose work outlives its HTTP wait."""
        with self._lock:
            self._orphaned_work += 1

    def orphaned_work_finished(self) -> None:
        """Release an orphaned request's work gauge after actual completion."""
        with self._lock:
            self._orphaned_work -= 1

    def job_queue_admitted(self, *, text_bytes: int) -> None:
        """Count one admitted async job and the document text bytes it holds."""
        with self._lock:
            self._job_queue_depth += 1
            self._job_queue_text_bytes += max(int(text_bytes), 0)

    def job_queue_released(self, *, text_bytes: int) -> None:
        """Release one finished, failed or cancelled async job from the gauges."""
        with self._lock:
            self._job_queue_depth = max(self._job_queue_depth - 1, 0)
            self._job_queue_text_bytes = max(
                self._job_queue_text_bytes - max(int(text_bytes), 0),
                0,
            )

    def request_finished(
        self,
        *,
        route: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        """Record one completed HTTP request."""
        route_label = str(route)
        status_label = str(int(status_code))
        observed_duration = max(float(duration_seconds), 0.0)

        with self._lock:
            self._inflight_requests = max(self._inflight_requests - 1, 0)
            key = (route_label, status_label)
            self._request_total[key] = self._request_total.get(key, 0) + 1

            bucket_counts = self._duration_bucket_counts.get(route_label)
            if bucket_counts is None:
                bucket_counts = [0] * (len(self._duration_buckets) + 1)
                self._duration_bucket_counts[route_label] = bucket_counts

            for index, bucket in enumerate(self._duration_buckets):
                if observed_duration <= bucket:
                    bucket_counts[index] += 1
            bucket_counts[-1] += 1
            self._duration_count[route_label] = (
                self._duration_count.get(route_label, 0) + 1
            )
            self._duration_sum[route_label] = (
                self._duration_sum.get(route_label, 0.0) + observed_duration
            )

    def record_shadow(self, outcome: str, count: int = 1) -> None:
        """Record only controlled aggregate outcomes of opt-in local comparisons."""
        if outcome not in {
            "compared",
            "error",
            "busy",
            "budget",
            "exact",
            "overlap",
            "active_only",
            "candidate_only",
            "missed_direct_identifiers",
        }:
            return
        with self._lock:
            self._shadow_counts[outcome] = self._shadow_counts.get(outcome, 0) + max(
                0, count
            )

    def record_decision_shadow(self, event: str, count: int = 1) -> None:
        """Record a controlled decision-shadow event count.

        Args:
            event: One of ``sampled``, ``agreed``, ``disagreed``,
                ``challenger_failures`` or ``dropped``; other values are
                ignored.
            count: Non-negative increment.
        """
        if event not in _DECISION_SHADOW_EVENTS:
            return
        with self._lock:
            self._decision_shadow_counts[event] = self._decision_shadow_counts.get(
                event, 0
            ) + max(0, count)

    def record_model_load(self, count: int = 1) -> None:
        """Record model resource loads performed by the warm-pool."""
        if count <= 0:
            return
        with self._lock:
            self._model_load_total += int(count)

    def record_model_eviction(self, count: int = 1) -> None:
        """Record model resource evictions performed by the warm-pool."""
        if count <= 0:
            return
        with self._lock:
            self._model_eviction_total += int(count)

    def record_mlx_paged_kv_cache(
        self,
        *,
        total_pages: int,
        resident_pages: int,
        evictions: int = 0,
        peak_pages: int | None = None,
        memory_budget_bytes: int = 0,
    ) -> None:
        """Record aggregate MLX-LM paged KV-cache occupancy."""
        capacity_pages = max(int(total_pages), 0)
        occupancy_pages = min(max(int(resident_pages), 0), capacity_pages)
        observed_peak = occupancy_pages if peak_pages is None else int(peak_pages)

        with self._lock:
            self._paged_kv_cache_capacity_pages = capacity_pages
            self._paged_kv_cache_occupancy_pages = occupancy_pages
            self._paged_kv_cache_peak_pages = max(
                self._paged_kv_cache_peak_pages,
                min(max(observed_peak, 0), capacity_pages),
            )
            self._paged_kv_cache_budget_bytes = max(int(memory_budget_bytes), 0)
            if evictions > 0:
                self._paged_kv_cache_eviction_total += int(evictions)

    def record_batch_queue_depth(self, *, priority: str, depth: int) -> None:
        """Set the current dynamic-batcher queue depth for one priority."""
        priority_label = str(priority)
        with self._lock:
            self._batch_queue_depth[priority_label] = max(int(depth), 0)

    def record_batch_queue_wait(
        self,
        *,
        priority: str,
        wait_seconds: float,
    ) -> None:
        """Record time spent queued before a dynamic-batcher dispatch."""
        priority_label = str(priority)
        observed_wait = max(float(wait_seconds), 0.0)

        with self._lock:
            bucket_counts = self._batch_wait_bucket_counts.get(priority_label)
            if bucket_counts is None:
                bucket_counts = [0] * (len(self._duration_buckets) + 1)
                self._batch_wait_bucket_counts[priority_label] = bucket_counts

            for index, bucket in enumerate(self._duration_buckets):
                if observed_wait <= bucket:
                    bucket_counts[index] += 1
            bucket_counts[-1] += 1
            self._batch_wait_count[priority_label] = (
                self._batch_wait_count.get(priority_label, 0) + 1
            )
            self._batch_wait_sum[priority_label] = (
                self._batch_wait_sum.get(priority_label, 0.0) + observed_wait
            )

    def record_batch_shed(self, *, priority: str, count: int = 1) -> None:
        """Record requests rejected because a priority queue was saturated."""
        if count <= 0:
            return
        priority_label = str(priority)
        with self._lock:
            self._batch_shed_total[priority_label] = self._batch_shed_total.get(
                priority_label, 0
            ) + int(count)

    def record_admission_queue_state(
        self,
        *,
        queue: str,
        depth: int,
        shedding: bool,
    ) -> None:
        """Set aggregate outstanding depth and load-shedding state."""
        queue_label = _admission_queue_label(queue)
        with self._lock:
            self._admission_queue_depth[queue_label] = max(int(depth), 0)
            self._admission_queue_shedding[queue_label] = int(bool(shedding))

    def record_admission_queue_wait(
        self,
        *,
        queue: str,
        wait_seconds: float,
    ) -> None:
        """Set the latest bounded pre-dispatch wait for an admission queue."""
        with self._lock:
            self._admission_queue_wait[_admission_queue_label(queue)] = max(
                float(wait_seconds),
                0.0,
            )

    def record_admission_shed(self, *, queue: str, count: int = 1) -> None:
        """Record requests rejected or expired by aggregate admission control."""
        if count <= 0:
            return
        queue_label = _admission_queue_label(queue)
        with self._lock:
            self._admission_shed_total[queue_label] = self._admission_shed_total.get(
                queue_label, 0
            ) + int(count)

    def record_graphql_rejection(self, *, reason: str, count: int = 1) -> None:
        """Record GraphQL requests rejected by a document or execution budget."""
        if count <= 0:
            return
        reason_label = _graphql_rejection_label(reason)
        with self._lock:
            self._graphql_rejection_total[reason_label] = (
                self._graphql_rejection_total.get(reason_label, 0) + int(count)
            )

    def record_principal_admission_state(
        self,
        *,
        in_flight: int,
        queued: int,
        active_principals: int,
    ) -> None:
        """Set aggregate fair-admission gauges without principal identifiers."""
        with self._lock:
            self._principal_admission_inflight = _non_negative_int(in_flight)
            self._principal_admission_queued = _non_negative_int(queued)
            self._principal_admission_active = _non_negative_int(active_principals)

    def record_principal_admission_rejection(
        self,
        *,
        reason: str,
        transport: str,
        count: int = 1,
    ) -> None:
        """Count fair-admission rejections by static reason and transport."""
        if count <= 0:
            return
        key = (
            _closed_label(reason, PRINCIPAL_ADMISSION_REASON_LABELS),
            _closed_label(transport, PRINCIPAL_ADMISSION_TRANSPORT_LABELS),
        )
        with self._lock:
            self._principal_admission_rejected[key] = (
                self._principal_admission_rejected.get(key, 0) + int(count)
            )

    def set_circuit_breaker_state_counts(self, counts: Mapping[str, int]) -> None:
        """Replace aggregate circuit-breaker state gauges."""
        with self._lock:
            self._circuit_breaker_state_counts = {
                "closed": int(counts.get("closed", 0)),
                "open": int(counts.get("open", 0)),
                "half_open": int(counts.get("half_open", 0)),
            }

    def record_model_residency(
        self,
        *,
        resident_count: int,
        resident_bytes: int,
        pending_bytes: int,
    ) -> None:
        """Record the current aggregate warm-pool residency state."""
        with self._lock:
            self._model_resident_total = max(int(resident_count), 0)
            self._model_resident_bytes = max(int(resident_bytes), 0)
            self._model_pending_load_bytes = max(int(pending_bytes), 0)

    def record_model_load_latency(self, seconds: float) -> None:
        """Record one cold model load duration in seconds."""
        observed = max(float(seconds), 0.0)
        with self._lock:
            self._model_load_duration_count += 1
            self._model_load_duration_sum += observed

    def record_model_rejection(self, count: int = 1) -> None:
        """Record model admission rejections from warm-pool backpressure."""
        if count <= 0:
            return
        with self._lock:
            self._model_rejection_total += int(count)

    def record_speculative_decode(self, metrics: Mapping[str, object] | object) -> None:
        """Record aggregate speculative decode counters.

        The payload must contain only non-PHI aggregate counts. Unknown keys are
        ignored so callers can pass ``SpeculativeDecodeMetrics.to_dict()``.
        """

        if hasattr(metrics, "to_dict"):
            metrics = metrics.to_dict()  # type: ignore[assignment]
        if not isinstance(metrics, Mapping):
            return

        drafted = _non_negative_int(metrics.get("drafted_tokens"))
        accepted = _non_negative_int(metrics.get("accepted_tokens"))
        rollbacks = _non_negative_int(metrics.get("rollback_count"))
        fallback_reason = metrics.get("fallback_reason")

        with self._lock:
            self._speculative_decode_total += 1
            self._speculative_draft_tokens += drafted
            self._speculative_accepted_tokens += accepted
            self._speculative_rollbacks += rollbacks
            if fallback_reason:
                self._speculative_fallbacks += 1

    def record_operational_event(self, event: OperationalEvent) -> None:
        """Record a closed-vocabulary, value-free operational event."""

        if not isinstance(event, OperationalEvent):
            raise TypeError("event must be an OperationalEvent")
        key = (event.category.value, event.operation, event.state.value)
        with self._lock:
            self._operational_total[key] = (
                self._operational_total.get(key, 0) + event.count
            )
            self._operational_duration_count[key] = (
                self._operational_duration_count.get(key, 0) + event.count
            )
            self._operational_duration_sum[key] = (
                self._operational_duration_sum.get(key, 0.0) + event.duration_seconds
            )

    def record_request_body_timeout(self, *, reason: str) -> None:
        """Count one request body rejected for a receive-time bound.

        Args:
            reason: ``"deadline"`` or ``"min_rate"``; any other value is
                counted as ``"other"`` so labels stay bounded.
        """
        label = str(reason)
        if label not in REQUEST_BODY_TIMEOUT_REASONS:
            label = UNKNOWN_REQUEST_BODY_TIMEOUT_REASON
        with self._lock:
            self._request_body_timeout_total[label] = (
                self._request_body_timeout_total.get(label, 0) + 1
            )

    def set_connection_rejected_total(self, count: int) -> None:
        """Set the process-wide count of connection-limit rejections."""
        with self._lock:
            self._connection_rejected_total = _non_negative_int(count)

    def set_draining(self, draining: bool) -> None:
        """Set the gauge reporting whether a service drain is running."""
        with self._lock:
            self._draining = 1 if draining else 0

    def record_drain_event(self, event: object) -> None:
        """Record one value-free drain progress event.

        Only the controlled phase, participant category, outcome, and the
        unfinished count are kept; anything outside that vocabulary is dropped.
        """
        phase = _drain_label(getattr(event, "phase", None))
        participant = _drain_label(getattr(event, "participant", None))
        outcome = _drain_label(getattr(event, "outcome", None))
        if phase is None or participant is None or outcome is None:
            return
        unfinished = _non_negative_int(getattr(event, "unfinished", 0))
        key = (phase, participant, outcome)
        with self._lock:
            self._drain_participant_total[key] = (
                self._drain_participant_total.get(key, 0) + 1
            )
            self._drain_unfinished[participant] = unfinished

    def diagnostic_snapshot(self) -> dict[str, Any]:
        """Return value-free aggregates for a diagnostic bundle.

        Route labels are collapsed into HTTP status classes, so the snapshot
        carries only closed-vocabulary keys and integer counts.

        Returns:
            A mapping with request status-class counts, operational event
            counts by category, operation and state, circuit-breaker state
            counts, and shedding, rejection and in-flight counters.
        """
        with self._lock:
            status_classes: dict[str, int] = {}
            for (_route, status), count in self._request_total.items():
                if len(status) == 3 and status[0] in "12345" and status.isdigit():
                    key = f"status_{status[0]}xx"
                else:
                    key = "status_other"
                status_classes[key] = status_classes.get(key, 0) + count
            operational: dict[str, dict[str, dict[str, int]]] = {}
            for (category, operation, state), count in sorted(
                self._operational_total.items()
            ):
                operational.setdefault(category, {}).setdefault(operation, {})[
                    state
                ] = count
            return {
                "request_status_classes": dict(sorted(status_classes.items())),
                "operational": operational,
                "circuit_breaker": dict(self._circuit_breaker_state_counts),
                "inflight_requests": int(self._inflight_requests),
                "orphaned_work": int(self._orphaned_work),
                "batch_shed_total": int(sum(self._batch_shed_total.values())),
                "admission_shed_total": int(sum(self._admission_shed_total.values())),
                "model_rejection_total": int(self._model_rejection_total),
                "model_load_total": int(self._model_load_total),
                "model_eviction_total": int(self._model_eviction_total),
            }

    def render(self) -> str:
        """Render metrics using the Prometheus 0.0.4 text format."""
        with self._lock:
            shadow_counts = dict(self._shadow_counts)
            decision_shadow_counts = dict(self._decision_shadow_counts)
            request_total = dict(self._request_total)
            duration_bucket_counts = {
                route: list(counts)
                for route, counts in self._duration_bucket_counts.items()
            }
            duration_count = dict(self._duration_count)
            duration_sum = dict(self._duration_sum)
            inflight_requests = self._inflight_requests
            orphaned_work = self._orphaned_work
            job_queue_depth = self._job_queue_depth
            job_queue_text_bytes = self._job_queue_text_bytes
            model_load_total = self._model_load_total
            model_eviction_total = self._model_eviction_total
            paged_kv_cache_occupancy_pages = self._paged_kv_cache_occupancy_pages
            paged_kv_cache_capacity_pages = self._paged_kv_cache_capacity_pages
            paged_kv_cache_peak_pages = self._paged_kv_cache_peak_pages
            paged_kv_cache_eviction_total = self._paged_kv_cache_eviction_total
            paged_kv_cache_budget_bytes = self._paged_kv_cache_budget_bytes
            batch_queue_depth = dict(self._batch_queue_depth)
            batch_wait_bucket_counts = {
                priority: list(counts)
                for priority, counts in self._batch_wait_bucket_counts.items()
            }
            batch_wait_count = dict(self._batch_wait_count)
            batch_wait_sum = dict(self._batch_wait_sum)
            batch_shed_total = dict(self._batch_shed_total)
            admission_queue_depth = dict(self._admission_queue_depth)
            admission_queue_shedding = dict(self._admission_queue_shedding)
            admission_queue_wait = dict(self._admission_queue_wait)
            admission_shed_total = dict(self._admission_shed_total)
            graphql_rejection_total = dict(self._graphql_rejection_total)
            principal_admission_inflight = self._principal_admission_inflight
            principal_admission_queued = self._principal_admission_queued
            principal_admission_active = self._principal_admission_active
            principal_admission_rejected = dict(self._principal_admission_rejected)
            circuit_breaker_state_counts = dict(self._circuit_breaker_state_counts)
            model_resident_total = self._model_resident_total
            model_resident_bytes = self._model_resident_bytes
            model_pending_load_bytes = self._model_pending_load_bytes
            model_load_duration_count = self._model_load_duration_count
            model_load_duration_sum = self._model_load_duration_sum
            model_rejection_total = self._model_rejection_total
            speculative_decode_total = self._speculative_decode_total
            speculative_draft_tokens = self._speculative_draft_tokens
            speculative_accepted_tokens = self._speculative_accepted_tokens
            speculative_rollbacks = self._speculative_rollbacks
            speculative_fallbacks = self._speculative_fallbacks
            operational_total = dict(self._operational_total)
            operational_duration_count = dict(self._operational_duration_count)
            operational_duration_sum = dict(self._operational_duration_sum)
            request_body_timeout_total = dict(self._request_body_timeout_total)
            connection_rejected_total = self._connection_rejected_total
            draining = self._draining
            drain_participant_total = dict(self._drain_participant_total)
            drain_unfinished = dict(self._drain_unfinished)

        lines: list[str] = []
        if shadow_counts:
            name = "openmed_service_shadow_total"
            _append_family_header(
                lines,
                name,
                "Local shadow comparison events and span counts.",
                "counter",
            )
            for outcome, count in sorted(shadow_counts.items()):
                lines.append(f"{name}{_label_suffix({'outcome': outcome})} {count}")
        if decision_shadow_counts:
            name = "openmed_service_decision_shadow_total"
            _append_family_header(
                lines,
                name,
                "Local decision shadow events: sampled, agreed, disagreed, "
                "challenger failures and dropped work.",
                "counter",
            )
            for event, count in sorted(decision_shadow_counts.items()):
                lines.append(f"{name}{_label_suffix({'event': event})} {count}")
        _append_family_header(
            lines,
            REQUEST_TOTAL_NAME,
            "Total REST requests by static route and HTTP status code.",
            "counter",
        )
        for (route, status_code), value in sorted(request_total.items()):
            labels = _label_suffix({"route": route, "status_code": status_code})
            lines.append(f"{REQUEST_TOTAL_NAME}{labels} {value}")

        _append_family_header(
            lines,
            REQUEST_DURATION_NAME,
            "REST request duration in seconds by static route.",
            "histogram",
        )
        for route in sorted(duration_bucket_counts):
            cumulative_counts = duration_bucket_counts[route]
            for bucket, value in zip(self._duration_buckets, cumulative_counts):
                labels = _label_suffix(
                    {"route": route, "le": _format_bucket_label(bucket)}
                )
                lines.append(f"{REQUEST_DURATION_NAME}_bucket{labels} {value}")
            labels = _label_suffix({"route": route, "le": "+Inf"})
            lines.append(
                f"{REQUEST_DURATION_NAME}_bucket{labels} {cumulative_counts[-1]}"
            )
            count_labels = _label_suffix({"route": route})
            lines.append(
                f"{REQUEST_DURATION_NAME}_count{count_labels} "
                f"{duration_count.get(route, 0)}"
            )
            lines.append(
                f"{REQUEST_DURATION_NAME}_sum{count_labels} "
                f"{_format_sample_value(duration_sum.get(route, 0.0))}"
            )

        _append_family_header(
            lines,
            INFLIGHT_NAME,
            "Active HTTP requests currently being handled.",
            "gauge",
        )
        lines.append(f"{INFLIGHT_NAME} {inflight_requests}")

        _append_family_header(
            lines,
            ORPHANED_WORK_NAME,
            "Requests with outstanding work after their HTTP wait has ended.",
            "gauge",
        )
        lines.append(f"{ORPHANED_WORK_NAME} {orphaned_work}")

        _append_family_header(
            lines,
            JOB_QUEUE_DEPTH_NAME,
            "Async de-identification jobs admitted and not yet finished.",
            "gauge",
        )
        lines.append(f"{JOB_QUEUE_DEPTH_NAME} {job_queue_depth}")

        _append_family_header(
            lines,
            JOB_QUEUE_TEXT_BYTES_NAME,
            "UTF-8 bytes of document text held by pending async jobs.",
            "gauge",
        )
        lines.append(f"{JOB_QUEUE_TEXT_BYTES_NAME} {job_queue_text_bytes}")

        _append_family_header(
            lines,
            MODEL_LOAD_NAME,
            "Model resource loads performed by the service warm-pool.",
            "counter",
        )
        lines.append(f"{MODEL_LOAD_NAME} {model_load_total}")

        _append_family_header(
            lines,
            MODEL_EVICTION_NAME,
            "Model resource evictions performed by the service warm-pool.",
            "counter",
        )
        lines.append(f"{MODEL_EVICTION_NAME} {model_eviction_total}")

        _append_family_header(
            lines,
            BATCH_QUEUE_DEPTH_NAME,
            "Dynamic-batcher queued jobs by priority class.",
            "gauge",
        )
        for priority, value in sorted(batch_queue_depth.items()):
            labels = _label_suffix({"priority": priority})
            lines.append(f"{BATCH_QUEUE_DEPTH_NAME}{labels} {value}")

        _append_family_header(
            lines,
            BATCH_QUEUE_WAIT_NAME,
            "Dynamic-batcher queue wait in seconds by priority class.",
            "histogram",
        )
        for priority in sorted(batch_wait_bucket_counts):
            cumulative_counts = batch_wait_bucket_counts[priority]
            for bucket, value in zip(self._duration_buckets, cumulative_counts):
                labels = _label_suffix(
                    {
                        "priority": priority,
                        "le": _format_bucket_label(bucket),
                    }
                )
                lines.append(f"{BATCH_QUEUE_WAIT_NAME}_bucket{labels} {value}")
            labels = _label_suffix({"priority": priority, "le": "+Inf"})
            lines.append(
                f"{BATCH_QUEUE_WAIT_NAME}_bucket{labels} {cumulative_counts[-1]}"
            )
            count_labels = _label_suffix({"priority": priority})
            lines.append(
                f"{BATCH_QUEUE_WAIT_NAME}_count{count_labels} "
                f"{batch_wait_count.get(priority, 0)}"
            )
            lines.append(
                f"{BATCH_QUEUE_WAIT_NAME}_sum{count_labels} "
                f"{_format_sample_value(batch_wait_sum.get(priority, 0.0))}"
            )

        _append_family_header(
            lines,
            BATCH_SHED_NAME,
            "Dynamic-batcher requests shed by saturated priority queue.",
            "counter",
        )
        for priority, value in sorted(batch_shed_total.items()):
            labels = _label_suffix({"priority": priority})
            lines.append(f"{BATCH_SHED_NAME}{labels} {value}")

        _append_family_header(
            lines,
            ADMISSION_QUEUE_DEPTH_NAME,
            "Outstanding requests admitted to each dynamic-batching path.",
            "gauge",
        )
        for queue, value in sorted(admission_queue_depth.items()):
            labels = _label_suffix({"queue": queue})
            lines.append(f"{ADMISSION_QUEUE_DEPTH_NAME}{labels} {value}")

        _append_family_header(
            lines,
            ADMISSION_QUEUE_SHEDDING_NAME,
            "Whether each dynamic-batching admission queue is shedding load.",
            "gauge",
        )
        for queue, value in sorted(admission_queue_shedding.items()):
            labels = _label_suffix({"queue": queue})
            lines.append(f"{ADMISSION_QUEUE_SHEDDING_NAME}{labels} {value}")

        _append_family_header(
            lines,
            ADMISSION_QUEUE_WAIT_NAME,
            "Latest pre-dispatch wait in seconds for each admission queue.",
            "gauge",
        )
        for queue, value in sorted(admission_queue_wait.items()):
            labels = _label_suffix({"queue": queue})
            lines.append(
                f"{ADMISSION_QUEUE_WAIT_NAME}{labels} {_format_sample_value(value)}"
            )

        _append_family_header(
            lines,
            ADMISSION_SHED_NAME,
            "Requests shed by bounded dynamic-batching admission control.",
            "counter",
        )
        for queue, value in sorted(admission_shed_total.items()):
            labels = _label_suffix({"queue": queue})
            lines.append(f"{ADMISSION_SHED_NAME}{labels} {value}")

        _append_family_header(
            lines,
            GRAPHQL_REJECTION_NAME,
            "GraphQL requests rejected by a document, variable, batch, or "
            "deadline budget.",
            "counter",
        )
        for reason, value in sorted(graphql_rejection_total.items()):
            labels = _label_suffix({"reason": reason})
            lines.append(f"{GRAPHQL_REJECTION_NAME}{labels} {value}")

        _append_family_header(
            lines,
            PRINCIPAL_ADMISSION_INFLIGHT_NAME,
            "Requests holding a fair-admission permit across all principals.",
            "gauge",
        )
        lines.append(
            f"{PRINCIPAL_ADMISSION_INFLIGHT_NAME} {principal_admission_inflight}"
        )

        _append_family_header(
            lines,
            PRINCIPAL_ADMISSION_QUEUED_NAME,
            "Requests waiting for a fair-admission permit across all principals.",
            "gauge",
        )
        lines.append(f"{PRINCIPAL_ADMISSION_QUEUED_NAME} {principal_admission_queued}")

        _append_family_header(
            lines,
            PRINCIPAL_ADMISSION_ACTIVE_NAME,
            "Principals with admitted or waiting requests.",
            "gauge",
        )
        lines.append(f"{PRINCIPAL_ADMISSION_ACTIVE_NAME} {principal_admission_active}")

        _append_family_header(
            lines,
            PRINCIPAL_ADMISSION_REJECTED_NAME,
            "Requests rejected by fair admission, by static reason and transport.",
            "counter",
        )
        for (reason, transport), value in sorted(principal_admission_rejected.items()):
            labels = _label_suffix({"reason": reason, "transport": transport})
            lines.append(f"{PRINCIPAL_ADMISSION_REJECTED_NAME}{labels} {value}")

        _append_family_header(
            lines,
            CIRCUIT_BREAKER_CLOSED_NAME,
            "Model/backend circuit breakers currently in the closed state.",
            "gauge",
        )
        lines.append(
            f"{CIRCUIT_BREAKER_CLOSED_NAME} "
            f"{circuit_breaker_state_counts.get('closed', 0)}"
        )

        _append_family_header(
            lines,
            MODEL_RESIDENT_NAME,
            "Resident models currently held by the service warm-pool.",
            "gauge",
        )
        lines.append(f"{MODEL_RESIDENT_NAME} {model_resident_total}")

        _append_family_header(
            lines,
            MODEL_RESIDENT_BYTES_NAME,
            "Resident model memory currently accounted by the service warm-pool.",
            "gauge",
        )
        lines.append(f"{MODEL_RESIDENT_BYTES_NAME} {model_resident_bytes}")

        _append_family_header(
            lines,
            MODEL_PENDING_LOAD_BYTES_NAME,
            "Reserved model memory for in-progress warm-pool loads.",
            "gauge",
        )
        lines.append(f"{MODEL_PENDING_LOAD_BYTES_NAME} {model_pending_load_bytes}")

        _append_family_header(
            lines,
            MODEL_LOAD_DURATION_NAME,
            "Cold model load duration observed by the service warm-pool.",
            "summary",
        )
        lines.append(f"{MODEL_LOAD_DURATION_NAME}_count {model_load_duration_count}")
        lines.append(
            f"{MODEL_LOAD_DURATION_NAME}_sum "
            f"{_format_sample_value(model_load_duration_sum)}"
        )

        _append_family_header(
            lines,
            CIRCUIT_BREAKER_OPEN_NAME,
            "Model/backend circuit breakers currently in the open state.",
            "gauge",
        )
        lines.append(
            f"{CIRCUIT_BREAKER_OPEN_NAME} {circuit_breaker_state_counts.get('open', 0)}"
        )

        _append_family_header(
            lines,
            CIRCUIT_BREAKER_HALF_OPEN_NAME,
            "Model/backend circuit breakers currently in the half-open state.",
            "gauge",
        )
        lines.append(
            f"{CIRCUIT_BREAKER_HALF_OPEN_NAME} "
            f"{circuit_breaker_state_counts.get('half_open', 0)}"
        )

        _append_family_header(
            lines,
            MODEL_REJECTION_NAME,
            "Model admission rejections from warm-pool backpressure.",
            "counter",
        )
        lines.append(f"{MODEL_REJECTION_NAME} {model_rejection_total}")

        _append_family_header(
            lines,
            PAGED_KV_CACHE_OCCUPANCY_NAME,
            "Current MLX-LM paged KV-cache resident pages.",
            "gauge",
        )
        lines.append(
            f"{PAGED_KV_CACHE_OCCUPANCY_NAME} {paged_kv_cache_occupancy_pages}"
        )

        _append_family_header(
            lines,
            PAGED_KV_CACHE_CAPACITY_NAME,
            "Configured MLX-LM paged KV-cache page capacity.",
            "gauge",
        )
        lines.append(f"{PAGED_KV_CACHE_CAPACITY_NAME} {paged_kv_cache_capacity_pages}")

        _append_family_header(
            lines,
            PAGED_KV_CACHE_PEAK_NAME,
            "Peak MLX-LM paged KV-cache resident pages observed in this process.",
            "gauge",
        )
        lines.append(f"{PAGED_KV_CACHE_PEAK_NAME} {paged_kv_cache_peak_pages}")

        _append_family_header(
            lines,
            PAGED_KV_CACHE_EVICTION_NAME,
            "Total MLX-LM paged KV-cache page evictions in this process.",
            "counter",
        )
        lines.append(f"{PAGED_KV_CACHE_EVICTION_NAME} {paged_kv_cache_eviction_total}")

        _append_family_header(
            lines,
            PAGED_KV_CACHE_BUDGET_BYTES_NAME,
            "Configured MLX-LM paged KV-cache memory budget in bytes.",
            "gauge",
        )
        lines.append(
            f"{PAGED_KV_CACHE_BUDGET_BYTES_NAME} {paged_kv_cache_budget_bytes}"
        )

        _append_family_header(
            lines,
            SPECULATIVE_DECODE_NAME,
            "MLX language-model speculative decode attempts.",
            "counter",
        )
        lines.append(f"{SPECULATIVE_DECODE_NAME} {speculative_decode_total}")

        _append_family_header(
            lines,
            SPECULATIVE_DRAFT_TOKEN_NAME,
            "Draft tokens proposed by MLX speculative decoding.",
            "counter",
        )
        lines.append(f"{SPECULATIVE_DRAFT_TOKEN_NAME} {speculative_draft_tokens}")

        _append_family_header(
            lines,
            SPECULATIVE_ACCEPTED_TOKEN_NAME,
            "Draft tokens accepted by target verification.",
            "counter",
        )
        lines.append(f"{SPECULATIVE_ACCEPTED_TOKEN_NAME} {speculative_accepted_tokens}")

        _append_family_header(
            lines,
            SPECULATIVE_ROLLBACK_NAME,
            "Speculative decode rollbacks after target verification.",
            "counter",
        )
        lines.append(f"{SPECULATIVE_ROLLBACK_NAME} {speculative_rollbacks}")

        _append_family_header(
            lines,
            SPECULATIVE_FALLBACK_NAME,
            "Speculative decode attempts that fell back to plain decoding.",
            "counter",
        )
        lines.append(f"{SPECULATIVE_FALLBACK_NAME} {speculative_fallbacks}")

        acceptance_rate = (
            speculative_accepted_tokens / speculative_draft_tokens
            if speculative_draft_tokens
            else 0.0
        )
        average_depth = (
            speculative_draft_tokens / speculative_decode_total
            if speculative_decode_total
            else 0.0
        )
        _append_family_header(
            lines,
            SPECULATIVE_ACCEPTANCE_RATE_NAME,
            "Aggregate accepted draft tokens divided by proposed draft tokens.",
            "gauge",
        )
        lines.append(
            f"{SPECULATIVE_ACCEPTANCE_RATE_NAME} "
            f"{_format_sample_value(acceptance_rate)}"
        )

        _append_family_header(
            lines,
            SPECULATIVE_AVERAGE_DEPTH_NAME,
            "Aggregate proposed draft tokens per speculative decode attempt.",
            "gauge",
        )
        lines.append(
            f"{SPECULATIVE_AVERAGE_DEPTH_NAME} {_format_sample_value(average_depth)}"
        )

        _append_family_header(
            lines,
            OPERATIONAL_TOTAL_NAME,
            "Value-free operations by bounded category, operation, and state.",
            "counter",
        )
        for key, value in sorted(operational_total.items()):
            category, operation, state = key
            labels = _label_suffix(
                {
                    "category": category,
                    "operation": operation,
                    "state": state,
                }
            )
            lines.append(f"{OPERATIONAL_TOTAL_NAME}{labels} {value}")

        _append_family_header(
            lines,
            OPERATIONAL_DURATION_NAME,
            "Aggregate value-free operation duration in seconds.",
            "summary",
        )
        for key, count in sorted(operational_duration_count.items()):
            category, operation, state = key
            labels = _label_suffix(
                {
                    "category": category,
                    "operation": operation,
                    "state": state,
                }
            )
            lines.append(f"{OPERATIONAL_DURATION_NAME}_count{labels} {count}")
            lines.append(
                f"{OPERATIONAL_DURATION_NAME}_sum{labels} "
                f"{_format_sample_value(operational_duration_sum[key])}"
            )

        _append_family_header(
            lines,
            REQUEST_BODY_TIMEOUT_NAME,
            "Request bodies rejected for missing a receive deadline, by reason.",
            "counter",
        )
        for reason, value in sorted(request_body_timeout_total.items()):
            labels = _label_suffix({"reason": reason})
            lines.append(f"{REQUEST_BODY_TIMEOUT_NAME}{labels} {value}")

        _append_family_header(
            lines,
            CONNECTION_REJECTED_NAME,
            "Requests the server rejected at its connection concurrency limit.",
            "counter",
        )
        lines.append(f"{CONNECTION_REJECTED_NAME} {connection_rejected_total}")

        _append_family_header(
            lines,
            DRAINING_NAME,
            "Whether a bounded service drain is running (1) or not (0).",
            "gauge",
        )
        lines.append(f"{DRAINING_NAME} {draining}")

        _append_family_header(
            lines,
            DRAIN_PARTICIPANT_TOTAL_NAME,
            "Drain phase results by controlled phase, participant, and outcome.",
            "counter",
        )
        for (phase, participant, outcome), value in sorted(
            drain_participant_total.items()
        ):
            labels = _label_suffix(
                {"phase": phase, "participant": participant, "outcome": outcome}
            )
            lines.append(f"{DRAIN_PARTICIPANT_TOTAL_NAME}{labels} {value}")

        _append_family_header(
            lines,
            DRAIN_UNFINISHED_NAME,
            "Work units still outstanding after a participant's last drain phase.",
            "gauge",
        )
        for participant, value in sorted(drain_unfinished.items()):
            labels = _label_suffix({"participant": participant})
            lines.append(f"{DRAIN_UNFINISHED_NAME}{labels} {value}")

        return "\n".join(lines) + "\n"


def _append_family_header(
    lines: list[str],
    name: str,
    help_text: str,
    metric_type: str,
) -> None:
    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} {metric_type}")


def _label_suffix(labels: Mapping[str, str]) -> str:
    if not labels:
        return ""
    rendered = ",".join(
        f'{name}="{_escape_label_value(value)}"' for name, value in labels.items()
    )
    return "{" + rendered + "}"


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _drain_label(value: object) -> str | None:
    label = getattr(value, "value", value)
    if isinstance(label, str) and _DRAIN_LABEL_PATTERN.fullmatch(label):
        return label
    return None


def _admission_queue_label(value: object) -> str:
    normalized = str(value).strip().casefold()
    if normalized in ADMISSION_QUEUE_LABELS:
        return normalized
    return UNKNOWN_ADMISSION_QUEUE_LABEL


def _graphql_rejection_label(value: object) -> str:
    normalized = str(value).strip().casefold()
    if normalized in GRAPHQL_REJECTION_REASONS:
        return normalized
    return UNKNOWN_GRAPHQL_REJECTION_REASON


def _closed_label(value: object, allowed: frozenset[str]) -> str:
    normalized = str(value).strip().casefold()
    if normalized in allowed:
        return normalized
    return UNKNOWN_ADMISSION_QUEUE_LABEL


def _non_negative_int(value: object) -> int:
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    return max(parsed, 0)


def _format_bucket_label(value: float) -> str:
    if value == math.inf:
        return "+Inf"
    return _format_sample_value(value)


def _format_sample_value(value: float) -> str:
    if math.isfinite(value):
        return f"{value:.12g}"
    if value == math.inf:
        return "+Inf"
    if value == -math.inf:
        return "-Inf"
    return "NaN"
