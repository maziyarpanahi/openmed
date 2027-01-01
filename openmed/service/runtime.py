"""Runtime helpers for the OpenMed REST service."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import ipaddress
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Callable, Dict, Optional, Tuple

from openmed.core.config import PROFILE_ENV_VAR as PROFILE_ENV_VAR
from openmed.core.config import OpenMedConfig
from openmed.core.errors import LegacyRootedError
from openmed.core.models import ModelLoader
from openmed.core.offline import is_local_only
from openmed.mlx.lm import PagedKVCacheConfig
from openmed.utils.validation import validate_batch_size as validate_batch_size
from openmed.utils.validation import validate_model_name

# Preserve 4.3 import paths while the service reads validated settings.
from .admission import (
    ADMISSION_MAX_CONCURRENCY_ENV_VAR as ADMISSION_MAX_CONCURRENCY_ENV_VAR,
)
from .admission import ADMISSION_MAX_QUEUE_ENV_VAR as ADMISSION_MAX_QUEUE_ENV_VAR
from .admission import (
    ADMISSION_NAMESPACE_CLAIM_ENV_VAR as ADMISSION_NAMESPACE_CLAIM_ENV_VAR,
)
from .admission import (
    ADMISSION_NAMESPACE_MAX_CONCURRENCY_ENV_VAR as ADMISSION_NAMESPACE_MAX_CONCURRENCY_ENV_VAR,
)
from .admission import (
    ADMISSION_NAMESPACE_MAX_QUEUE_ENV_VAR as ADMISSION_NAMESPACE_MAX_QUEUE_ENV_VAR,
)
from .admission import (
    ADMISSION_PRINCIPAL_MAX_CONCURRENCY_ENV_VAR as ADMISSION_PRINCIPAL_MAX_CONCURRENCY_ENV_VAR,
)
from .admission import (
    ADMISSION_PRINCIPAL_MAX_QUEUE_ENV_VAR as ADMISSION_PRINCIPAL_MAX_QUEUE_ENV_VAR,
)
from .admission import (
    ADMISSION_QUEUE_TIMEOUT_ENV_VAR as ADMISSION_QUEUE_TIMEOUT_ENV_VAR,
)
from .admission import ADMISSION_RETRY_AFTER_ENV_VAR as ADMISSION_RETRY_AFTER_ENV_VAR
from .admission import (
    DEFAULT_ADMISSION_QUEUE_TIMEOUT_SECONDS as DEFAULT_ADMISSION_QUEUE_TIMEOUT_SECONDS,
)
from .admission import (
    DEFAULT_ADMISSION_RETRY_AFTER_SECONDS as DEFAULT_ADMISSION_RETRY_AFTER_SECONDS,
)
from .admission import (
    AdmissionConfig,
    AdmissionController,
)
from .drain import (
    DEFAULT_RELEASE_SECONDS,
    AcceleratorDrainParticipant,
    DrainBudget,
    DrainCoordinator,
    WarmPoolDrainParticipant,
    detect_accelerator_devices,
)
from .keep_alive import parse_keep_alive
from .resilience import ResilienceManager, ServiceResilienceConfig
from .settings import (
    CONFLICTING_SETTINGS,
    ServiceSettings,
    ServiceSettingsError,
    SettingIssue,
    parse_byte_size,
    parse_setting_value,
)
from .warm_pool import (
    DEFAULT_MEMORY_ADMISSION_WAIT_SECONDS,
    DEFAULT_MODEL_FOOTPRINT_BYTES,
    WarmPool,
)
from .warm_pool import (
    parse_default_model_footprint_bytes as parse_default_model_footprint_bytes,
)
from .warm_pool import parse_max_resident_models as parse_max_resident_models
from .warm_pool import (
    parse_memory_admission_wait_seconds as parse_memory_admission_wait_seconds,
)
from .warm_pool import (
    parse_model_memory_budget_bytes as parse_model_memory_budget_bytes,
)

_LOGGER = logging.getLogger(__name__)

SERVICE_PRELOAD_ENV_VAR = "OPENMED_SERVICE_PRELOAD_MODELS"
SERVICE_SERVED_MODELS_ENV_VAR = "OPENMED_SERVICE_SERVED_MODELS"
SERVICE_SHADOW_MODEL_ENV_VAR = "OPENMED_SERVICE_SHADOW_MODEL"
SERVICE_SHADOW_SAMPLE_RATE_ENV_VAR = "OPENMED_SERVICE_SHADOW_SAMPLE_RATE"
DEFAULT_SERVED_MODELS = (
    "disease_detection_superclinical",
    "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1",
)
SERVICE_KEEP_ALIVE_ENV_VAR = "OPENMED_SERVICE_KEEP_ALIVE"
SERVICE_MAX_RESIDENT_ENV_VAR = "OPENMED_SERVICE_MAX_RESIDENT_MODELS"
SERVICE_MODEL_MEMORY_BUDGET_ENV_VAR = "OPENMED_SERVICE_MODEL_MEMORY_BUDGET_BYTES"
SERVICE_DEFAULT_MODEL_FOOTPRINT_ENV_VAR = (
    "OPENMED_SERVICE_DEFAULT_MODEL_FOOTPRINT_BYTES"
)
SERVICE_MODEL_ADMISSION_WAIT_ENV_VAR = "OPENMED_SERVICE_MODEL_ADMISSION_WAIT_SECONDS"
SERVICE_BATCHING_ENABLED_ENV_VAR = "OPENMED_SERVICE_BATCHING_ENABLED"
SERVICE_BATCH_MAX_SIZE_ENV_VAR = "OPENMED_SERVICE_BATCH_MAX_SIZE"
SERVICE_BATCH_MAX_WAIT_MS_ENV_VAR = "OPENMED_SERVICE_BATCH_MAX_WAIT_MS"
SERVICE_BATCH_MAX_QUEUE_SIZE_ENV_VAR = "OPENMED_SERVICE_BATCH_MAX_QUEUE_SIZE"
SERVICE_BATCH_HIGH_WATERMARK_ENV_VAR = "OPENMED_SERVICE_BATCH_HIGH_WATERMARK"
SERVICE_BATCH_LOW_WATERMARK_ENV_VAR = "OPENMED_SERVICE_BATCH_LOW_WATERMARK"
SERVICE_BATCH_MAX_QUEUE_WAIT_MS_ENV_VAR = "OPENMED_SERVICE_BATCH_MAX_QUEUE_WAIT_MS"
SERVICE_COALESCING_ENABLED_ENV_VAR = "OPENMED_SERVICE_COALESCING_ENABLED"
SERVICE_SHUTDOWN_DRAIN_ENV_VAR = "OPENMED_SERVICE_SHUTDOWN_DRAIN_SECONDS"
SERVICE_STREAM_WRITE_IDLE_ENV_VAR = "OPENMED_SERVICE_STREAM_WRITE_IDLE_SECONDS"
SERVICE_STREAM_MAX_EVENTS_ENV_VAR = "OPENMED_SERVICE_STREAM_MAX_EVENTS"
SERVICE_SHUTDOWN_RELEASE_ENV_VAR = "OPENMED_SERVICE_SHUTDOWN_RELEASE_SECONDS"
SERVICE_RATE_LIMIT_RPS_ENV_VAR = "OPENMED_SERVICE_RATE_LIMIT_RPS"
SERVICE_RATE_LIMIT_BURST_ENV_VAR = "OPENMED_SERVICE_RATE_LIMIT_BURST"
SERVICE_MAX_CONCURRENCY_ENV_VAR = "OPENMED_SERVICE_RATE_LIMIT_MAX_CONCURRENCY"
SERVICE_THROTTLE_KEY_ENV_VAR = "OPENMED_SERVICE_THROTTLE_KEY"
SERVICE_CONCURRENCY_WAIT_ENV_VAR = "OPENMED_SERVICE_CONCURRENCY_WAIT_SECONDS"
SERVICE_TRUSTED_PROXIES_ENV_VAR = "OPENMED_SERVICE_TRUSTED_PROXIES"
SERVICE_TRUSTED_PROXY_HOPS_ENV_VAR = "OPENMED_SERVICE_TRUSTED_PROXY_HOPS"
SERVICE_THROTTLE_MAX_TRACKED_KEYS_ENV_VAR = "OPENMED_SERVICE_THROTTLE_MAX_TRACKED_KEYS"
SERVICE_MLX_PAGED_KV_CACHE_BUDGET_ENV_VAR = "OPENMED_SERVICE_MLX_PAGED_KV_CACHE_BUDGET"
SERVICE_MLX_PAGED_KV_CACHE_PAGE_TOKENS_ENV_VAR = (
    "OPENMED_SERVICE_MLX_PAGED_KV_CACHE_PAGE_TOKENS"
)
SERVICE_MLX_PAGED_KV_CACHE_CHUNK_TOKENS_ENV_VAR = (
    "OPENMED_SERVICE_MLX_PAGED_KV_CACHE_CHUNK_TOKENS"
)
SERVICE_MLX_PAGED_KV_CACHE_WINDOW_TOKENS_ENV_VAR = (
    "OPENMED_SERVICE_MLX_PAGED_KV_CACHE_WINDOW_TOKENS"
)
SERVICE_MLX_PAGED_KV_CACHE_BYTES_PER_TOKEN_ENV_VAR = (
    "OPENMED_SERVICE_MLX_PAGED_KV_CACHE_BYTES_PER_TOKEN"
)
SERVICE_RESILIENCE_ENABLED_ENV_VAR = "OPENMED_SERVICE_RESILIENCE_ENABLED"
SERVICE_RETRY_MAX_ATTEMPTS_ENV_VAR = "OPENMED_SERVICE_RETRY_MAX_ATTEMPTS"
SERVICE_RETRY_BACKOFF_INITIAL_ENV_VAR = "OPENMED_SERVICE_RETRY_BACKOFF_INITIAL_SECONDS"
SERVICE_RETRY_BACKOFF_MULTIPLIER_ENV_VAR = "OPENMED_SERVICE_RETRY_BACKOFF_MULTIPLIER"
SERVICE_RETRY_BACKOFF_MAX_ENV_VAR = "OPENMED_SERVICE_RETRY_BACKOFF_MAX_SECONDS"
SERVICE_RETRY_BACKOFF_JITTER_ENV_VAR = "OPENMED_SERVICE_RETRY_BACKOFF_JITTER_SECONDS"
SERVICE_BREAKER_FAILURE_THRESHOLD_ENV_VAR = (
    "OPENMED_SERVICE_CIRCUIT_BREAKER_FAILURE_THRESHOLD"
)
SERVICE_BREAKER_RECOVERY_TIMEOUT_ENV_VAR = (
    "OPENMED_SERVICE_CIRCUIT_BREAKER_RECOVERY_TIMEOUT_SECONDS"
)
DEFAULT_SERVICE_BATCH_MAX_SIZE = 8
DEFAULT_SERVICE_BATCH_MAX_WAIT_MS = 5.0
DEFAULT_SERVICE_BATCH_MAX_QUEUE_SIZE = 256
DEFAULT_SERVICE_BATCH_HIGH_WATERMARK = DEFAULT_SERVICE_BATCH_MAX_QUEUE_SIZE
DEFAULT_SERVICE_BATCH_LOW_WATERMARK = DEFAULT_SERVICE_BATCH_HIGH_WATERMARK // 2
DEFAULT_SERVICE_BATCH_MAX_QUEUE_WAIT_MS = 1000.0
DEFAULT_SERVICE_SHUTDOWN_DRAIN_SECONDS = 30.0
DEFAULT_SERVICE_STREAM_WRITE_IDLE_SECONDS = 30.0
DEFAULT_SERVICE_STREAM_MAX_EVENTS = 100_000
MAX_SERVICE_STREAM_MAX_EVENTS = 10_000_000
DEFAULT_SERVICE_SHUTDOWN_RELEASE_SECONDS = DEFAULT_RELEASE_SECONDS
DEFAULT_SERVICE_CONCURRENCY_WAIT_SECONDS = 0.05
DEFAULT_SERVICE_TRUSTED_PROXY_HOPS = 1
DEFAULT_SERVICE_THROTTLE_MAX_TRACKED_KEYS = 10_000
DEFAULT_MLX_PAGED_KV_CACHE_PAGE_TOKENS = 128
DEFAULT_MLX_PAGED_KV_CACHE_CHUNK_TOKENS = 512
DEFAULT_MLX_PAGED_KV_CACHE_BYTES_PER_TOKEN = 65_536
DEFAULT_SERVICE_RETRY_MAX_ATTEMPTS = 3
DEFAULT_SERVICE_RETRY_BACKOFF_INITIAL_SECONDS = 0.05
DEFAULT_SERVICE_RETRY_BACKOFF_MULTIPLIER = 2.0
DEFAULT_SERVICE_RETRY_BACKOFF_MAX_SECONDS = 1.0
DEFAULT_SERVICE_RETRY_BACKOFF_JITTER_SECONDS = 0.01
DEFAULT_SERVICE_BREAKER_FAILURE_THRESHOLD = 3
DEFAULT_SERVICE_BREAKER_RECOVERY_TIMEOUT_SECONDS = 30.0


IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


@dataclass(frozen=True)
class TrustedProxyConfig:
    """Reverse proxies whose ``X-Forwarded-For`` entries may identify clients.

    Attributes:
        networks: Proxy addresses or CIDR networks. When empty, forwarding
            headers are ignored and the direct peer identifies the client.
        hops: Maximum number of trusted proxies, counting the direct peer,
            skipped while reading ``X-Forwarded-For`` from right to left.
    """

    networks: tuple[IPNetwork, ...] = ()
    hops: int = DEFAULT_SERVICE_TRUSTED_PROXY_HOPS

    @property
    def enabled(self) -> bool:
        """Return whether any forwarding header may be honored."""
        return bool(self.networks)


@dataclass(frozen=True)
class ServiceBatchingConfig:
    """Dynamic batching settings for REST model-backed endpoints."""

    enabled: bool = False
    max_batch_size: int = DEFAULT_SERVICE_BATCH_MAX_SIZE
    max_wait_ms: float = DEFAULT_SERVICE_BATCH_MAX_WAIT_MS
    max_queue_size: int = DEFAULT_SERVICE_BATCH_MAX_QUEUE_SIZE
    high_watermark: int = DEFAULT_SERVICE_BATCH_HIGH_WATERMARK
    low_watermark: int = DEFAULT_SERVICE_BATCH_LOW_WATERMARK
    max_queue_wait_ms: float = DEFAULT_SERVICE_BATCH_MAX_QUEUE_WAIT_MS


@dataclass(frozen=True)
class ServiceCoalescingConfig:
    """Request coalescing settings for REST model-backed endpoints."""

    enabled: bool = False


@dataclass(frozen=True)
class ServiceThrottleConfig:
    """Rate and concurrency limits for REST model-backed endpoints."""

    rate_limit_rps: float = 0.0
    rate_limit_burst: int = 0
    max_concurrency: int = 0
    concurrency_wait_seconds: float = DEFAULT_SERVICE_CONCURRENCY_WAIT_SECONDS
    key_by: str = "global"
    proxies: TrustedProxyConfig = TrustedProxyConfig()
    max_tracked_keys: int = DEFAULT_SERVICE_THROTTLE_MAX_TRACKED_KEYS

    @property
    def rate_limit_enabled(self) -> bool:
        """Return whether token-bucket rate limiting is active."""
        return self.rate_limit_rps > 0 and self.rate_limit_burst > 0

    @property
    def concurrency_enabled(self) -> bool:
        """Return whether in-flight concurrency limiting is active."""
        return self.max_concurrency > 0

    @property
    def enabled(self) -> bool:
        """Return whether any throttling gate is active."""
        return self.rate_limit_enabled or self.concurrency_enabled


def _setting(name: str, raw_value: Optional[str]) -> Any:
    # One parser for every service setting: the settings loader's.
    return parse_setting_value(name, raw_value)


def _loaded(settings: Optional[ServiceSettings]) -> ServiceSettings:
    return ServiceSettings.load() if settings is None else settings


def parse_memory_budget_bytes(raw_value: Optional[str], *, env_var: str) -> int:
    """Parse a memory budget string into bytes.

    Bare numbers are bytes. Decimal units (MB/GB) and binary units (MiB/GiB)
    are accepted to keep deployment configuration explicit.

    Args:
        raw_value: Raw size text; unset or blank means 0.
        env_var: Setting name reported when the value is invalid.

    Returns:
        The size in bytes.

    Raises:
        ValueError: If the value is not a size. The message names ``env_var``
            and never repeats the value.
    """
    if raw_value is None or not raw_value.strip():
        return 0
    try:
        return parse_byte_size(raw_value)
    except ValueError:
        pass
    raise ValueError(f"{env_var} must be a byte count or size like '512MiB'")


def parse_service_batching_enabled(raw_value: Optional[str]) -> bool:
    """Parse the dynamic-batching feature flag."""
    return _setting(SERVICE_BATCHING_ENABLED_ENV_VAR, raw_value)


def parse_service_coalescing_enabled(raw_value: Optional[str]) -> bool:
    """Parse the request-coalescing feature flag."""
    return _setting(SERVICE_COALESCING_ENABLED_ENV_VAR, raw_value)


def parse_service_resilience_enabled(raw_value: Optional[str]) -> bool:
    """Parse the resilience feature flag."""
    return _setting(SERVICE_RESILIENCE_ENABLED_ENV_VAR, raw_value)


def parse_service_batch_max_size(raw_value: Optional[str]) -> int:
    """Parse the configured dynamic-batching maximum size."""
    return _setting(SERVICE_BATCH_MAX_SIZE_ENV_VAR, raw_value)


def parse_service_batch_max_wait_ms(raw_value: Optional[str]) -> float:
    """Parse the configured dynamic-batching wait window in milliseconds."""
    return _setting(SERVICE_BATCH_MAX_WAIT_MS_ENV_VAR, raw_value)


def parse_service_batch_max_queue_size(raw_value: Optional[str]) -> int:
    """Parse the configured per-priority dynamic-batching queue capacity."""
    return _setting(SERVICE_BATCH_MAX_QUEUE_SIZE_ENV_VAR, raw_value)


def parse_service_batch_high_watermark(
    raw_value: Optional[str],
    *,
    default: int = DEFAULT_SERVICE_BATCH_HIGH_WATERMARK,
) -> int:
    """Parse the aggregate outstanding-request high watermark."""
    if raw_value is None or not raw_value.strip():
        return int(default)
    return _setting(SERVICE_BATCH_HIGH_WATERMARK_ENV_VAR, raw_value)


def parse_service_batch_low_watermark(
    raw_value: Optional[str],
    *,
    high_watermark: int,
) -> int:
    """Parse the depth below which hysteretic shedding stops.

    Raises:
        ServiceSettingsError: If the value is invalid or not below
            ``high_watermark``.
    """
    if raw_value is None or not raw_value.strip():
        return max(0, int(high_watermark) // 2)
    parsed = _setting(SERVICE_BATCH_LOW_WATERMARK_ENV_VAR, raw_value)
    if parsed >= high_watermark:
        raise ServiceSettingsError(
            [
                SettingIssue(
                    SERVICE_BATCH_LOW_WATERMARK_ENV_VAR,
                    CONFLICTING_SETTINGS,
                    related=SERVICE_BATCH_HIGH_WATERMARK_ENV_VAR,
                )
            ]
        )
    return parsed


def parse_service_batch_max_queue_wait_ms(raw_value: Optional[str]) -> float:
    """Parse the maximum time a request may wait before batch dispatch."""
    return _setting(SERVICE_BATCH_MAX_QUEUE_WAIT_MS_ENV_VAR, raw_value)


def parse_shadow_sample_rate(raw_value: Optional[str]) -> float:
    """Parse the fraction of de-identification requests compared in shadow.

    Args:
        raw_value: Raw ``OPENMED_SERVICE_SHADOW_SAMPLE_RATE`` value.

    Returns:
        A finite fraction from 0 to 1. Unset or blank disables sampling.

    Raises:
        ServiceSettingsError: If the value is not a number from 0 to 1. The
            message names the variable and never repeats the value.
    """
    return _setting(SERVICE_SHADOW_SAMPLE_RATE_ENV_VAR, raw_value)


def parse_shutdown_drain_seconds(raw_value: Optional[str]) -> float:
    """Parse the configured graceful-shutdown drain window in seconds."""
    return _setting(SERVICE_SHUTDOWN_DRAIN_ENV_VAR, raw_value)


def parse_shutdown_release_seconds(raw_value: Optional[str]) -> float:
    """Parse the flush-and-release window that follows the in-flight drain.

    Args:
        raw_value: Raw ``OPENMED_SERVICE_SHUTDOWN_RELEASE_SECONDS`` value.

    Returns:
        Finite, non-negative seconds; defaults to 5.
    """
    return _setting(SERVICE_SHUTDOWN_RELEASE_ENV_VAR, raw_value)


def parse_stream_write_idle_seconds(raw_value: Optional[str]) -> float:
    """Parse how long an NDJSON stream may stay blocked on one client write.

    Args:
        raw_value: Raw ``OPENMED_SERVICE_STREAM_WRITE_IDLE_SECONDS`` value.

    Returns:
        A positive, finite number of seconds. Blank values use the default.

    Raises:
        ServiceSettingsError: If the value is not a positive, finite number.
            The bound cannot be disabled.
    """
    return _setting(SERVICE_STREAM_WRITE_IDLE_ENV_VAR, raw_value)


def parse_stream_max_events(raw_value: Optional[str]) -> int:
    """Parse the maximum number of NDJSON events one stream may emit.

    Args:
        raw_value: Raw ``OPENMED_SERVICE_STREAM_MAX_EVENTS`` value.

    Returns:
        An event count between 1 and ``MAX_SERVICE_STREAM_MAX_EVENTS``. Blank
        values use the default.

    Raises:
        ServiceSettingsError: If the value is not an integer inside that
            range. The cap cannot be disabled.
    """
    return _setting(SERVICE_STREAM_MAX_EVENTS_ENV_VAR, raw_value)


def parse_service_rate_limit_rps(raw_value: Optional[str]) -> float:
    """Parse the configured token-bucket refill rate in requests per second."""
    return _setting(SERVICE_RATE_LIMIT_RPS_ENV_VAR, raw_value)


def parse_service_rate_limit_burst(raw_value: Optional[str]) -> int:
    """Parse the configured token-bucket burst capacity."""
    return _setting(SERVICE_RATE_LIMIT_BURST_ENV_VAR, raw_value)


def parse_service_max_concurrency(raw_value: Optional[str]) -> int:
    """Parse the configured maximum number of in-flight model requests."""
    return _setting(SERVICE_MAX_CONCURRENCY_ENV_VAR, raw_value)


def parse_service_concurrency_wait_seconds(raw_value: Optional[str]) -> float:
    """Parse the bounded wait before rejecting saturated requests."""
    return _setting(SERVICE_CONCURRENCY_WAIT_ENV_VAR, raw_value)


def parse_service_retry_max_attempts(raw_value: Optional[str]) -> int:
    """Parse the configured retry attempt cap."""
    return _setting(SERVICE_RETRY_MAX_ATTEMPTS_ENV_VAR, raw_value)


def parse_service_retry_backoff_multiplier(raw_value: Optional[str]) -> float:
    """Parse the exponential backoff multiplier."""
    return _setting(SERVICE_RETRY_BACKOFF_MULTIPLIER_ENV_VAR, raw_value)


def parse_service_breaker_failure_threshold(raw_value: Optional[str]) -> int:
    """Parse the circuit-breaker consecutive failure threshold."""
    return _setting(SERVICE_BREAKER_FAILURE_THRESHOLD_ENV_VAR, raw_value)


def parse_service_throttle_key(raw_value: Optional[str]) -> str:
    """Parse how throttle buckets are keyed: global, x-forwarded-for or peer."""
    return _setting(SERVICE_THROTTLE_KEY_ENV_VAR, raw_value)


def parse_service_trusted_proxies(raw_value: Optional[str]) -> tuple[IPNetwork, ...]:
    """Parse trusted reverse-proxy addresses and CIDR networks."""
    return _networks(_setting(SERVICE_TRUSTED_PROXIES_ENV_VAR, raw_value))


def parse_service_trusted_proxy_hops(raw_value: Optional[str]) -> int:
    """Parse the maximum number of trusted proxy hops to skip."""
    return _setting(SERVICE_TRUSTED_PROXY_HOPS_ENV_VAR, raw_value)


def parse_service_throttle_max_tracked_keys(raw_value: Optional[str]) -> int:
    """Parse the per-limiter bound on tracked client identities."""
    return _setting(SERVICE_THROTTLE_MAX_TRACKED_KEYS_ENV_VAR, raw_value)


def parse_service_trusted_proxy_config(
    settings: Optional[ServiceSettings] = None,
) -> TrustedProxyConfig:
    """Build the trusted reverse-proxy settings.

    The request throttle and the authentication-failure limiter both use this
    configuration, so a client resolves to the same identity in each.

    Args:
        settings: Validated service settings; loaded with
            :meth:`ServiceSettings.load` when omitted.

    Returns:
        Trusted proxy networks and the hop bound; empty networks by default.

    Raises:
        ServiceSettingsError: If the settings cannot be loaded.
    """
    runtime = _loaded(settings).runtime
    return TrustedProxyConfig(
        networks=_networks(runtime.trusted_proxies),
        hops=runtime.trusted_proxy_hops,
    )


def parse_service_throttle_config(
    settings: Optional[ServiceSettings] = None,
) -> ServiceThrottleConfig:
    """Build the throttling settings from validated service settings.

    Args:
        settings: Validated service settings; loaded with
            :meth:`ServiceSettings.load` when omitted.
    """
    settings = _loaded(settings)
    runtime = settings.runtime
    return ServiceThrottleConfig(
        rate_limit_rps=runtime.rate_limit_rps,
        rate_limit_burst=runtime.rate_limit_burst,
        max_concurrency=runtime.rate_limit_max_concurrency,
        concurrency_wait_seconds=runtime.concurrency_wait_seconds,
        key_by=runtime.throttle_key,
        proxies=parse_service_trusted_proxy_config(settings),
        max_tracked_keys=runtime.throttle_max_tracked_keys,
    )


def parse_service_batching_config(
    settings: Optional[ServiceSettings] = None,
) -> ServiceBatchingConfig:
    """Build the dynamic-batching settings from validated service settings.

    The high watermark defaults to the queue size and the low watermark to
    half of the high watermark.

    Args:
        settings: Validated service settings; loaded with
            :meth:`ServiceSettings.load` when omitted.
    """
    settings = _loaded(settings)
    runtime = settings.runtime
    high_watermark = (
        runtime.batch_high_watermark
        if settings.has_value(SERVICE_BATCH_HIGH_WATERMARK_ENV_VAR)
        else runtime.batch_max_queue_size
    )
    low_watermark = (
        runtime.batch_low_watermark
        if settings.has_value(SERVICE_BATCH_LOW_WATERMARK_ENV_VAR)
        else max(0, high_watermark // 2)
    )
    return ServiceBatchingConfig(
        enabled=runtime.batching_enabled,
        max_batch_size=runtime.batch_max_size,
        max_wait_ms=runtime.batch_max_wait_ms,
        max_queue_size=runtime.batch_max_queue_size,
        high_watermark=high_watermark,
        low_watermark=low_watermark,
        max_queue_wait_ms=runtime.batch_max_queue_wait_ms,
    )


def parse_service_coalescing_config(
    settings: Optional[ServiceSettings] = None,
) -> ServiceCoalescingConfig:
    """Build the request-coalescing settings from validated service settings.

    Args:
        settings: Validated service settings; loaded with
            :meth:`ServiceSettings.load` when omitted.
    """
    return ServiceCoalescingConfig(enabled=_loaded(settings).runtime.coalescing_enabled)


def parse_service_admission_config(
    settings: Optional[ServiceSettings] = None,
) -> AdmissionConfig:
    """Build the fair request-admission ceilings from validated settings.

    Args:
        settings: Validated service settings; loaded with
            :meth:`ServiceSettings.load` when omitted.
    """
    admission = _loaded(settings).admission
    return AdmissionConfig(
        max_concurrency=admission.max_concurrency,
        max_queue=admission.max_queue,
        principal_max_concurrency=admission.principal_max_concurrency,
        principal_max_queue=admission.principal_max_queue,
        namespace_max_concurrency=admission.namespace_max_concurrency,
        namespace_max_queue=admission.namespace_max_queue,
        namespace_claim=admission.namespace_claim or None,
        queue_timeout_seconds=admission.queue_timeout_seconds,
        retry_after_seconds=admission.retry_after_seconds,
    )


def parse_service_mlx_paged_kv_cache_config(
    settings: Optional[ServiceSettings] = None,
) -> PagedKVCacheConfig | None:
    """Build the optional MLX-LM paged KV-cache settings.

    Args:
        settings: Validated service settings; loaded with
            :meth:`ServiceSettings.load` when omitted.

    Returns:
        The cache settings, or ``None`` when the cache budget is zero.
    """
    runtime = _loaded(settings).runtime
    if runtime.mlx_paged_kv_cache_budget <= 0:
        return None
    return PagedKVCacheConfig(
        memory_budget_bytes=runtime.mlx_paged_kv_cache_budget,
        page_size_tokens=runtime.mlx_paged_kv_cache_page_tokens,
        chunk_size_tokens=runtime.mlx_paged_kv_cache_chunk_tokens,
        window_size_tokens=runtime.mlx_paged_kv_cache_window_tokens,
        bytes_per_token=runtime.mlx_paged_kv_cache_bytes_per_token,
    )


def parse_service_resilience_config(
    settings: Optional[ServiceSettings] = None,
) -> ServiceResilienceConfig:
    """Build the retry and circuit-breaker settings.

    Args:
        settings: Validated service settings; loaded with
            :meth:`ServiceSettings.load` when omitted.
    """
    runtime = _loaded(settings).runtime
    return ServiceResilienceConfig(
        enabled=runtime.resilience_enabled,
        max_attempts=runtime.retry_max_attempts,
        backoff_initial_seconds=runtime.retry_backoff_initial_seconds,
        backoff_multiplier=runtime.retry_backoff_multiplier,
        backoff_max_seconds=runtime.retry_backoff_max_seconds,
        backoff_jitter_seconds=runtime.retry_backoff_jitter_seconds,
        failure_threshold=runtime.circuit_breaker_failure_threshold,
        recovery_timeout_seconds=runtime.circuit_breaker_recovery_timeout_seconds,
    )


def parse_preload_models(raw_value: Optional[str]) -> Tuple[str, ...]:
    """Parse and validate the preload-model environment variable."""
    return _preload_models(_setting(SERVICE_PRELOAD_ENV_VAR, raw_value))


def _preload_models(names: Tuple[str, ...]) -> Tuple[str, ...]:
    models: list[str] = []
    for model_name in names:
        validated = validate_model_name(model_name)
        if validated not in models:
            models.append(validated)
    return tuple(models)


def _networks(entries: Tuple[str, ...]) -> tuple[IPNetwork, ...]:
    # The settings loader already checked that every entry is a network.
    return tuple(ipaddress.ip_network(entry, strict=False) for entry in entries)


class ModelNotServedError(ValueError, LegacyRootedError):
    """A network request selected a model outside the operator's served set."""

    code = "model_not_served"

    def __init__(self) -> None:
        super().__init__("model_not_served")


class StreamDeadlineExceeded(TimeoutError, LegacyRootedError):
    """A streaming request ran past its one request-wide deadline.

    Attributes:
        timeout_seconds: The configured deadline, in seconds. The exception
            carries no request content.
    """

    def __init__(self, timeout_seconds: float) -> None:
        self.timeout_seconds = float(timeout_seconds)
        super().__init__("stream_deadline_exceeded")


def _is_served_identifier(value: str) -> bool:
    # Deliberately pure: never expand a home directory or probe the filesystem.
    return (
        bool(
            re.fullmatch(
                r"[A-Za-z0-9_][A-Za-z0-9_.-]*(/[A-Za-z0-9_][A-Za-z0-9_.-]*)?", value
            )
        )
        and ".." not in value
    )


@dataclass
class ServiceRuntime:
    """Shared runtime state for the REST service."""

    profile: str
    config: OpenMedConfig
    preload_models: Tuple[str, ...] = ()
    served_models: Optional[Tuple[str, ...]] = field(default=None, kw_only=True)
    shadow_model: Optional[str] = field(default=None, kw_only=True)
    shadow_sample_rate: float = field(default=0.0, kw_only=True)
    max_resident_models: Optional[int] = None
    model_memory_budget_bytes: Optional[int] = None
    default_model_footprint_bytes: int = DEFAULT_MODEL_FOOTPRINT_BYTES
    model_admission_wait_seconds: float = DEFAULT_MEMORY_ADMISSION_WAIT_SECONDS
    default_keep_alive_seconds: Optional[float] = None
    shutdown_drain_seconds: float = DEFAULT_SERVICE_SHUTDOWN_DRAIN_SECONDS
    stream_write_idle_seconds: float = DEFAULT_SERVICE_STREAM_WRITE_IDLE_SECONDS
    stream_max_events: int = DEFAULT_SERVICE_STREAM_MAX_EVENTS
    shutdown_release_seconds: float = field(
        default=DEFAULT_SERVICE_SHUTDOWN_RELEASE_SECONDS, kw_only=True
    )
    batching: ServiceBatchingConfig = field(default_factory=ServiceBatchingConfig)
    coalescing: ServiceCoalescingConfig = field(default_factory=ServiceCoalescingConfig)
    throttle: ServiceThrottleConfig = field(default_factory=ServiceThrottleConfig)
    admission: AdmissionConfig = field(default_factory=AdmissionConfig, kw_only=True)
    paged_kv_cache: PagedKVCacheConfig | None = None
    resilience_config: ServiceResilienceConfig = field(
        default_factory=ServiceResilienceConfig
    )
    _loader_factory: Optional[Callable[[OpenMedConfig], ModelLoader]] = None
    _loader: Optional[ModelLoader] = None
    _warm_pool: Optional[WarmPool] = None
    _resilience: Optional[ResilienceManager] = None
    _loader_lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _workflow_store: Optional[Any] = field(default=None, init=False, repr=False)
    _workflow_store_lock: threading.RLock = field(
        default_factory=threading.RLock,
        init=False,
        repr=False,
    )
    _admission_controller: Optional[AdmissionController] = field(
        default=None,
        init=False,
        repr=False,
    )
    _drain: Optional[DrainCoordinator] = field(default=None, init=False, repr=False)

    metrics: Optional[Any] = None

    def __post_init__(self) -> None:
        if self.served_models is not None and any(
            not _is_served_identifier(item) for item in self.served_models
        ):
            raise ValueError(
                "Served model configuration must contain public identifiers only"
            )

        rate = self.shadow_sample_rate
        if (
            isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not 0 <= rate <= 1
        ):
            raise ValueError("Shadow sample rate must be between 0 and 1")
        if self.shadow_sample_rate:
            if self.shadow_model is None:
                raise ValueError(
                    f"{SERVICE_SHADOW_MODEL_ENV_VAR} is required when "
                    f"{SERVICE_SHADOW_SAMPLE_RATE_ENV_VAR} is above 0"
                )
            self.validate_served_model(self.shadow_model)
            if not is_local_only(self.config):
                raise ValueError("Shadow inference requires local-only model execution")
            active_models = set(self.preload_models)
            default_pii = self.config.pii_model or DEFAULT_SERVED_MODELS[1]
            if default_pii in self.served_model_ids():
                active_models.add(default_pii)
            if not self.get_loader().shadow_models_fit(
                active_models | {self.shadow_model}
            ):
                raise ValueError("Shadow model exceeds the configured warm-pool budget")

    @classmethod
    def from_settings(
        cls, settings: ServiceSettings, *, metrics: Optional[Any] = None
    ) -> "ServiceRuntime":
        """Create a runtime from validated service settings.

        Args:
            settings: Settings returned by :meth:`ServiceSettings.load`.
            metrics: Optional metrics registry the runtime reports to.

        Returns:
            The runtime; models load lazily or on :meth:`preload`.
        """
        profile = settings.profile if settings.profile is not None else "prod"
        runtime = settings.runtime
        return cls(
            profile=profile,
            config=OpenMedConfig.from_profile(profile),
            preload_models=_preload_models(runtime.preload_models),
            shadow_model=runtime.shadow_model or None,
            shadow_sample_rate=runtime.shadow_sample_rate,
            served_models=runtime.served_models,
            max_resident_models=runtime.max_resident_models,
            model_memory_budget_bytes=runtime.model_memory_budget_bytes,
            default_model_footprint_bytes=runtime.default_model_footprint_bytes,
            model_admission_wait_seconds=runtime.model_admission_wait_seconds,
            default_keep_alive_seconds=runtime.keep_alive,
            shutdown_drain_seconds=runtime.shutdown_drain_seconds,
            stream_write_idle_seconds=runtime.stream_write_idle_seconds,
            stream_max_events=runtime.stream_max_events,
            shutdown_release_seconds=runtime.shutdown_release_seconds,
            batching=parse_service_batching_config(settings),
            coalescing=parse_service_coalescing_config(settings),
            throttle=parse_service_throttle_config(settings),
            admission=parse_service_admission_config(settings),
            paged_kv_cache=parse_service_mlx_paged_kv_cache_config(settings),
            resilience_config=parse_service_resilience_config(settings),
            _loader_factory=ModelLoader,
            metrics=metrics,
        )

    @classmethod
    def from_env(cls, *, metrics: Optional[Any] = None) -> "ServiceRuntime":
        """Create a runtime from :meth:`ServiceSettings.load`.

        Raises:
            ServiceSettingsError: If any service setting is invalid.
        """
        return cls.from_settings(ServiceSettings.load(), metrics=metrics)

    def get_model_loader(self) -> ModelLoader:
        """Return the wrapped model loader, creating it on first use."""
        if self._loader is None:
            with self._loader_lock:
                if self._loader is None:
                    factory = self._loader_factory or ModelLoader
                    self._loader = factory(self.config)
        return self._loader

    def get_loader(self) -> WarmPool:
        """Return the shared warm-pool loader proxy."""
        if self._warm_pool is None:
            with self._loader_lock:
                if self._warm_pool is None:
                    self._warm_pool = WarmPool(
                        self.get_model_loader,
                        warm_models=self.preload_models,
                        max_resident_models=self.max_resident_models,
                        memory_budget_bytes=self.model_memory_budget_bytes,
                        default_model_footprint_bytes=(
                            self.default_model_footprint_bytes
                        ),
                        memory_admission_wait_seconds=(
                            self.model_admission_wait_seconds
                        ),
                        default_keep_alive_seconds=self.default_keep_alive_seconds,
                        metrics=self.metrics,
                    )
        return self._warm_pool

    @property
    def admission_controller(self) -> AdmissionController:
        """Return the fair-admission controller shared by every transport.

        REST, GraphQL and any other transport given this runtime draw on one
        principal, namespace and global budget.
        """
        if self._admission_controller is None:
            with self._loader_lock:
                if self._admission_controller is None:
                    self._admission_controller = AdmissionController(
                        self.admission,
                        metrics=self.metrics,
                    )
        return self._admission_controller

    def get_resilience(self) -> ResilienceManager:
        """Return the shared retry and circuit-breaker manager."""
        if self._resilience is None:
            with self._loader_lock:
                if self._resilience is None:
                    self._resilience = ResilienceManager(self.resilience_config)
        return self._resilience

    def get_drain_coordinator(self) -> DrainCoordinator:
        """Return this runtime's single-shot drain coordinator.

        The coordinator is created on first use with the configured drain and
        release windows. The runtime registers the resources it owns: the warm
        pool (fenced and released) and accelerators already in use (released
        back to the baseline captured here). REST, GraphQL, gRPC, jobs, and
        other surfaces built on this runtime register their own participants.

        Returns:
            The shared coordinator.
        """
        if self._drain is None:
            with self._loader_lock:
                if self._drain is None:
                    coordinator = DrainCoordinator(
                        DrainBudget(
                            drain_seconds=self.shutdown_drain_seconds,
                            release_seconds=self.shutdown_release_seconds,
                        ),
                        metrics=self.metrics,
                    )
                    coordinator.register(
                        WarmPoolDrainParticipant(lambda: self._warm_pool)
                    )
                    coordinator.register(
                        AcceleratorDrainParticipant(detect_accelerator_devices())
                    )
                    self._drain = coordinator
        return self._drain

    def preload(self) -> None:
        """Warm configured model pipelines during service startup."""
        if not self.preload_models:
            return

        self.get_loader().preload()

    def run_model_request(
        self,
        model_name: str,
        keep_alive: Any,
        operation: Callable[[], Any],
    ) -> Any:
        """Run one model-backed operation with retry and breaker protection."""
        model_key = self._resolve_model_name(model_name)
        return self.get_resilience().execute(
            model_key,
            lambda: self._run_model_request_once(model_key, keep_alive, operation),
        )

    def _run_model_request_once(
        self,
        model_key: str,
        keep_alive: Any,
        operation: Callable[[], Any],
    ) -> Any:
        """Run one model-backed attempt and update idle-unload bookkeeping."""
        pool = self.get_loader()
        active_model_key = pool.begin_request(model_key)
        try:
            return operation()
        finally:
            pool.finish_request(active_model_key, keep_alive)

    async def stream_pii_extract(
        self,
        *,
        text: str,
        model_name: str,
        confidence_threshold: float,
        use_smart_merging: bool,
        lang: str,
        normalize_accents: Optional[bool],
        keep_alive: Any,
        chunk_size: int,
        window_chars: int,
        tokenizer_context_chars: int,
        max_entity_chars: int,
        timeout_seconds: Optional[float] = None,
        retain_abandoned_work: Optional[Callable[["asyncio.Future[Any]"], None]] = None,
    ) -> AsyncGenerator[Any, None]:
        """Yield incremental PII extraction events for a service request.

        One deadline spans every ``append`` and ``finish`` window. The deadline
        is checked before a window starts, so an expired request never starts
        new model work, and each window wait is bounded by the time left. A
        worker thread cannot be interrupted, so when the stream ends while a
        window is still running (deadline, cancellation, or the consumer
        closing the stream) the model reference is released only after that
        window returns.

        Args:
            text: Source text to classify. It never reaches logs or errors.
            model_name: Served model identifier.
            confidence_threshold: Minimum span confidence.
            use_smart_merging: Whether to merge adjacent subword spans.
            lang: PII language code.
            normalize_accents: Optional accent normalization override.
            keep_alive: Request-level keep-alive override.
            chunk_size: Characters appended per window.
            window_chars: Model input window size.
            tokenizer_context_chars: Recomputed tokenizer context.
            max_entity_chars: Longest entity the tail must keep open.
            timeout_seconds: Request-wide deadline in seconds. ``None`` uses
                the active profile timeout; ``0`` disables the deadline.
            retain_abandoned_work: Optional callback that receives a window
                future the stream stopped waiting for while it still runs, so
                admission capacity can stay held until it settles.

        Yields:
            Streaming token-classification events.

        Raises:
            StreamDeadlineExceeded: If the deadline passes before every window
                completes. Events already yielded remain valid; no later events
                follow.
        """
        import openmed
        from openmed.processing.advanced_ner import StreamingTokenClassifier

        loop = asyncio.get_running_loop()
        if timeout_seconds is None:
            timeout_seconds = float(getattr(self.config, "timeout", 0) or 0)
        timeout_seconds = float(timeout_seconds)
        deadline = loop.time() + timeout_seconds if timeout_seconds > 0 else None
        model_key = self.begin_model_request(model_name)

        def classify(window_text: str) -> Any:
            return openmed.extract_pii(
                window_text,
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                config=self.config,
                use_smart_merging=use_smart_merging,
                lang=lang,
                normalize_accents=normalize_accents,
                loader=self.get_loader(),
            )

        streamer = StreamingTokenClassifier(
            classify,
            window_chars=window_chars,
            tokenizer_context_chars=tokenizer_context_chars,
            max_entity_chars=max_entity_chars,
            confidence_threshold=confidence_threshold,
        )

        window: Optional[asyncio.Future[Any]] = None
        try:
            for chunk in _iter_text_chunks(text, chunk_size):
                window = _start_stream_window(
                    loop, deadline, timeout_seconds, streamer.append, chunk
                )
                events = await _await_stream_window(window, deadline, timeout_seconds)
                for event in events:
                    yield event
                await asyncio.sleep(0)
            window = _start_stream_window(
                loop, deadline, timeout_seconds, streamer.finish
            )
            events = await _await_stream_window(window, deadline, timeout_seconds)
            for event in events:
                yield event
        finally:
            self._release_stream_model(
                model_key, keep_alive, window, retain_abandoned_work
            )

    def _release_stream_model(
        self,
        model_key: str,
        keep_alive: Any,
        window: Optional["asyncio.Future[Any]"],
        retain_abandoned_work: Optional[Callable[["asyncio.Future[Any]"], None]],
    ) -> None:
        """Release a stream's model reference once its last window has settled.

        The recorded resilience outcome is the worker's own result, so stream
        control (deadline, disconnect, slow consumer) never counts as a model
        failure, matching the shielded single-shot timeout path.
        """
        if window is None or window.done():
            self.finish_model_request(
                model_key, keep_alive, _stream_window_outcome(window)
            )
            return

        def settled(done: "asyncio.Future[Any]") -> None:
            try:
                self.finish_model_request(
                    model_key, keep_alive, _stream_window_outcome(done)
                )
            except Exception as exc:
                # A loop callback has no caller; report only the type name.
                _LOGGER.warning(
                    "Deferred stream model release failed (%s)", type(exc).__name__
                )

        # Callbacks run on the event loop in registration order: the model
        # reference is released before any retained admission is returned.
        window.add_done_callback(settled)
        if retain_abandoned_work is not None:
            retain_abandoned_work(window)

    def begin_model_request(self, model_name: str) -> str:
        """Mark a resolved model as active and cancel pending idle unload."""
        model_key = self._resolve_model_name(model_name)
        resilience = self.get_resilience()
        resilience.check_available(model_key)
        try:
            return self.get_loader().begin_request(model_key)
        except Exception as exc:
            resilience.record_error(model_key, exc)
            raise

    def finish_model_request(
        self,
        model_key: str,
        keep_alive: Any,
        error: Optional[BaseException] = None,
    ) -> None:
        """Mark a model request as complete and schedule idle unloading."""
        finish_error: Optional[BaseException] = None
        try:
            self.get_loader().finish_request(model_key, keep_alive)
        except Exception as exc:
            finish_error = exc
        if error is None and finish_error is None:
            self.get_resilience().record_success(model_key)
        elif finish_error is not None:
            self.get_resilience().record_error(model_key, finish_error)
        else:
            self.get_resilience().record_error(model_key, error)
        if finish_error is not None:
            raise finish_error

    def circuit_breaker_state_counts(self) -> dict[str, int]:
        """Return aggregate circuit-breaker states without model/backend labels."""
        return self.get_resilience().state_counts()

    def unload_model(self, model_name: str) -> Dict[str, Any]:
        """Unload one inactive model from the shared loader cache."""
        self.validate_served_model(model_name)
        return self.get_loader().unload_model(model_name)

    def unload_all_models(self) -> Dict[str, Any]:
        """Unload every inactive model from the shared loader cache."""
        return self.get_loader().unload_all_models()

    def loaded_models(self) -> Dict[str, Any]:
        """Return cache and keep-alive status for the service runtime."""
        if self._warm_pool is None and self._loader is None:
            result: Dict[str, Any] = {
                "default_keep_alive_seconds": self.default_keep_alive_seconds,
                "max_resident_models": self.max_resident_models,
                "memory_budget_bytes": self.model_memory_budget_bytes,
                "resident_memory_bytes": 0,
                "pending_memory_bytes": 0,
                "memory_admission_wait_seconds": (self.model_admission_wait_seconds),
                "warm_models": list(self.preload_models),
                "models": {},
            }
        else:
            result = dict(self.get_loader().loaded_models())
        result["served_models"] = list(self.served_model_ids())
        result["model_policy"] = self.model_policy_report()
        return result

    def served_model_ids(self) -> tuple[str, ...]:
        """Return the operator-selected public ids without filesystem inspection."""
        candidates = self.served_models
        if candidates is None:
            candidates = (*DEFAULT_SERVED_MODELS, *self.preload_models)
            if self.config.pii_model:
                candidates += (self.config.pii_model,)
        return tuple(
            sorted({item for item in candidates if _is_served_identifier(item)})
        )

    def validate_served_model(self, model_name: str) -> str:
        """Reject undeclared identifiers before logging, loading, or path probing."""
        if (
            not _is_served_identifier(model_name)
            or model_name not in self.served_model_ids()
        ):
            raise ModelNotServedError()
        return model_name

    def model_policy_report(self) -> dict[str, Any]:
        """Expose value-free production findings for deployment self-checks."""
        return {
            "explicit": self.served_models is not None,
            "findings": ["served_models_not_explicit"]
            if self.profile == "prod" and self.served_models is None
            else [],
        }

    def get_workflow_store(self) -> Any:
        """Return the in-process MCP workflow state store."""
        if self._workflow_store is None:
            with self._workflow_store_lock:
                if self._workflow_store is None:
                    from openmed.mcp.workflow import WorkflowStateStore

                    self._workflow_store = WorkflowStateStore()
        return self._workflow_store

    def record_speculative_decode(self, metrics: Any) -> None:
        """Forward aggregate speculative decode metrics to the metrics registry."""
        if self.metrics is None:
            return
        recorder = getattr(self.metrics, "record_speculative_decode", None)
        if callable(recorder):
            recorder(metrics)

    def _resolve_keep_alive_seconds(self, keep_alive: Any) -> Optional[float]:
        if keep_alive is None:
            return self.default_keep_alive_seconds
        return parse_keep_alive(keep_alive)

    def _resolve_model_name(self, model_name: str) -> str:
        validated = self.validate_served_model(model_name)
        loader = self.get_model_loader()
        resolver = getattr(loader, "resolve_model_name", None)
        if callable(resolver):
            return resolver(validated)
        return validated


def _iter_text_chunks(text: str, chunk_size: int):
    chunk_size = max(1, int(chunk_size))
    for index in range(0, len(text), chunk_size):
        yield text[index : index + chunk_size]


def _start_stream_window(
    loop: asyncio.AbstractEventLoop,
    deadline: Optional[float],
    timeout_seconds: float,
    func: Callable[..., Any],
    *args: Any,
) -> "asyncio.Future[Any]":
    """Start one blocking stream window in a worker thread, or refuse late.

    The returned future settles only when the worker thread returns, so it is
    the handle for deferring cleanup of a window the caller stopped awaiting.
    """
    if deadline is not None and deadline - loop.time() <= 0:
        raise StreamDeadlineExceeded(timeout_seconds)
    context = contextvars.copy_context()
    return loop.run_in_executor(None, functools.partial(context.run, func, *args))


async def _await_stream_window(
    window: "asyncio.Future[Any]",
    deadline: Optional[float],
    timeout_seconds: float,
) -> Any:
    """Wait for a window without cancelling it, bounded by the time left."""
    if deadline is None:
        return await asyncio.shield(window)
    remaining = deadline - asyncio.get_running_loop().time()
    try:
        return await asyncio.wait_for(asyncio.shield(window), max(remaining, 0.0))
    except TimeoutError:
        if window.done():
            # The worker itself raised TimeoutError; surface its own outcome.
            return window.result()
        raise StreamDeadlineExceeded(timeout_seconds) from None


def _stream_window_outcome(
    window: Optional["asyncio.Future[Any]"],
) -> Optional[BaseException]:
    if window is None or window.cancelled():
        return None
    return window.exception()
