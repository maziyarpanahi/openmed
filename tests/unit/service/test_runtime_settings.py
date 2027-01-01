"""Tests for building the service runtime from validated settings."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from openmed.service import runtime as rt
from openmed.service.app import create_app
from openmed.service.settings import (
    CONFLICTING_SETTINGS,
    INVALID_VALUE,
    ServiceSettings,
    ServiceSettingsError,
    SettingIssue,
)

RUNTIME_SOURCE = Path(rt.__file__)
LOOPBACK_BASE_URL = "http://127.0.0.1"
SENTINEL = "synthetic-runtime-sentinel-7d20"
PREFLIGHT_PATH = "/experimental/multimodal/preflight"


@pytest.fixture(autouse=True)
def _clean_service_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("OPENMED_SERVICE_") or name == "OPENMED_PROFILE":
            monkeypatch.delenv(name)


def _settings(**values: str) -> ServiceSettings:
    environ = {"OPENMED_PROFILE": "test"}
    environ.update({f"OPENMED_SERVICE_{key}": value for key, value in values.items()})
    return ServiceSettings.load(environ)


def _has_preflight_route(app) -> bool:
    return any(getattr(route, "path", None) == PREFLIGHT_PATH for route in app.routes)


def _issues(environ: dict[str, str]) -> tuple[SettingIssue, ...]:
    with pytest.raises(ServiceSettingsError) as caught:
        ServiceSettings.load(environ)
    return caught.value.issues


def test_runtime_module_never_reads_the_environment() -> None:
    tree = ast.parse(RUNTIME_SOURCE.read_text(encoding="utf-8"))
    reads = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
        and node.attr in {"getenv", "environ", "environb", "getenvb"}
    ]
    imports_os = any(
        isinstance(node, ast.Import) and any(a.name == "os" for a in node.names)
        for node in ast.walk(tree)
    )

    assert reads == []
    assert not imports_os


def test_from_settings_uses_the_given_settings_not_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_SIZE", "2")
    monkeypatch.setenv("OPENMED_SERVICE_RATE_LIMIT_RPS", "9")
    settings = _settings(
        BATCHING_ENABLED="true",
        BATCH_MAX_SIZE="12",
        BATCH_MAX_WAIT_MS="3.5",
        RATE_LIMIT_RPS="2.5",
        RATE_LIMIT_BURST="5",
        THROTTLE_KEY="peer",
        COALESCING_ENABLED="true",
        RESILIENCE_ENABLED="false",
        RETRY_MAX_ATTEMPTS="4",
        KEEP_ALIVE="90s",
        MAX_RESIDENT_MODELS="3",
        MODEL_MEMORY_BUDGET_BYTES="2GiB",
        STREAM_MAX_EVENTS="50",
        SHUTDOWN_DRAIN_SECONDS="7",
        ADMISSION_MAX_CONCURRENCY="6",
        ADMISSION_NAMESPACE_CLAIM="tenant",
        TRUSTED_PROXIES="10.0.0.0/8, 192.0.2.1",
        TRUSTED_PROXY_HOPS="2",
    )

    runtime = rt.ServiceRuntime.from_settings(settings)

    assert runtime.profile == "test"
    assert runtime.batching.enabled is True
    assert runtime.batching.max_batch_size == 12
    assert runtime.batching.max_wait_ms == 3.5
    assert runtime.throttle.rate_limit_rps == 2.5
    assert runtime.throttle.rate_limit_burst == 5
    assert runtime.throttle.key_by == "peer"
    assert [str(net) for net in runtime.throttle.proxies.networks] == [
        "10.0.0.0/8",
        "192.0.2.1/32",
    ]
    assert runtime.throttle.proxies.hops == 2
    assert runtime.coalescing.enabled is True
    assert runtime.resilience_config.enabled is False
    assert runtime.resilience_config.max_attempts == 4
    assert runtime.default_keep_alive_seconds == 90.0
    assert runtime.max_resident_models == 3
    assert runtime.model_memory_budget_bytes == 2 * 1024**3
    assert runtime.stream_max_events == 50
    assert runtime.shutdown_drain_seconds == 7.0
    assert runtime.admission_controller.config.max_concurrency == 6
    assert runtime.admission_controller.config.namespace_claim == "tenant"


def test_from_env_is_from_settings_over_the_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_SIZE", "9")
    monkeypatch.setenv("OPENMED_SERVICE_COALESCING_ENABLED", "true")

    from_env = rt.ServiceRuntime.from_env()
    from_settings = rt.ServiceRuntime.from_settings(ServiceSettings.load())

    assert from_env.batching == from_settings.batching
    assert from_env.coalescing == from_settings.coalescing
    assert from_env.throttle == from_settings.throttle
    assert from_env.batching.max_batch_size == 9


def test_from_env_reports_every_invalid_setting_without_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_SIZE", SENTINEL)
    monkeypatch.setenv("OPENMED_SERVICE_STREAM_MAX_EVENTS", "0")

    with pytest.raises(ServiceSettingsError) as caught:
        rt.ServiceRuntime.from_env()

    assert caught.value.issues == (
        SettingIssue("OPENMED_SERVICE_BATCH_MAX_SIZE", INVALID_VALUE),
        SettingIssue("OPENMED_SERVICE_STREAM_MAX_EVENTS", INVALID_VALUE),
    )
    assert SENTINEL not in str(caught.value)


def test_unset_profile_runs_the_runtime_as_prod() -> None:
    settings = ServiceSettings.load({})

    assert settings.profile is None
    assert rt.ServiceRuntime.from_settings(settings).profile == "prod"


def test_batch_watermarks_derive_from_the_queue_size() -> None:
    derived = rt.parse_service_batching_config(_settings(BATCH_MAX_QUEUE_SIZE="40"))
    explicit_high = rt.parse_service_batching_config(
        _settings(BATCH_MAX_QUEUE_SIZE="40", BATCH_HIGH_WATERMARK="30")
    )
    explicit_both = rt.parse_service_batching_config(
        _settings(BATCH_HIGH_WATERMARK="30", BATCH_LOW_WATERMARK="10")
    )

    blank = rt.parse_service_batching_config(
        _settings(
            BATCH_MAX_QUEUE_SIZE="40", BATCH_HIGH_WATERMARK=" ", BATCH_LOW_WATERMARK=""
        )
    )

    assert (derived.high_watermark, derived.low_watermark) == (40, 20)
    # A blank watermark is unset, as in 4.x.
    assert (blank.high_watermark, blank.low_watermark) == (40, 20)
    assert (explicit_high.high_watermark, explicit_high.low_watermark) == (30, 15)
    assert (explicit_both.high_watermark, explicit_both.low_watermark) == (30, 10)


def test_low_watermark_above_derived_high_watermark_fails_at_load() -> None:
    issues = _issues(
        {
            "OPENMED_SERVICE_BATCH_MAX_QUEUE_SIZE": "8",
            "OPENMED_SERVICE_BATCH_LOW_WATERMARK": "8",
        }
    )

    assert issues == (
        SettingIssue(
            "OPENMED_SERVICE_BATCH_LOW_WATERMARK",
            CONFLICTING_SETTINGS,
            related="OPENMED_SERVICE_BATCH_HIGH_WATERMARK",
        ),
    )


def test_served_models_distinguish_unset_from_blank() -> None:
    unset = rt.ServiceRuntime.from_settings(_settings())
    blank = rt.ServiceRuntime.from_settings(_settings(SERVED_MODELS=" "))
    listed = rt.ServiceRuntime.from_settings(
        _settings(SERVED_MODELS="OpenMed/model-a, OpenMed/model-b")
    )

    assert unset.served_models is None
    assert blank.served_models == ()
    assert listed.served_models == ("OpenMed/model-a", "OpenMed/model-b")


def test_preload_models_are_validated_and_deduplicated() -> None:
    runtime = rt.ServiceRuntime.from_settings(
        _settings(PRELOAD_MODELS="OpenMed/model-a, OpenMed/model-a ,OpenMed/model-b")
    )

    assert runtime.preload_models == ("OpenMed/model-a", "OpenMed/model-b")


def test_paged_kv_cache_is_built_only_with_a_budget() -> None:
    assert rt.parse_service_mlx_paged_kv_cache_config(_settings()) is None

    config = rt.parse_service_mlx_paged_kv_cache_config(
        _settings(MLX_PAGED_KV_CACHE_BUDGET="1MiB", MLX_PAGED_KV_CACHE_PAGE_TOKENS="8")
    )

    assert config is not None
    assert config.memory_budget_bytes == 1024**2
    assert config.page_size_tokens == 8


@pytest.mark.parametrize("alias", ["xff", "process", "client", "remote"])
def test_throttle_key_aliases_are_rejected(alias: str) -> None:
    assert _issues({"OPENMED_SERVICE_THROTTLE_KEY": alias}) == (
        SettingIssue("OPENMED_SERVICE_THROTTLE_KEY", INVALID_VALUE),
    )
    with pytest.raises(ServiceSettingsError):
        rt.parse_service_throttle_key(alias)


def test_invalid_trusted_proxy_fails_at_load_without_the_value() -> None:
    with pytest.raises(ServiceSettingsError) as caught:
        ServiceSettings.load(
            {"OPENMED_SERVICE_TRUSTED_PROXIES": f"10.0.0.0/8,{SENTINEL}"}
        )

    assert caught.value.issues == (
        SettingIssue("OPENMED_SERVICE_TRUSTED_PROXIES", INVALID_VALUE),
    )
    assert SENTINEL not in str(caught.value)


@pytest.mark.parametrize(
    ("parser", "raw", "expected"),
    [
        (rt.parse_service_batch_max_size, "8", 8),
        (rt.parse_service_batch_max_size, None, rt.DEFAULT_SERVICE_BATCH_MAX_SIZE),
        (rt.parse_service_batching_enabled, "on", True),
        (rt.parse_service_coalescing_enabled, "disabled", False),
        (rt.parse_service_rate_limit_rps, "1.5", 1.5),
        (
            rt.parse_shutdown_drain_seconds,
            "",
            rt.DEFAULT_SERVICE_SHUTDOWN_DRAIN_SECONDS,
        ),
        (rt.parse_stream_max_events, "25", 25),
    ],
)
def test_parse_helpers_use_the_loader_parser(parser, raw, expected) -> None:
    assert parser(raw) == expected


@pytest.mark.parametrize(
    ("parser", "name"),
    [
        (rt.parse_service_batch_max_size, "OPENMED_SERVICE_BATCH_MAX_SIZE"),
        (rt.parse_service_rate_limit_burst, "OPENMED_SERVICE_RATE_LIMIT_BURST"),
        (
            rt.parse_stream_write_idle_seconds,
            "OPENMED_SERVICE_STREAM_WRITE_IDLE_SECONDS",
        ),
    ],
)
def test_parse_helpers_report_the_setting_name_only(parser, name) -> None:
    with pytest.raises(ServiceSettingsError) as caught:
        parser(SENTINEL)

    assert caught.value.issues == (SettingIssue(name, INVALID_VALUE),)
    assert SENTINEL not in str(caught.value)


def test_create_app_builds_the_runtime_from_its_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(
        BATCH_MAX_SIZE="6",
        COALESCING_ENABLED="true",
        SYSTEM_ONE="true",
        EXPERIMENTAL_MULTIMODAL_PREFLIGHT="true",
    )
    app = create_app(settings=settings)
    # Changing the environment after creation must not change the runtime.
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_SIZE", "99")
    monkeypatch.setenv("OPENMED_SERVICE_COALESCING_ENABLED", "false")

    with TestClient(app, base_url=LOOPBACK_BASE_URL):
        runtime = app.state.runtime

    assert runtime.batching.max_batch_size == 6
    assert runtime.coalescing.enabled is True
    assert app.state.system_one_enabled is True
    assert _has_preflight_route(app)


def test_create_app_flags_default_off() -> None:
    app = create_app(settings=_settings())

    assert app.state.system_one_enabled is False
    assert not _has_preflight_route(app)


def test_invalid_runtime_setting_fails_before_the_app_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_WAIT_MS", SENTINEL)

    with pytest.raises(ServiceSettingsError) as caught:
        create_app()

    assert caught.value.issues == (
        SettingIssue("OPENMED_SERVICE_BATCH_MAX_WAIT_MS", INVALID_VALUE),
    )
    assert SENTINEL not in str(caught.value)
