"""Tracing, metrics, logging, limits and job settings come from the loader."""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from openmed.service import (
    bulk_data,
    jobs,
    limits,
    metrics,
    request_limits,
    security_headers,
    tracing,
)
from openmed.service import logging as service_logging
from openmed.service.settings import (
    CONFLICTING_SETTINGS,
    INVALID_VALUE,
    ServiceSettings,
    ServiceSettingsError,
    check_service_settings,
)

ROOT = Path(__file__).resolve().parents[3]
MODULES = (
    "tracing",
    "metrics",
    "logging",
    "limits",
    "request_limits",
    "jobs",
    "bulk_data",
    "security_headers",
)
CANARY = "synthetic-canary-value"
DIGEST_KEY = "synthetic-digest-key-" + "0" * 24


@pytest.fixture(autouse=True)
def clean_service_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(("OPENMED_SERVICE_", "OPENMED_PRIVACY_PROXY_")):
            monkeypatch.delenv(name)
    monkeypatch.delenv("OPENMED_PROFILE", raising=False)


def _issues(error: ServiceSettingsError) -> list[tuple[str, str]]:
    return [(issue.name, issue.code) for issue in error.issues]


def _environment_reads(tree: ast.AST) -> list[int]:
    """Return line numbers that read the process environment."""

    stores: set[int] = set()
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else []
        for target in targets:
            if isinstance(target, ast.Subscript):
                stores.add(id(target.value))
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            if any(alias.name in {"environ", "getenv"} for alias in node.names):
                lines.append(node.lineno)
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
            and node.attr in {"environ", "getenv", "environb", "getenvb"}
            and id(node) not in stores
        ):
            lines.append(node.lineno)
    return sorted(lines)


@pytest.mark.parametrize("module", MODULES)
def test_module_does_not_read_the_environment(module: str) -> None:
    path = ROOT / "openmed" / "service" / f"{module}.py"

    assert _environment_reads(ast.parse(path.read_text(encoding="utf-8"))) == []


def test_environment_read_check_catches_reads_but_not_launcher_writes() -> None:
    source = (
        "import os\n"
        "from os import getenv\n"
        "a = os.getenv('OPENMED_SERVICE_X')\n"
        "b = os.environ.get('OPENMED_SERVICE_X')\n"
        "c = os.environ['OPENMED_SERVICE_X']\n"
        "os.environ['OPENMED_SERVICE_LISTEN_HOST'] = 'h'\n"
    )

    assert _environment_reads(ast.parse(source)) == [2, 3, 4, 5]


def test_invalid_metrics_flag_fails_at_settings_load_with_its_name() -> None:
    environ = {metrics.METRICS_ENABLED_ENV_VAR: CANARY}

    with pytest.raises(ServiceSettingsError) as caught:
        ServiceSettings.load(environ)

    assert _issues(caught.value) == [(metrics.METRICS_ENABLED_ENV_VAR, INVALID_VALUE)]
    assert metrics.METRICS_ENABLED_ENV_VAR in str(caught.value)
    assert CANARY not in str(caught.value)
    assert check_service_settings(environ)[0].code == INVALID_VALUE
    with pytest.raises(ServiceSettingsError):
        metrics.parse_metrics_enabled(CANARY)


def test_invalid_metrics_flag_stops_app_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openmed.service.app import create_app

    monkeypatch.setenv("OPENMED_PROFILE", "test")
    monkeypatch.setenv(metrics.METRICS_ENABLED_ENV_VAR, CANARY)

    with pytest.raises(ServiceSettingsError) as caught:
        create_app()

    assert _issues(caught.value) == [(metrics.METRICS_ENABLED_ENV_VAR, INVALID_VALUE)]
    assert CANARY not in str(caught.value)


def test_metrics_flag_comes_from_the_given_settings() -> None:
    on = ServiceSettings.load({metrics.METRICS_ENABLED_ENV_VAR: "Yes"})

    assert metrics.metrics_enabled_from_settings(on) is True
    assert metrics.metrics_enabled_from_settings(ServiceSettings.defaults()) is False
    assert metrics.parse_metrics_enabled(None) is False
    assert metrics.parse_metrics_enabled(" ") is False


@pytest.mark.parametrize(
    ("environ", "enabled"),
    [
        ({}, False),
        ({tracing.OTLP_ENDPOINT_ENV_VAR: "https://otel.example.test/v1"}, True),
        (
            {
                tracing.OTLP_ENDPOINT_ENV_VAR: "https://otel.example.test/v1",
                tracing.TRACING_ENABLED_ENV_VAR: "",
            },
            False,
        ),
        (
            {
                tracing.OTLP_ENDPOINT_ENV_VAR: "https://otel.example.test/v1",
                tracing.TRACING_ENABLED_ENV_VAR: "off",
            },
            False,
        ),
        ({tracing.TRACING_ENABLED_ENV_VAR: "on"}, True),
    ],
)
def test_tracing_follows_the_flag_or_the_endpoint(
    environ: dict[str, str], enabled: bool
) -> None:
    config = tracing.service_trace_config_from_settings(ServiceSettings.load(environ))

    assert config.enabled is enabled
    assert config.otlp_endpoint == environ.get(tracing.OTLP_ENDPOINT_ENV_VAR)


def test_tracing_headers_and_timeout_come_from_the_given_settings() -> None:
    settings = ServiceSettings.load(
        {
            tracing.OTLP_HEADERS_ENV_VAR: "X-Scope = clinic-a, X-Tenant=demo",
            tracing.OTLP_TIMEOUT_ENV_VAR: "2.5",
        }
    )

    config = tracing.service_trace_config_from_settings(settings)

    assert dict(config.otlp_headers) == {"X-Scope": "clinic-a", "X-Tenant": "demo"}
    assert config.otlp_timeout_seconds == 2.5
    assert "clinic-a" not in repr(settings.to_safe_dict())
    disabled = tracing.service_tracing_from_settings(settings)
    assert disabled.enabled is False


@pytest.mark.parametrize(
    "environ",
    [
        {tracing.OTLP_HEADERS_ENV_VAR: CANARY},
        {tracing.OTLP_HEADERS_ENV_VAR: f"={CANARY}"},
        {tracing.OTLP_TIMEOUT_ENV_VAR: "0"},
        {tracing.TRACING_ENABLED_ENV_VAR: CANARY},
    ],
)
def test_invalid_tracing_settings_fail_at_load_without_values(
    environ: dict[str, str],
) -> None:
    with pytest.raises(ServiceSettingsError) as caught:
        ServiceSettings.load(environ)

    assert _issues(caught.value) == [(next(iter(environ)), INVALID_VALUE)]
    assert CANARY not in str(caught.value)


def test_log_config_comes_from_the_given_settings() -> None:
    config = service_logging.service_log_config_from_settings(
        ServiceSettings.load(
            {
                service_logging.SERVICE_LOG_LEVEL_ENV_VAR: "off",
                service_logging.SERVICE_LOG_FORMAT_ENV_VAR: "PLAIN",
            }
        )
    )
    default = service_logging.service_log_config_from_settings(
        ServiceSettings.defaults()
    )

    assert (config.enabled, config.fmt) == (False, "plain")
    assert (default.level, default.fmt) == (logging.INFO, "json")


def test_log_format_outside_the_schema_fails_at_load() -> None:
    environ = {service_logging.SERVICE_LOG_FORMAT_ENV_VAR: CANARY}

    with pytest.raises(ServiceSettingsError) as caught:
        ServiceSettings.load(environ)

    assert _issues(caught.value) == [
        (service_logging.SERVICE_LOG_FORMAT_ENV_VAR, INVALID_VALUE)
    ]


def test_text_cap_reads_settings_or_the_current_value_leniently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = limits.SERVICE_MAX_TEXT_LENGTH_ENV_VAR
    settings = ServiceSettings.load({name: "5000"})

    assert limits.get_max_text_length(settings) == 5000
    assert limits.max_text_length_from_settings(ServiceSettings.defaults()) == (
        limits.DEFAULT_MAX_TEXT_LENGTH
    )
    monkeypatch.setenv(name, "7")
    assert limits.get_max_text_length() == 7
    monkeypatch.setenv(name, CANARY)
    assert limits.get_max_text_length() == limits.DEFAULT_MAX_TEXT_LENGTH


def test_request_and_connection_limits_come_from_the_given_settings() -> None:
    settings = ServiceSettings.load(
        {
            request_limits.MAX_REQUEST_BYTES_ENV_VAR: "2048",
            request_limits.REQUEST_BODY_TIMEOUT_ENV_VAR: "30",
            request_limits.LIMIT_CONCURRENCY_ENV_VAR: "16",
        }
    )

    assert (
        request_limits.request_limits_from_settings(settings).max_request_bytes == 2048
    )
    body = request_limits.request_body_read_limits_from_settings(settings)
    assert body.timeout_seconds == 30.0
    connections = request_limits.server_connection_limits_from_settings(settings)
    assert connections.limit_concurrency == 16
    defaults = ServiceSettings.defaults()
    assert request_limits.request_limits_from_settings(defaults) == (
        request_limits.OperationalLimits()
    )
    assert request_limits.server_connection_limits_from_settings(defaults) == (
        request_limits.ServerConnectionLimits()
    )


def test_privacy_proxy_byte_limit_keeps_its_own_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openmed.service.privacy_proxy.settings import (
        PRIVACY_PROXY_MAX_REQUEST_BYTES_ENV_VAR,
        privacy_proxy_request_limits_from_env,
    )

    monkeypatch.setenv(request_limits.MAX_REQUEST_BYTES_ENV_VAR, "4096")
    monkeypatch.setenv(PRIVACY_PROXY_MAX_REQUEST_BYTES_ENV_VAR, "1024")
    assert privacy_proxy_request_limits_from_env().max_request_bytes == 1024

    monkeypatch.setenv(PRIVACY_PROXY_MAX_REQUEST_BYTES_ENV_VAR, CANARY)
    with pytest.raises(ValueError) as caught:
        privacy_proxy_request_limits_from_env()
    assert PRIVACY_PROXY_MAX_REQUEST_BYTES_ENV_VAR in str(caught.value)
    assert CANARY not in str(caught.value)


def test_job_settings_come_from_the_given_settings(tmp_path: Path) -> None:
    settings = ServiceSettings.load(
        {
            jobs.SERVICE_JOBS_STORE_ENV_VAR: str(tmp_path / "jobs.json"),
            jobs.SERVICE_JOBS_MAX_ATTEMPTS_ENV_VAR: "5",
            jobs.SERVICE_JOBS_RETRY_BASE_ENV_VAR: "0",
            jobs.SERVICE_JOBS_MAX_PENDING_ENV_VAR: "9",
            jobs.SERVICE_JOBS_PAYLOAD_MODE_ENV_VAR: "Memory",
            jobs.SERVICE_JOBS_PAYLOAD_RETENTION_ENV_VAR: "120",
            jobs.SERVICE_JOBS_WORKERS_ENV_VAR: "1",
            jobs.SERVICE_JOBS_LEASE_ENV_VAR: "30",
            jobs.SERVICE_JOBS_RECONCILE_ENV_VAR: "0",
        }
    )

    assert jobs.jobs_retry_policy_from_settings(settings).max_attempts == 5
    assert jobs.job_admission_limits_from_settings(settings).max_pending_jobs == 9
    store = jobs.job_payload_store_from_settings(settings)
    assert (store.mode, store.max_retention_seconds) == ("memory", 120)
    queue = jobs.DeidentifyJobQueue.from_settings(
        SimpleNamespace(metrics=None),  # type: ignore[arg-type]
        settings,
    )
    try:
        assert queue.store.path == tmp_path / "jobs.json"
        assert queue.retry_policy.base_delay_seconds == 0
        assert queue.admission.limits.max_pending_jobs == 9
        assert queue.lease_seconds == 30
        assert queue.reconcile_interval_seconds is None
        assert queue.digests.keyed is False
    finally:
        queue.shutdown()


def test_job_digest_policy_comes_from_the_given_settings() -> None:
    keyed = jobs.JobDigestPolicy.from_settings(
        ServiceSettings.load(
            {
                "OPENMED_PROFILE": "prod",
                "OPENMED_SERVICE_DIGEST_KEY": DIGEST_KEY,
                "OPENMED_SERVICE_DIGEST_KEY_ID": "synthetic-key",
            }
        )
    )
    omitted = jobs.JobDigestPolicy.from_settings(
        ServiceSettings.load({"OPENMED_PROFILE": "prod"})
    )

    assert keyed.keyed and keyed.key.key_id == "synthetic-key"
    assert omitted.keyed is False


def test_bulk_settings_come_from_the_given_settings(tmp_path: Path) -> None:
    settings = ServiceSettings.load(
        {
            bulk_data.BULK_INPUT_ROOTS_ENV_VAR: f"{tmp_path / 'a'}, {tmp_path / 'b'}",
            bulk_data.BULK_OUTPUT_ROOT_ENV_VAR: str(tmp_path / "out"),
            bulk_data.BULK_MAX_RUNNING_JOBS_ENV_VAR: "3",
            bulk_data.BULK_MAX_RETAINED_JOBS_ENV_VAR: "12",
        }
    )

    policy = bulk_data.BulkStoragePolicy.from_settings(settings)
    bounds = bulk_data.bulk_job_bounds_from_settings(settings)

    assert policy.input_roots == (
        (tmp_path / "a").resolve(),
        (tmp_path / "b").resolve(),
    )
    assert policy.output_root == (tmp_path / "out").resolve()
    assert (bounds.max_running_jobs, bounds.max_retained_jobs) == (3, 12)


def test_bulk_running_ceiling_above_retained_cap_fails_at_load() -> None:
    environ = {
        bulk_data.BULK_MAX_RUNNING_JOBS_ENV_VAR: "9",
        bulk_data.BULK_MAX_RETAINED_JOBS_ENV_VAR: "8",
    }
    expected = [(bulk_data.BULK_MAX_RUNNING_JOBS_ENV_VAR, CONFLICTING_SETTINGS)]

    with pytest.raises(ServiceSettingsError) as caught:
        ServiceSettings.load(environ)

    assert _issues(caught.value) == expected
    assert caught.value.issues[0].related == bulk_data.BULK_MAX_RETAINED_JOBS_ENV_VAR
    assert [
        (issue.name, issue.code) for issue in check_service_settings(environ)
    ] == expected


def test_security_allowlists_come_from_the_given_settings() -> None:
    settings = ServiceSettings.load(
        {
            security_headers.SERVICE_CORS_ORIGINS_ENV_VAR: (
                "https://a.example, https://a.example"
            ),
            security_headers.SERVICE_TRUSTED_HOSTS_ENV_VAR: "api.example",
        }
    )

    config = security_headers.parse_service_security_config(settings)

    assert config.cors_origins == ("https://a.example",)
    assert config.trusted_hosts == ("api.example",)
    defaults = security_headers.parse_service_security_config(
        ServiceSettings.defaults()
    )
    assert defaults.trusted_hosts == security_headers.DEFAULT_TRUSTED_HOSTS
    wildcard = ServiceSettings.load(
        {security_headers.SERVICE_CORS_ORIGINS_ENV_VAR: "*"}
    )
    with pytest.raises(ValueError, match="exact origins"):
        security_headers.parse_service_security_config(wildcard)


def test_create_app_uses_the_given_settings_not_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from openmed.service.app import create_app

    monkeypatch.setenv("OPENMED_PROFILE", "test")
    settings = ServiceSettings.load(
        {
            "OPENMED_PROFILE": "test",
            metrics.METRICS_ENABLED_ENV_VAR: "true",
            request_limits.MAX_REQUEST_BYTES_ENV_VAR: "2048",
            request_limits.REQUEST_BODY_GRACE_ENV_VAR: "2.5",
            security_headers.SERVICE_TRUSTED_HOSTS_ENV_VAR: "api.example",
            bulk_data.BULK_MAX_RUNNING_JOBS_ENV_VAR: "2",
            bulk_data.BULK_OUTPUT_ROOT_ENV_VAR: str(tmp_path),
            limits.SERVICE_MAX_TEXT_LENGTH_ENV_VAR: "100",
        }
    )

    app = create_app(settings=settings)

    assert app.state.metrics is not None
    assert app.state.tracing.enabled is False
    assert app.state.operational_limits.max_request_bytes == 2048
    assert app.state.request_body_read_limits.grace_seconds == 2.5
    assert app.state.security.trusted_hosts == ("api.example",)
    assert app.state.bulk_job_bounds.max_running_jobs == 2
    assert app.state.bulk_storage.output_root == tmp_path.resolve()
    assert app.state.model_body_limit_bytes < 100_000


def test_enumerated_settings_match_case_insensitively() -> None:
    settings = ServiceSettings.load(
        {
            service_logging.SERVICE_LOG_FORMAT_ENV_VAR: "Text",
            jobs.SERVICE_JOBS_PAYLOAD_MODE_ENV_VAR: "ENCRYPTED",
        }
    )

    assert settings.value(service_logging.SERVICE_LOG_FORMAT_ENV_VAR) == "text"
    assert settings.value(jobs.SERVICE_JOBS_PAYLOAD_MODE_ENV_VAR) == "encrypted"
