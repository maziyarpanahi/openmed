"""Tests for the one validated service settings loader."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

from openmed.core.settings_registry import (
    SECTION_SERVICE,
    declared_setting_names,
    service_setting_findings,
    setting_declarations,
)
from openmed.service.settings import (
    CONFLICTING_SETTINGS,
    INVALID_SETTING_NAME,
    INVALID_VALUE,
    MISSING_REQUIRED_SETTING,
    NOT_ALLOWED_IN_SETTINGS_FILE,
    SETTINGS_FILE_ENV_VAR,
    SETTINGS_FILE_INVALID,
    SOURCE_DEFAULT,
    SOURCE_ENVIRONMENT,
    SOURCE_SECRET_FILE,
    SOURCE_SETTINGS_FILE,
    UNKNOWN_SETTING,
    SecretValue,
    ServiceSettings,
    ServiceSettingsError,
    SettingIssue,
    check_service_settings,
    parse_byte_size,
    parse_setting_value,
    setting_field,
    setting_fields,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SENTINEL = "synthetic-settings-sentinel-41c9"
BATCH_MAX_SIZE = "OPENMED_SERVICE_BATCH_MAX_SIZE"
API_KEYS = "OPENMED_SERVICE_AUTH_API_KEYS"
API_KEYS_FILE = "OPENMED_SERVICE_AUTH_API_KEYS_FILE"
OTLP_HEADERS = "OPENMED_SERVICE_OTLP_HEADERS"
OTLP_HEADERS_FILE = "OPENMED_SERVICE_OTLP_HEADERS_FILE"


def _issues(environ, **kwargs) -> list[SettingIssue]:
    with pytest.raises(ServiceSettingsError) as caught:
        ServiceSettings.load(environ, **kwargs)
    return list(caught.value.issues)


def _private_file(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


# -- schema coverage ------------------------------------------------------------


def test_every_declared_service_setting_maps_to_exactly_one_field():
    fields = setting_fields()
    names = [item.name for item in fields]

    gateway = {
        declaration.name
        for declaration in setting_declarations("mcp")
        if declaration.module == "openmed.service.security"
    }

    assert gateway == {
        "OPENMED_MCP_ALLOW_INSECURE_LOCALHOST",
        "OPENMED_MCP_AUTHORIZATION_SERVER_URL",
        "OPENMED_MCP_AUTH_ENABLED",
        "OPENMED_MCP_REQUIRED_SCOPES",
        "OPENMED_MCP_RESOURCE_URL",
        "OPENMED_MCP_STATE_CHANGE_SCOPES",
    }
    assert sorted(names) == sorted(declared_setting_names(SECTION_SERVICE) | gateway)
    assert len(set(names)) == len(names)
    locations = [(item.section, item.field) for item in fields]
    assert len(set(locations)) == len(locations)
    for item in fields:
        assert item.section == item.declaration.module.rsplit(".", 1)[-1]
        assert item.name.lower().endswith(item.field)
        assert getattr(
            ServiceSettings.defaults().section(item.section), item.field
        ) == (ServiceSettings.defaults().value(item.name))


def test_sections_follow_owning_modules_and_strip_section_prefixes():
    settings = ServiceSettings.defaults()

    assert settings.runtime.setting_name("batch_max_size") == BATCH_MAX_SIZE
    assert settings.auth.setting_name("enabled") == "OPENMED_SERVICE_AUTH_ENABLED"
    assert settings.mtls.setting_name("enabled") == "OPENMED_SERVICE_MTLS_ENABLED"
    assert settings.jobs.setting_name("workers") == "OPENMED_SERVICE_JOBS_WORKERS"
    assert settings.tracing.setting_name("otlp_endpoint") == (
        "OPENMED_SERVICE_OTLP_ENDPOINT"
    )
    assert settings.settings.setting_name("file") == SETTINGS_FILE_ENV_VAR
    assert {"runtime", "auth", "mtls", "tracing", "metrics", "jobs"} <= set(
        settings.sections
    )
    assert "privacy_gateway" in settings.sections
    assert "limits" in settings.sections


def test_defaults_match_every_declared_default():
    settings = ServiceSettings.defaults()

    for declaration in setting_declarations(SECTION_SERVICE):
        value = settings.value(declaration.name)
        if declaration.secret or not declaration.has_default:
            assert value is None
        else:
            assert value == declaration.default, declaration.name
        assert not settings.is_set(declaration.name)
        assert settings.source(declaration.name) == SOURCE_DEFAULT


# -- parsing and validation -------------------------------------------------------


def test_invalid_batch_size_names_the_variable_and_never_the_value():
    with pytest.raises(ServiceSettingsError) as caught:
        ServiceSettings.load({BATCH_MAX_SIZE: "abc"})

    message = str(caught.value)
    assert BATCH_MAX_SIZE in message
    assert "abc" not in message
    assert caught.value.issues == (SettingIssue(BATCH_MAX_SIZE, INVALID_VALUE),)
    assert "abc" not in "".join(traceback.format_exception_only(caught.value))
    assert caught.value.__cause__ is None and caught.value.__context__ is None


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        (BATCH_MAX_SIZE, "101"),
        (BATCH_MAX_SIZE, "0"),
        ("OPENMED_SERVICE_AUTH_ENABLED", SENTINEL),
        ("OPENMED_SERVICE_RATE_LIMIT_RPS", "nan"),
        ("OPENMED_SERVICE_LOG_FORMAT", SENTINEL),
        ("OPENMED_SERVICE_THROTTLE_KEY", "xff"),
        ("OPENMED_SERVICE_OTLP_ENDPOINT", "ftp://collector.invalid"),
        ("OPENMED_SERVICE_MODEL_MEMORY_BUDGET_BYTES", "12 parsecs"),
        ("OPENMED_SERVICE_KEEP_ALIVE", "-5"),
        ("OPENMED_SERVICE_AUTH_ROUTE_SCOPES", '{"a": NaN}'),
        (API_KEYS, SENTINEL),
    ],
)
def test_invalid_values_are_rejected_without_echo(name, raw):
    issues = _issues({name: raw})

    assert issues == [SettingIssue(name, INVALID_VALUE)]
    assert raw not in str(ServiceSettingsError(issues))


def test_values_parse_into_declared_types():
    settings = ServiceSettings.load(
        {
            BATCH_MAX_SIZE: " 16 ",
            "OPENMED_SERVICE_BATCHING_ENABLED": "on",
            "OPENMED_SERVICE_RATE_LIMIT_RPS": "2.5",
            "OPENMED_SERVICE_KEEP_ALIVE": "1h30m",
            "OPENMED_SERVICE_MODEL_MEMORY_BUDGET_BYTES": "2GiB",
            "OPENMED_SERVICE_PRELOAD_MODELS": "a, b,,",
            "OPENMED_SERVICE_AUTH_ROUTE_SCOPES": '{"POST /analyze": ["x"]}',
            "OPENMED_SERVICE_OTLP_ENDPOINT": "https://collector.example.test:4318",
        }
    )

    assert settings.runtime.batch_max_size == 16
    assert settings.runtime.batching_enabled is True
    assert settings.runtime.rate_limit_rps == 2.5
    assert settings.runtime.keep_alive == 5400.0
    assert settings.runtime.model_memory_budget_bytes == 2 * 1024**3
    assert settings.runtime.preload_models == ("a", "b")
    assert dict(settings.auth.route_scopes) == {"POST /analyze": ("x",)}
    assert settings.source(BATCH_MAX_SIZE) == SOURCE_ENVIRONMENT


def test_blank_values_use_defaults_but_count_as_set():
    settings = ServiceSettings.load(
        {
            BATCH_MAX_SIZE: "",
            "OPENMED_SERVICE_SERVED_MODELS": " ",
            "OPENMED_SERVICE_AUTH_JWT_MAX_LIFETIME_SECONDS": "",
            API_KEYS: "  ",
        }
    )

    assert settings.runtime.batch_max_size == 8
    assert settings.is_set(BATCH_MAX_SIZE)
    # A blank list that may be unset is an explicit empty list.
    assert settings.runtime.served_models == ()
    assert settings.auth.jwt_max_lifetime_seconds == 3600.0
    assert settings.is_set("OPENMED_SERVICE_AUTH_JWT_MAX_LIFETIME_SECONDS")
    assert settings.auth.api_keys is None
    assert not settings.is_set(API_KEYS)
    # ``has_value`` treats blank as unset, for defaults derived elsewhere.
    assert not settings.has_value(BATCH_MAX_SIZE)
    assert not settings.has_value("OPENMED_SERVICE_AUTH_JWT_MAX_LIFETIME_SECONDS")


def test_has_value_reports_configured_values_only():
    settings = ServiceSettings.load({BATCH_MAX_SIZE: "8"})

    assert settings.has_value(BATCH_MAX_SIZE)
    assert not settings.has_value("OPENMED_SERVICE_BATCH_MAX_WAIT_MS")
    assert settings != ServiceSettings.load({BATCH_MAX_SIZE: " "})


def test_parse_setting_value_shares_the_loader_parser():
    assert parse_setting_value(BATCH_MAX_SIZE, None) == 8
    assert parse_setting_value(BATCH_MAX_SIZE, "12") == 12
    with pytest.raises(ServiceSettingsError, match=BATCH_MAX_SIZE):
        parse_setting_value(BATCH_MAX_SIZE, "abc")
    with pytest.raises(KeyError):
        parse_setting_value("OPENMED_SERVICE_NOT_DECLARED", "1")
    assert parse_byte_size("512MiB") == 512 * 1024**2
    assert parse_byte_size("3") == 3
    with pytest.raises(ValueError):
        parse_byte_size("3 parsecs")


# -- unknown names ----------------------------------------------------------------


def test_unknown_name_fails_and_suggests_the_closest_declared_name():
    issues = _issues({"OPENMED_SERVICE_BATCH_MAX_SIZ": "8"})

    assert issues == [
        SettingIssue(
            "OPENMED_SERVICE_BATCH_MAX_SIZ", UNKNOWN_SETTING, suggestion=BATCH_MAX_SIZE
        )
    ]
    assert f"did you mean {BATCH_MAX_SIZE}?" in str(ServiceSettingsError(issues))


def test_unknown_name_without_a_close_match_has_no_suggestion():
    name = "OPENMED_SERVICE_" + "UNRECOGNIZED_OPTION"

    assert _issues({name: SENTINEL}) == [SettingIssue(name, UNKNOWN_SETTING)]


def test_unsafe_unknown_names_are_not_echoed():
    unsafe = "OPENMED_SERVICE_" + SENTINEL

    issues = _issues({unsafe: "1"})

    assert issues == [SettingIssue(INVALID_SETTING_NAME, UNKNOWN_SETTING)]
    assert SENTINEL not in str(ServiceSettingsError(issues))


def test_names_declared_in_other_sections_are_not_unknown():
    other = [
        declaration.name
        for declaration in setting_declarations()
        if declaration.name.startswith("OPENMED_SERVICE_")
        and declaration.section != SECTION_SERVICE
    ]
    assert other, "expected a service-prefixed setting owned by another section"

    ServiceSettings.load({name: "synthetic" for name in other})


def test_every_issue_is_reported_at_once():
    issues = _issues(
        {
            BATCH_MAX_SIZE: "abc",
            "OPENMED_SERVICE_RATE_LIMIT_RPS": "-1",
            "OPENMED_SERVICE_BATCH_MAX_SIZ": "8",
        }
    )

    assert [issue.name for issue in issues] == [
        "OPENMED_SERVICE_BATCH_MAX_SIZ",
        BATCH_MAX_SIZE,
        "OPENMED_SERVICE_RATE_LIMIT_RPS",
    ]


# -- cross-setting rules ----------------------------------------------------------


def test_low_watermark_must_stay_below_the_effective_high_watermark():
    low = "OPENMED_SERVICE_BATCH_LOW_WATERMARK"
    high = "OPENMED_SERVICE_BATCH_HIGH_WATERMARK"

    assert _issues({low: "256"}) == [
        SettingIssue(low, CONFLICTING_SETTINGS, related=high)
    ]
    # The high watermark defaults to the queue size.
    assert _issues({low: "20", "OPENMED_SERVICE_BATCH_MAX_QUEUE_SIZE": "10"}) == [
        SettingIssue(low, CONFLICTING_SETTINGS, related=high)
    ]
    ServiceSettings.load(
        {low: "5", high: "10", "OPENMED_SERVICE_BATCH_MAX_QUEUE_SIZE": "4"}
    )
    # A blank high watermark falls back to the queue size, as in 4.x.
    blank_high = {low: "20", high: " ", "OPENMED_SERVICE_BATCH_MAX_QUEUE_SIZE": "10"}
    assert _issues(blank_high) == [
        SettingIssue(low, CONFLICTING_SETTINGS, related=high)
    ]
    assert check_service_settings(blank_high) == [
        SettingIssue(low, CONFLICTING_SETTINGS, related=high)
    ]
    # A blank low watermark is unset and takes half the high watermark.
    ServiceSettings.load({low: "", "OPENMED_SERVICE_BATCH_MAX_QUEUE_SIZE": "4"})


def test_shadow_sampling_requires_a_shadow_model():
    rate = "OPENMED_SERVICE_SHADOW_SAMPLE_RATE"

    assert _issues({rate: "0.5"}) == [
        SettingIssue(
            rate, MISSING_REQUIRED_SETTING, related="OPENMED_SERVICE_SHADOW_MODEL"
        )
    ]
    ServiceSettings.load({rate: "0.5", "OPENMED_SERVICE_SHADOW_MODEL": "candidate"})


# -- secrets ------------------------------------------------------------------------


def test_secret_file_values_are_loaded_but_never_exposed(tmp_path):
    keys = json.dumps([{"id": "synthetic", "key_hash": "sha256:" + "a" * 64}])
    keys_file = _private_file(tmp_path / "api-keys.json", keys)
    headers_file = _private_file(
        tmp_path / "otlp", f"authorization=Bearer {SENTINEL}\n"
    )

    settings = ServiceSettings.load(
        {API_KEYS_FILE: str(keys_file), OTLP_HEADERS_FILE: str(headers_file)}
    )

    assert settings.secret(OTLP_HEADERS) == f"authorization=Bearer {SENTINEL}"
    assert settings.secret(API_KEYS)[0]["id"] == "synthetic"
    assert isinstance(settings.tracing.otlp_headers, SecretValue)
    assert settings.source(OTLP_HEADERS) == SOURCE_SECRET_FILE
    safe = json.dumps(settings.to_safe_dict())
    for leaked in (SENTINEL, "sha256:", str(tmp_path), keys_file.name):
        assert leaked not in safe
    assert OTLP_HEADERS in settings.to_safe_dict()["redacted"]
    assert OTLP_HEADERS_FILE in settings.to_safe_dict()["redacted"]
    assert SENTINEL not in repr(settings) + repr(settings.tracing)
    assert SENTINEL not in repr(settings.tracing.otlp_headers)
    with pytest.raises(TypeError):
        pickle.dumps(settings.tracing.otlp_headers)


def test_inline_secrets_are_wrapped_and_omitted_from_the_safe_dict():
    settings = ServiceSettings.load({OTLP_HEADERS: f"x-token={SENTINEL}"})

    assert settings.secret(OTLP_HEADERS) == f"x-token={SENTINEL}"
    assert settings.source(OTLP_HEADERS) == SOURCE_ENVIRONMENT
    assert SENTINEL not in json.dumps(settings.to_safe_dict())
    with pytest.raises(KeyError):
        settings.secret(BATCH_MAX_SIZE)


def test_secret_set_inline_and_as_file_conflicts(tmp_path):
    headers_file = _private_file(tmp_path / "otlp", "a=b")

    issues = _issues({OTLP_HEADERS: "a=b", OTLP_HEADERS_FILE: str(headers_file)})

    assert issues == [SettingIssue(OTLP_HEADERS_FILE, "secret_source_conflict")]


def test_open_secret_file_is_refused_under_prod_without_echo(tmp_path):
    headers_file = tmp_path / "otlp"
    headers_file.write_text(f"X-Synthetic={SENTINEL}", encoding="utf-8")
    headers_file.chmod(0o644)

    issues = _issues({OTLP_HEADERS_FILE: str(headers_file)})

    assert issues == [
        SettingIssue(OTLP_HEADERS_FILE, "secret_file_permissions_too_open")
    ]
    message = str(ServiceSettingsError(issues))
    assert SENTINEL not in message and str(tmp_path) not in message
    ServiceSettings.load(
        {OTLP_HEADERS_FILE: str(headers_file), "OPENMED_PROFILE": "dev"}
    )


def test_invalid_secret_file_content_names_the_file_setting(tmp_path):
    keys_file = _private_file(tmp_path / "api-keys.json", SENTINEL)

    issues = _issues({API_KEYS_FILE: str(keys_file)})

    assert issues == [SettingIssue(API_KEYS_FILE, INVALID_VALUE)]
    assert SENTINEL not in str(ServiceSettingsError(issues))


def test_missing_secret_file_names_only_the_setting(tmp_path):
    missing = tmp_path / "absent"

    issues = _issues({OTLP_HEADERS_FILE: str(missing)})

    assert issues == [SettingIssue(OTLP_HEADERS_FILE, "secret_file_unreadable")]
    assert str(tmp_path) not in str(ServiceSettingsError(issues))


# -- settings file ------------------------------------------------------------------


def test_settings_file_values_load_and_the_environment_wins(tmp_path):
    settings_file = tmp_path / "service-settings.json"
    settings_file.write_text(
        json.dumps(
            {
                BATCH_MAX_SIZE: 12,
                "OPENMED_SERVICE_BATCHING_ENABLED": True,
                "OPENMED_SERVICE_PRELOAD_MODELS": ["a", "b"],
                "OPENMED_SERVICE_AUTH_ROUTE_SCOPES": {"POST /analyze": ["x"]},
                "OPENMED_SERVICE_RATE_LIMIT_RPS": 1.5,
                "OPENMED_SERVICE_SHADOW_MODEL": None,
            }
        ),
        encoding="utf-8",
    )

    settings = ServiceSettings.load(
        {
            SETTINGS_FILE_ENV_VAR: str(settings_file),
            "OPENMED_SERVICE_RATE_LIMIT_RPS": "3",
        }
    )

    assert settings.runtime.batch_max_size == 12
    assert settings.source(BATCH_MAX_SIZE) == SOURCE_SETTINGS_FILE
    assert settings.runtime.batching_enabled is True
    assert settings.runtime.preload_models == ("a", "b")
    assert dict(settings.auth.route_scopes) == {"POST /analyze": ("x",)}
    assert settings.runtime.rate_limit_rps == 3.0
    assert settings.source("OPENMED_SERVICE_RATE_LIMIT_RPS") == SOURCE_ENVIRONMENT
    assert not settings.is_set("OPENMED_SERVICE_SHADOW_MODEL")
    explicit = ServiceSettings.load({}, settings_file=settings_file)
    assert explicit.runtime.batch_max_size == 12
    assert not explicit.is_set(SETTINGS_FILE_ENV_VAR)


def test_settings_file_rejects_secrets_unknown_names_and_bad_values(tmp_path):
    settings_file = tmp_path / "service-settings.json"
    settings_file.write_text(
        json.dumps(
            {
                OTLP_HEADERS: SENTINEL,
                SETTINGS_FILE_ENV_VAR: "nested.json",
                "OPENMED_SERVICE_BATCH_MAX_SIZ": 8,
                "OPENMED_PROFILE": "dev",
                BATCH_MAX_SIZE: [SENTINEL],
                "OPENMED_SERVICE_RATE_LIMIT_RPS": SENTINEL,
            }
        ),
        encoding="utf-8",
    )

    issues = _issues({}, settings_file=settings_file)

    assert issues == [
        SettingIssue("OPENMED_PROFILE", UNKNOWN_SETTING),
        SettingIssue(
            "OPENMED_SERVICE_BATCH_MAX_SIZ", UNKNOWN_SETTING, suggestion=BATCH_MAX_SIZE
        ),
        SettingIssue(BATCH_MAX_SIZE, INVALID_VALUE),
        SettingIssue(OTLP_HEADERS, NOT_ALLOWED_IN_SETTINGS_FILE),
        SettingIssue("OPENMED_SERVICE_RATE_LIMIT_RPS", INVALID_VALUE),
        SettingIssue(SETTINGS_FILE_ENV_VAR, NOT_ALLOWED_IN_SETTINGS_FILE),
    ]
    assert SENTINEL not in str(ServiceSettingsError(issues))


@pytest.mark.parametrize(
    "content",
    ["[1, 2]", "{not json", '{"a": 1, "a": 2}', '{"x": NaN}', ""],
)
def test_malformed_settings_file_is_reported_without_its_path(tmp_path, content):
    settings_file = tmp_path / "service-settings.json"
    settings_file.write_text(content, encoding="utf-8")

    issues = _issues({SETTINGS_FILE_ENV_VAR: str(settings_file)})

    assert [issue.name for issue in issues] == [SETTINGS_FILE_ENV_VAR]
    assert issues[0].code in {SETTINGS_FILE_INVALID, "secret_file_empty"}
    assert str(tmp_path) not in str(ServiceSettingsError(issues))


# -- the snapshot ---------------------------------------------------------------


def test_settings_are_frozen_and_read_once():
    environ = {BATCH_MAX_SIZE: "9"}
    settings = ServiceSettings.load(environ)
    environ[BATCH_MAX_SIZE] = "10"

    assert settings.runtime.batch_max_size == 9
    with pytest.raises(AttributeError):
        settings.runtime = None  # type: ignore[misc]
    with pytest.raises(AttributeError):
        settings.runtime.batch_max_size = 1
    with pytest.raises(AttributeError):
        settings.missing_section  # noqa: B018
    with pytest.raises(AttributeError):
        settings.runtime.missing_field  # noqa: B018
    with pytest.raises(KeyError):
        settings.value("OPENMED_SERVICE_NOT_DECLARED")


def test_load_defaults_to_the_process_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith("OPENMED_SERVICE_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv(BATCH_MAX_SIZE, "7")
    monkeypatch.setenv("OPENMED_PROFILE", "test")

    settings = ServiceSettings.load()

    assert settings.runtime.batch_max_size == 7
    assert settings.profile == "test"


def test_safe_dict_keeps_only_url_origins_and_omits_paths():
    settings = ServiceSettings.load(
        {
            "OPENMED_SERVICE_OTLP_ENDPOINT": (
                f"https://user:{SENTINEL}@collector.example.test:4318/v1?t={SENTINEL}"
            ),
            "OPENMED_SERVICE_JOBS_STORE_PATH": f"/srv/{SENTINEL}/jobs.json",
        }
    )

    safe = settings.to_safe_dict()

    assert safe["sections"]["tracing"]["otlp_endpoint"] == (
        "https://collector.example.test:4318"
    )
    assert "store_path" not in safe["sections"]["jobs"]
    assert "OPENMED_SERVICE_JOBS_STORE_PATH" in safe["redacted"]
    assert SENTINEL not in json.dumps(safe)
    assert safe["sources"] == {
        "OPENMED_SERVICE_JOBS_STORE_PATH": SOURCE_ENVIRONMENT,
        "OPENMED_SERVICE_OTLP_ENDPOINT": SOURCE_ENVIRONMENT,
    }


def test_setting_field_lookup():
    item = setting_field(BATCH_MAX_SIZE)

    assert (item.section, item.field) == ("runtime", "batch_max_size")
    with pytest.raises(KeyError):
        setting_field("OPENMED_SERVICE_NOT_DECLARED")


def test_errors_pickle_with_their_issues():
    error = ServiceSettingsError([SettingIssue(BATCH_MAX_SIZE, INVALID_VALUE)])

    restored = pickle.loads(pickle.dumps(error))

    assert restored.issues == error.issues
    assert str(restored) == str(error)
    assert isinstance(error, ValueError)


# -- offline check and startup ------------------------------------------------------


def test_offline_check_matches_the_loader_without_opening_files(tmp_path):
    missing = tmp_path / "absent"
    environ = {
        OTLP_HEADERS_FILE: str(missing),
        SETTINGS_FILE_ENV_VAR: str(missing),
        "OPENMED_SERVICE_BATCH_LOW_WATERMARK": "300",
        "OPENMED_SERVICE_BATCH_MAX_SIZ": "8",
    }

    assert check_service_settings(environ) == [
        SettingIssue(
            "OPENMED_SERVICE_BATCH_LOW_WATERMARK",
            CONFLICTING_SETTINGS,
            related="OPENMED_SERVICE_BATCH_HIGH_WATERMARK",
        ),
        SettingIssue(
            "OPENMED_SERVICE_BATCH_MAX_SIZ", UNKNOWN_SETTING, suggestion=BATCH_MAX_SIZE
        ),
    ]
    assert service_setting_findings(environ) == [
        {
            "name": "OPENMED_SERVICE_BATCH_LOW_WATERMARK",
            "code": CONFLICTING_SETTINGS,
            "related": "OPENMED_SERVICE_BATCH_HIGH_WATERMARK",
        },
        {
            "name": "OPENMED_SERVICE_BATCH_MAX_SIZ",
            "code": UNKNOWN_SETTING,
            "suggestion": BATCH_MAX_SIZE,
        },
    ]
    assert check_service_settings({OTLP_HEADERS: "a=b", OTLP_HEADERS_FILE: "x"}) == [
        SettingIssue(OTLP_HEADERS_FILE, "secret_source_conflict")
    ]


def test_create_app_fails_startup_on_invalid_settings(monkeypatch):
    from openmed.service.app import create_app

    for name in list(os.environ):
        if name.startswith("OPENMED_SERVICE_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("OPENMED_SERVICE_BATCH_MAX_SIZ", SENTINEL)

    with pytest.raises(ServiceSettingsError) as caught:
        create_app()

    assert caught.value.issues == (
        SettingIssue(
            "OPENMED_SERVICE_BATCH_MAX_SIZ", UNKNOWN_SETTING, suggestion=BATCH_MAX_SIZE
        ),
    )
    assert SENTINEL not in str(caught.value)


def test_create_app_keeps_the_settings_it_was_given(monkeypatch):
    from openmed.service.app import create_app

    monkeypatch.setenv("OPENMED_PROFILE", "test")
    settings = ServiceSettings.load({BATCH_MAX_SIZE: "4", "OPENMED_PROFILE": "test"})

    app = create_app(settings=settings)

    assert app.state.settings is settings


def test_loader_import_stays_lightweight():
    code = (
        "import sys\n"
        "from openmed.service.settings import ServiceSettings\n"
        "ServiceSettings.defaults()\n"
        "heavy = ('fastapi', 'starlette', 'strawberry', 'grpc', 'torch')\n"
        "print(','.join(m for m in heavy if m in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
        env={
            **{k: v for k, v in os.environ.items() if not k.startswith("OPENMED_")},
            "PYTHONPATH": os.pathsep.join(
                filter(None, (str(REPO_ROOT), os.environ.get("PYTHONPATH")))
            ),
        },
    )
    assert result.stdout.strip() == ""
