"""Value-free configuration checks from the 4.3 migration, enforced in 5.0."""

import importlib
import json
import os
import subprocess
import sys

import pytest

from openmed.cli.main import main
from openmed.core.settings_registry import service_setting_findings
from openmed.service.settings import ServiceSettingsError


def test_preflight_and_startup_share_safe_findings(monkeypatch, capsys):
    from openmed.service.app import create_app

    key = "OPENMED_SERVICE_" + "UNRECOGNIZED_OPTION"
    for name in list(os.environ):
        if name.startswith("OPENMED_SERVICE_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv(key, "sensitive-example-never-print")
    assert main(["config", "service-check"]) == 1
    output = capsys.readouterr().out
    assert json.loads(output) == {
        "findings": [{"name": key, "code": "unknown_setting"}]
    }
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    # 4.3 logged this finding at startup; 5.0 refuses to start.
    with pytest.raises(ServiceSettingsError) as caught:
        create_app()
    assert [issue.to_dict() for issue in caught.value.issues] == [
        {"name": key, "code": "unknown_setting"}
    ]
    assert "sensitive-example-never-print" not in str(caught.value) + output


def test_valid_formats_ranges_and_invalid_values():
    assert (
        service_setting_findings(
            {
                "OPENMED_SERVICE_AUTH_ENABLED": "true",
                "OPENMED_SERVICE_KEEP_ALIVE": "1h30m",
                "OPENMED_SERVICE_SERVED_MODELS": "a,b",
                "OPENMED_SERVICE_MODEL_MEMORY_BUDGET_BYTES": "2GiB",
                "OPENMED_SERVICE_LOG_FORMAT": "json",
                "OPENMED_SERVICE_AUTH_API_KEYS": "[]",
                "OPENMED_SERVICE_BATCH_MAX_SIZE": "10",
            }
        )
        == []
    )
    invalid = {
        "OPENMED_SERVICE_AUTH_ENABLED": "private",
        "OPENMED_SERVICE_BATCH_MAX_SIZE": "101",
        "OPENMED_SERVICE_AUTH_API_KEYS": "private",
        "OPENMED_SERVICE_LOG_FORMAT": "private",
        "OPENMED_SERVICE_RATE_LIMIT_RPS": "nan",
    }
    assert service_setting_findings(invalid) == [
        {"name": name, "code": "invalid_value"} for name in sorted(invalid)
    ]


REMOVED_HELPERS = {
    "openmed.service.request_limits": (
        "request_limits_from_env",
        "request_body_read_limits_from_env",
        "server_connection_limits_from_env",
    ),
    "openmed.service.logging": ("service_log_config_from_env",),
    "openmed.service.tracing": (
        "service_trace_config_from_env",
        "service_tracing_from_env",
    ),
    # 4.3 kept these 4.2 import paths on the app module; 5.0 removes them.
    "openmed.service.app": (
        "service_log_config_from_env",
        "request_body_read_limits_from_env",
        "request_limits_from_env",
        "service_tracing_from_env",
    ),
}


@pytest.mark.parametrize(
    ("module_name", "name"),
    [(module, name) for module, names in REMOVED_HELPERS.items() for name in names],
)
def test_legacy_service_settings_helpers_are_removed(module_name, name):
    module = importlib.import_module(module_name)

    assert not hasattr(module, name)
    assert name not in getattr(module, "__all__", ())


def test_service_startup_emits_no_settings_deprecation_warning():
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENMED_SERVICE_")}
    env["OPENMED_PROFILE"] = "test"
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import warnings
from openmed.service.app import create_app
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always", DeprecationWarning)
    create_app()
legacy = [w for w in seen if "_from_env is deprecated" in str(w.message)]
assert legacy == [], [str(w.message) for w in legacy]
""",
        ],
        check=True,
        env=env,
    )
