"""Tests for building auth, mTLS and MCP gateway security from settings."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest

from openmed.service import auth as auth_module
from openmed.service import mtls as mtls_module
from openmed.service import security as security_module
from openmed.service.app import create_app
from openmed.service.auth import (
    hash_api_key,
    parse_api_docs_config,
    parse_failure_rate_limit_key,
    parse_service_auth_config,
)
from openmed.service.mtls import parse_service_mtls_config
from openmed.service.security import MCPAuthorizationConfig, MCPConfigurationError
from openmed.service.settings import (
    INVALID_VALUE,
    MISSING_REQUIRED_SETTING,
    ServiceSettings,
    ServiceSettingsError,
    SettingIssue,
    check_service_settings,
)

SENTINEL = "synthetic-security-sentinel-5e18"
AUTH_ENABLED = "OPENMED_SERVICE_AUTH_ENABLED"
API_KEYS = "OPENMED_SERVICE_AUTH_API_KEYS"
API_KEYS_FILE = "OPENMED_SERVICE_AUTH_API_KEYS_FILE"
JWKS = "OPENMED_SERVICE_AUTH_JWKS"
JWKS_FILE = "OPENMED_SERVICE_AUTH_JWKS_FILE"
MTLS_ENABLED = "OPENMED_SERVICE_MTLS_ENABLED"
MTLS_CA_BUNDLE = "OPENMED_SERVICE_MTLS_CA_BUNDLE"
MTLS_HEADER = "OPENMED_SERVICE_MTLS_CLIENT_CERT_HEADER"
MTLS_PROXIES = "OPENMED_SERVICE_MTLS_TRUSTED_PROXIES"
SYNTHETIC_KEY = "synthetic-api-key-for-settings-tests"


@pytest.fixture(autouse=True)
def _clean_service_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(("OPENMED_SERVICE_", "OPENMED_MCP_")) or name in {
            "OPENMED_PROFILE"
        }:
            monkeypatch.delenv(name)


def _api_keys() -> str:
    return json.dumps(
        [
            {
                "id": "synthetic-key",
                "key_hash": hash_api_key(SYNTHETIC_KEY),
                "principal": "synthetic-client",
                "scopes": ["pii:read"],
            }
        ]
    )


def _jwks() -> str:
    return json.dumps(
        {"keys": [{"kty": "oct", "kid": "file-kid", "alg": "HS256", "k": "c3ludGg"}]}
    )


def _load(**environ: str) -> ServiceSettings:
    return ServiceSettings.load({"OPENMED_PROFILE": "test", **environ})


def _issues(environ: dict[str, str]) -> tuple[SettingIssue, ...]:
    with pytest.raises(ServiceSettingsError) as caught:
        ServiceSettings.load({"OPENMED_PROFILE": "test", **environ})
    return caught.value.issues


def _secret(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


# -- no direct environment reads --------------------------------------------------


@pytest.mark.parametrize("module", [auth_module, mtls_module, security_module])
def test_security_modules_never_read_the_environment(module) -> None:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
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


# -- authentication ---------------------------------------------------------------


def test_auth_without_a_credential_source_fails_at_settings_load() -> None:
    expected = (SettingIssue(AUTH_ENABLED, MISSING_REQUIRED_SETTING, related=API_KEYS),)

    assert _issues({AUTH_ENABLED: "true"}) == expected
    assert _issues({AUTH_ENABLED: "true", API_KEYS: " "}) == expected
    assert tuple(check_service_settings({AUTH_ENABLED: "true"})) == expected


@pytest.mark.parametrize(
    "credentials",
    [
        {API_KEYS: _api_keys()},
        {JWKS: _jwks()},
        {API_KEYS: "[]"},
    ],
)
def test_any_inline_credential_source_satisfies_the_rule(credentials) -> None:
    settings = _load(**{AUTH_ENABLED: "true"}, **credentials)

    assert parse_service_auth_config(settings).enabled is True


def test_client_certificates_count_as_a_credential_source(tmp_path: Path) -> None:
    bundle = _secret(tmp_path, "ca.pem", "synthetic bundle")

    settings = _load(
        **{AUTH_ENABLED: "true", MTLS_ENABLED: "true", MTLS_CA_BUNDLE: str(bundle)}
    )

    assert parse_service_auth_config(settings).api_keys == ()
    assert parse_service_mtls_config(settings).enabled is True


def test_a_failing_credential_file_is_reported_once(tmp_path: Path) -> None:
    missing = tmp_path / "absent.json"

    issues = _issues({AUTH_ENABLED: "true", API_KEYS_FILE: str(missing)})

    assert issues == (SettingIssue(API_KEYS_FILE, "secret_file_unreadable"),)
    assert str(missing) not in str(ServiceSettingsError(issues))


def test_auth_config_comes_from_the_given_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AUTH_ENABLED, "false")
    settings = _load(
        **{
            AUTH_ENABLED: "true",
            API_KEYS: _api_keys(),
            "OPENMED_SERVICE_AUTH_DENY_BY_DEFAULT": "off",
            "OPENMED_SERVICE_AUTH_JWT_ISSUER": " https://issuer.example.test ",
            "OPENMED_SERVICE_AUTH_JWT_AUDIENCE": "aud-one aud-two, aud-three",
            "OPENMED_SERVICE_AUTH_JWT_LEEWAY_SECONDS": "5",
            "OPENMED_SERVICE_AUTH_FAILURE_RATE_LIMIT_RPS": "2",
            "OPENMED_SERVICE_AUTH_FAILURE_RATE_LIMIT_BURST": "3",
            "OPENMED_SERVICE_AUTH_FAILURE_RATE_LIMIT_KEY": "peer",
            "OPENMED_SERVICE_AUTH_ROUTE_SCOPES": json.dumps(
                {"POST /analyze": "analyze:write extra:scope"}
            ),
            "OPENMED_SERVICE_THROTTLE_MAX_TRACKED_KEYS": "50",
            "OPENMED_SERVICE_TRUSTED_PROXIES": "10.0.0.0/8",
        }
    )

    config = parse_service_auth_config(settings)

    assert config.enabled is True
    assert config.deny_by_default is False
    assert [(key.key_id, key.principal) for key in config.api_keys] == [
        ("synthetic-key", "synthetic-client")
    ]
    assert config.jwt_issuer == "https://issuer.example.test"
    # Audiences split on commas and whitespace, as in 4.x.
    assert config.jwt_audiences == ("aud-one", "aud-two", "aud-three")
    assert config.jwt_leeway_seconds == 5.0
    assert config.failure_rate_limit_rps == 2.0
    assert config.failure_rate_limit_burst == 3
    assert config.failure_rate_limit_key_by == "peer"
    assert config.failure_rate_limit_max_tracked_keys == 50
    assert [str(net) for net in config.proxies.networks] == ["10.0.0.0/8"]
    assert config.route_scopes[("POST", "/analyze")] == (
        "analyze:write",
        "extra:scope",
    )


def test_credentials_load_from_secret_files_and_stay_out_of_safe_output(
    tmp_path: Path,
) -> None:
    keys = _secret(tmp_path, "keys.json", _api_keys())
    jwks = _secret(tmp_path, "jwks.json", _jwks())

    settings = _load(
        **{AUTH_ENABLED: "true", API_KEYS_FILE: str(keys), JWKS_FILE: str(jwks)}
    )
    config = parse_service_auth_config(settings)
    safe = json.dumps(settings.to_safe_dict())

    assert [key.key_id for key in config.api_keys] == ["synthetic-key"]
    assert [key["kid"] for key in config.jwks] == ["file-kid"]
    assert isinstance(config.jwks[0], dict)
    for fragment in (hash_api_key(SYNTHETIC_KEY), "c3ludGg", str(tmp_path)):
        assert fragment not in safe
    assert {API_KEYS, JWKS, API_KEYS_FILE, JWKS_FILE} <= set(
        settings.to_safe_dict()["redacted"]
    )


def test_malformed_credentials_name_the_setting_without_the_value() -> None:
    settings = _load(**{AUTH_ENABLED: "true", API_KEYS: json.dumps([SENTINEL])})

    with pytest.raises(ValueError) as caught:
        parse_service_auth_config(settings)

    assert API_KEYS in str(caught.value)
    assert SENTINEL not in str(caught.value)


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({"OPENMED_PROFILE": "dev"}, None),
        ({"OPENMED_PROFILE": "prod"}, 3600.0),
        (
            {"OPENMED_PROFILE": "dev", "OPENMED_SERVICE_SECURITY_PROFILE": "prod"},
            3600.0,
        ),
        (
            {
                "OPENMED_PROFILE": "dev",
                "OPENMED_SERVICE_AUTH_JWT_MAX_LIFETIME_SECONDS": "600",
            },
            600.0,
        ),
    ],
)
def test_jwt_lifetime_bound_follows_the_loaded_profile(
    monkeypatch: pytest.MonkeyPatch, environ, expected
) -> None:
    # The live environment disagrees; only the loaded snapshot counts.
    monkeypatch.setenv("OPENMED_PROFILE", "prod" if expected is None else "dev")
    settings = ServiceSettings.load({AUTH_ENABLED: "true", JWKS: _jwks(), **environ})

    assert parse_service_auth_config(settings).jwt_max_lifetime_seconds == expected


@pytest.mark.parametrize("alias", ["xff", "process", "client", "remote"])
def test_failure_rate_limit_key_aliases_are_rejected(alias: str) -> None:
    key = "OPENMED_SERVICE_AUTH_FAILURE_RATE_LIMIT_KEY"

    assert _issues({key: alias}) == (SettingIssue(key, INVALID_VALUE),)
    with pytest.raises(ServiceSettingsError):
        parse_failure_rate_limit_key(alias)


@pytest.mark.parametrize(
    ("environ", "openapi", "docs", "public"),
    [
        ({"OPENMED_PROFILE": "dev"}, "/openapi.json", "/docs", True),
        (
            {"OPENMED_PROFILE": "dev", "OPENMED_SERVICE_OPENAPI_ENABLED": " "},
            "/openapi.json",
            "/docs",
            True,
        ),
        (
            {"OPENMED_PROFILE": "dev", "OPENMED_SERVICE_OPENAPI_ENABLED": "false"},
            None,
            None,
            False,
        ),
        ({}, None, None, False),
        ({"OPENMED_SERVICE_OPENAPI_ENABLED": "true"}, "/openapi.json", None, False),
    ],
)
def test_api_docs_follow_the_loaded_profile(environ, openapi, docs, public) -> None:
    config = parse_api_docs_config(ServiceSettings.load(environ))

    assert (config.openapi_url, config.docs_url, config.public) == (
        openapi,
        docs,
        public,
    )


def test_create_app_builds_auth_from_its_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The digest-key guard still reads the live profile.
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    settings = _load(**{AUTH_ENABLED: "true", API_KEYS: _api_keys()})
    app = create_app(settings=settings)
    monkeypatch.setenv(AUTH_ENABLED, "false")

    assert app.state.auth.enabled is True
    assert app.state.mtls.enabled is False


# -- mutual TLS -------------------------------------------------------------------


def test_mtls_without_a_ca_bundle_fails_at_settings_load() -> None:
    assert _issues({MTLS_ENABLED: "true"}) == (
        SettingIssue(MTLS_CA_BUNDLE, MISSING_REQUIRED_SETTING, related=MTLS_ENABLED),
    )


def test_forwarded_certificates_need_trusted_proxies(tmp_path: Path) -> None:
    bundle = _secret(tmp_path, "ca.pem", "synthetic bundle")

    assert _issues(
        {
            MTLS_ENABLED: "true",
            MTLS_CA_BUNDLE: str(bundle),
            MTLS_HEADER: "x-client-cert",
        }
    ) == (SettingIssue(MTLS_PROXIES, MISSING_REQUIRED_SETTING, related=MTLS_HEADER),)
    # The rule applies only when mTLS is enabled, as in 4.x.
    _load(**{MTLS_HEADER: "x-client-cert"})


def test_invalid_mtls_proxy_fails_at_load_without_the_value() -> None:
    with pytest.raises(ServiceSettingsError) as caught:
        ServiceSettings.load({MTLS_PROXIES: SENTINEL})

    assert caught.value.issues == (SettingIssue(MTLS_PROXIES, INVALID_VALUE),)
    assert SENTINEL not in str(caught.value)


def test_mtls_config_comes_from_the_given_settings(tmp_path: Path) -> None:
    bundle = _secret(tmp_path, "ca.pem", "synthetic bundle")
    settings = _load(
        **{
            MTLS_ENABLED: "true",
            MTLS_CA_BUNDLE: str(bundle),
            MTLS_HEADER: "x-client-cert",
            MTLS_PROXIES: "192.0.2.0/24",
            "OPENMED_SERVICE_MTLS_PRINCIPALS": json.dumps(
                [
                    {
                        "identity": "CN=synthetic-client",
                        "principal": "svc",
                        "scopes": "a b",
                    }
                ]
            ),
            "OPENMED_SERVICE_MTLS_CRL_FILES": f"{tmp_path / 'one.crl'},,"
            f"{tmp_path / 'two.crl'}",
            "OPENMED_SERVICE_MTLS_CRL_GRACE_SECONDS": "30",
            "OPENMED_SERVICE_MTLS_RELOAD_INTERVAL_SECONDS": "15",
            "OPENMED_SERVICE_MTLS_TRUST_OVERLAP_SECONDS": "60",
        }
    )

    config = parse_service_mtls_config(settings)

    assert config.ca_bundle == bundle
    assert config.client_cert_header == "x-client-cert"
    assert [str(net) for net in config.trusted_proxies] == ["192.0.2.0/24"]
    assert [(m.principal, m.scopes) for m in config.principals] == [("svc", ("a", "b"))]
    assert [path.name for path in config.crl_files] == ["one.crl", "two.crl"]
    assert config.crl_grace_seconds == 30.0
    assert config.reload_interval_seconds == 15.0
    assert config.trust_overlap_seconds == 60.0


@pytest.mark.parametrize(
    ("profile", "override", "expected"),
    [
        ("dev", None, False),
        ("dev", " ", False),
        ("dev", "true", True),
        ("prod", None, True),
        ("test", "false", False),
    ],
)
def test_crl_fail_closed_follows_the_loaded_profile(
    tmp_path: Path, profile, override, expected
) -> None:
    bundle = _secret(tmp_path, "ca.pem", "synthetic bundle")
    environ = {
        "OPENMED_PROFILE": profile,
        MTLS_ENABLED: "true",
        MTLS_CA_BUNDLE: str(bundle),
    }
    if override is not None:
        environ["OPENMED_SERVICE_MTLS_CRL_FAIL_CLOSED"] = override

    config = parse_service_mtls_config(ServiceSettings.load(environ))

    assert config.crl_fail_closed is expected


def test_crl_checks_cannot_fail_open_in_production(tmp_path: Path) -> None:
    bundle = _secret(tmp_path, "ca.pem", "synthetic bundle")
    settings = ServiceSettings.load(
        {
            MTLS_ENABLED: "true",
            MTLS_CA_BUNDLE: str(bundle),
            "OPENMED_SERVICE_MTLS_CRL_FAIL_CLOSED": "false",
        }
    )

    with pytest.raises(ValueError, match="cannot be disabled"):
        parse_service_mtls_config(settings)


# -- MCP gateway security ---------------------------------------------------------


def test_gateway_settings_form_the_security_section() -> None:
    settings = ServiceSettings.load(
        {
            "OPENMED_MCP_AUTH_ENABLED": "yes",
            "OPENMED_MCP_RESOURCE_URL": "https://mcp.example.test/mcp",
            "OPENMED_MCP_AUTHORIZATION_SERVER_URL": "https://as.example.test/oauth",
            "OPENMED_MCP_REQUIRED_SCOPES": "mcp:read mcp:tools, mcp:read",
            "OPENMED_MCP_STATE_CHANGE_SCOPES": "mcp:state:admin",
        }
    )

    config = MCPAuthorizationConfig.from_settings(settings)

    assert config.enabled is True
    assert config.resource_url == "https://mcp.example.test/mcp"
    # Scope lists split on commas and whitespace, as in 4.x.
    assert config.required_scopes == ("mcp:read", "mcp:tools")
    assert config.state_change_scopes == ("mcp:state:admin",)
    safe = settings.to_safe_dict()["sections"]["security"]
    assert safe["mcp_authorization_server_url"] == "https://as.example.test"


def test_gateway_defaults_keep_remote_authorization_off() -> None:
    config = MCPAuthorizationConfig.from_settings(ServiceSettings.load({}))

    assert config.enabled is False
    assert config.required_scopes == ()
    assert config.state_change_scopes == ("mcp:state:write",)
    blank = MCPAuthorizationConfig.from_settings(
        ServiceSettings.load({"OPENMED_MCP_STATE_CHANGE_SCOPES": " , "})
    )
    assert blank.state_change_scopes == ("mcp:state:write",)


def test_gateway_from_env_uses_the_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENMED_MCP_REQUIRED_SCOPES", "mcp:read")

    assert MCPAuthorizationConfig.from_env() == MCPAuthorizationConfig.from_settings(
        ServiceSettings.load()
    )
    assert MCPAuthorizationConfig.from_env().required_scopes == ("mcp:read",)


def test_invalid_gateway_flag_fails_at_load_without_the_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_MCP_AUTH_ENABLED", SENTINEL)

    with pytest.raises(ServiceSettingsError) as caught:
        MCPAuthorizationConfig.from_env()

    assert caught.value.issues == (
        SettingIssue("OPENMED_MCP_AUTH_ENABLED", INVALID_VALUE),
    )
    assert SENTINEL not in str(caught.value)


def test_enabled_gateway_without_urls_is_rejected() -> None:
    settings = ServiceSettings.load({"OPENMED_MCP_AUTH_ENABLED": "true"})

    with pytest.raises(MCPConfigurationError):
        MCPAuthorizationConfig.from_settings(settings)
