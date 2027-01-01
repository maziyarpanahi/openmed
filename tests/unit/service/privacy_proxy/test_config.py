"""Privacy-proxy configuration file: schema, loader, precedence and secrets."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from openmed.core.errors import OpenMedError
from openmed.core.schemas.contract_registry import default_schema_contract_registry
from openmed.service.auth import hash_api_key
from openmed.service.privacy_proxy import app as proxy_app
from openmed.service.privacy_proxy.app import create_app
from openmed.service.privacy_proxy.settings import (
    DEFAULT_LISTEN_HOST,
    DEFAULT_LISTEN_PORT,
    DEFAULT_MAX_MESSAGES,
    DEFAULT_MAX_STREAM_SECONDS,
    DEFAULT_MAX_TEXT_CHARS,
    DEFAULT_REDACTION_MODEL,
    PRIVACY_PROXY_CONFIG_ERROR_CODES,
    PRIVACY_PROXY_CONFIG_SCHEMA_ID,
    PRIVACY_PROXY_ROUTE_SCOPES,
    PrivacyProxyConfigError,
    load_privacy_proxy_config,
    load_privacy_proxy_config_schema,
    parse_privacy_proxy_config,
    validate_privacy_proxy_config,
)

ROOT = Path(__file__).resolve().parents[4]
DOCS = ROOT / "docs" / "service" / "privacy-proxy.md"
SENTINEL = "SYNTHETIC-CONFIG-SENTINEL-4471"
FAKE_KEY = "synthetic-proxy-config-key-0001"
ENV_VARS = (
    "OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS",
    "OPENMED_PRIVACY_PROXY_MAX_REQUEST_BYTES",
    "OPENMED_PRIVACY_PROXY_MAX_MESSAGES",
    "OPENMED_PRIVACY_PROXY_MAX_TEXT_CHARS",
    "OPENMED_PRIVACY_PROXY_MAX_STREAM_SECONDS",
    "OPENMED_SERVICE_AUTH_ENABLED",
    "OPENMED_SERVICE_AUTH_API_KEYS",
    "OPENMED_SERVICE_AUTH_JWKS",
    "OPENMED_SERVICE_AUTH_JWKS_FILE",
)
POSIX_ONLY = pytest.mark.skipif(
    os.name != "posix" or sys.platform == "emscripten",
    reason="POSIX permission bits",
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENMED_PROFILE", "dev")


def _write(tmp_path: Path, text: str, name: str = "proxy.toml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _findings(error: PrivacyProxyConfigError) -> list[tuple[str, str]]:
    return [(finding.pointer, finding.code) for finding in error.findings]


def _assert_value_free(error: PrivacyProxyConfigError, *values: str) -> None:
    rendered = " ".join(
        [str(error), repr(error), json.dumps([f.to_dict() for f in error.findings])]
    )
    for value in values:
        assert value not in rendered
    assert error.__cause__ is None
    assert error.__context__ is None or not any(
        value in str(error.__context__) for value in values
    )


def _docs_toml_blocks() -> list[str]:
    text = DOCS.read_text(encoding="utf-8")
    return re.findall(r"```toml\n(.*?)```", text, flags=re.DOTALL)


# ---------------------------------------------------------------------------
# Documented examples and defaults
# ---------------------------------------------------------------------------


def test_every_documented_toml_example_validates(tmp_path: Path) -> None:
    blocks = _docs_toml_blocks()

    assert blocks, "the privacy-proxy page documents an example config"
    for index, block in enumerate(blocks):
        config = load_privacy_proxy_config(_write(tmp_path, block, f"ex{index}.toml"))
        # No example exposes a listener beyond loopback without authentication.
        assert config.listen.host == DEFAULT_LISTEN_HOST or config.auth_enabled


def test_documented_full_example_matches_the_defaults(tmp_path: Path) -> None:
    section = DOCS.read_text(encoding="utf-8").split("## Configuration file", 1)[1]
    defaults = re.search(r"```toml\n(.*?)```", section, flags=re.DOTALL)
    assert defaults, "missing default configuration example"
    documented = load_privacy_proxy_config(_write(tmp_path, defaults[1]))
    empty = load_privacy_proxy_config(_write(tmp_path, "", "empty.toml"))

    keys = ("listen", "api", "redaction", "policy", "limits", "conversation_vault")
    for key in keys:
        assert documented.to_dict()[key] == empty.to_dict()[key]


def test_omitting_the_listen_host_binds_loopback(tmp_path: Path) -> None:
    only_port = load_privacy_proxy_config(_write(tmp_path, "[listen]\nport = 9001\n"))
    empty = load_privacy_proxy_config(_write(tmp_path, "", "empty.toml"))

    assert only_port.listen.host == "127.0.0.1"
    assert only_port.listen.port == 9001
    assert empty.listen.host == "127.0.0.1"
    assert empty.listen.port == DEFAULT_LISTEN_PORT == 8787
    assert empty.listen.trusted_hosts == ("localhost", "127.0.0.1", "[::1]")
    assert empty.auth is None
    assert empty.auth_enabled is False


def test_schema_defaults_match_the_python_defaults() -> None:
    schema = load_privacy_proxy_config_schema()
    props = schema["properties"]
    limits = props["limits"]["properties"]

    assert schema["$id"] == PRIVACY_PROXY_CONFIG_SCHEMA_ID
    assert props["listen"]["properties"]["host"]["default"] == DEFAULT_LISTEN_HOST
    assert props["listen"]["properties"]["port"]["default"] == DEFAULT_LISTEN_PORT
    assert props["redaction"]["properties"]["model"]["default"] == (
        DEFAULT_REDACTION_MODEL
    )
    assert DEFAULT_REDACTION_MODEL == proxy_app.DEFAULT_REDACTION_MODEL
    assert limits["max_messages"]["default"] == DEFAULT_MAX_MESSAGES
    assert limits["max_text_chars"]["default"] == DEFAULT_MAX_TEXT_CHARS
    assert limits["max_stream_seconds"]["default"] == DEFAULT_MAX_STREAM_SECONDS
    config = parse_privacy_proxy_config({})
    assert limits["max_request_bytes"]["default"] == (
        config.operational_limits.max_request_bytes
    )
    assert props["policy"]["properties"]["min_confidence"]["default"] == (
        config.policy.min_confidence
    )
    assert props["policy"]["properties"]["name"]["default"] == config.policy.name
    Draft202012Validator.check_schema(schema)


def test_schema_is_registered_as_a_file_contract() -> None:
    registry = default_schema_contract_registry()
    contract = registry.resolve(PRIVACY_PROXY_CONFIG_SCHEMA_ID)

    assert contract.name == "privacy_proxy_config"
    assert contract.kind == "file"
    assert contract.owner == "privacy-proxy"
    assert contract.version == "1.0.0"
    assert contract.load_schema() == load_privacy_proxy_config_schema()
    assert registry.check() == ()


# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------


def test_inline_api_key_is_rejected_with_its_field_path(tmp_path: Path) -> None:
    path = _write(tmp_path, f'[auth]\nenabled = true\napi_key = "{SENTINEL}"\n')

    with pytest.raises(PrivacyProxyConfigError) as caught:
        load_privacy_proxy_config(path)

    assert ("/auth/api_key", "inline_secret") in _findings(caught.value)
    assert "/auth/api_key" in str(caught.value)
    # The inline key is not reported a second time as unknown.
    assert ("/auth/api_key", "unknown_key") not in _findings(caught.value)
    _assert_value_free(caught.value, SENTINEL)


@pytest.mark.parametrize(
    ("document", "pointer"),
    [
        ({"api_key": SENTINEL}, "/api_key"),
        ({"routes": {"token": SENTINEL}}, "/routes/token"),
        ({"auth": {"password": [SENTINEL]}}, "/auth/password"),
        ({"conversation_vault": {"key": SENTINEL}}, "/conversation_vault/key"),
        ({"upstream": {"client_secret": SENTINEL}}, "/upstream/client_secret"),
    ],
    ids=["root-api-key", "routes-token", "auth-password", "vault-key", "nested"],
)
def test_inline_secrets_are_refused_anywhere(
    document: dict[str, Any], pointer: str
) -> None:
    with pytest.raises(PrivacyProxyConfigError) as caught:
        parse_privacy_proxy_config(document)

    assert (pointer, "inline_secret") in _findings(caught.value)
    _assert_value_free(caught.value, SENTINEL)


def test_file_references_and_counters_are_not_mistaken_for_secrets() -> None:
    findings = validate_privacy_proxy_config(
        {
            "auth": {"enabled": True, "api_keys_file": "keys.json"},
            "conversation_vault": {
                "store": "file",
                "path": "vault.bin",
                "key_file": "vault.key",
                "max_entries": 10,
            },
        }
    )

    assert findings == ()


def test_enabled_auth_without_a_credential_file_is_refused() -> None:
    with pytest.raises(PrivacyProxyConfigError) as caught:
        parse_privacy_proxy_config({"auth": {"enabled": True}})

    assert _findings(caught.value) == [("/auth", "auth_credentials_required")]


def _keys_file(tmp_path: Path, payload: Any, mode: int = 0o600) -> Path:
    path = tmp_path / "secrets" / "proxy-api-keys.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    path.chmod(mode)
    return path


def test_api_keys_file_is_read_relative_to_the_config(tmp_path: Path) -> None:
    _keys_file(
        tmp_path,
        [{"id": "proxy", "key_hash": hash_api_key(FAKE_KEY), "scopes": ["pii:write"]}],
    )
    path = _write(
        tmp_path,
        '[auth]\nenabled = true\napi_keys_file = "secrets/proxy-api-keys.json"\n',
    )

    config = load_privacy_proxy_config(path)
    auth = config.resolve_auth_config()

    assert config.auth_enabled is True
    assert auth.enabled is True
    assert [credential.key_id for credential in auth.api_keys] == ["proxy"]
    for route, scopes in PRIVACY_PROXY_ROUTE_SCOPES.items():
        assert auth.route_scopes[route] == scopes
    rendered = json.dumps(config.to_dict())
    assert "secrets" not in rendered
    assert str(tmp_path) not in rendered
    assert hash_api_key(FAKE_KEY) not in rendered
    assert config.to_dict()["auth"]["api_keys_file"]["kind"] == "secret_file"


def test_api_key_config_builds_an_app_that_requires_the_key(tmp_path: Path) -> None:
    _keys_file(
        tmp_path,
        [{"id": "proxy", "key_hash": hash_api_key(FAKE_KEY), "scopes": ["pii:write"]}],
    )
    config = load_privacy_proxy_config(
        _write(
            tmp_path,
            '[auth]\nenabled = true\napi_keys_file = "secrets/proxy-api-keys.json"\n',
        )
    )
    application = create_app(
        transport=lambda payload, **_: {"content": "ok"},
        extractor=lambda text, **_: [],
        tripwire_extractor=lambda text, **_: [],
        **config.create_app_kwargs(),
    )
    body = {"messages": [{"role": "user", "content": "hello"}]}

    with TestClient(application, base_url="http://127.0.0.1") as client:
        assert client.get("/health").status_code == 200
        assert client.post("/v1/chat/completions", json=body).status_code == 401
        allowed = client.post(
            "/v1/chat/completions",
            json=body,
            headers={"x-api-key": FAKE_KEY},
        )
    assert allowed.status_code == 200


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ("not json", "credential_file_invalid"),
        ([], "auth_credentials_empty"),
    ],
    ids=["invalid-json", "empty-list"],
)
def test_unusable_credential_files_are_refused_by_pointer(
    tmp_path: Path, payload: Any, code: str
) -> None:
    path = tmp_path / "keys.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
    path.chmod(0o600)
    config = parse_privacy_proxy_config(
        {"auth": {"enabled": True, "api_keys_file": str(path)}}
    )

    with pytest.raises(PrivacyProxyConfigError) as caught:
        config.resolve_auth_config()

    assert caught.value.reason == code
    assert caught.value.pointer in {"/auth", "/auth/api_keys_file"}
    _assert_value_free(caught.value, str(path), "not json")


def test_missing_credential_file_names_the_key_not_the_path(tmp_path: Path) -> None:
    missing = tmp_path / f"{SENTINEL}.json"
    config = parse_privacy_proxy_config(
        {"auth": {"enabled": True, "api_keys_file": str(missing)}}
    )

    with pytest.raises(PrivacyProxyConfigError) as caught:
        config.create_app_kwargs()

    assert _findings(caught.value) == [
        ("/auth/api_keys_file", "secret_file_unreadable")
    ]
    _assert_value_free(caught.value, SENTINEL, str(tmp_path))


@POSIX_ONLY
def test_world_readable_credential_file_is_refused_in_production(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENMED_PROFILE", "prod")
    path = _keys_file(
        tmp_path,
        [{"id": "proxy", "key_hash": hash_api_key(FAKE_KEY)}],
        mode=0o644,
    )
    config = parse_privacy_proxy_config(
        {"auth": {"enabled": True, "api_keys_file": str(path)}}
    )

    with pytest.raises(PrivacyProxyConfigError) as caught:
        config.resolve_auth_config()

    assert caught.value.reason == "secret_file_permissions_too_open"


# ---------------------------------------------------------------------------
# Structural errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "pointer"),
    [
        ('[listen]\nhots = "127.0.0.1"\n', "/listen/hots"),
        ('[upstream]\nurl = "http://upstream.invalid"\n', "/upstream"),
        ('[listen]\n"a/b~c" = 1\n', "/listen/a~1b~0c"),
        ("[limits]\nmax_tokens = 5\n", "/limits/max_tokens"),
    ],
    ids=["listen-typo", "unknown-table", "escaped-pointer", "unknown-limit"],
)
def test_unknown_keys_fail_with_their_json_pointer(
    tmp_path: Path, text: str, pointer: str
) -> None:
    with pytest.raises(PrivacyProxyConfigError) as caught:
        load_privacy_proxy_config(_write(tmp_path, text))

    assert _findings(caught.value) == [(pointer, "unknown_key")]
    assert pointer in str(caught.value)


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        ({"listen": {"port": SENTINEL}}, ("/listen/port", "invalid_type")),
        ({"listen": {"port": 70000}}, ("/listen/port", "out_of_range")),
        ({"listen": {"host": f"{SENTINEL} x"}}, ("/listen/host", "invalid_format")),
        ({"listen": {"trusted_hosts": ["*"]}}, ("/listen/trusted_hosts/0", "not_allowed")),
        ({"api": {"shapes": [SENTINEL]}}, ("/api/shapes/0", "not_allowed")),
        ({"api": {"shapes": []}}, ("/api/shapes", "invalid_items")),
        ({"redaction": {"confidence_floor": 2}}, ("/redaction/confidence_floor", "out_of_range")),
        ({"policy": {"min_confidence": True}}, ("/policy/min_confidence", "invalid_type")),
        ({"limits": {"max_messages": 0}}, ("/limits/max_messages", "out_of_range")),
        ({"limits": {"max_stream_seconds": 0}}, ("/limits/max_stream_seconds", "out_of_range")),
        ({"limits": {"max_stream_seconds": float("inf")}}, ("/limits/max_stream_seconds", "non_finite_number")),
        ({"schema_version": 2}, ("/schema_version", "unsupported_schema_version")),
        ({"conversation_vault": {"store": SENTINEL}}, ("/conversation_vault/store", "not_allowed")),
    ],
    ids=[
        "port-type",
        "port-range",
        "host-format",
        "wildcard-host",
        "shape-enum",
        "shapes-empty",
        "floor-range",
        "bool-is-not-number",
        "messages-range",
        "stream-zero",
        "stream-inf",
        "schema-version",
        "vault-store",
    ],
)  # fmt: skip
def test_invalid_values_report_pointer_and_code_without_the_value(
    document: dict[str, Any], expected: tuple[str, str]
) -> None:
    with pytest.raises(PrivacyProxyConfigError) as caught:
        parse_privacy_proxy_config(document)

    assert expected in _findings(caught.value)
    assert {code for _, code in _findings(caught.value)} <= (
        PRIVACY_PROXY_CONFIG_ERROR_CODES
    )
    _assert_value_free(caught.value, SENTINEL)


def test_file_store_requires_path_and_key_file() -> None:
    with pytest.raises(PrivacyProxyConfigError) as caught:
        parse_privacy_proxy_config({"conversation_vault": {"store": "file"}})

    assert _findings(caught.value) == [
        ("/conversation_vault/key_file", "missing_required"),
        ("/conversation_vault/path", "missing_required"),
    ]
    assert str(caught.value) == (
        "privacy proxy config /conversation_vault/key_file: missing_required; "
        "/conversation_vault/path: missing_required"
    )


def test_all_findings_are_reported_together() -> None:
    findings = validate_privacy_proxy_config(
        {"listen": {"port": "x", "extra": 1}, "token": SENTINEL}
    )

    assert [(item.pointer, item.code) for item in findings] == [
        ("/listen/extra", "unknown_key"),
        ("/listen/port", "invalid_type"),
        ("/token", "inline_secret"),
    ]


# ---------------------------------------------------------------------------
# File handling
# ---------------------------------------------------------------------------


def test_missing_file_is_unreadable_without_the_path(tmp_path: Path) -> None:
    missing = tmp_path / f"{SENTINEL}.toml"

    with pytest.raises(PrivacyProxyConfigError) as caught:
        load_privacy_proxy_config(missing)

    assert _findings(caught.value) == [("", "config_file_unreadable")]
    _assert_value_free(caught.value, SENTINEL, str(tmp_path))


def test_directory_is_unreadable(tmp_path: Path) -> None:
    with pytest.raises(PrivacyProxyConfigError) as caught:
        load_privacy_proxy_config(tmp_path)

    assert caught.value.reason == "config_file_unreadable"


def test_oversized_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "big.toml"
    path.write_bytes(b"#" * (1024 * 1024 + 1))

    with pytest.raises(PrivacyProxyConfigError) as caught:
        load_privacy_proxy_config(path)

    assert caught.value.reason == "config_file_too_large"


def test_non_utf8_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "latin.toml"
    path.write_bytes(b'[listen]\nhost = "\xff"\n')

    with pytest.raises(PrivacyProxyConfigError) as caught:
        load_privacy_proxy_config(path)

    assert caught.value.reason == "config_not_utf8"


def test_invalid_toml_reports_the_line_only(tmp_path: Path) -> None:
    path = _write(tmp_path, f'[listen]\nport = 8787\nhost = "{SENTINEL}\n')

    with pytest.raises(PrivacyProxyConfigError) as caught:
        load_privacy_proxy_config(path)

    (finding,) = caught.value.findings
    assert (finding.pointer, finding.code, finding.line) == ("", "invalid_toml", 3)
    _assert_value_free(caught.value, SENTINEL)


def test_config_digest_tracks_the_file_bytes(tmp_path: Path) -> None:
    first = load_privacy_proxy_config(_write(tmp_path, "[listen]\nport = 9001\n"))
    same = load_privacy_proxy_config(_write(tmp_path, "[listen]\nport = 9001\n", "b"))
    other = load_privacy_proxy_config(_write(tmp_path, "[listen]\nport = 9002\n", "c"))

    assert first.config_sha256 == same.config_sha256 != other.config_sha256
    assert re.fullmatch(r"[0-9a-f]{64}", first.config_sha256)


# ---------------------------------------------------------------------------
# Precedence: file, then environment, then default
# ---------------------------------------------------------------------------


def test_file_values_override_environment_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_PRIVACY_PROXY_MAX_MESSAGES", "12")
    monkeypatch.setenv("OPENMED_PRIVACY_PROXY_MAX_REQUEST_BYTES", "2048")
    monkeypatch.setenv("OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS", "proxy.local")

    from_env = parse_privacy_proxy_config({})
    from_file = parse_privacy_proxy_config(
        {
            "listen": {"trusted_hosts": ["localhost"]},
            "limits": {"max_messages": 7, "max_request_bytes": 4096},
        }
    )

    assert from_env.limits.max_messages == 12
    assert from_env.operational_limits.max_request_bytes == 2048
    assert from_env.listen.trusted_hosts == ("proxy.local",)
    assert from_env.sources["/limits/max_messages"] == "environment"
    assert from_env.sources["/limits/max_text_chars"] == "default"
    assert from_file.limits.max_messages == 7
    assert from_file.operational_limits.max_request_bytes == 4096
    assert from_file.listen.trusted_hosts == ("localhost",)
    assert from_file.sources["/limits/max_messages"] == "file"
    assert from_file.sources["/listen/trusted_hosts"] == "file"


def test_invalid_fallback_setting_is_reported_by_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_PRIVACY_PROXY_MAX_TEXT_CHARS", SENTINEL)

    with pytest.raises(PrivacyProxyConfigError) as caught:
        parse_privacy_proxy_config({})
    assert _findings(caught.value) == [
        ("/limits/max_text_chars", "environment_setting_invalid")
    ]
    _assert_value_free(caught.value, SENTINEL)

    # A file value means the invalid fallback is never read.
    config = parse_privacy_proxy_config({"limits": {"max_text_chars": 10}})
    assert config.limits.max_text_chars == 10


def test_auth_table_replaces_the_environment_auth_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_AUTH_ENABLED", "true")

    from_env = parse_privacy_proxy_config({})
    from_file = parse_privacy_proxy_config({"auth": {"enabled": False}})

    assert from_env.auth is None
    assert from_env.auth_enabled is True
    assert from_env.sources["/auth"] == "environment"
    assert from_file.auth_enabled is False
    assert from_file.sources["/auth"] == "file"
    assert from_file.resolve_auth_config().enabled is False


# ---------------------------------------------------------------------------
# App wiring and error shape
# ---------------------------------------------------------------------------


def test_create_app_kwargs_apply_the_file_bounds(tmp_path: Path) -> None:
    config = load_privacy_proxy_config(
        _write(tmp_path, '[limits]\nmax_messages = 1\n[policy]\nname = "synthetic"\n')
    )
    application = create_app(
        transport=lambda payload, **_: {"content": "ok"},
        extractor=lambda text, **_: [],
        tripwire_extractor=lambda text, **_: [],
        **config.create_app_kwargs(),
    )
    two = {
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
        ]
    }

    with TestClient(application, base_url="http://127.0.0.1") as client:
        refused = client.post("/v1/chat/completions", json=two)
        rebound = client.get("/health", headers={"host": "rebound.example.test"})

    assert refused.status_code == 413
    assert refused.json()["error"]["details"]["reason"] == "message_count_exceeded"
    assert rebound.status_code == 400
    assert application.state.privacy_proxy.policy.name == "synthetic"


def test_config_error_is_a_rooted_value_error() -> None:
    with pytest.raises(PrivacyProxyConfigError) as caught:
        parse_privacy_proxy_config({"listen": []})

    assert isinstance(caught.value, ValueError)
    assert isinstance(caught.value, OpenMedError)
    assert PrivacyProxyConfigError.code == "privacy_proxy_config_invalid"
    assert caught.value.to_dict()["code"] == "privacy_proxy_config_invalid"
    assert _findings(caught.value) == [("/listen", "invalid_type")]


def test_non_mapping_document_is_refused() -> None:
    with pytest.raises(PrivacyProxyConfigError) as caught:
        parse_privacy_proxy_config(["listen"])  # type: ignore[arg-type]

    assert _findings(caught.value) == [("", "invalid_type")]
