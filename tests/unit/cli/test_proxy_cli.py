"""``openmed proxy check`` and ``openmed proxy serve`` without real sockets."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from openmed.cli import main
from openmed.cli.proxy import run_check, run_serve
from openmed.core.errors import MissingExtraError
from openmed.service.auth import hash_api_key
from openmed.service.privacy_proxy import serve as proxy_serve
from openmed.service.privacy_proxy.app import create_app
from openmed.service.privacy_proxy.settings import (
    PRIVACY_PROXY_CONFIG_ERROR_CODES,
    load_privacy_proxy_config,
)

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs" / "service" / "privacy-proxy.md"
FAKE_KEY = "synthetic-proxy-cli-key-0001"
SENTINEL = "SYNTHETIC-PROXY-CLI-SENTINEL-2291"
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


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENMED_PROFILE", "dev")


class _Runner:
    """Records the serve call instead of binding a socket."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, app: Any, *, host: str, port: int) -> None:
        self.calls.append({"app": app, "host": host, "port": port})


def _write(tmp_path: Path, text: str, name: str = "proxy.toml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _docs_example() -> str:
    blocks = re.findall(
        r"```toml\n(.*?)```", DOCS.read_text(encoding="utf-8"), flags=re.DOTALL
    )
    return blocks[0]


def _keys_file(tmp_path: Path) -> Path:
    path = tmp_path / "secrets" / "proxy-api-keys.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps(
            [
                {
                    "id": "proxy",
                    "key_hash": hash_api_key(FAKE_KEY),
                    "scopes": ["pii:write"],
                }
            ]
        ),
        encoding="utf-8",
    )
    path.chmod(0o600)
    return path


def _auth_config(tmp_path: Path, host: str = "127.0.0.1") -> Path:
    _keys_file(tmp_path)
    return _write(
        tmp_path,
        f'[listen]\nhost = "{host}"\n\n'
        "[auth]\nenabled = true\n"
        'api_keys_file = "secrets/proxy-api-keys.json"\n',
    )


def _json(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    return json.loads(capsys.readouterr().out)


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------


def test_check_on_the_documented_example_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, _docs_example())

    exit_code = main(["proxy", "check", "--config", str(path), "--json"])
    payload = _json(capsys)

    assert exit_code == 0
    assert payload["ok"] is True
    assert payload["command"] == "proxy check"
    data = payload["data"]
    assert data["valid"] is True
    assert data["listener"] == {"address": "127.0.0.1:8787", "loopback": True}
    assert data["routes"] == [
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/messages",
        "/messages",
    ]
    assert data["transport_configured"] is False
    assert data["findings"] == [] and data["warnings"] == []


def test_check_json_holds_no_secret_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _auth_config(tmp_path)

    exit_code = main(["proxy", "check", "--config", str(path), "--json"])
    output = capsys.readouterr().out
    data = json.loads(output)["data"]

    assert exit_code == 0
    assert data["auth"] == {"enabled": True, "api_key_count": 1, "jwks_key_count": 0}
    for secret in (FAKE_KEY, hash_api_key(FAKE_KEY), "proxy-api-keys", str(tmp_path)):
        assert secret not in output
    assert data["config"]["auth"]["api_keys_file"]["kind"] == "secret_file"


def test_check_prints_a_human_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, "[listen]\nport = 9100\n")

    assert main(["proxy", "check", "--config", str(path)]) == 0
    text = capsys.readouterr().out

    assert text.startswith("privacy proxy config: valid")
    assert "listen: 127.0.0.1:9100 (loopback only)" in text
    assert "transport: none (completion requests fail closed with 503)" in text


@pytest.mark.parametrize(
    ("text", "finding"),
    [
        (f'[auth]\napi_key = "{SENTINEL}"\n', ["/auth/api_key", "inline_secret"]),
        ('[listen]\nhost = "0.0.0.0"\n', ["/listen/host", "non_loopback_bind_requires_auth"]),
        ("[listen]\nhots = 1\n", ["/listen/hots", "unknown_key"]),
        (f'[listen]\nhost = "{SENTINEL}\n', ["", "invalid_toml"]),
    ],
    ids=["inline-secret", "exposed-listener", "unknown-key", "bad-toml"],
)  # fmt: skip
def test_check_exits_non_zero_with_value_free_findings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    text: str,
    finding: list[str],
) -> None:
    path = _write(tmp_path, text)

    exit_code = main(["proxy", "check", "--config", str(path), "--json"])
    output = capsys.readouterr().out
    payload = json.loads(output)

    assert exit_code == 1
    assert payload["outcome"] == "check_failed"
    assert payload["data"]["valid"] is False
    pairs = [[item["pointer"], item["code"]] for item in payload["data"]["findings"]]
    assert finding in pairs
    assert {code for _, code in pairs} <= PRIVACY_PROXY_CONFIG_ERROR_CODES
    assert SENTINEL not in output
    assert str(tmp_path) not in output


def test_check_reports_an_unreadable_credential_file_by_pointer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(
        tmp_path,
        f'[auth]\nenabled = true\napi_keys_file = "{SENTINEL}.json"\n',
    )

    exit_code = main(["proxy", "check", "--config", str(path), "--json"])
    output = capsys.readouterr().out

    assert exit_code == 1
    assert json.loads(output)["data"]["findings"] == [
        {"pointer": "/auth/api_keys_file", "code": "secret_file_unreadable"}
    ]
    assert SENTINEL not in output


def test_check_warns_about_keys_this_build_does_not_act_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, '[routes]\ntable = "routes.toml"\n')

    exit_code = main(["proxy", "check", "--config", str(path), "--json"])
    data = _json(capsys)["data"]

    assert exit_code == 0
    assert data["warnings"] == [
        {"pointer": "/routes/table", "code": "route_table_not_enforced"}
    ]
    assert "routes.toml" not in json.dumps(data)


def test_missing_config_argument_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["proxy", "check"])

    assert caught.value.code == 2


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------


def test_serve_hands_the_app_to_an_injected_runner(tmp_path: Path) -> None:
    runner = _Runner()
    stderr = io.StringIO()
    args = argparse.Namespace(config=_write(tmp_path, ""), json_output=False)

    assert run_serve(args, runner=runner, stderr=stderr) == 0

    (call,) = runner.calls
    assert (call["host"], call["port"]) == ("127.0.0.1", 8787)
    with TestClient(call["app"], base_url="http://127.0.0.1") as client:
        health = client.get("/health")
        refused = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}]},
        )
    assert health.json() == {"status": "ok", "transport_configured": False}
    assert refused.status_code == 503
    assert "no upstream transport" in stderr.getvalue()


def test_serve_through_main_uses_the_default_runner_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _Runner()
    monkeypatch.setattr(proxy_serve, "run_uvicorn", runner)
    path = _write(tmp_path, "[listen]\nport = 9001\n")

    assert main(["proxy", "serve", "--config", str(path)]) == 0
    assert [(call["host"], call["port"]) for call in runner.calls] == [
        ("127.0.0.1", 9001)
    ]


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10", "proxy.example.test"])
def test_non_loopback_bind_without_auth_is_refused_before_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    host: str,
) -> None:
    runner = _Runner()
    monkeypatch.setattr(proxy_serve, "run_uvicorn", runner)
    path = _write(tmp_path, f'[listen]\nhost = "{host}"\n')

    exit_code = main(["proxy", "serve", "--config", str(path), "--json"])
    payload = _json(capsys)

    assert exit_code == 2
    assert runner.calls == []
    assert payload["ok"] is False
    assert payload["error"]["code"] == "non_loopback_bind_requires_auth"
    assert "/listen/host" in payload["error"]["message"]


def test_non_loopback_bind_is_allowed_with_authentication(tmp_path: Path) -> None:
    runner = _Runner()
    args = argparse.Namespace(config=_auth_config(tmp_path, host="0.0.0.0"))

    assert run_serve(args, runner=runner, stderr=io.StringIO()) == 0
    (call,) = runner.calls
    assert call["host"] == "0.0.0.0"
    with TestClient(call["app"], base_url="http://127.0.0.1") as client:
        assert client.get("/health").status_code == 200
        assert client.post("/v1/chat/completions", json={}).status_code == 401


def test_serve_refuses_an_invalid_config_without_echoing_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = _Runner()
    monkeypatch.setattr(proxy_serve, "run_uvicorn", runner)
    path = _write(tmp_path, f'[auth]\ntoken = "{SENTINEL}"\n')

    exit_code = main(["proxy", "serve", "--config", str(path), "--json"])
    output = capsys.readouterr().out

    assert exit_code == 2
    assert runner.calls == []
    assert json.loads(output)["error"]["code"] == "privacy_proxy_config_invalid"
    assert "/auth/token: inline_secret" in output
    assert SENTINEL not in output


def test_serve_prints_value_free_warnings(tmp_path: Path) -> None:
    stderr = io.StringIO()
    path = _write(tmp_path, f'[routes]\ntable = "{SENTINEL}.toml"\n')

    run_serve(argparse.Namespace(config=path), runner=_Runner(), stderr=stderr)

    assert "privacy proxy warning /routes/table: route_table_not_enforced" in (
        stderr.getvalue()
    )
    assert SENTINEL not in stderr.getvalue()


# ---------------------------------------------------------------------------
# API shapes and the default runner
# ---------------------------------------------------------------------------


def test_api_shapes_select_routes_and_refuse_unserved_shapes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    served = {route.path for route in create_app().router.routes}
    path = _write(tmp_path, '[api]\nshapes = ["anthropic_messages"]\n')

    exit_code = main(["proxy", "check", "--config", str(path), "--json"])
    data = _json(capsys)["data"]

    if "/v1/messages" in served:
        assert exit_code == 0
        assert "/v1/chat/completions" not in data["routes"]
    else:
        assert exit_code == 1
        assert data["findings"] == [
            {"pointer": "/api/shapes/0", "code": "api_shape_unavailable"}
        ]


def test_disabled_shapes_lose_their_routes(tmp_path: Path) -> None:
    config = load_privacy_proxy_config(_write(tmp_path, ""))
    prepared = proxy_serve.prepare_privacy_proxy(config)
    paths = {getattr(route, "path", None) for route in prepared.app.router.routes}

    assert {"/v1/chat/completions", "/chat/completions", "/health"} <= paths
    assert "/v1/messages" not in paths
    assert "/messages" not in paths


def test_default_runner_needs_the_service_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "uvicorn", None)

    with pytest.raises(MissingExtraError) as caught:
        proxy_serve.run_uvicorn(object(), host="127.0.0.1", port=8787)

    assert "openmed[service]" in str(caught.value)
    assert caught.value.extra == "service"


def test_missing_uvicorn_is_a_usage_error_in_the_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    path = _write(tmp_path, "")

    exit_code = main(["proxy", "serve", "--config", str(path), "--json"])
    payload = _json(capsys)

    assert exit_code == 2
    assert payload["error"]["code"] == "service_extra_missing"
    assert "openmed[service]" in payload["error"]["message"]


def test_default_runner_passes_the_launcher_safeguards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    fake = types.SimpleNamespace(run=lambda app, **options: calls.append(options))
    monkeypatch.setitem(sys.modules, "uvicorn", fake)

    proxy_serve.run_uvicorn(object(), host="127.0.0.1", port=8787)

    (options,) = calls
    assert options["host"] == "127.0.0.1"
    assert options["port"] == 8787
    assert options["access_log"] is False
    assert options["server_header"] is False
    assert options["limit_concurrency"] >= 1
    assert "log_config" in options


def test_check_handler_accepts_a_caller_stream(tmp_path: Path) -> None:
    stream = io.StringIO()
    args = argparse.Namespace(
        config=_write(tmp_path, ""), json_output=True, command_path="proxy check"
    )

    assert run_check(args, stdout=stream) == 0
    assert json.loads(stream.getvalue())["data"]["valid"] is True
