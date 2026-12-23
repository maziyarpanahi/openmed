"""Offline ``openmed router check`` and ``openmed router explain``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from openmed.cli.main import main
from openmed.service.model_router import RouteContext, RouteTable

ENDPOINT = "https://llm.example.com/v1/chat/completions"
CREDENTIAL = "/run/secrets/synthetic-hosted-key"
TABLE = f"""
schema_version = 1

[[providers]]
provider_id = "local-summarizer"
api_shape = "openmed_local"
egress_class = "local_only"

[[providers]]
provider_id = "hosted-chat"
api_shape = "openai_chat"
egress_class = "public_internet"
endpoint = "{ENDPOINT}"
credential_file = "{CREDENTIAL}"

[[routes]]
route_id = "gateway-chat"
surface = "gateway"
tasks = ["chat"]
models = ["hosted-model"]
providers = ["hosted-chat"]
data_class = "redacted_text"

[[routes]]
route_id = "proxy-local"
surface = "proxy"
tasks = ["summarize"]
models = ["*"]
providers = ["local-summarizer"]
data_class = "raw_text"
"""
EXPLAIN_CASES = [
    ("proxy", "summarize", "any-model", "raw_text", False),
    ("gateway", "chat", "hosted-model", "redacted_text", True),
    ("gateway", "chat", "hosted-model", "redacted_text", False),
    ("gateway", "chat", "hosted-model", "raw_text", False),
    ("gateway", "chat", "other-model", "redacted_text", True),
    ("mcp", "extract", "any-model", "value_free", False),
]


@pytest.fixture(autouse=True)
def _online(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENMED_OFFLINE", raising=False)


@pytest.fixture
def table_path(tmp_path: Path) -> Path:
    path = tmp_path / "routes.toml"
    path.write_text(TABLE, encoding="utf-8")
    return path


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def _assert_value_free(output: str) -> None:
    assert ENDPOINT not in output
    assert "llm.example.com" not in output
    assert CREDENTIAL not in output


def test_check_accepts_a_valid_table_and_prints_endpoint_hashes(
    table_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(["router", "check", str(table_path), "--json"], capsys)

    assert code == 0
    envelope = json.loads(output)
    assert envelope["ok"] is True
    assert envelope["command"] == "router check"
    data = envelope["data"]
    expected = RouteTable.from_file(table_path).to_safe_dict()
    assert data == {"valid": True, "table": expected}
    hosted = next(
        provider
        for provider in data["table"]["providers"]
        if provider["provider_id"] == "hosted-chat"
    )
    assert hosted["endpoint_digest"].startswith("sha256:")
    assert hosted["credential"] == "file"
    assert [route["route_id"] for route in data["table"]["routes"]] == [
        "gateway-chat",
        "proxy-local",
    ]
    _assert_value_free(output)


def test_check_human_output_lists_providers_and_routes(
    table_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(["router", "check", str(table_path)], capsys)

    assert code == 0
    table = RouteTable.from_file(table_path)
    assert f"Route table valid: {table.digest}" in output
    assert "hosted-chat  shape=openai_chat  egress=public_internet" in output
    assert table.provider("hosted-chat").endpoint_digest in output
    assert "1. gateway-chat  surface=gateway" in output
    assert "2. proxy-local  surface=proxy" in output
    _assert_value_free(output)


@pytest.mark.parametrize("json_flag", [True, False], ids=["json", "text"])
def test_check_rejects_an_invalid_table_with_its_json_pointer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], json_flag: bool
) -> None:
    path = tmp_path / "broken.toml"
    path.write_text(TABLE.replace('egress_class = "public_internet"\n', ""), "utf-8")
    argv = ["router", "check", str(path)] + (["--json"] if json_flag else [])

    code, output = _run(argv, capsys)

    assert code == 1
    if json_flag:
        envelope = json.loads(output)
        assert envelope["outcome"] == "check_failed"
        assert envelope["data"] == {
            "valid": False,
            "reason_code": "missing_field",
            "pointer": "/providers/1/egress_class",
        }
    else:
        assert "Route table refused: missing_field at /providers/1/egress_class" in (
            output
        )
    _assert_value_free(output)


def test_check_reports_semantic_refusals_and_unreadable_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "raw-remote.toml"
    path.write_text(
        TABLE.replace(
            'providers = ["hosted-chat"]\ndata_class = "redacted_text"',
            'providers = ["hosted-chat"]\ndata_class = "raw_text"',
        ),
        "utf-8",
    )
    code, output = _run(["router", "check", str(path), "--json"], capsys)
    assert code == 1
    assert json.loads(output)["data"]["reason_code"] == "raw_text_to_remote_provider"
    assert json.loads(output)["data"]["pointer"] == "/routes/0/providers/0"

    secret_dir = tmp_path / "SENTINEL-private-dir"
    code, output = _run(
        ["router", "check", str(secret_dir / "missing.toml"), "--json"], capsys
    )
    assert code == 1
    assert json.loads(output)["data"]["reason_code"] == "route_table_unreadable"
    assert "SENTINEL-private-dir" not in output


@pytest.mark.parametrize(
    ("surface", "task", "model", "data_class", "tripwire"),
    EXPLAIN_CASES,
    ids=[
        "local-raw",
        "remote-redacted-tripwire",
        "remote-redacted-no-tripwire",
        "remote-raw",
        "unrouted-model",
        "unrouted-surface",
    ],
)
def test_explain_prints_the_decision_the_router_returns(
    table_path: Path,
    capsys: pytest.CaptureFixture[str],
    surface: str,
    task: str,
    model: str,
    data_class: str,
    tripwire: bool,
) -> None:
    argv = [
        "router",
        "explain",
        "--surface",
        surface,
        "--task",
        task,
        "--model",
        model,
        "--data-class",
        data_class,
        str(table_path),
        "--json",
    ] + (["--tripwire-passed"] if tripwire else [])

    code, output = _run(argv, capsys)

    table = RouteTable.from_file(table_path)
    expected = table.resolve(
        RouteContext(
            surface=surface,
            task=task,
            model=model,
            data_class=data_class,
            tripwire_passed=tripwire,
        )
    )
    envelope = json.loads(output)
    assert envelope["command"] == "router explain"
    assert envelope["data"]["decision"] == expected.to_safe_dict()
    assert code == (0 if expected.allowed else 1)
    assert envelope["outcome"] == ("completed" if expected.allowed else "refused")
    if expected.allowed:
        assert envelope["data"]["provider"] == (
            table.provider(expected.provider_id).to_safe_dict()
        )
    else:
        assert envelope["data"]["provider"] is None
    _assert_value_free(output)


def test_explain_human_output(
    table_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = ["router", "explain", "--surface", "gateway", "--task", "chat"]
    code, output = _run(
        base
        + [
            "--model",
            "hosted-model",
            "--data-class",
            "redacted_text",
            "--tripwire-passed",
            str(table_path),
        ],
        capsys,
    )

    table = RouteTable.from_file(table_path)
    assert code == 0
    assert output.splitlines()[0] == "allow: route_matched"
    assert "  provider: hosted-chat" in output
    assert "  egress class: public_internet" in output
    assert f"  endpoint: {table.provider('hosted-chat').endpoint_digest}" in output
    assert f"  table: {table.digest}" in output
    assert "  offline mode: off" in output
    _assert_value_free(output)

    code, output = _run(base + ["--model", "hosted-model", str(table_path)], capsys)
    assert code == 1
    assert output.splitlines()[0] == "deny: data_class_not_allowed"
    assert "  data class: raw_text" in output


def test_explain_does_not_echo_the_model_alias(
    table_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    alias = "SENTINEL-Jane-Roe-MRN-000123"

    code, output = _run(
        [
            "router",
            "explain",
            "--surface",
            "proxy",
            "--task",
            "summarize",
            "--model",
            alias,
            str(table_path),
            "--json",
        ],
        capsys,
    )

    assert code == 0
    assert alias not in output


def test_explain_with_an_invalid_table_fails_with_the_reason_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "broken.json"
    path.write_text(json.dumps({"routes": [{"route_id": "x"}]}), "utf-8")
    argv: list[Any] = [
        "router",
        "explain",
        "--surface",
        "proxy",
        "--task",
        "summarize",
        "--model",
        "m",
        str(path),
        "--json",
    ]

    code, output = _run(argv, capsys)

    assert code == 1
    envelope = json.loads(output)
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "missing_field"
    assert "/routes/0/" in envelope["error"]["message"]


def _explain_argv(table_path: Path, *extra: str) -> list[str]:
    return [
        "router",
        "explain",
        "--surface",
        "gateway",
        "--task",
        "chat",
        "--model",
        "hosted-model",
        "--data-class",
        "redacted_text",
        "--tripwire-passed",
        str(table_path),
        *extra,
    ]


def test_explain_reports_offline_mode_off_by_default(
    table_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(_explain_argv(table_path, "--json"), capsys)

    context = json.loads(output)["data"]["context"]
    assert code == 0
    assert (context["offline_mode"], context["offline_mode_source"]) == (
        False,
        "none",
    )


def test_explain_denies_a_public_route_under_openmed_offline(
    table_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENMED_OFFLINE", "1")

    code, output = _run(_explain_argv(table_path, "--json"), capsys)

    envelope = json.loads(output)
    assert code == 1
    assert envelope["outcome"] == "refused"
    assert envelope["data"]["decision"]["reason_code"] == "offline_mode"
    assert envelope["data"]["decision"]["route_id"] == "gateway-chat"
    assert envelope["data"]["provider"] is None
    assert envelope["data"]["context"]["offline_mode"] is True
    assert envelope["data"]["context"]["offline_mode_source"] == "environment"
    _assert_value_free(output)

    code, output = _run(_explain_argv(table_path), capsys)
    assert output.splitlines()[0] == "deny: offline_mode"
    assert "  offline mode: on (OPENMED_OFFLINE)" in output


def test_explain_offline_flag_previews_the_mode(
    table_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(_explain_argv(table_path, "--offline"), capsys)

    assert code == 1
    assert output.splitlines()[0] == "deny: offline_mode"
    assert "  offline mode: on (--offline)" in output

    local = [
        "router",
        "explain",
        "--surface",
        "proxy",
        "--task",
        "summarize",
        "--model",
        "any-model",
        "--offline",
        str(table_path),
        "--json",
    ]
    code, output = _run(local, capsys)
    envelope = json.loads(output)
    assert code == 0
    assert envelope["data"]["decision"]["reason_code"] == "route_matched"
    assert envelope["data"]["decision"]["provider_id"] == "local-summarizer"
    assert envelope["data"]["context"]["offline_mode_source"] == "config"
