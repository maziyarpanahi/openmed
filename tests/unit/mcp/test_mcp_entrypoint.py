"""Tests for the OpenMed MCP console entry point."""

from __future__ import annotations

import builtins
import json
from importlib import metadata
from typing import Any

import pytest

from openmed.mcp import server
from openmed.mcp.tool_registry import TOOL_REGISTRY

HINTS = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")


def test_console_entry_point_resolves() -> None:
    entry_point = next(
        item
        for item in metadata.entry_points(group="console_scripts")
        if item.name == "openmed-mcp"
    )

    assert entry_point.value == "openmed.mcp.server:main"
    assert entry_point.load() is server.main


@pytest.mark.parametrize(
    ("requested_transport", "expected_transport"),
    [("stdio", "stdio"), ("streamable-http", "streamable-http")],
)
def test_console_entry_point_runs_transport(
    monkeypatch: pytest.MonkeyPatch,
    requested_transport: str,
    expected_transport: str,
) -> None:
    calls: dict[str, Any] = {}

    class FakeServer:
        def run(self, *, transport: str) -> None:
            calls["transport"] = transport

    def fake_create_mcp_server(**kwargs: Any) -> FakeServer:
        calls["server_kwargs"] = kwargs
        return FakeServer()

    monkeypatch.setattr(server, "create_mcp_server", fake_create_mcp_server)

    exit_code = server.main(
        [
            "--transport",
            requested_transport,
            "--host",
            "127.0.0.1",
            "--port",
            "9081",
            "--streamable-http-path",
            "/openmed-mcp",
        ]
    )

    assert exit_code == 0
    assert calls == {
        "server_kwargs": {
            "host": "127.0.0.1",
            "port": 9081,
            "streamable_http_path": "/openmed-mcp",
        },
        "transport": expected_transport,
    }


def test_invalid_transport_env_is_rejected(monkeypatch):
    def fail_if_called(**kwargs):
        pytest.fail("Server should not be created")

    monkeypatch.setenv("OPENMED_MCP_TRANSPORT", "sse")
    monkeypatch.setattr(server, "create_mcp_server", fail_if_called)

    with pytest.raises(SystemExit) as error:
        server.main([])

    assert error.value.code == 2


@pytest.mark.parametrize("bad_port", ["abc", "0", "65536"])
def test_invalid_port_env_is_rejected(monkeypatch, bad_port):
    def fail_if_called(**kwargs):
        pytest.fail("Server should not be created")

    monkeypatch.setenv("OPENMED_MCP_PORT", bad_port)
    monkeypatch.setattr(server, "create_mcp_server", fail_if_called)

    with pytest.raises(SystemExit) as error:
        server.main([])

    assert error.value.code == 2


def test_invalid_path_env_is_rejected(monkeypatch):
    def fail_if_called(**kwargs):
        pytest.fail("Server should not be created")

    monkeypatch.setenv("OPENMED_MCP_PATH", "mcp")
    monkeypatch.setattr(server, "create_mcp_server", fail_if_called)

    with pytest.raises(SystemExit) as error:
        server.main([])

    assert error.value.code == 2


@pytest.mark.parametrize(
    ("flag", "bad_value"),
    [
        ("--transport", "sse"),
        ("--port", "abc"),
        ("--streamable-http-path", "mcp-secret"),
    ],
)
def test_invalid_flag_value_is_not_echoed(monkeypatch, capsys, flag, bad_value):
    def fail_if_called(**kwargs):
        pytest.fail("Server should not be created")

    monkeypatch.setattr(server, "create_mcp_server", fail_if_called)

    with pytest.raises(SystemExit) as error:
        server.main([flag, bad_value])

    assert error.value.code == 2
    assert bad_value not in capsys.readouterr().err


@pytest.fixture
def no_server(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_create_mcp_server(**kwargs: Any) -> None:
        raise AssertionError("--list-tools must not create the MCP server")

    monkeypatch.setattr(server, "create_mcp_server", fail_create_mcp_server)


def test_list_tools_prints_every_registered_tool(
    no_server: None, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = server.main(["--list-tools"])

    lines = capsys.readouterr().out.splitlines()
    specs = TOOL_REGISTRY.latest_specs()
    assert exit_code == 0
    assert [line.split()[0] for line in lines] == [spec.name for spec in specs]
    for line, spec in zip(lines, specs):
        assert spec.version in line
        assert spec.title in line


def test_list_tools_json_carries_the_four_hints_per_tool(
    no_server: None, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = server.main(["--list-tools", "--json"])

    tools = json.loads(capsys.readouterr().out)
    specs = TOOL_REGISTRY.latest_specs()
    assert exit_code == 0
    assert tools == [
        {"name": spec.name, "version": spec.version, **spec.annotations()}
        for spec in specs
    ]
    for tool in tools:
        assert all(isinstance(tool[hint], bool) for hint in HINTS)


def test_list_tools_works_without_the_mcp_package(
    no_server: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_import = builtins.__import__

    def import_without_mcp(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "mcp" or name.startswith("mcp."):
            raise ImportError(f"blocked import of {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_mcp)

    exit_code = server.main(["--list-tools", "--json"])

    names = [tool["name"] for tool in json.loads(capsys.readouterr().out)]
    assert exit_code == 0
    assert names == [spec.name for spec in TOOL_REGISTRY.latest_specs()]


def test_json_without_list_tools_still_runs_the_server(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[str] = []

    class FakeServer:
        def run(self, *, transport: str) -> None:
            calls.append(transport)

    monkeypatch.delenv("OPENMED_MCP_TRANSPORT", raising=False)
    monkeypatch.setattr(server, "create_mcp_server", lambda **kwargs: FakeServer())

    assert server.main(["--json"]) == 0
    assert calls == ["stdio"]
    assert capsys.readouterr().out == ""
