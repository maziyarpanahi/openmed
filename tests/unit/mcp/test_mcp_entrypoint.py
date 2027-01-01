"""Tests for the OpenMed MCP console entry point."""

from __future__ import annotations

import json
from importlib import metadata
from typing import Any

import pytest

from openmed.mcp import server
from openmed.mcp.tool_registry import TOOL_REGISTRY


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


def test_list_tools_prints_every_registered_tool_without_starting_server(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started: list[Any] = []
    monkeypatch.setattr(
        server, "create_mcp_server", lambda **kwargs: started.append(kwargs)
    )

    exit_code = server.main(["--list-tools"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert started == []
    for spec in TOOL_REGISTRY.latest_specs():
        assert spec.name in output


def test_list_tools_json_reports_four_hints_per_tool(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started: list[Any] = []
    monkeypatch.setattr(
        server, "create_mcp_server", lambda **kwargs: started.append(kwargs)
    )

    exit_code = server.main(["--list-tools", "--json"])

    output = capsys.readouterr().out
    payload = json.loads(output)
    assert exit_code == 0
    assert started == []
    tools = payload["tools"]
    assert [tool["name"] for tool in tools] == [
        spec.name for spec in TOOL_REGISTRY.latest_specs()
    ]
    for tool in tools:
        assert set(tool) == {"name", "title", "version", "hints"}
        assert set(tool["hints"]) == {
            "readOnlyHint",
            "destructiveHint",
            "idempotentHint",
            "openWorldHint",
        }
        assert all(isinstance(value, bool) for value in tool["hints"].values())


def test_list_tools_works_without_the_mcp_package(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import builtins

    real_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "mcp" or name.startswith("mcp."):
            raise ImportError("synthetic blocked mcp package")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    monkeypatch.setattr(
        server,
        "create_mcp_server",
        lambda **kwargs: pytest.fail("server must not start for --list-tools"),
    )

    exit_code = server.main(["--list-tools"])

    assert exit_code == 0
    assert TOOL_REGISTRY.latest_specs()[0].name in capsys.readouterr().out
