"""OpenMed 5.0 removed the ``auth_config`` alias of ``create_mcp_server``.

Authorization is configured only through ``authorization_config``.  These
tests pin the removal, keep the canonical parameter's behaviour, and fail if a
doc, example or package module still passes the alias to the factory.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import warnings
from pathlib import Path

import pytest

from openmed.mcp.server import MCPAuthorizationConfig, create_mcp_server

ROOT = Path(__file__).resolve().parents[3]
LEGACY_KEYWORD = re.compile(r"\bauth_config\s*=")
FACTORY_CALL = "create_mcp_server("
SCANNED_ROOTS = ("docs", "examples", "skills", "openmed")
SCANNED_TOP_LEVEL = ("README.md",)
SCANNED_SUFFIXES = {".py", ".md", ".ipynb", ".txt"}
# Migration records keep the 4.3 call as the "before" example.
MIGRATION_RECORDS = {
    "docs/migration.md",
    "docs/migration/4.2-to-4.3.md",
    "docs/migration/4.3-to-5.0.md",
}


def _factory_arguments(text: str):
    """Yield the argument text of every ``create_mcp_server(...)`` call."""
    start = text.find(FACTORY_CALL)
    while start != -1:
        index = start + len(FACTORY_CALL)
        depth = 1
        while index < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[index], 0)
            index += 1
        yield text[start + len(FACTORY_CALL) : index - 1]
        start = text.find(FACTORY_CALL, index)


def _scanned_files():
    for name in SCANNED_TOP_LEVEL:
        path = ROOT / name
        if path.is_file():
            yield path
    for root in SCANNED_ROOTS:
        for path in (ROOT / root).rglob("*"):
            if path.suffix in SCANNED_SUFFIXES and path.is_file():
                yield path


def _enabled_config() -> MCPAuthorizationConfig:
    return MCPAuthorizationConfig(
        enabled=True,
        resource_url="https://private-fixture.example/mcp",
        authorization_server_url="https://issuer.example",
    )


def test_factory_rejects_the_removed_alias():
    assert "auth_config" not in inspect.signature(create_mcp_server).parameters
    with pytest.raises(TypeError, match="auth_config"):
        create_mcp_server(auth_config=_enabled_config())
    with pytest.raises(TypeError, match="auth_config"):
        create_mcp_server(
            auth_config=MCPAuthorizationConfig(),
            authorization_config=MCPAuthorizationConfig(),
        )


def test_authorization_config_still_protects_the_server():
    pytest.importorskip("mcp.server.fastmcp")
    with warnings.catch_warnings():
        # OpenMed itself must not warn; the MCP SDK's own notices are not ours.
        warnings.filterwarnings(
            "error", message=".*(auth_config|OpenMed).*", category=DeprecationWarning
        )
        server = create_mcp_server(authorization_config=_enabled_config())
    result = asyncio.run(server.call_tool("openmed_loaded_models", {}))
    assert result.isError
    assert result.structuredContent["error"]["code"] == "invalid_token"
    assert "/.well-known/oauth-protected-resource/mcp" in {
        route.path for route in server.streamable_http_app().routes
    }


def test_factory_argument_scan_finds_the_alias():
    sample = (
        "server = create_mcp_server(\n"
        "    host=resolve(host),\n"
        "    auth_config=config,\n"
        ")\n"
        "create_mcp_server(authorization_config=config)\n"
    )
    matches = [LEGACY_KEYWORD.search(a) for a in _factory_arguments(sample)]
    assert [match is not None for match in matches] == [True, False]


def test_no_doc_or_example_passes_the_alias_to_the_factory():
    offenders = []
    for path in _scanned_files():
        relative = path.relative_to(ROOT).as_posix()
        if relative in MIGRATION_RECORDS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if FACTORY_CALL not in text:
            continue
        if any(LEGACY_KEYWORD.search(args) for args in _factory_arguments(text)):
            offenders.append(relative)

    assert offenders == []
