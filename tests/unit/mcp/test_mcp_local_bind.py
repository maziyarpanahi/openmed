"""The PHI-capable MCP server refuses every listener that is not loopback."""

from __future__ import annotations

import logging
import warnings

import pytest

from openmed.core.errors import ConfigurationError
from openmed.mcp import server

LOOPBACK_HOSTS = ("127.0.0.1", "127.0.0.2", "::1", "localhost", "::ffff:127.0.0.2")
NON_LOOPBACK_HOSTS = (
    "0.0.0.0",
    "::",
    "192.0.2.23",
    "2001:db8::23",
    "private-fixture.example",
    "",
)
# Hosts whose text cannot occur in the fixed refusal message by coincidence.
DISTINCT_HOSTS = frozenset(
    {"0.0.0.0", "192.0.2.23", "2001:db8::23", "private-fixture.example"}
)


def _fastmcp(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Replace the SDK listeners with recorders so no socket is ever opened."""

    fastmcp = pytest.importorskip("mcp.server.fastmcp").FastMCP
    started: list[tuple[str, str]] = []

    async def start_http(self):
        started.append(("streamable-http", self.settings.host))

    async def start_sse(self, mount_path=None):
        started.append(("sse", self.settings.host))

    async def start_stdio(self):
        started.append(("stdio", self.settings.host))

    monkeypatch.setattr(fastmcp, "run_streamable_http_async", start_http)
    monkeypatch.setattr(fastmcp, "run_sse_async", start_sse)
    monkeypatch.setattr(fastmcp, "run_stdio_async", start_stdio)
    return started


@pytest.mark.parametrize("host", LOOPBACK_HOSTS)
@pytest.mark.parametrize("transport", ["streamable-http", "http"])
def test_loopback_http_listener_starts(transport, host, monkeypatch, caplog):
    started = _fastmcp(monkeypatch)

    with (
        caplog.at_level(logging.WARNING, logger=server.__name__),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error", DeprecationWarning)
        assert server.main(["--transport", transport, "--host", host]) == 0

    assert started == [("streamable-http", host)]
    assert not [r for r in caplog.records if r.name == server.__name__]


@pytest.mark.parametrize("host", NON_LOOPBACK_HOSTS)
def test_stdio_ignores_the_http_host(host, monkeypatch):
    started = _fastmcp(monkeypatch)

    assert server.main(["--transport", "stdio", "--host", host]) == 0
    assert [transport for transport, _ in started] == ["stdio"]


@pytest.mark.parametrize("host", NON_LOOPBACK_HOSTS)
@pytest.mark.parametrize("transport", ["streamable-http", "http"])
def test_cli_refuses_non_loopback_before_creating_a_server(
    transport, host, monkeypatch, capsys
):
    started = _fastmcp(monkeypatch)

    def fail_if_called(**kwargs):
        pytest.fail("the server must not be created for a refused bind")

    monkeypatch.setattr(server, "create_mcp_server", fail_if_called)
    with pytest.raises(SystemExit) as raised:
        server.main(["--transport", transport, "--host", host])

    assert raised.value.code == 2
    assert started == []
    stderr = capsys.readouterr().err
    assert "loopback" in stderr and "med-codes" in stderr
    if host in DISTINCT_HOSTS:
        assert host not in stderr


def test_cli_refuses_a_non_loopback_host_from_the_environment(monkeypatch, capsys):
    started = _fastmcp(monkeypatch)
    monkeypatch.setenv("OPENMED_MCP_HOST", "0.0.0.0")
    monkeypatch.setenv("OPENMED_MCP_TRANSPORT", "streamable-http")

    with pytest.raises(SystemExit) as raised:
        server.main([])

    assert raised.value.code == 2
    assert started == []
    assert "0.0.0.0" not in capsys.readouterr().err


# The factory treats an empty host as "use the loopback default".
@pytest.mark.parametrize("host", [host for host in NON_LOOPBACK_HOSTS if host])
@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
def test_embedded_server_refuses_non_loopback_listeners(transport, host, monkeypatch):
    started = _fastmcp(monkeypatch)
    mcp_server = server.create_mcp_server(host=host)

    with pytest.raises(ConfigurationError) as raised:
        mcp_server.run(transport=transport)

    assert started == []
    assert raised.value.code == "configuration_error"
    assert raised.value.details == {"setting": "host", "bind_class": "non_loopback"}
    if host in DISTINCT_HOSTS:
        assert host not in str(raised.value)


@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
def test_embedded_server_keeps_loopback_listeners(transport, monkeypatch):
    started = _fastmcp(monkeypatch)

    server.create_mcp_server(host="127.0.0.1").run(transport=transport)

    assert started == [(transport, "127.0.0.1")]


def test_the_43_bind_deprecation_is_gone():
    assert not hasattr(server, "_allow_non_loopback_bind")
