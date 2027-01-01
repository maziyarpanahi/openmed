"""Guards for the MCP client, threat-model and authorization docs."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[3]
CLIENT_DOCS = ROOT / "docs" / "mcp-clients.md"
THREAT_MODEL = ROOT / "docs" / "security" / "mcp-threat-model.md"
AUTHORIZATION_MATRIX = ROOT / "docs" / "security" / "mcp-authorization-matrix.md"
MCP_DOCS = (
    CLIENT_DOCS,
    THREAT_MODEL,
    AUTHORIZATION_MATRIX,
    ROOT / "docs" / "deploy" / "self-hosted-compose.md",
)

FENCED_BLOCK = re.compile(r"^```[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
HOST_VALUES = (
    re.compile(r"--host[ =]+[\"']?([^\s\"',\]\\]+)"),
    re.compile(r"\"--host\"\s*,\s*\"([^\"]*)\""),
    re.compile(r"OPENMED_MCP_HOST\s*[=:]\s*[\"']?([^\s\"',]+)"),
    re.compile(r"\bhost\s*=\s*[\"']([^\"']*)[\"']"),
)
CONTAINER_RUN = re.compile(r"\b(?:docker|podman)\b.*\brun\b")
PUBLISH = re.compile(r"(?:^|\s)(?:-p|--publish)[ =]+(\S+)")
EMAIL = re.compile(r"[\w.+-]+@((?:[\w-]+\.)+[A-Za-z]{2,})\b")
URL = re.compile(r"https?://[^\s\"'`)<>]+")
TERM_VALUE = re.compile(r"\"term\"\s*:\s*\"([^\"]*)\"")
RESERVED_DOMAIN = re.compile(
    r"(?:^|\.)(?:example\.(?:com|org|net)|example|test|invalid)$"
)
IDENTIFIER_LABELS = frozenset(
    {"ssn", "phone_number", "credit_debit_card", "medical_record_number", "date"}
)


def _blocks(path: Path) -> list[str]:
    return FENCED_BLOCK.findall(path.read_text(encoding="utf-8"))


def _configures_only_med_codes(block: str) -> bool:
    return "openmed-med-codes" in block and "openmed-mcp" not in block


def openmed_mcp_bind_violations(block: str) -> list[str]:
    """Return non-loopback binds an ``openmed-mcp`` snippet would request."""

    pytest.importorskip("mcp")
    from openmed.mcp.server import _is_loopback_bind

    if _configures_only_med_codes(block):
        return []
    hosts = [value for pattern in HOST_VALUES for value in pattern.findall(block)]
    violations = [host for host in hosts if not _is_loopback_bind(host)]
    commands = re.sub(r"\\\n\s*", " ", block).splitlines()
    for command in filter(CONTAINER_RUN.search, commands):
        for published in PUBLISH.findall(command):
            host = published.rsplit(":", 2)[0] if published.count(":") == 2 else ""
            if not _is_loopback_bind(host):
                violations.append(f"publish {published}")
    return violations


# --- openmed-mcp stays on loopback ----------------------------------------


@pytest.mark.parametrize("path", MCP_DOCS, ids=lambda path: path.name)
def test_no_snippet_binds_openmed_mcp_beyond_loopback(path: Path) -> None:
    violations = [
        found for block in _blocks(path) for found in openmed_mcp_bind_violations(block)
    ]

    assert violations == []


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ("openmed-mcp --transport streamable-http --host 0.0.0.0\n", "0.0.0.0"),
        ("export OPENMED_MCP_HOST=10.0.0.5\nopenmed-mcp\n", "10.0.0.5"),
        ('{"args": ["openmed-mcp", "--host", "mcp.example.org"]}\n', "mcp.example.org"),
        ("create_mcp_server(host='::')\n", "::"),
        ("docker run -i -p 8081:8081 openmed-mcp:local\n", "publish 8081:8081"),
    ],
)
def test_bind_check_flags_non_loopback_openmed_mcp_snippets(block, expected) -> None:
    assert expected in openmed_mcp_bind_violations(block)


@pytest.mark.parametrize(
    "block",
    [
        "openmed-mcp --transport streamable-http --host 127.0.0.1 --port 8081\n",
        "docker run -i -p 127.0.0.1:8081:8081 openmed-mcp:local\n",
        "openmed-med-codes --transport streamable-http --host 0.0.0.0\n",
    ],
)
def test_bind_check_allows_loopback_and_med_codes_snippets(block) -> None:
    assert openmed_mcp_bind_violations(block) == []


# --- synthetic examples ---------------------------------------------------


def _non_synthetic_values(block: str) -> list[str]:
    from openmed.core.safety_sweep import safety_sweep

    found = [
        f"email {domain}"
        for domain in EMAIL.findall(block)
        if not RESERVED_DOMAIN.search(domain.casefold())
    ]
    for url in URL.findall(block):
        host = (urlsplit(url).hostname or "").casefold()
        if host in {"localhost", "127.0.0.1", "::1"} or RESERVED_DOMAIN.search(host):
            continue
        found.append(f"url {host}")
    found.extend(
        f"identifier {span.label}"
        for span in safety_sweep(block, [])
        if span.label in IDENTIFIER_LABELS
    )
    return found


@pytest.mark.parametrize("path", MCP_DOCS, ids=lambda path: path.name)
def test_examples_use_synthetic_values(path: Path) -> None:
    found = [value for block in _blocks(path) for value in _non_synthetic_values(block)]

    assert found == []


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ('{"term": "fever jane@clinic-records.com"}\n', "email clinic-records.com"),
        ('{"url": "https://mcp.hospital-network.com/mcp"}\n', "url"),
        ('{"text": "SSN 123-45-6789"}\n', "identifier ssn"),
        ('{"text": "call 555-123-4567"}\n', "identifier phone_number"),
    ],
)
def test_synthetic_check_flags_real_looking_values(block, expected) -> None:
    assert any(value.startswith(expected) for value in _non_synthetic_values(block))


def test_med_codes_term_examples_pass_the_input_checks() -> None:
    from openmed.mcp.med_codes.guard import check_term

    terms = [
        term for block in _blocks(CLIENT_DOCS) for term in TERM_VALUE.findall(block)
    ]

    assert terms
    for term in terms:
        assert check_term(term) == term


# --- page structure -------------------------------------------------------


def test_client_page_separates_the_two_servers() -> None:
    text = CLIENT_DOCS.read_text(encoding="utf-8")
    anchors = ["{#choose-a-server}", "{#med-codes}", "{#openmed-mcp}"]

    positions = [text.index(anchor) for anchor in anchors]
    assert positions == sorted(positions)
    decision = text[positions[0] : positions[1]]
    for row in ("Data it handles", "Transports", "Where to run", "Hosted agents"):
        assert row in decision
    assert "loopback only" in decision
    med_codes = text[positions[1] : positions[2]]
    openmed_mcp = text[positions[2] :]
    assert any(
        '"openmed-med-codes"' in block for block in FENCED_BLOCK.findall(med_codes)
    )
    assert any(
        "openmed-mcp" in block and "mcpServers" in block
        for block in FENCED_BLOCK.findall(openmed_mcp)
    )


def test_threat_model_names_the_boundary_and_its_tests() -> None:
    text = THREAT_MODEL.read_text(encoding="utf-8")
    mentioned = set(re.findall(r"tests/unit/[\w/]+\.py", text))

    assert "{#med-codes-boundary}" in text
    assert {
        "tests/unit/mcp/test_med_codes_server.py",
        "tests/unit/mcp/test_med_codes_isolation.py",
        "tests/unit/mcp/test_mcp_local_bind.py",
        "tests/unit/mcp/test_mcp_docs.py",
    } <= mentioned
    assert [path for path in sorted(mentioned) if not (ROOT / path).is_file()] == []


def test_authorization_matrix_scopes_its_cases_to_openmed_mcp() -> None:
    text = AUTHORIZATION_MATRIX.read_text(encoding="utf-8")

    assert "`openmed-mcp`" in text
    assert "`openmed-med-codes` server has no authorization layer" in text
    assert "mcp-threat-model.md#med-codes-boundary" in text
