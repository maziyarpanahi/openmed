"""Smoke coverage for the OpenMed MCP container surfaces."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

BASE_DIR = Path(__file__).resolve().parents[3]
REST_DOCKERFILE = BASE_DIR / "Dockerfile"
MCP_DOCKERFILE = BASE_DIR / "Dockerfile.mcp"
COMPOSE_FILE = BASE_DIR / "docker-compose.yml"
BUNDLE_FILE = BASE_DIR / "deploy" / "openmed-compose.yaml"
CLIENT_DOCS = BASE_DIR / "docs" / "mcp-clients.md"
ALL_INTERFACE_BIND = re.compile(
    r"(?:--host[ =]+|OPENMED_MCP_HOST=|-\s+)(?:0\.0\.0\.0|::)(?=[\s\"']|$)",
    re.MULTILINE,
)
FENCED_BLOCK = re.compile(r"^```[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
MCP_DOCS = (
    BASE_DIR / "docs" / "security" / "mcp-threat-model.md",
    BASE_DIR / "docs" / "deploy" / "self-hosted-compose.md",
)


def _json_instruction(contents: str, instruction: str) -> list[str]:
    prefix = f"{instruction} "
    line = next(line for line in contents.splitlines() if line.startswith(prefix))
    value = json.loads(line.removeprefix(prefix))
    assert isinstance(value, list)
    return value


def _load_compose() -> dict[str, Any]:
    payload = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def test_mcp_image_runs_stdio_and_exposes_no_port() -> None:
    dockerfile = MCP_DOCKERFILE.read_text(encoding="utf-8")

    assert 'pip install --no-cache-dir ".[hf,mcp,service]"' in dockerfile
    assert not [line for line in dockerfile.splitlines() if line.startswith("EXPOSE")]
    assert _json_instruction(dockerfile, "ENTRYPOINT") == ["openmed-mcp"]
    assert _json_instruction(dockerfile, "CMD") == ["--transport", "stdio"]


def test_rest_image_uses_the_safe_service_launcher() -> None:
    dockerfile = REST_DOCKERFILE.read_text(encoding="utf-8")

    assert "EXPOSE 8080" in dockerfile
    assert _json_instruction(dockerfile, "CMD") == [
        "python",
        "-m",
        "openmed.service.logging",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
    ]


def test_compose_runs_the_mcp_service_over_stdio_with_persistent_cache() -> None:
    compose = _load_compose()
    mcp = compose["services"]["mcp"]

    assert mcp["build"] == {"context": ".", "dockerfile": "Dockerfile.mcp"}
    assert mcp["command"] == ["--transport", "stdio"]
    assert mcp["stdin_open"] is True
    assert "ports" not in mcp
    assert "healthcheck" not in mcp
    assert "hf-cache:/root/.cache/huggingface" in mcp["volumes"]
    assert "hf-cache" in compose["volumes"]


def test_bundled_mcp_profile_runs_over_stdio_without_a_listener() -> None:
    compose = yaml.safe_load(BUNDLE_FILE.read_text(encoding="utf-8"))
    mcp = compose["services"]["mcp"]

    assert mcp["command"] == ["--transport", "stdio"]
    assert mcp["stdin_open"] is True
    assert mcp["restart"] == "no"
    assert "ports" not in mcp
    assert "healthcheck" not in mcp


def test_container_client_commands_are_documented() -> None:
    docs = CLIENT_DOCS.read_text(encoding="utf-8")

    assert "docker build -f Dockerfile.mcp -t openmed-mcp:local ." in docs
    assert '"command": "docker"' in docs
    assert "docker run -i --rm" in docs
    assert "docker compose run --rm -T mcp" in docs


def test_no_manifest_or_doc_binds_the_phi_capable_server_off_loopback() -> None:
    # The bundle's other services keep their own binds; its mcp service is
    # checked structurally above.
    for path in (MCP_DOCKERFILE, COMPOSE_FILE):
        assert not ALL_INTERFACE_BIND.search(path.read_text(encoding="utf-8"))
    # Docs may show the PHI-free med-codes server on a network interface, but
    # no snippet that starts openmed-mcp may bind beyond loopback.
    for path in (CLIENT_DOCS, *MCP_DOCS):
        for block in FENCED_BLOCK.findall(path.read_text(encoding="utf-8")):
            if "openmed-med-codes" in block:
                continue
            assert not ALL_INTERFACE_BIND.search(block), path.name
