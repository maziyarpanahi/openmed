#!/usr/bin/env python3
"""Write and verify the ``server.json`` manifests of both OpenMed MCP servers.

MCP registries and clients discover servers through a ``server.json``
manifest. This script builds one per server from the sources that already
define them, so the manifests cannot drift by hand:

* ``openmed/mcp/manifests/openmed-mcp.server.json``: the local, PHI-capable
  ``openmed-mcp`` server. Its tool list comes from the built-in tool registry
  (SDK plugin tools vary per install and are left out) and its environment
  variables from ``openmed/core/settings.schema.json``. It declares stdio only.
* ``openmed/mcp/manifests/med-codes.server.json``: the PHI-free
  ``openmed-med-codes`` server, with its tool list from the med-codes
  registry. It declares stdio and Streamable HTTP.

Both carry the package version from ``openmed/__about__.py`` and a PyPI
package entry. Environment variables are listed with descriptions only, never
values. The ``mcp-name:`` markers in ``README.md`` (the PyPI long description)
must name both servers; the registry uses them to check PyPI ownership.

Run without arguments to rewrite the manifests, or with ``--check`` to fail
when a committed manifest is stale. Run it after every version bump.
Publishing to a registry is a separate maintainer step.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_URL = (
    "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
)
NAMESPACE = "io.github.maziyarpanahi"
OPENMED_MCP_NAME = f"{NAMESPACE}/openmed-mcp"
MED_CODES_NAME = f"{NAMESPACE}/openmed-med-codes"
MANIFEST_DIR = Path("openmed/mcp/manifests")
OPENMED_MCP_PATH = MANIFEST_DIR / "openmed-mcp.server.json"
MED_CODES_PATH = MANIFEST_DIR / "med-codes.server.json"
README_PATH = Path("README.md")
UPDATE_COMMAND = "python scripts/generate_mcp_manifests.py"
PUBLISHER_META = "io.modelcontextprotocol.registry/publisher-provided"
REPOSITORY = {"url": "https://github.com/maziyarpanahi/openmed", "source": "github"}
WEBSITE_URL = "https://openmed.life/docs/mcp-clients/"
PYPI = {"registryType": "pypi", "registryBaseUrl": "https://pypi.org"}

# Settings openmed-mcp reads over stdio. Every setting in the schema's "mcp"
# section must be listed here or in _NOT_FOR_STDIO, so a new setting cannot
# be left out of the manifest unnoticed.
_STDIO_SETTINGS = ("OPENMED_MCP_INJECTION_GUARD_MODE", "OPENMED_GROUNDING_CACHE_DIR")
_NOT_FOR_STDIO = frozenset(
    {
        # The manifest pins --transport stdio.
        "OPENMED_MCP_TRANSPORT",
        # Streamable HTTP bind and remote authorization settings.
        "OPENMED_MCP_HOST",
        "OPENMED_MCP_PORT",
        "OPENMED_MCP_PATH",
        "OPENMED_MCP_AUTH_ENABLED",
        "OPENMED_MCP_AUTHORIZATION_SERVER_URL",
        "OPENMED_MCP_RESOURCE_URL",
        "OPENMED_MCP_REQUIRED_SCOPES",
        "OPENMED_MCP_STATE_CHANGE_SCOPES",
        "OPENMED_MCP_ALLOW_INSECURE_LOCALHOST",
    }
)
_FORMATS = {"boolean": "boolean", "integer": "number", "number": "number"}


class ManifestError(RuntimeError):
    """Raised when a manifest source is inconsistent."""


def package_version(root: Path = ROOT) -> str:
    """Return ``__version__`` from ``openmed/__about__.py`` without importing it."""

    text = (root / "openmed" / "__about__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise ManifestError("openmed/__about__.py does not define __version__")
    return match.group(1)


def _pypi_package(
    version: str,
    transport: Mapping[str, Any],
    arguments: Sequence[Mapping[str, Any]],
    environment: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    package: dict[str, Any] = {
        **PYPI,
        "identifier": "openmed",
        "version": version,
        "transport": dict(transport),
        "packageArguments": [dict(argument) for argument in arguments],
    }
    if environment:
        package["environmentVariables"] = [dict(item) for item in environment]
    return package


def _publisher_meta(
    version: str, console_script: str, data_class: str, tools: list[Any]
) -> dict[str, Any]:
    return {
        PUBLISHER_META: {
            "console_script": console_script,
            "install": f'pip install "openmed[mcp]=={version}"',
            "data_class": data_class,
            "tools": tools,
        }
    }


def _stdio_environment() -> list[dict[str, Any]]:
    from openmed.core.settings_registry import (
        load_settings_schema,
        parse_settings_schema,
    )

    sections = parse_settings_schema(load_settings_schema())
    declared = {setting.name: setting for s in sections for setting in s.settings}
    mcp_section = {s.name: s for s in sections}["mcp"].names()
    unclassified = sorted(mcp_section - set(_STDIO_SETTINGS) - _NOT_FOR_STDIO)
    if unclassified:
        raise ManifestError(
            "classify these mcp settings in scripts/generate_mcp_manifests.py: "
            + ", ".join(unclassified)
        )
    missing = [name for name in _STDIO_SETTINGS if name not in declared]
    if missing:
        raise ManifestError(
            "settings.schema.json does not declare: " + ", ".join(missing)
        )
    environment = []
    for name in _STDIO_SETTINGS:
        setting = declared[name]
        entry: dict[str, Any] = {
            "name": name,
            "description": setting.description,
            "isRequired": False,
            "isSecret": bool(setting.secret),
        }
        kinds = [kind for kind in setting.types if kind != "null"]
        if kinds and kinds[0] in _FORMATS:
            entry["format"] = _FORMATS[kinds[0]]
        if setting.env_format == "path":
            entry["format"] = "filepath"
        choices = setting.bounds.get("enum")
        if choices:
            entry["choices"] = [str(choice) for choice in choices]
        environment.append(entry)
    return environment


def _openmed_mcp_tools() -> list[str]:
    from openmed.mcp.tool_registry import (
        CLINICAL_WORKFLOW_SPEC,
        TOOL_SPECS,
        ToolRegistry,
    )

    built_in = ToolRegistry(TOOL_SPECS, workflows=(CLINICAL_WORKFLOW_SPEC,))
    return [spec.name for spec in built_in.latest_specs()]


def build_openmed_mcp_manifest(version: str) -> dict[str, Any]:
    """Return the ``openmed-mcp`` manifest for ``version``.

    Args:
        version: Package version.

    Returns:
        A ``server.json`` document that declares stdio only.
    """

    return {
        "$schema": SCHEMA_URL,
        "name": OPENMED_MCP_NAME,
        "title": "OpenMed (local)",
        "description": (
            "Local clinical NLP and de-identification tools for patient text. "
            "Runs on your machine over stdio."
        ),
        "version": version,
        "repository": dict(REPOSITORY),
        "websiteUrl": WEBSITE_URL,
        "packages": [
            _pypi_package(
                version,
                {"type": "stdio"},
                [{"type": "named", "name": "--transport", "value": "stdio"}],
                _stdio_environment(),
            )
        ],
        "_meta": _publisher_meta(
            version, "openmed-mcp", "phi_capable", _openmed_mcp_tools()
        ),
    }


def _med_codes_tools() -> list[dict[str, Any]]:
    from openmed.mcp.med_codes.tools import MED_CODES_REGISTRY

    return [
        {"name": spec.name, "data_class": spec.data_class, "read_only": True}
        for spec in MED_CODES_REGISTRY.specs()
    ]


def build_med_codes_manifest(version: str) -> dict[str, Any]:
    """Return the ``openmed-med-codes`` manifest for ``version``.

    Args:
        version: Package version.

    Returns:
        A ``server.json`` document that declares stdio and Streamable HTTP.
    """

    from openmed.mcp.med_codes.server import DEFAULT_PATH, DEFAULT_PORT

    vocabulary = {
        "type": "named",
        "name": "--vocabulary",
        "description": (
            "Load a release file for a free code system, as SYSTEM=PATH "
            "(icd10cm, hpo, loinc, rxnorm, mesh or cvx). Repeat per system."
        ),
        "valueHint": "SYSTEM=PATH",
        "isRepeated": True,
        "isRequired": False,
    }
    port = {
        "type": "named",
        "name": "--port",
        "description": "Port for the Streamable HTTP transport.",
        "format": "number",
        "default": str(DEFAULT_PORT),
        "isRequired": False,
    }
    return {
        "$schema": SCHEMA_URL,
        "name": MED_CODES_NAME,
        "title": "OpenMed med-codes",
        "description": (
            "PHI-free medical code lookup, validation and hierarchy. Takes "
            "codes and short terms only."
        ),
        "version": version,
        "repository": dict(REPOSITORY),
        "websiteUrl": WEBSITE_URL,
        "packages": [
            _pypi_package(
                version,
                {"type": "stdio"},
                [
                    {"type": "named", "name": "--transport", "value": "stdio"},
                    vocabulary,
                ],
            ),
            _pypi_package(
                version,
                {
                    "type": "streamable-http",
                    "url": f"http://localhost:{{--port}}{DEFAULT_PATH}",
                },
                [
                    {
                        "type": "named",
                        "name": "--transport",
                        "value": "streamable-http",
                    },
                    port,
                    vocabulary,
                ],
            ),
        ],
        "_meta": _publisher_meta(
            version, "openmed-med-codes", "phi_free", _med_codes_tools()
        ),
    }


def render(manifest: Mapping[str, Any]) -> str:
    """Return the canonical JSON text of a manifest."""

    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def expected_files(root: Path = ROOT) -> dict[Path, str]:
    """Return the manifest text each manifest path should hold."""

    version = package_version(root)
    return {
        OPENMED_MCP_PATH: render(build_openmed_mcp_manifest(version)),
        MED_CODES_PATH: render(build_med_codes_manifest(version)),
    }


def missing_readme_markers(root: Path = ROOT) -> list[str]:
    """Return the server names without an ``mcp-name:`` marker in README.md."""

    text = (root / README_PATH).read_text(encoding="utf-8")
    return [
        name
        for name in (OPENMED_MCP_NAME, MED_CODES_NAME)
        if f"mcp-name: {name}" not in text
    ]


def stale_files(root: Path = ROOT) -> list[Path]:
    """Return manifest paths whose committed text differs from the sources."""

    stale = []
    for path, text in expected_files(root).items():
        target = root / path
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            stale.append(path)
    return stale


def write_files(root: Path = ROOT) -> list[Path]:
    """Rewrite every stale manifest and return the paths written."""

    written = []
    for path, text in expected_files(root).items():
        target = root / path
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Run the generator.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        ``0`` on success, ``1`` when ``--check`` finds a stale manifest or a
        missing README marker.
    """

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail instead of writing when a manifest is stale.",
    )
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    markers = missing_readme_markers(args.root)
    if args.check:
        stale = stale_files(args.root)
        for path in stale:
            print(f"{path} is stale; run `{UPDATE_COMMAND}`.", file=sys.stderr)
        for name in markers:
            print(f"README.md has no `mcp-name: {name}` marker.", file=sys.stderr)
        return 1 if stale or markers else 0

    for path in write_files(args.root):
        print(f"wrote {path}")
    for name in markers:
        print(f"README.md has no `mcp-name: {name}` marker.", file=sys.stderr)
    return 1 if markers else 0


if __name__ == "__main__":
    raise SystemExit(main())
