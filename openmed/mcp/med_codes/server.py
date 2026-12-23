"""FastMCP server and ``openmed-med-codes`` console entry point.

The server lists only the PHI-free tools of
:data:`~openmed.mcp.med_codes.tools.MED_CODES_REGISTRY`. It runs over stdio or
Streamable HTTP; because it never receives patient text, it may listen on a
non-loopback host for hosted agents.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from openmed.__about__ import __version__
from openmed.core.errors import ConfigurationError, MissingExtraError
from openmed.service.security import install_mcp_log_filter

from .tools import (
    DATA_CLASS_META_KEY,
    MED_CODES_REGISTRY,
    MedCodesToolRegistry,
    call_med_codes_tool,
)
from .vocabularies import MedCodesVocabularies, load_vocabularies

__all__ = [
    "MED_CODES_INSTRUCTIONS",
    "MED_CODES_SERVER_NAME",
    "build_arg_parser",
    "create_med_codes_server",
    "main",
]

MED_CODES_SERVER_NAME = "OpenMed med-codes"
MED_CODES_INSTRUCTIONS = (
    "OpenMed med-codes looks up, validates and navigates medical code systems "
    "from vocabulary releases the operator loaded, plus small bundled CC0 "
    "crosswalks. Send codes and short terms of a few words only. Never send "
    "patient text, clinical notes, names, dates of birth or identifiers; "
    "inputs that look like them are refused. Results describe codes, not "
    "patients, and are not clinical advice."
)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8082
DEFAULT_PATH = "/mcp"


def _load_fastmcp() -> Any:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - exercised by packaging users
        raise MissingExtraError(
            "The MCP SDK is not installed. Install OpenMed with the MCP extra: "
            'pip install "openmed[mcp]".',
            package="mcp",
            feature="The med-codes MCP server",
            extra="mcp",
        ) from exc
    return FastMCP


def create_med_codes_server(
    vocabularies: MedCodesVocabularies | None = None,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    streamable_http_path: str = DEFAULT_PATH,
    registry: MedCodesToolRegistry = MED_CODES_REGISTRY,
) -> Any:
    """Create the PHI-free med-codes FastMCP server.

    Args:
        vocabularies: Loaded vocabularies. Defaults to the bundled CC0
            crosswalks with no code-system release loaded.
        host: Bind host for Streamable HTTP.
        port: Bind port for Streamable HTTP.
        streamable_http_path: Streamable HTTP endpoint path.
        registry: Tool registry; it only ever holds ``phi_free`` tools.

    Returns:
        A FastMCP server whose ``run(transport=...)`` serves the tools.

    Raises:
        MissingExtraError: If the ``mcp`` extra is not installed.
    """

    base = _load_fastmcp()
    from mcp.types import (
        CallToolRequest,
        CallToolResult,
        ServerResult,
        TextContent,
        Tool,
        ToolAnnotations,
    )

    selected = vocabularies if vocabularies is not None else MedCodesVocabularies()
    install_mcp_log_filter()

    class _MedCodesFastMCP(base):  # type: ignore[misc, valid-type]
        def _setup_handlers(self) -> None:
            super()._setup_handlers()
            # The SDK's call handler logs unlisted tool names, and a client
            # chooses that name, so med-codes dispatches calls itself.
            self._mcp_server.request_handlers[CallToolRequest] = (
                self._handle_call_tool_request
            )

        async def _handle_call_tool_request(
            self, request: CallToolRequest
        ) -> ServerResult:
            result = await self.call_tool(
                request.params.name, request.params.arguments or {}
            )
            return ServerResult(result)

        async def list_tools(self) -> list[Tool]:
            return [
                Tool(
                    name=spec.name,
                    title=spec.title,
                    description=spec.description,
                    inputSchema=dict(spec.input_schema),
                    outputSchema=dict(spec.output_schema),
                    annotations=ToolAnnotations(**spec.annotations()),
                    _meta={DATA_CLASS_META_KEY: spec.data_class},
                )
                for spec in registry.specs()
            ]

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            payload, is_error = call_med_codes_tool(
                selected, name, arguments, registry=registry
            )
            return CallToolResult(
                content=[
                    TextContent(
                        type="text",
                        text=json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    )
                ],
                structuredContent=payload,
                isError=is_error,
            )

    return _MedCodesFastMCP(
        MED_CODES_SERVER_NAME,
        instructions=MED_CODES_INSTRUCTIONS,
        website_url="https://openmed.life/docs/",
        host=host,
        port=port,
        streamable_http_path=streamable_http_path,
        stateless_http=True,
        json_response=True,
    )


def _vocabulary_argument(value: str) -> tuple[str, str]:
    system, separator, path = value.partition("=")
    if not separator or not system.strip() or not path.strip():
        raise argparse.ArgumentTypeError("use SYSTEM=PATH, for example icd10cm=PATH")
    return system.strip(), path.strip()


def _port_argument(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("use an integer from 1 to 65535")
    return port


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the ``openmed-med-codes`` argument parser."""

    parser = argparse.ArgumentParser(
        prog="openmed-med-codes",
        description=(
            "Run the PHI-free OpenMed med-codes MCP server for code lookup, "
            "validation and hierarchy."
        ),
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "http"),
        default="stdio",
        help="MCP transport. Defaults to stdio.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Host for streamable HTTP transport. Defaults to {DEFAULT_HOST}.",
    )
    parser.add_argument(
        "--port",
        type=_port_argument,
        default=DEFAULT_PORT,
        help=f"Port for streamable HTTP transport. Defaults to {DEFAULT_PORT}.",
    )
    parser.add_argument(
        "--streamable-http-path",
        default=DEFAULT_PATH,
        help=f"Path for streamable HTTP transport. Defaults to {DEFAULT_PATH}.",
    )
    parser.add_argument(
        "--vocabulary",
        action="append",
        type=_vocabulary_argument,
        default=[],
        metavar="SYSTEM=PATH",
        help=(
            "Load a release file for a free code system (icd10cm, hpo, loinc, "
            "rxnorm, mesh, cvx). Repeat for several systems. Restricted "
            "systems such as SNOMED CT, CPT and UMLS are refused."
        ),
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the OpenMed package version and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``openmed-med-codes``.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status.
    """

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(__version__)
        return 0
    transport = "streamable-http" if args.transport == "http" else args.transport
    try:
        vocabularies = load_vocabularies(args.vocabulary)
    except ConfigurationError as error:
        parser.error(str(error))
    server = create_med_codes_server(
        vocabularies,
        host=args.host,
        port=args.port,
        streamable_http_path=args.streamable_http_path,
    )
    server.run(transport=transport)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
