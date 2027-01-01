"""``openmed proxy`` commands: check and serve the local privacy proxy.

``openmed proxy check --config proxy.toml`` validates the configuration file,
builds the app without opening a socket and prints the value-free effective
configuration. ``openmed proxy serve --config proxy.toml`` runs the same
checks and then serves the app on the configured listener, ``127.0.0.1:8787``
by default. A listener that is not loopback-only is refused before binding
unless the file enables inbound authentication.

Output and errors carry JSON pointers, fixed codes, counts and digests only,
never credentials, paths or request content. Both commands need the
``service`` extra.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional, TextIO

from ._output import EXIT_USAGE, CliError, emit

_MISSING_EXTRA = (
    "service_extra_missing",
    'The privacy proxy needs the service extra: pip install "openmed[service]".',
)
_EXPOSED_LISTENER = "non_loopback_bind_requires_auth"


def add_proxy_command(subparsers: argparse._SubParsersAction) -> None:
    """Register ``openmed proxy check`` and ``openmed proxy serve``.

    Args:
        subparsers: The root subparser collection.
    """
    proxy = subparsers.add_parser(
        "proxy",
        help="Check or serve the local privacy proxy from a configuration file.",
        description=(
            "Run the OpenAI-compatible local privacy proxy from a TOML "
            "configuration file. See docs/service/privacy-proxy.md."
        ),
    )
    commands = proxy.add_subparsers(dest="proxy_command", required=True)
    check = commands.add_parser(
        "check",
        help="Validate a proxy configuration and print the effective settings.",
        description=(
            "Validate the configuration, build the app without opening a "
            "socket and print the value-free effective configuration. Exit 0 "
            "when the proxy can start, 1 when the configuration is refused, "
            "2 for usage errors."
        ),
    )
    check.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Privacy-proxy TOML configuration file.",
    )
    check.set_defaults(handler=run_check)
    serve = commands.add_parser(
        "serve",
        help="Serve the privacy proxy on the configured local listener.",
        description=(
            "Validate the configuration and serve the proxy. The listener "
            "defaults to 127.0.0.1:8787; a non-loopback host is refused "
            "before binding unless the file enables authentication. Exit 2 "
            "when the configuration is refused."
        ),
    )
    serve.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Privacy-proxy TOML configuration file.",
    )
    serve.set_defaults(handler=run_serve)


def run_check(args: argparse.Namespace, *, stdout: Optional[TextIO] = None) -> int:
    """Validate a configuration and emit the value-free effective settings.

    Args:
        args: Parsed arguments with ``config`` and the uniform JSON flag.
        stdout: Optional caller-owned output stream.

    Returns:
        Zero when the proxy can start, one when the configuration is refused.

    Raises:
        CliError: Exit code two when the ``service`` extra is missing.
    """
    settings, serve = _service_modules()
    try:
        config = settings.load_privacy_proxy_config(args.config)
        prepared = serve.prepare_privacy_proxy(config)
    except settings.PrivacyProxyConfigError as exc:
        report = {
            "valid": False,
            "findings": [finding.to_dict() for finding in exc.findings],
            "warnings": [],
        }
        return emit(
            args,
            report,
            human=_check_text(report),
            stream=stdout,
            outcome="check_failed",
        )
    report = prepared.report()
    return emit(args, report, human=_check_text(report), stream=stdout)


def run_serve(
    args: argparse.Namespace,
    *,
    runner: Optional[Any] = None,
    stderr: Optional[TextIO] = None,
) -> int:
    """Validate a configuration and serve the privacy proxy.

    Args:
        args: Parsed arguments with ``config``.
        runner: Serves the app as ``runner(app, host=..., port=...)``.
            Defaults to Uvicorn.
        stderr: Stream for the value-free warning lines.

    Returns:
        Zero after the runner returns.

    Raises:
        CliError: Exit code two when the configuration is refused, including
            a non-loopback listener without authentication, or when the
            ``service`` extra is missing. Raised before any socket is bound.
    """
    settings, serve = _service_modules()
    try:
        config = settings.load_privacy_proxy_config(args.config)
        prepared = serve.prepare_privacy_proxy(config)
    except settings.PrivacyProxyConfigError as exc:
        code = (
            _EXPOSED_LISTENER
            if exc.reason == _EXPOSED_LISTENER
            else "privacy_proxy_config_invalid"
        )
        raise CliError(str(exc), code=code, exit_code=EXIT_USAGE) from None
    out = stderr if stderr is not None else sys.stderr
    for warning in prepared.warnings:
        out.write(f"privacy proxy warning {warning.pointer}: {warning.code}\n")
    if not prepared.transport_configured:
        out.write(
            "privacy proxy warning: no upstream transport is configured; "
            "completion requests fail closed with 503\n"
        )
    active_runner = runner if runner is not None else serve.run_uvicorn
    try:
        active_runner(prepared.app, host=config.listen.host, port=config.listen.port)
    except ImportError:
        code, message = _MISSING_EXTRA
        raise CliError(message, code=code, exit_code=EXIT_USAGE) from None
    return 0


def _service_modules() -> tuple[Any, Any]:
    """Import the proxy modules, which need the ``service`` extra."""
    try:
        from openmed.service.privacy_proxy import serve, settings
    except ImportError:
        code, message = _MISSING_EXTRA
        raise CliError(message, code=code, exit_code=EXIT_USAGE) from None
    return settings, serve


def _check_text(report: dict[str, Any]) -> str:
    if not report["valid"]:
        lines = ["privacy proxy config: refused"]
        lines.extend(
            f"  {finding['pointer'] or '/'}: {finding['code']}"
            + (f" (line {finding['line']})" if "line" in finding else "")
            for finding in report["findings"]
        )
        return "\n".join(lines)
    config = report["config"]
    auth = report["auth"]
    listener = report["listener"]
    exposure = "loopback only" if listener["loopback"] else "network"
    auth_text = (
        f"enabled ({auth['api_key_count']} API keys, {auth['jwks_key_count']} JWT keys)"
        if auth["enabled"]
        else "disabled"
    )
    lines = [
        "privacy proxy config: valid",
        f"  config sha256: {config['config_sha256']}",
        f"  listen: {listener['address']} ({exposure})",
        f"  api shapes: {', '.join(config['api']['shapes'])}",
        f"  routes: {', '.join(report['routes'])}",
        f"  redaction model: {config['redaction']['model']}",
        f"  auth: {auth_text}",
        "  conversation vault: " + _vault_text(report["conversation_vault"]),
        "  transport: "
        + (
            "configured"
            if report["transport_configured"]
            else "none (completion requests fail closed with 503)"
        ),
    ]
    lines.extend(
        f"  warning {warning['pointer']}: {warning['code']}"
        for warning in report["warnings"]
    )
    return "\n".join(lines)


def _vault_text(vault: dict[str, Any]) -> str:
    if not vault["enabled"]:
        return "disabled"
    return (
        f"{vault['store']} store ({vault['conversations']} conversations, "
        f"{vault['entries']} entries)"
    )


__all__ = ["add_proxy_command", "run_check", "run_serve"]
