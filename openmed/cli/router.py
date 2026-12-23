"""Check model route tables and explain route decisions from the command line.

``openmed router check <file>`` validates a ``.toml`` or ``.json`` route table
with the same loader the service uses and prints the effective providers and
routes. ``openmed router explain`` resolves one synthetic call against a table
and prints the decision the router returns.

Both commands run offline. Output carries provider ids, egress classes,
endpoint digests, route ids and reason codes; it never carries endpoint URLs,
credential paths or file content.

Exit codes follow :mod:`openmed.cli._output`: ``check`` exits 0 for a valid
table and 1 with a reason code and JSON pointer for an invalid one.
``explain`` exits 0 when the call is allowed, 1 when it is denied, and 1 when
the table cannot be loaded. ``explain`` also reports whether offline and
local-only mode is on (``OPENMED_OFFLINE``, or ``--offline`` to preview it);
in that mode only ``local_only`` and ``loopback`` providers are eligible.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Any

from openmed.cli._output import CliError, add_json_flag, emit
from openmed.core.offline import offline_mode_assertion
from openmed.service.model_router import (
    DataClass,
    ModelRouteError,
    RouteContext,
    RouteSurface,
    RouteTable,
)


def add_router_command(subparsers: Any) -> None:
    """Register ``openmed router check`` and ``openmed router explain``.

    Args:
        subparsers: The root ``argparse`` subparsers action.
    """

    group = subparsers.add_parser(
        "router", help="Check model route tables and explain route decisions."
    )
    commands = group.add_subparsers(dest="router_command", required=True)

    check = commands.add_parser(
        "check", help="Validate a route table and print its providers and routes."
    )
    check.add_argument("file", help="Route-table file (.toml or .json).")
    add_json_flag(check)
    check.set_defaults(handler=_check, command_path="router check")

    explain = commands.add_parser(
        "explain", help="Print the route decision for one synthetic call."
    )
    explain.add_argument(
        "--surface",
        required=True,
        choices=[surface.value for surface in RouteSurface],
        help="Surface the call enters through.",
    )
    explain.add_argument("--task", required=True, help="Task of the call.")
    explain.add_argument("--model", required=True, help="Model alias the call names.")
    explain.add_argument(
        "--data-class",
        default=DataClass.RAW_TEXT.value,
        choices=[data_class.value for data_class in DataClass],
        help=(
            "Data class the provider would receive. Defaults to raw_text, the "
            "router's assumption when a caller does not say."
        ),
    )
    explain.add_argument(
        "--tripwire-passed",
        action="store_true",
        help="Treat the outbound tripwire as passed for redacted text.",
    )
    explain.add_argument(
        "--offline",
        action="store_true",
        help=(
            "Resolve as if offline and local-only mode were on. "
            "OPENMED_OFFLINE=1 turns it on without this flag."
        ),
    )
    explain.add_argument("file", help="Route-table file (.toml or .json).")
    add_json_flag(explain)
    explain.set_defaults(handler=_explain, command_path="router explain")


def _refusal_message(error: ModelRouteError) -> str:
    where = ""
    if error.pointer is not None:
        where = f" at {error.pointer}" if error.pointer else " at the document root"
    return f"Route table refused: {error.reason_code}{where}"


def _check(args: argparse.Namespace) -> int:
    try:
        table = RouteTable.from_file(args.file)
    except ModelRouteError as error:
        return emit(
            args,
            {
                "valid": False,
                "reason_code": error.reason_code,
                "pointer": error.pointer,
            },
            human=_refusal_message(error),
            outcome="check_failed",
        )
    view = table.to_safe_dict()
    return emit(
        args,
        {"valid": True, "table": view},
        human=_check_text(view),
        outcome="completed",
    )


def _check_text(view: dict[str, Any]) -> str:
    lines = [f"Route table valid: {view['digest']}"]
    lines.append(f"Providers ({len(view['providers'])}):")
    for provider in view["providers"]:
        lines.append(
            "  {provider_id}  shape={api_shape}  egress={egress_class}  "
            "endpoint={endpoint}  credential={credential}".format(
                endpoint=provider["endpoint_digest"] or "none", **provider
            )
        )
    lines.append(f"Routes ({len(view['routes'])}, first match wins):")
    for position, route in enumerate(view["routes"], start=1):
        raw = "  allow_raw_text" if route.get("allow_raw_text") else ""
        lines.append(
            f"  {position}. {route['route_id']}  surface={route['surface']}  "
            f"tasks={','.join(route['tasks'])}  models={','.join(route['models'])}  "
            f"data_class={route['data_class']}  "
            f"providers={','.join(route['providers'])}{raw}"
        )
    return "\n".join(lines)


def _explain(args: argparse.Namespace) -> int:
    try:
        table = RouteTable.from_file(args.file)
    except ModelRouteError as error:
        raise CliError(_refusal_message(error), code=error.reason_code) from None
    config = SimpleNamespace(local_only=bool(getattr(args, "offline", False)))
    offline = offline_mode_assertion(config)
    decision = table.resolve(
        RouteContext(
            surface=args.surface,
            task=args.task,
            model=args.model,
            data_class=args.data_class,
            tripwire_passed=bool(args.tripwire_passed),
        ),
        config=config,
    )
    provider = (
        table.provider(decision.provider_id).to_safe_dict()
        if decision.provider_id is not None
        else None
    )
    payload = {
        "decision": decision.to_safe_dict(),
        "provider": provider,
        "context": {
            "surface": args.surface,
            "data_class": args.data_class,
            "tripwire_passed": bool(args.tripwire_passed),
            "offline_mode": offline["local_only"],
            "offline_mode_source": offline["source"],
        },
    }
    lines = [
        f"{decision.outcome.value}: {decision.reason_code}",
        f"  route: {decision.route_id or '-'}",
        f"  provider: {decision.provider_id or '-'}",
        "  egress class: "
        + (decision.egress_class.value if decision.egress_class else "-"),
    ]
    if provider is not None:
        lines.append(f"  endpoint: {provider['endpoint_digest'] or 'none'}")
    lines.append(
        f"  data class: {args.data_class}"
        f"{' (tripwire passed)' if args.tripwire_passed else ''}"
    )
    lines.append(
        "  offline mode: "
        + (
            f"on ({_OFFLINE_SOURCES[offline['source']]})"
            if offline["local_only"]
            else "off"
        )
    )
    lines.append(f"  table: {decision.table_digest}")
    return emit(
        args,
        payload,
        human="\n".join(lines),
        outcome="completed" if decision.allowed else "refused",
    )


_OFFLINE_SOURCES = {
    "config": "--offline",
    "environment": "OPENMED_OFFLINE",
    "config+environment": "--offline and OPENMED_OFFLINE",
    "none": "off",
}


__all__ = ["add_router_command"]
