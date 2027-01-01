"""``openmed router`` commands that stage, promote and roll back route tables.

The commands drive :class:`~openmed.service.model_router.versions.RouteTableStore`.
Output carries digests, sequence numbers and reason codes only; table
contents, endpoints and file paths are never printed.
"""

from __future__ import annotations

import argparse
import json
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from ._output import EXIT_USAGE, CliError, emit

_ROUTER_HELP = "Manage model-router route tables."


def add_router_version_commands(subparsers: argparse._SubParsersAction) -> None:
    """Register ``openmed router stage|promote|rollback|status``.

    The ``router`` group is created when it does not exist yet and reused when
    another registrar already added it, so other ``openmed router`` commands
    can share the group.

    Args:
        subparsers: The top-level ``openmed`` subparsers action.
    """

    router_sub = _router_subparsers(subparsers)

    stage = router_sub.add_parser(
        "stage",
        help="Validate a route table and store it as a content-addressed version.",
    )
    stage.add_argument(
        "table", type=Path, help="Route table file (.json, or .toml for TOML)."
    )
    _add_store_argument(stage)
    stage.set_defaults(handler=handle_router_stage)

    promote = router_sub.add_parser(
        "promote",
        help="Activate a stored route-table version by digest.",
    )
    promote.add_argument("digest", help="Version digest printed by 'router stage'.")
    _add_store_argument(promote)
    _add_audit_argument(promote)
    promote.set_defaults(handler=handle_router_promote)

    rollback = router_sub.add_parser(
        "rollback",
        help="Reactivate the last known good route-table version.",
    )
    _add_store_argument(rollback)
    _add_audit_argument(rollback)
    rollback.set_defaults(handler=handle_router_rollback)

    status = router_sub.add_parser(
        "status",
        help="Show the active, previous and last known good version digests.",
    )
    _add_store_argument(status)
    status.set_defaults(handler=handle_router_status)


def handle_router_stage(args: argparse.Namespace) -> int:
    """Stage a route-table file and print its version digest."""

    from openmed.service.model_router.versions import RouteTableStore

    document = _read_table_document(args.table)
    store = RouteTableStore(args.store)
    digest = _refusable(lambda: store.stage(document))
    version = _refusable(lambda: store.get(digest))
    payload = {"digest": digest, "table_digest": version.table_digest}
    return emit(args, payload, human=f"staged {digest}")


def handle_router_promote(args: argparse.Namespace) -> int:
    """Activate a stored version and print the transition."""

    from openmed.service.model_router.versions import RouteTableStore

    store = RouteTableStore(args.store, audit_sink=_audit_sink(args))
    transition = _refusable(lambda: store.promote(args.digest))
    return _emit_transition(args, transition.to_safe_dict())


def handle_router_rollback(args: argparse.Namespace) -> int:
    """Reactivate the last known good version and print the transition."""

    from openmed.service.model_router.versions import RouteTableStore

    store = RouteTableStore(args.store, audit_sink=_audit_sink(args))
    transition = _refusable(store.rollback)
    return _emit_transition(args, transition.to_safe_dict())


def handle_router_status(args: argparse.Namespace) -> int:
    """Print the pointer and the number of stored versions."""

    from openmed.service.model_router.versions import RouteTableStore

    store = RouteTableStore(args.store)
    pointer = _refusable(store.pointer)
    digests = _refusable(store.digests)
    payload = {
        "active": pointer.active,
        "previous": pointer.previous,
        "last_known_good": pointer.last_known_good,
        "sequence": pointer.sequence,
        "versions": len(digests),
    }
    human = "\n".join(
        (
            f"active: {pointer.active or '-'}",
            f"previous: {pointer.previous or '-'}",
            f"last_known_good: {pointer.last_known_good or '-'}",
            f"sequence: {pointer.sequence}",
            f"versions: {len(digests)}",
        )
    )
    return emit(args, payload, human=human)


class _ChainFileSink:
    """Append transitions to a core audit-chain file before the pointer moves."""

    def __init__(self, path: Path) -> None:
        from openmed.compliance.audit_chain import CoreAuditSink
        from openmed.core.audit_chain import AuditChain

        self._path = path
        chain = AuditChain.load(path) if path.exists() else AuditChain()
        if not chain.verify():
            raise ValueError("audit chain does not verify")
        self._sink = CoreAuditSink(chain)

    def append(self, event_type: str, payload: Mapping[str, Any]) -> Any:
        record = self._sink.append(event_type, payload)
        self._sink.chain.write(self._path)
        return record


def _audit_sink(args: argparse.Namespace) -> Optional[_ChainFileSink]:
    path = getattr(args, "audit_chain", None)
    if path is None:
        return None
    try:
        return _ChainFileSink(path)
    except (OSError, ValueError, TypeError):
        raise CliError(
            "The audit chain file could not be loaded or does not verify.",
            code="audit_unavailable",
        ) from None


def _emit_transition(args: argparse.Namespace, payload: dict[str, Any]) -> int:
    human = (
        f"{payload['action']} #{payload['sequence']}: "
        f"{payload['from_digest'] or '-'} -> {payload['to_digest']}"
    )
    return emit(args, payload, human=human)


def _refusable(operation: Any) -> Any:
    from openmed.service.model_router.versions import RouteVersionError

    try:
        return operation()
    except RouteVersionError as error:
        message = f"Route-table version refused: {error.reason_code}"
        if error.table_reason_code is not None:
            where = ""
            if error.table_pointer is not None:
                where = f" at {error.table_pointer or 'the document root'}"
            message += f" ({error.table_reason_code}{where})"
        raise CliError(message, code=error.reason_code) from None


def _file_error(message: str, code: str) -> CliError:
    return CliError(message, code=code, exit_code=EXIT_USAGE)


def _read_table_document(path: Path) -> Mapping[str, Any]:
    # Same file rules and codes as ``RouteTable.from_file`` and
    # ``openmed router check``.
    from openmed.service.model_router.routes import MAX_ROUTE_TABLE_BYTES

    suffix = path.suffix.lower()
    if suffix not in {".toml", ".json"}:
        raise _file_error(
            "The route table file must end in .toml or .json.",
            "unsupported_route_table_format",
        )
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_ROUTE_TABLE_BYTES + 1)
    except OSError:
        raise _file_error(
            "The route table file could not be read.", "route_table_unreadable"
        ) from None
    if len(raw) > MAX_ROUTE_TABLE_BYTES:
        raise _file_error("The route table file is too large.", "route_table_too_large")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _file_error(
            "The route table file is not UTF-8.", "route_table_unreadable"
        ) from None
    try:
        document: Any = tomllib.loads(text) if suffix == ".toml" else json.loads(text)
    except ValueError:
        code = "invalid_toml" if suffix == ".toml" else "invalid_json"
        raise _file_error("The route table file does not parse.", code) from None
    if not isinstance(document, Mapping):
        raise CliError(
            "The route table file must hold one object.",
            code="invalid_document",
            exit_code=EXIT_USAGE,
        )
    return document


def _add_store_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--store",
        required=True,
        type=Path,
        help="Route-table store directory (holds versions/ and pointer.json).",
    )


def _add_audit_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--audit-chain",
        type=Path,
        default=None,
        help=(
            "Core audit-chain file to append the transition to before the "
            "pointer moves; created when missing."
        ),
    )


def _router_subparsers(
    subparsers: argparse._SubParsersAction,
) -> argparse._SubParsersAction:
    router = subparsers.choices.get("router")
    if router is None:
        router = subparsers.add_parser("router", help=_ROUTER_HELP)
    for action in router._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return router.add_subparsers(dest="router_command", required=True)


__all__ = [
    "add_router_version_commands",
    "handle_router_promote",
    "handle_router_rollback",
    "handle_router_stage",
    "handle_router_status",
]
