"""Offline ``openmed migrate`` commands for stored records and source code.

* ``check`` reads one JSON record, identifies its schema id and version,
  resolves a chain through the record migration registry, runs it in memory
  and prints the value-free migration report.
* ``records`` does the same for every ``.json`` and ``.jsonl`` record under a
  directory and prints aggregate counts per schema id, version and outcome
  (see :mod:`openmed.cli.migrate_records`).
* ``audit-chain`` verifies a pre-5.0 audit chain (a 4.x compliance payload, a
  version 1 Part 11 export or a report-only core chain) and writes a new
  unified chain whose first event anchors it. It never modifies the legacy
  file and refuses to overwrite an existing output file.
* ``code`` rewrites the Python aliases removed in OpenMed 5.0 and prints a
  unified diff, or replaces the files with ``--write`` (see
  :mod:`openmed.cli.migrate_code`).
The check and records commands are dry runs by default: the input is opened read-only and the
migrated record is discarded. With ``--write`` they replace each file whose
records all migrate losslessly, atomically, through a temporary file in the
same directory (:func:`replace_file_atomically`). Output contains schema ids,
versions, counts, digests, JSON Pointer field paths and unknown span
evidence key names only; record values and file paths never appear.

Exit codes follow ``docs/output-formatting.md``: ``0`` when the record is
current or migratable, ``2`` (usage) when the record cannot be read, no
unique migration path exists or a write is refused, and ``1`` when a migrator
or a write fails.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import stat
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openmed.core.errors import LegacyRootedError

from ._output import EXIT_ERROR, EXIT_USAGE, CliError, emit

if TYPE_CHECKING:
    from openmed.core.record_migrations import (
        MigrationRefusal,
        MigratorRegistry,
        RecordMigrationReport,
    )

MAX_RECORD_BYTES = 16 * 1024 * 1024
"""Largest record file ``migrate check`` reads."""

MAX_AUDIT_CHAIN_BYTES = 256 * 1024 * 1024
"""Largest legacy audit-chain file ``migrate audit-chain`` reads."""

_RUNTIME_REASONS = frozenset(
    {"migrator_failed", "migrator_output_invalid", "version_mismatch"}
)

UNREPORTABLE_KEY = "<unreportable>"
"""Name reported for an unknown evidence key that is not a plain identifier."""

TEMPORARY_PREFIX = ".openmed-migrate-"
"""Prefix of the temporary file a ``--write`` run renames over the original."""

_REPORTABLE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")


def add_migrate_command(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``openmed migrate`` command group.

    Args:
        subparsers: The top-level subparser collection.
    """

    parser = subparsers.add_parser(
        "migrate",
        help="Migrate records, re-anchor audit chains and rewrite Python aliases.",
    )
    commands = parser.add_subparsers(dest="migrate_command")

    check = commands.add_parser(
        "check",
        help="Dry-run the migration of one JSON record and report field paths.",
    )
    check.add_argument("record", type=Path, help="JSON file holding one record.")
    check.add_argument(
        "--schema",
        default=None,
        metavar="SCHEMA_ID",
        help="Schema id of the record; identified from its fields when omitted.",
    )
    check.add_argument(
        "--to-version",
        default=None,
        metavar="VERSION",
        help="Target version; the schema's current version when omitted.",
    )
    check.add_argument(
        "--write",
        action="store_true",
        help="Replace the file with the migrated record (lossless chains only).",
    )
    check.set_defaults(handler=_handle_check)

    from .migrate_records import add_records_arguments

    records = commands.add_parser(
        "records",
        help="Migrate a directory of records (dry run by default); counts only.",
    )
    add_records_arguments(records)
    records.set_defaults(handler=_handle_records)

    audit_chain = commands.add_parser(
        "audit-chain",
        help=(
            "Re-anchor a verified pre-5.0 audit chain on a new unified chain "
            "without modifying it."
        ),
    )
    audit_chain.add_argument(
        "legacy",
        type=Path,
        help=(
            "4.x compliance chain payload, version 1 Part 11 export, or "
            "report-only core chain. Read only."
        ),
    )
    audit_chain.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New unified chain file to create; an existing file is refused.",
    )
    audit_chain.set_defaults(handler=_handle_audit_chain)

    from .migrate_code import add_code_arguments

    code = commands.add_parser(
        "code",
        help="Rewrite Python aliases removed in 5.0; prints a diff unless --write.",
    )
    add_code_arguments(code)
    code.set_defaults(handler=_handle_code)


def _registry() -> MigratorRegistry:
    from openmed.core.record_migrations import default_registry

    return default_registry()


def _handle_records(args: argparse.Namespace) -> int:
    from .migrate_records import handle_records

    return handle_records(args)


def _handle_code(args: argparse.Namespace) -> int:
    from .migrate_code import handle_code

    return handle_code(args)


def _handle_check(args: argparse.Namespace) -> int:
    from openmed.core.record_migrations import RecordMigrationRefused

    data, info = _read_regular_file(args.record)
    record = _parse_record(data)
    try:
        result = _registry().migrate_record(
            record, schema_id=args.schema, to_version=args.to_version
        )
    except RecordMigrationRefused as exc:
        raise refusal_error(exc.refusal) from None
    written = False
    if getattr(args, "write", False) and result.report.steps:
        if result.report.lossy:
            raise CliError(
                "The migration is lossy; --write only applies lossless migrations.",
                code="migration_write_refused_lossy",
                exit_code=EXIT_USAGE,
            )
        if args.record.is_symlink() or info.st_nlink > 1:
            raise CliError(
                "The record path is a link; --write only replaces a regular "
                "file with a single name.",
                code="record_write_refused",
                exit_code=EXIT_USAGE,
            )
        body = json.dumps(result.record, ensure_ascii=False, indent=2) + "\n"
        try:
            replace_file_atomically(args.record, body.encode("utf-8"), expected=info)
        except FileChangedError:
            raise CliError(
                "The record file changed while it was migrated; nothing was written.",
                code="record_changed",
                exit_code=EXIT_USAGE,
            ) from None
        except OSError:
            raise CliError(
                "The record file could not be written.",
                code="record_write_failed",
                exit_code=EXIT_ERROR,
            ) from None
        written = True
    payload = check_payload(
        result.report,
        written=written,
        dry_run=not getattr(args, "write", False),
        unknown_evidence_keys=unknown_evidence_key_counts(
            result.report.schema_id, record if result.report.steps else {}
        ),
    )
    return emit(args, payload, human=_format_check(payload))


def _handle_audit_chain(args: argparse.Namespace) -> int:
    from openmed.core.audit_chain_legacy import (
        LegacyAuditChainError,
        reanchor_legacy_chain,
    )

    data, _ = _read_regular_file(args.legacy, MAX_AUDIT_CHAIN_BYTES)
    output: Path = args.output
    if output.exists() or output.is_symlink():
        raise CliError(
            "The output file already exists; choose a new path.",
            code="output_exists",
            exit_code=EXIT_USAGE,
        )
    try:
        chain = reanchor_legacy_chain(data)
    except LegacyAuditChainError as exc:
        raise CliError(
            f"{exc} Nothing was written.",
            code=f"legacy_chain_{exc.reason}",
            exit_code=EXIT_ERROR if exc.reason == "unverified" else EXIT_USAGE,
        ) from None
    try:
        _write_new_file(output, chain.to_json() + "\n")
    except FileExistsError:
        raise CliError(
            "The output file already exists; choose a new path.",
            code="output_exists",
            exit_code=EXIT_USAGE,
        ) from None
    except OSError:
        raise CliError(
            "The new audit chain could not be written.",
            code="output_write_failed",
            exit_code=EXIT_ERROR,
        ) from None
    anchor = dict(chain.event_entries[0].payload)
    payload = {
        "status": "anchored",
        "legacy_format": anchor["legacy_format"],
        "legacy_version": anchor.get("legacy_version"),
        "legacy_entry_count": anchor["legacy_entry_count"],
        "legacy_head_hash": anchor["legacy_head_hash"],
        "legacy_document_hash": anchor["legacy_document_hash"],
        "chain_version": chain.version,
        "chain_head_hash": chain.head_hash,
        "legacy_modified": False,
        "written": True,
    }
    return emit(args, payload, human=_format_audit_chain(payload))


def _write_new_file(path: Path, text: str) -> None:
    # O_EXCL refuses an existing file or symlink, so a concurrent writer or a
    # pre-placed link can never be overwritten.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if descriptor != -1:
            os.close(descriptor)
        path.unlink(missing_ok=True)
        raise


def _format_audit_chain(payload: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"migrate audit-chain: anchored {payload['legacy_format']} "
            f"({payload['legacy_entry_count']} entries)",
            f"  legacy head: {payload['legacy_head_hash']}",
            f"  legacy document: {payload['legacy_document_hash']}",
            f"  new chain head: {payload['chain_head_hash']} "
            f"(version {payload['chain_version']})",
            "the legacy file was not modified",
        ]
    )


class FileChangedError(OSError, LegacyRootedError):
    """The file changed between the read and the atomic replacement.

    The message is a fixed phrase; it never names the path.
    """


def replace_file_atomically(
    path: Path, data: bytes, *, expected: os.stat_result | None = None
) -> None:
    """Replace ``path`` with ``data`` without ever leaving a partial file.

    The bytes go to a temporary file in the same directory (named with
    :data:`TEMPORARY_PREFIX`, so record walks ignore it), which is flushed,
    given the original file mode and renamed over ``path``. A failure removes
    the temporary file and leaves the original untouched.

    Args:
        path: Regular file to replace.
        data: The new file content.
        expected: The ``stat`` result taken when the file was read. When the
            file's device, inode, size or modification time differ, nothing is
            written.

    Raises:
        FileChangedError: The file changed after ``expected`` was taken.
        OSError: The temporary file could not be written or renamed.
    """

    info = os.stat(path, follow_symlinks=False)
    if expected is not None and _identity(info) != _identity(expected):
        raise FileChangedError("record file changed")
    descriptor, temporary = tempfile.mkstemp(
        prefix=TEMPORARY_PREFIX, suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, stat.S_IMODE(info.st_mode))
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
    _sync_directory(path.parent)


def unknown_evidence_key_counts(
    schema_id: str | None, record: Mapping[str, Any]
) -> dict[str, int]:
    """Count the unknown 4.x evidence keys of a span the span rule migrates.

    Only ``span`` records are inspected. Key names that are not plain
    identifiers are counted under :data:`UNREPORTABLE_KEY`, so a report never
    carries free text.

    Args:
        schema_id: Schema id the record was identified as.
        record: The record before migration.

    Returns:
        Unknown key names mapped to ``1``, or an empty mapping.
    """

    from openmed.core.schemas.span import (
        SPAN_MIGRATION_SCHEMA_ID,
        unknown_span_evidence_keys,
    )

    if schema_id != SPAN_MIGRATION_SCHEMA_ID:
        return {}
    counts: Counter[str] = Counter(
        key if _REPORTABLE_KEY_RE.fullmatch(key) else UNREPORTABLE_KEY
        for key in unknown_span_evidence_keys(record)
    )
    return dict(sorted(counts.items()))


def _identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _sync_directory(directory: Path) -> None:
    flags = getattr(os, "O_DIRECTORY", None)
    if flags is None:
        return
    with contextlib.suppress(OSError):
        descriptor = os.open(directory, os.O_RDONLY | flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def read_record(path: Path) -> dict[str, Any]:
    """Read one JSON object from ``path`` without modifying the file.

    Args:
        path: Record file supplied on the command line.

    Returns:
        The parsed record.

    Raises:
        CliError: With a usage exit code when the file is missing, not a
            regular file, larger than :data:`MAX_RECORD_BYTES`, not UTF-8
            JSON, or not a JSON object. Messages never include the path.
    """

    data, _ = _read_regular_file(path)
    return _parse_record(data)


def _parse_record(data: bytes) -> dict[str, Any]:
    try:
        record = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise CliError(
            "The record file is not valid UTF-8 JSON.",
            code="record_invalid",
            exit_code=EXIT_USAGE,
        ) from None
    if not isinstance(record, dict):
        raise CliError(
            "The record file must hold one JSON object.",
            code="record_invalid",
            exit_code=EXIT_USAGE,
        )
    return record


def refusal_error(refusal: MigrationRefusal) -> CliError:
    """Turn a typed migration refusal into a coded, value-free CLI error.

    Args:
        refusal: The refusal raised by the registry.

    Returns:
        A :class:`CliError` whose code is ``migration_<reason>`` and whose
        message names only the schema id and versions.
    """

    subject = refusal.schema_id or "unidentified schema"
    versions = " ".join(
        part
        for part in (
            f"from {refusal.from_version}" if refusal.from_version else "",
            f"to {refusal.to_version}" if refusal.to_version else "",
        )
        if part
    )
    message = f"Record migration refused ({refusal.reason}) for {subject}"
    if versions:
        message += f" {versions}"
    if refusal.error_type:
        message += f" after {refusal.error_type}"
    return CliError(
        message + ".",
        code=f"migration_{refusal.reason}",
        exit_code=EXIT_ERROR if refusal.reason in _RUNTIME_REASONS else EXIT_USAGE,
    )


def check_payload(
    report: RecordMigrationReport,
    *,
    written: bool = False,
    dry_run: bool = True,
    unknown_evidence_keys: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Return the payload printed by ``migrate check``.

    Args:
        report: The value-free report of the in-memory migration.
        written: Whether ``--write`` replaced the record file.
        dry_run: Whether the run was a dry run (no ``--write``).
        unknown_evidence_keys: Unknown span evidence key names and counts
            from :func:`unknown_evidence_key_counts`.

    Returns:
        The report fields with ``status`` set to ``current`` or
        ``migratable``, the ``dry_run`` and ``written`` markers and
        ``unknown_span_evidence_keys``.
    """

    payload = report.to_dict()
    payload["status"] = "migratable" if report.steps else "current"
    payload["dry_run"] = dry_run
    payload["written"] = written
    payload["unknown_span_evidence_keys"] = dict(unknown_evidence_keys or {})
    return payload


def _read_regular_file(
    path: Path, limit: int | None = None
) -> tuple[bytes, os.stat_result]:
    if limit is None:
        limit = MAX_RECORD_BYTES

    def unreadable(message: str, code: str = "record_unreadable") -> CliError:
        return CliError(message, code=code, exit_code=EXIT_USAGE)

    try:
        # Check before opening so a FIFO or device never blocks the command,
        # then re-check the opened descriptor in case the path was swapped.
        if not stat.S_ISREG(path.stat().st_mode):
            raise unreadable("The record path is not a regular file.")
        with path.open("rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise unreadable("The record path is not a regular file.")
            if info.st_size > limit:
                raise unreadable(
                    "The record file is larger than the supported limit.",
                    "record_too_large",
                )
            data = handle.read(limit + 1)
    except CliError:
        raise
    except OSError:
        raise unreadable("The record file could not be read.") from None
    if len(data) > limit:
        raise unreadable(
            "The record file is larger than the supported limit.", "record_too_large"
        )
    return data, info


def _format_check(payload: dict[str, Any]) -> str:
    schema = payload["schema_id"]
    if payload["status"] == "current":
        lines = [f"migrate check: current ({schema} {payload['source_version']})"]
    else:
        loss = "lossy" if payload["lossy"] else "lossless"
        lines = [
            f"migrate check: migratable ({schema} {payload['source_version']} -> "
            f"{payload['target_version']}, {loss})"
        ]
        for label in ("added", "moved", "changed", "dropped"):
            values = payload[label]
            if label == "moved":
                values = [f"{item['from']} -> {item['to']}" for item in values]
            lines.append(f"  {label}: {', '.join(values) if values else 'none'}")
        for step in payload["steps"]:
            kind = "lossless" if step["lossless"] else "lossy"
            lines.append(
                f"  step: {step['from_version']} -> {step['to_version']} ({kind})"
            )
    unknown = payload.get("unknown_span_evidence_keys") or {}
    if unknown:
        lines.append(
            "  unknown span evidence keys: "
            + ", ".join(f"{name} {count}" for name, count in unknown.items())
        )
    if payload["written"]:
        lines.append("written: the record file was replaced")
    elif payload["dry_run"]:
        lines.append("dry run: no file was written")
    else:
        lines.append("no file was written: the record is current")
    return "\n".join(lines)


__all__ = [
    "MAX_AUDIT_CHAIN_BYTES",
    "MAX_RECORD_BYTES",
    "TEMPORARY_PREFIX",
    "UNREPORTABLE_KEY",
    "FileChangedError",
    "add_migrate_command",
    "check_payload",
    "read_record",
    "refusal_error",
    "replace_file_atomically",
    "unknown_evidence_key_counts",
]
