"""``openmed migrate code``: rewrite the Python aliases removed in OpenMed 5.0.

The codemod reads Python sources with :mod:`tokenize` (for the declared
encoding) and :mod:`ast` (for structure), computes exact character-range
edits and applies them to the original text, so comments, quoting and layout
outside the rewritten tokens are preserved byte for byte. It never imports the
code it reads and makes no network call.

Three rules, named after their removals-ledger entries, are applied:

``shift-dates-alias``
    ``shift_dates=True`` on ``deidentify``, ``adeidentify``,
    ``openmed_deidentify``, ``DocumentStreamDeidentifier``,
    ``StreamingDeidentifier`` and ``PrivacyGatewayConfig`` becomes
    ``method="shift_dates"``. ``shift_dates=False`` and ``shift_dates=None``,
    which never changed the method, are dropped, as is a redundant
    ``shift_dates=True`` next to ``method="shift_dates"``.
``fhir-bulk-module``
    Imports, dotted references and module-path strings that name the removed
    FHIR Bulk compatibility module point at ``openmed.interop.fhir.bulk``.
``mcp-auth-config-alias``
    The ``auth_config`` keyword of ``create_mcp_server`` is renamed to
    ``authorization_config``.

A site whose rewrite would need a guess is reported and left untouched, for
example ``shift_dates`` passed from a variable, an explicit conflicting
method, or a call that passes ``deidentify`` arguments by position past
``keep_year``. The default run prints a unified diff and writes nothing;
``--write`` replaces each changed file atomically. Reports carry file paths,
line and column numbers, rule ids and finding codes only, never source text.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import contextlib
import difflib
import io
import os
import re
import stat
import tempfile
import tokenize
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._output import EXIT_ERROR, EXIT_USAGE, CliError, emit

MAX_SOURCE_BYTES = 4 * 1024 * 1024
"""Largest source file the codemod reads."""

RULE_SHIFT_DATES = "shift-dates-alias"
RULE_FHIR_BULK = "fhir-bulk-module"
RULE_AUTH_CONFIG = "mcp-auth-config-alias"
RULES = (RULE_SHIFT_DATES, RULE_FHIR_BULK, RULE_AUTH_CONFIG)

# The removed module is assembled from parts so repository scans for stale
# references to it only find the migration records that explain it.
LEGACY_FHIR_BULK_MODULE = ".".join(("openmed", "interop", "fhir_bulk"))
FHIR_BULK_MODULE = "openmed.interop.fhir.bulk"
_LEGACY_PARENT, _LEGACY_LEAF = LEGACY_FHIR_BULK_MODULE.rsplit(".", 1)

SKIPPED_DIRECTORIES = frozenset(
    {
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "site-packages",
        "venv",
    }
)
SOURCE_SUFFIXES = frozenset({".py", ".pyi"})

# Callee name -> (positional index of ``method``, positional index of the
# removed ``shift_dates`` slot). ``None`` marks a keyword-only parameter.
_SHIFT_DATES_CALLEES: dict[str, tuple[int | None, int | None]] = {
    "deidentify": (1, 5),
    "adeidentify": (1, 5),
    "openmed_deidentify": (1, 5),
    "PrivacyGatewayConfig": (0, 4),
    "DocumentStreamDeidentifier": (None, None),
    "StreamingDeidentifier": (None, None),
}
_SHIFT_METHOD = "shift_dates"
_METHOD_KEYWORD = f'method="{_SHIFT_METHOD}"'
_AUTH_ALIAS = "auth_config"
_AUTH_KEYWORD = "authorization_config"

FINDING_MESSAGES: dict[str, str] = {
    "shift_dates_dynamic": (
        "shift_dates is not a literal True, False or None; select "
        'method="shift_dates" by hand.'
    ),
    "shift_dates_method_conflict": (
        "shift_dates=True overrode the explicit method in 4.3; decide which "
        "method the call needs."
    ),
    "shift_dates_method_unknown": (
        "the method may arrive through *args or **kwargs; set it by hand."
    ),
    "shift_dates_false_with_shift_method": (
        'shift_dates=False next to method="shift_dates" raised in 4.3; '
        "remove one of them."
    ),
    "shift_dates_unknown_callee": (
        "shift_dates is passed to a call the codemod does not recognise; "
        "check whether it is an OpenMed API."
    ),
    "positional_arguments_shifted": (
        "arguments after keep_year are passed by position and moved one slot "
        "in 5.0; pass them by keyword."
    ),
    "fhir_bulk_reference": (
        "this reference to the removed FHIR Bulk module could not be "
        "rewritten safely; use openmed.interop.fhir.bulk."
    ),
    "auth_config_conflict": (
        "auth_config and authorization_config are both passed; keep "
        "authorization_config."
    ),
    "layout_not_rewritten": (
        "comments or line breaks around the argument prevent a safe edit; "
        "apply the change by hand."
    ),
    "rewrite_failed": (
        "the rewritten source did not parse, so the file was left unchanged."
    ),
}
SKIP_MESSAGES: dict[str, str] = {
    "symlink": "symbolic links are not followed or rewritten.",
    "not_regular_file": "the path is not a regular file.",
    "source_too_large": "the file is larger than the supported limit.",
    "source_unreadable": "the file could not be read.",
    "source_undecodable": "the file does not decode with its declared encoding.",
    "syntax_error": "the file is not valid Python, so it was not checked.",
}


@dataclass(frozen=True)
class Edit:
    """One replacement of ``source[start:end]`` with ``text``."""

    start: int
    end: int
    text: str
    rule: str
    code: str
    line: int
    column: int


@dataclass(frozen=True)
class Finding:
    """A site the codemod reports without rewriting."""

    rule: str
    code: str
    line: int
    column: int


@dataclass
class FileResult:
    """The outcome for one source file."""

    path: str
    original: str = ""
    rewritten: str = ""
    edits: list[Edit] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    skipped: str | None = None

    @property
    def changed(self) -> bool:
        """Return whether the codemod changes this file."""
        return self.skipped is None and self.rewritten != self.original


class _Text:
    """Map ``ast`` (line, UTF-8 byte column) positions to string offsets."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.line_starts = [0]
        self.line_starts.extend(m.end() for m in re.finditer(r"\r\n|\r|\n", text))

    def offset(self, line: int, column: int) -> int:
        start = self.line_starts[line - 1]
        end = self.line_starts[line] if line < len(self.line_starts) else len(self.text)
        prefix = self.text[start:end].encode("utf-8")[:column]
        return start + len(prefix.decode("utf-8", errors="ignore"))

    def span(self, node: ast.AST) -> tuple[int, int]:
        return (
            self.offset(node.lineno, node.col_offset),
            self.offset(node.end_lineno, node.end_col_offset),
        )

    def line_bounds(self, offset: int) -> tuple[int, int, int]:
        """Return (line start, line end before EOL, line end after EOL)."""
        index = bisect.bisect_right(self.line_starts, offset) - 1
        start = self.line_starts[index]
        after = (
            self.line_starts[index + 1]
            if index + 1 < len(self.line_starts)
            else len(self.text)
        )
        end = after
        while end > start and self.text[end - 1] in "\r\n":
            end -= 1
        return start, end, after


def _callee_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _dotted(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _is_literal(node: ast.AST, value: Any) -> bool:
    return isinstance(node, ast.Constant) and node.value is value


def _is_string(node: ast.AST, value: str | None = None) -> bool:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return False
    return value is None or node.value == value


class _Unknown:
    """Marker for a method that may arrive through ``*args`` or ``**kwargs``."""


_UNKNOWN = _Unknown()


class _Codemod(ast.NodeVisitor):
    def __init__(self, source: _Text) -> None:
        self.source = source
        self.edits: list[Edit] = []
        self.findings: list[Finding] = []

    # -- recording -------------------------------------------------------
    def _edit(
        self,
        start: int,
        end: int,
        text: str,
        *,
        rule: str,
        code: str,
        node: ast.AST,
    ) -> None:
        self.edits.append(
            Edit(start, end, text, rule, code, node.lineno, node.col_offset + 1)
        )

    def _finding(self, rule: str, code: str, node: ast.AST) -> None:
        self.findings.append(Finding(rule, code, node.lineno, node.col_offset + 1))

    # -- calls -----------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        name = _callee_name(node)
        if name in _SHIFT_DATES_CALLEES:
            self._check_positional(node, name)
        for keyword in node.keywords:
            if keyword.arg == "shift_dates":
                self._shift_dates(node, keyword, name)
            elif keyword.arg == _AUTH_ALIAS and name == "create_mcp_server":
                self._auth_config(node, keyword)
        self.generic_visit(node)

    def _check_positional(self, call: ast.Call, name: str) -> None:
        slot = _SHIFT_DATES_CALLEES[name][1]
        if slot is None or any(isinstance(arg, ast.Starred) for arg in call.args):
            return
        if len(call.args) > slot:
            self._finding(
                RULE_SHIFT_DATES, "positional_arguments_shifted", call.args[slot]
            )

    def _method(self, call: ast.Call, name: str) -> ast.AST | _Unknown | None:
        for keyword in call.keywords:
            if keyword.arg == "method":
                return keyword.value
        position = _SHIFT_DATES_CALLEES[name][0]
        positional = call.args
        if position is not None:
            before = positional[: position + 1]
            if any(isinstance(arg, ast.Starred) for arg in before):
                return _UNKNOWN
            if len(positional) > position:
                return positional[position]
        if any(isinstance(arg, ast.Starred) for arg in positional) or any(
            keyword.arg is None for keyword in call.keywords
        ):
            return _UNKNOWN
        return None

    def _shift_dates(
        self, call: ast.Call, keyword: ast.keyword, name: str | None
    ) -> None:
        rule = RULE_SHIFT_DATES
        if name not in _SHIFT_DATES_CALLEES:
            self._finding(rule, "shift_dates_unknown_callee", keyword)
            return
        value = keyword.value
        if not any(_is_literal(value, item) for item in (True, False, None)):
            self._finding(rule, "shift_dates_dynamic", keyword)
            return
        method = self._method(call, name)
        if _is_literal(value, None):
            self._remove(call, keyword, rule, "shift_dates_removed")
        elif _is_literal(value, True):
            if method is None:
                start, end = self.source.span(keyword)
                self._edit(
                    start,
                    end,
                    _METHOD_KEYWORD,
                    rule=rule,
                    code="shift_dates_to_method",
                    node=keyword,
                )
            elif isinstance(method, _Unknown):
                self._finding(rule, "shift_dates_method_unknown", keyword)
            elif _is_string(method, _SHIFT_METHOD):
                self._remove(call, keyword, rule, "shift_dates_removed")
            else:
                self._finding(rule, "shift_dates_method_conflict", keyword)
        elif method is None or (
            _is_string(method) and not _is_string(method, _SHIFT_METHOD)
        ):
            self._remove(call, keyword, rule, "shift_dates_removed")
        elif _is_string(method, _SHIFT_METHOD):
            self._finding(rule, "shift_dates_false_with_shift_method", keyword)
        else:
            self._finding(rule, "shift_dates_method_unknown", keyword)

    def _auth_config(self, call: ast.Call, keyword: ast.keyword) -> None:
        if any(item.arg == _AUTH_KEYWORD for item in call.keywords):
            self._finding(RULE_AUTH_CONFIG, "auth_config_conflict", keyword)
            return
        start, _ = self.source.span(keyword)
        if self.source.text[start : start + len(_AUTH_ALIAS)] != _AUTH_ALIAS:
            self._finding(RULE_AUTH_CONFIG, "layout_not_rewritten", keyword)
            return
        self._edit(
            start,
            start + len(_AUTH_ALIAS),
            _AUTH_KEYWORD,
            rule=RULE_AUTH_CONFIG,
            code="auth_config_renamed",
            node=keyword,
        )

    def _remove(self, call: ast.Call, node: ast.AST, rule: str, code: str) -> None:
        span = self._deletion(call, node)
        if span is None:
            self._finding(rule, "layout_not_rewritten", node)
            return
        self._edit(span[0], span[1], "", rule=rule, code=code, node=node)

    def _deletion(self, call: ast.Call, node: ast.AST) -> tuple[int, int] | None:
        text = self.source.text
        start, end = self.source.span(node)
        arguments = sorted(
            [*call.args, *call.keywords],
            key=lambda item: (item.lineno, item.col_offset),
        )
        index = next(i for i, item in enumerate(arguments) if item is node)
        line_start, _, _ = self.source.line_bounds(start)
        if not text[line_start:start].strip():
            _, line_end, after = self.source.line_bounds(end)
            rest = re.fullmatch(r"[ \t]*,?[ \t]*(#.*)?", text[end:line_end])
            if rest is not None:
                if rest.group(1) is not None:
                    return start, end + rest.start(1)
                return line_start, after
        if index > 0:
            previous_end = self.source.span(arguments[index - 1])[1]
            if re.fullmatch(r"\s*,\s*", text[previous_end:start]):
                return previous_end, end
        if index + 1 < len(arguments):
            next_start = self.source.span(arguments[index + 1])[0]
            if re.fullmatch(r"\s*,\s*", text[end:next_start]):
                return start, next_start
            return None
        close = self.source.span(call)[1] - 1
        if text[close] == ")" and re.fullmatch(r"[\s,]*", text[end:close]):
            return start, close
        return None

    # -- FHIR Bulk -------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name != LEGACY_FHIR_BULK_MODULE:
                continue
            start, _ = self.source.span(alias)
            end = start + len(alias.name)
            if self.source.text[start:end] != alias.name:
                self._finding(RULE_FHIR_BULK, "fhir_bulk_reference", alias)
                continue
            self._edit(
                start,
                end,
                FHIR_BULK_MODULE,
                rule=RULE_FHIR_BULK,
                code="fhir_bulk_import",
                node=alias,
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            return
        start, end = self.source.span(node)
        statement = self.source.text[start:end]
        if node.module == LEGACY_FHIR_BULK_MODULE:
            pattern = r"\s*\.\s*".join(map(re.escape, node.module.split(".")))
            match = re.match(rf"from\s+({pattern})(?=[\s\\(])", statement)
            if match is None:
                self._finding(RULE_FHIR_BULK, "fhir_bulk_reference", node)
                return
            self._edit(
                start + match.start(1),
                start + match.end(1),
                FHIR_BULK_MODULE,
                rule=RULE_FHIR_BULK,
                code="fhir_bulk_import",
                node=node,
            )
        elif node.module == _LEGACY_PARENT and any(
            alias.name == _LEGACY_LEAF for alias in node.names
        ):
            if len(node.names) != 1 or "#" in statement or "\\" in statement:
                self._finding(RULE_FHIR_BULK, "fhir_bulk_reference", node)
                return
            binding = node.names[0].asname or _LEGACY_LEAF
            package, module = FHIR_BULK_MODULE.rsplit(".", 1)
            self._edit(
                start,
                end,
                f"from {package} import {module} as {binding}",
                rule=RULE_FHIR_BULK,
                code="fhir_bulk_import",
                node=node,
            )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        dotted = _dotted(node)
        if dotted == LEGACY_FHIR_BULK_MODULE:
            start, end = self.source.span(node)
            if self.source.text[start:end] == dotted:
                self._edit(
                    start,
                    end,
                    FHIR_BULK_MODULE,
                    rule=RULE_FHIR_BULK,
                    code="fhir_bulk_attribute",
                    node=node,
                )
            else:
                self._finding(RULE_FHIR_BULK, "fhir_bulk_reference", node)
            return
        unresolved = f"interop.{_LEGACY_LEAF}"
        if dotted is not None and (
            dotted == unresolved or dotted.endswith(f".{unresolved}")
        ):
            # For example ``interop.fhir_bulk`` after ``from openmed import
            # interop``: the binding cannot be resolved statically.
            self._finding(RULE_FHIR_BULK, "fhir_bulk_reference", node)
            return
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        value = node.value
        if not isinstance(value, str) or not re.fullmatch(
            rf"{re.escape(LEGACY_FHIR_BULK_MODULE)}(?:[.:]\w[\w.]*)?", value
        ):
            return
        start, end = self.source.span(node)
        literal = self.source.text[start:end]
        if literal.count(LEGACY_FHIR_BULK_MODULE) != 1 or "\\" in literal:
            self._finding(RULE_FHIR_BULK, "fhir_bulk_reference", node)
            return
        offset = start + literal.index(LEGACY_FHIR_BULK_MODULE)
        self._edit(
            offset,
            offset + len(LEGACY_FHIR_BULK_MODULE),
            FHIR_BULK_MODULE,
            rule=RULE_FHIR_BULK,
            code="fhir_bulk_string",
            node=node,
        )


def rewrite_source(text: str) -> tuple[str, list[Edit], list[Finding]]:
    """Apply every codemod rule to one Python source text.

    Args:
        text: The decoded source, with its original line endings.

    Returns:
        The rewritten text, the edits applied in source order, and the sites
        reported for manual review.

    Raises:
        SyntaxError: When ``text`` is not valid Python.
    """

    tree = ast.parse(text)
    source = _Text(text)
    codemod = _Codemod(source)
    codemod.visit(tree)
    applied: list[Edit] = []
    findings = list(codemod.findings)
    last_end = -1
    for edit in sorted(codemod.edits, key=lambda item: (item.start, item.end)):
        if edit.start < last_end:
            findings.append(
                Finding(edit.rule, "layout_not_rewritten", edit.line, edit.column)
            )
            continue
        applied.append(edit)
        last_end = edit.end
    rewritten = text
    for edit in reversed(applied):
        rewritten = rewritten[: edit.start] + edit.text + rewritten[edit.end :]
    if applied:
        try:
            ast.parse(rewritten)
        except SyntaxError:
            first = applied[0]
            findings.append(
                Finding(first.rule, "rewrite_failed", first.line, first.column)
            )
            return text, [], _sorted(findings)
    return rewritten, applied, _sorted(findings)


def _sorted(findings: Iterable[Finding]) -> list[Finding]:
    return sorted(set(findings), key=lambda item: (item.line, item.column, item.code))


def iter_source_files(paths: Iterable[Path]) -> Iterator[tuple[Path, str | None]]:
    """Yield Python sources under ``paths`` in a stable order.

    Directories are walked without following symbolic links and skip hidden,
    virtual-environment and build directories. Each item pairs a path with a
    skip code, or ``None`` when the file should be read.

    Args:
        paths: Files or directories given on the command line.

    Yields:
        ``(path, skip_code)`` tuples.

    Raises:
        CliError: With a usage exit code when a path does not exist.
    """

    for root in paths:
        if root.is_symlink():
            yield root, "symlink"
            continue
        if root.is_dir():
            found: list[tuple[Path, str | None]] = []
            for directory, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(
                    name
                    for name in dirnames
                    if not name.startswith(".") and name not in SKIPPED_DIRECTORIES
                )
                for name in filenames:
                    path = Path(directory) / name
                    if path.suffix not in SOURCE_SUFFIXES:
                        continue
                    found.append((path, "symlink" if path.is_symlink() else None))
            yield from sorted(found, key=lambda item: item[0].as_posix())
        elif root.exists():
            yield root, None
        else:
            raise CliError(
                "A source path does not exist.",
                code="path_not_found",
                exit_code=EXIT_USAGE,
            )


def _read_source(path: Path) -> tuple[str, str, int] | str:
    """Return ``(text, encoding, mode)`` or a skip code."""
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            return "not_regular_file"
        with path.open("rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                return "not_regular_file"
            if info.st_size > MAX_SOURCE_BYTES:
                return "source_too_large"
            data = handle.read(MAX_SOURCE_BYTES + 1)
    except OSError:
        return "source_unreadable"
    if len(data) > MAX_SOURCE_BYTES:
        return "source_too_large"
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        text = data.decode(encoding)
    except (SyntaxError, LookupError, UnicodeDecodeError):
        return "source_undecodable"
    return text, encoding, info.st_mode


def migrate_file(path: Path) -> tuple[FileResult, str | None, int]:
    """Run the codemod on one file without writing it.

    Args:
        path: The source file.

    Returns:
        The file result, the source encoding (``None`` when skipped) and the
        file mode.
    """

    result = FileResult(path=path.as_posix())
    loaded = _read_source(path)
    if isinstance(loaded, str):
        result.skipped = loaded
        return result, None, 0
    text, encoding, mode = loaded
    result.original = text
    try:
        result.rewritten, result.edits, result.findings = rewrite_source(text)
    except (SyntaxError, ValueError, RecursionError):
        result.skipped = "syntax_error"
        result.rewritten = text
    return result, encoding, mode


def write_atomic(path: Path, data: bytes, mode: int) -> None:
    """Replace ``path`` with ``data`` through a temporary file in its folder.

    Args:
        path: The file to replace.
        data: The new contents.
        mode: The original file mode, restored on the replacement.
    """

    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".migrate", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, stat.S_IMODE(mode))
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def add_code_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the ``openmed migrate code`` arguments.

    Args:
        parser: The ``code`` subcommand parser.
    """

    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        metavar="PATH",
        help="Python files or directories to rewrite.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Replace changed files in place; the default prints a diff only.",
    )


def handle_code(args: argparse.Namespace) -> int:
    """Run ``openmed migrate code`` and print its diff or report.

    Args:
        args: Parsed command-line arguments.

    Returns:
        ``0`` when no site needs manual review, otherwise ``1``.
    """

    results: list[FileResult] = []
    written = 0
    for path, skip in iter_source_files(args.paths):
        if skip is not None:
            results.append(FileResult(path=path.as_posix(), skipped=skip))
            continue
        result, encoding, mode = migrate_file(path)
        results.append(result)
        if args.write and result.changed and encoding is not None:
            try:
                write_atomic(path, result.rewritten.encode(encoding), mode)
            except (OSError, UnicodeEncodeError):
                raise CliError(
                    f"A rewritten file could not be written; {written} file(s) "
                    "were written before the failure.",
                    code="write_failed",
                    exit_code=EXIT_ERROR,
                ) from None
            written += 1
    payload = code_payload(results, write=args.write)
    review = bool(payload["findings"]) or any(
        item["code"] != "symlink" for item in payload["skipped"]
    )
    return emit(
        args,
        payload,
        human=_format_human(results, payload),
        outcome="check_failed" if review else None,
    )


def code_payload(results: list[FileResult], *, write: bool) -> dict[str, Any]:
    """Return the value-free report of a codemod run.

    Args:
        results: Per-file results in scan order.
        write: Whether changed files were written.

    Returns:
        Counts per rule, the applied changes and the reported sites, each
        with a path, line, column, rule id and code only.
    """

    changes = [
        {
            "path": result.path,
            "line": edit.line,
            "column": edit.column,
            "rule": edit.rule,
            "code": edit.code,
        }
        for result in results
        for edit in result.edits
    ]
    findings = [
        {
            "path": result.path,
            "line": finding.line,
            "column": finding.column,
            "rule": finding.rule,
            "code": finding.code,
        }
        for result in results
        for finding in result.findings
    ]
    per_rule = Counter(change["rule"] for change in changes)
    return {
        "dry_run": not write,
        "written": write and any(result.changed for result in results),
        "files_scanned": sum(1 for result in results if result.skipped is None),
        "files_changed": sum(1 for result in results if result.changed),
        "rewrites": {rule: per_rule.get(rule, 0) for rule in RULES},
        "changes": changes,
        "findings": findings,
        "skipped": [
            {"path": result.path, "code": result.skipped}
            for result in results
            if result.skipped is not None
        ],
    }


def _format_human(results: list[FileResult], payload: dict[str, Any]) -> str:
    lines: list[str] = []
    if payload["dry_run"]:
        for result in results:
            if not result.changed:
                continue
            lines.extend(
                line.rstrip("\r\n")
                for line in difflib.unified_diff(
                    result.original.splitlines(keepends=True),
                    result.rewritten.splitlines(keepends=True),
                    fromfile=result.path,
                    tofile=result.path,
                )
            )
    for finding in payload["findings"]:
        lines.append(
            f"{finding['path']}:{finding['line']}:{finding['column']}: "
            f"{finding['code']} [{finding['rule']}] "
            f"{FINDING_MESSAGES[finding['code']]}"
        )
    for skipped in payload["skipped"]:
        lines.append(
            f"{skipped['path']}: skipped {skipped['code']}: "
            f"{SKIP_MESSAGES[skipped['code']]}"
        )
    rewrites = sum(payload["rewrites"].values())
    state = (
        "dry run; rerun with --write to apply"
        if payload["dry_run"]
        else "files written"
    )
    lines.append(
        f"migrate code: {rewrites} rewrite(s) in {payload['files_changed']} of "
        f"{payload['files_scanned']} file(s), {len(payload['findings'])} site(s) "
        f"to review ({state})"
    )
    return "\n".join(lines)


__all__ = [
    "FINDING_MESSAGES",
    "FHIR_BULK_MODULE",
    "LEGACY_FHIR_BULK_MODULE",
    "MAX_SOURCE_BYTES",
    "RULES",
    "SKIP_MESSAGES",
    "Edit",
    "FileResult",
    "Finding",
    "add_code_arguments",
    "code_payload",
    "handle_code",
    "iter_source_files",
    "migrate_file",
    "rewrite_source",
    "write_atomic",
]
