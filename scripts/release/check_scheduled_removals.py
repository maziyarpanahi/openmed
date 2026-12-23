#!/usr/bin/env python3
"""Fail a release candidate while an API scheduled for removal still ships.

The removals ledger (``docs/migration/5.0-removals.json``) lists every API that
4.3 deprecated for removal in 5.0. For a candidate at or above that release
this check reports:

* ``pending_removal``: a ledger entry whose status is not yet ``removed``.
* ``removed_api_ships``: a ``removed`` entry whose symbol still ships. A Python
  class, function, attribute, parameter or module is checked by name; any
  other surface by the deprecation marker the ledger checker recognizes.
* ``due_removal_marker``: a deprecation marker whose removal release is at or
  below the candidate version. Python markers are the
  ``openmed.utils.deprecation`` helpers (``deprecated``,
  ``deprecated_parameter``, ``deprecated_attribute``, ``deprecated_module``)
  and ``warn_deprecated`` calls with a literal ``remove_in``. Kotlin
  ``@Deprecated``, Swift ``@available(..., deprecated, ...)``, TypeScript
  ``@deprecated`` and Go ``Deprecated:`` markers count when their message
  says ``removal in X.Y`` or ``removed in X.Y``.

Below the ledger's release (for example a 4.3 patch candidate) nothing is
enforced and the report says so. Sources are parsed, never imported, and the
report lists codes, symbol names, ledger ids and ``file:line`` locations only.

Usage::

    python scripts/release/check_scheduled_removals.py --version 5.0.0 \\
        --json artifacts/sdk-readiness/scheduled-removals.json
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

try:
    from scripts.release import check_removals_ledger as ledger_check
except ModuleNotFoundError:  # run directly as scripts/release/<this file>
    import check_removals_ledger as ledger_check

SCHEMA_VERSION = 1
PYTHON_ROOT = "openmed"
NATIVE_ROOTS = ("android", "swift", "js", "clients")
NATIVE_SUFFIXES = frozenset({".kt", ".swift", ".ts", ".go"})
SKIPPED_DIRECTORIES = frozenset(
    {"node_modules", "build", ".build", "dist", ".gradle", "DerivedData"}
)
_VERSION = re.compile(r"(0|[1-9][0-9]*)(?:\.(0|[1-9][0-9]*)){1,2}")
_NATIVE_RELEASE = re.compile(
    r"\bremov(?:al|ed)\s+in\s+(?:OpenMed\s+)?v?([0-9]+\.[0-9]+(?:\.[0-9]+)?)\b",
    re.IGNORECASE,
)
_KOTLIN_DECLARATION = re.compile(
    r"(?:@\w+(?:\([^()]*\))?\s*|(?:public|internal|private|protected|suspend|"
    r"override|enum|data|open|inline|operator|abstract|sealed|annotation|const|"
    r"lateinit|value|companion)\s+)*"
    r"(?:fun|class|val|var|object|interface|typealias)\s+(?:<[^>]*>\s*)?"
    r"(?:[\w.]+\.)?(\w+)"
)
_SWIFT_DECLARATION = re.compile(
    r"(?:@\w+(?:\([^()]*\))?\s*|(?:public|open|internal|private|fileprivate|"
    r"static|final|override|class|mutating|nonisolated|convenience|required)\s+)*"
    r"(?:func|var|let|class|struct|enum|protocol|typealias|actor|case)\s+(\w+)"
)
_TYPESCRIPT_DECLARATION = re.compile(
    r"(?:(?:export|declare|default|abstract|async|static|readonly|public|"
    r"protected|private)\s+)*"
    r"(?:(?:class|function|interface|type|const|let|var|enum|namespace)\s+)?"
    r"([A-Za-z_$][\w$]*)"
)
_GO_DECLARATION = re.compile(r"(?:type|const|var|func)\s+(?:\([^)]*\)\s*)?(\w+)")
_SPACE = re.compile(r"\s*")


@dataclass(frozen=True)
class Finding:
    """One scheduled removal that still ships.

    Attributes:
        code: ``pending_removal``, ``removed_api_ships`` or
            ``due_removal_marker``.
        symbol: Ledger symbol or declaration name.
        file: Repository-relative POSIX path.
        line: One-based line of the declaration, marker or ledger entry.
        entry: Removals ledger id, for the ledger-based codes.
    """

    code: str
    symbol: str
    file: str
    line: int
    entry: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the value-free JSON form of this finding."""
        payload = asdict(self)
        if self.entry is None:
            payload.pop("entry")
        return payload


@dataclass(frozen=True)
class ScheduledRemovalReport:
    """Outcome of one scheduled-removal check.

    Attributes:
        release: Candidate version that was checked.
        enforced: Whether the candidate is at or above the ledger's release.
        findings: Scheduled removals that still ship, in a stable order.
    """

    release: str
    enforced: bool
    findings: tuple[Finding, ...]

    @property
    def passed(self) -> bool:
        """Report whether nothing scheduled for removal still ships."""
        return not self.findings

    def to_dict(self) -> dict[str, object]:
        """Return the value-free JSON report."""
        return {
            "schema_version": SCHEMA_VERSION,
            "release": self.release,
            "removal_release": ledger_check.REMOVAL_RELEASE,
            "enforced": self.enforced,
            "passed": self.passed,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _version(value: str) -> tuple[int, int, int]:
    if not isinstance(value, str) or not _VERSION.fullmatch(value):
        raise ValueError("invalid release version")
    major, minor, patch = ([int(part) for part in value.split(".")] + [0])[:3]
    return major, minor, patch


def _due(release: str | None, target: tuple[int, int, int]) -> bool:
    if not release:
        return False
    try:
        return _version(release) <= target
    except ValueError:
        return False


def _python_symbols(source: str | bytes) -> dict[str, int]:
    """Map class, function, attribute and parameter paths to their lines."""
    found: dict[str, int] = {}

    def visit(node: ast.AST, parents: tuple[str, ...], in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                path = (*parents, child.name)
                found.setdefault(".".join(path), child.lineno)
                if not isinstance(child, ast.ClassDef):
                    arguments = child.args
                    for argument in (
                        *arguments.posonlyargs,
                        *arguments.args,
                        *arguments.kwonlyargs,
                        *(a for a in (arguments.vararg, arguments.kwarg) if a),
                    ):
                        found.setdefault(".".join((*path, argument.arg)), child.lineno)
                visit(child, path, not isinstance(child, ast.ClassDef))
            elif isinstance(child, (ast.Assign, ast.AnnAssign)):
                if in_function:
                    continue
                targets = (
                    child.targets if isinstance(child, ast.Assign) else [child.target]
                )
                for target in targets:
                    if isinstance(target, ast.Name):
                        found.setdefault(".".join((*parents, target.id)), child.lineno)
            elif isinstance(child, ast.stmt):
                visit(child, parents, in_function)

    visit(ast.parse(source), (), False)
    return found


def _first_line(source: str, symbol: str) -> int:
    word = symbol.rsplit(" ", 1)[-1].rsplit(".", 1)[-1]
    pattern = re.compile(rf"(?<![\w$]){re.escape(word)}(?![\w$])")
    for number, line in enumerate(source.splitlines(), start=1):
        if pattern.search(line):
            return number
    return 1


def _ledger_line(ledger_text: str, entry: str) -> int:
    needle = json.dumps(entry)
    for number, line in enumerate(ledger_text.splitlines(), start=1):
        if '"id"' in line and needle in line:
            return number
    return 1


def _shipping_location(
    root: Path, filename: str, symbol: str, *, removed: bool
) -> int | None:
    """Return where a ledger symbol still ships, or ``None`` when it is gone."""
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return None
    source = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        if symbol == "__module__":
            return 1
        try:
            return _python_symbols(source).get(symbol)
        except SyntaxError:
            return 1
    if removed and not ledger_check._has_marker(path, symbol, source):
        return None
    return _first_line(source, symbol)


def _ledger_findings(root: Path) -> list[Finding]:
    ledger_path = root / ledger_check.LEDGER
    ledger_text = ledger_path.read_text(encoding="utf-8")
    rows = json.loads(ledger_text)
    if not isinstance(rows, list):
        raise ValueError("invalid removals ledger")
    findings: list[Finding] = []
    ledger_file = ledger_check.LEDGER.as_posix()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("symbols"), dict):
            raise ValueError("invalid removals ledger")
        entry = str(row.get("id"))
        removed = row.get("status") == "removed"
        for filename, symbols in row["symbols"].items():
            for symbol in symbols if isinstance(symbols, list) else ():
                if not isinstance(symbol, str):
                    continue
                line = _shipping_location(root, filename, symbol, removed=removed)
                if removed:
                    if line is not None:
                        findings.append(
                            Finding("removed_api_ships", symbol, filename, line, entry)
                        )
                    continue
                if line is None:
                    filename_shown, line = ledger_file, _ledger_line(ledger_text, entry)
                else:
                    filename_shown = filename
                findings.append(
                    Finding("pending_removal", symbol, filename_shown, line, entry)
                )
    return findings


def _enclosing_names(tree: ast.AST) -> dict[int, str]:
    """Map the id of every call node to its enclosing qualified name."""
    names: dict[int, str] = {}

    def visit(node: ast.AST, parents: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, (*parents, child.name))
                continue
            if isinstance(child, ast.Call):
                names[id(child)] = ".".join(parents) or "<module>"
            visit(child, parents)

    visit(tree, ())
    return names


def _warn_deprecated_calls(tree: ast.AST) -> list[tuple[ast.Call, str | None]]:
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if ast.unparse(node.func).rsplit(".", 1)[-1] != "warn_deprecated":
            continue
        remove_in = None
        if len(node.args) >= 3:
            remove_in = node.args[2]
        for keyword in node.keywords:
            if keyword.arg == "remove_in":
                remove_in = keyword.value
        literal = (
            remove_in.value
            if isinstance(remove_in, ast.Constant) and isinstance(remove_in.value, str)
            else None
        )
        calls.append((node, literal))
    return calls


def _python_marker_findings(root: Path, target: tuple[int, int, int]) -> list[Finding]:
    findings: list[Finding] = []
    package = root / PYTHON_ROOT
    if not package.is_dir():
        return findings
    for path in sorted(package.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        filename = path.relative_to(root).as_posix()
        source = path.read_bytes()
        # Every helper name contains "deprecat"; skip parsing other modules.
        if b"deprecat" not in source:
            continue
        try:
            markers = ledger_check.python_deprecation_markers(source)
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for symbol, marker in markers.items():
            if _due(marker.remove_in, target):
                findings.append(
                    Finding("due_removal_marker", symbol, filename, marker.line)
                )
        names = None
        for call, remove_in in _warn_deprecated_calls(tree):
            if not _due(remove_in, target):
                continue
            names = names or _enclosing_names(tree)
            findings.append(
                Finding(
                    "due_removal_marker",
                    names.get(id(call), "<module>"),
                    filename,
                    call.lineno,
                )
            )
    return findings


def _balanced_end(source: str, start: int) -> int:
    """Return the index after the parenthesis group that opens at ``start``."""
    depth = 0
    index = start
    quote: str | None = None
    while index < len(source):
        char = source[index]
        if quote:
            if char == "\\":
                index += 1
            elif source.startswith(quote, index):
                index += len(quote) - 1
                quote = None
        elif source.startswith('"""', index):
            quote = '"""'
            index += 2
        elif char == '"':
            quote = '"'
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return len(source)


def _annotation_markers(
    source: str, opener: re.Pattern[str], declaration: re.Pattern[str]
) -> list[tuple[str, int, str]]:
    markers = []
    for match in opener.finditer(source):
        start = source.index("(", match.start())
        end = _balanced_end(source, start)
        name = declaration.match(source, _SPACE.match(source, end).end())
        if name is not None:
            markers.append((source[start:end], match.start(), name.group(1)))
    return markers


def _native_markers(path: Path, source: str) -> list[tuple[str, int, str]]:
    """Return ``(message, offset, declaration)`` for each native deprecation."""
    if path.suffix == ".kt":
        return _annotation_markers(
            source, re.compile(r"@Deprecated\s*\("), _KOTLIN_DECLARATION
        )
    if path.suffix == ".swift":
        return [
            marker
            for marker in _annotation_markers(
                source, re.compile(r"@available\s*\("), _SWIFT_DECLARATION
            )
            if re.search(r"\bdeprecated\b", marker[0])
        ]
    if path.suffix == ".ts":
        markers = []
        for match in re.finditer(r"/\*\*(?:(?!\*/)[\s\S])*?\*/", source):
            block = match.group(0)
            if not re.search(r"@deprecated\b", block):
                continue
            name = _TYPESCRIPT_DECLARATION.match(
                source, _SPACE.match(source, match.end()).end()
            )
            if name is not None:
                markers.append((block, match.start(), name.group(1)))
        return markers
    if path.suffix == ".go":
        markers = []
        for match in re.finditer(r"(?m)(?:^[ \t]*//[^\n]*\n)+", source):
            block = match.group(0)
            if not re.search(r"(?m)^[ \t]*// Deprecated:", block):
                continue
            name = _GO_DECLARATION.match(source, match.end())
            if name is not None:
                markers.append((block, match.start(), name.group(1)))
        return markers
    return []


def _native_files(root: Path):
    for top in NATIVE_ROOTS:
        base = root / top
        if not base.is_dir():
            continue
        for directory, subdirectories, files in os.walk(base):
            subdirectories[:] = sorted(
                name for name in subdirectories if name not in SKIPPED_DIRECTORIES
            )
            for name in sorted(files):
                path = Path(directory, name)
                if path.suffix in NATIVE_SUFFIXES and not name.endswith(".d.ts"):
                    yield path


def _native_marker_findings(root: Path, target: tuple[int, int, int]) -> list[Finding]:
    findings: list[Finding] = []
    for path in _native_files(root):
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for message, offset, name in _native_markers(path, source):
            release = _NATIVE_RELEASE.search(message)
            if release is None or not _due(release.group(1), target):
                continue
            findings.append(
                Finding(
                    "due_removal_marker",
                    name,
                    path.relative_to(root).as_posix(),
                    source.count("\n", 0, offset) + 1,
                )
            )
    return findings


def scheduled_removals(root: Path, version: str) -> ScheduledRemovalReport:
    """Check a source tree for APIs whose scheduled removal is due.

    Args:
        root: Repository root holding ``openmed/`` and the removals ledger.
        version: Candidate release version, ``X.Y.Z``.

    Returns:
        A value-free report. Below the ledger's removal release it is not
        enforced and carries no findings.

    Raises:
        ValueError: If ``version`` or the removals ledger is invalid.
    """
    target = _version(version)
    root = root.resolve()
    if target < _version(ledger_check.REMOVAL_RELEASE):
        return ScheduledRemovalReport(version, False, ())
    found = [
        *_ledger_findings(root),
        *_python_marker_findings(root, target),
        *_native_marker_findings(root, target),
    ]
    # A ledger finding and a marker finding for the same declaration are one
    # finding: keep the ledger id and the marker's line.
    unique: dict[tuple[str, str], Finding] = {}
    for finding in found:
        key = (finding.file, finding.symbol)
        earlier = unique.get(key)
        if earlier is None:
            unique[key] = finding
        elif earlier.entry is not None and finding.entry is None:
            unique[key] = replace(earlier, line=finding.line)
    ordered = sorted(
        unique.values(), key=lambda item: (item.file, item.line, item.symbol)
    )
    return ScheduledRemovalReport(version, True, tuple(ordered))


def main(argv: list[str] | None = None) -> int:
    """Run the check and exit non-zero while a scheduled removal still ships."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--version", required=True, help="Candidate X.Y.Z version.")
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--json", type=Path, help="Write the JSON report here.")
    args = parser.parse_args(argv)
    try:
        report = scheduled_removals(args.root, args.version)
    except (OSError, ValueError) as exc:
        print(f"Cannot check scheduled removals: {exc}", file=sys.stderr)
        return 2
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if not report.enforced:
        print(
            f"Scheduled removals not enforced below {ledger_check.REMOVAL_RELEASE}: "
            f"{report.release}"
        )
        return 0
    for finding in report.findings:
        entry = f" [{finding.entry}]" if finding.entry else ""
        print(
            f"{finding.code}: {finding.symbol}{entry} at {finding.file}:{finding.line}"
        )
    if report.passed:
        print(f"No scheduled removal ships in {report.release}")
    return int(not report.passed)


if __name__ == "__main__":
    raise SystemExit(main())
