"""Validate the planned OpenMed 5.0 removals against the checked-in sources."""

from __future__ import annotations

import argparse
import ast
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

LEDGER = Path("docs/migration/5.0-removals.json")
REMOVAL_RELEASE = "5.0"
# ``removed`` marks an entry whose symbols 5.0 deleted. Its sources may be gone,
# so only its fields and migration anchor are checked here; the release gate
# owns proving that nothing it lists still ships.
STATUSES = frozenset({"planned", "deprecated", "removed"})
DEPRECATION_HELPERS = frozenset(
    {"deprecated", "deprecated_parameter", "deprecated_attribute", "deprecated_module"}
)


@dataclass(frozen=True)
class PythonMarker:
    """One static deprecation marker found in a Python source file.

    Attributes:
        helper: Name of the ``openmed.utils.deprecation`` helper that warns.
        since: Literal ``since`` version, when the call spells one.
        remove_in: Literal ``remove_in`` version, when the call spells one.
        line: First source line of the marker call. Not part of equality.
    """

    helper: str
    since: str | None
    remove_in: str | None
    line: int = field(default=0, compare=False)


def _helper_call(node: ast.AST | None) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    name = ast.unparse(node.func).rsplit(".", 1)[-1]
    return name if name in DEPRECATION_HELPERS else None


def _marker(helper: str, call: ast.Call) -> PythonMarker:
    versions = {
        keyword.arg: keyword.value.value
        for keyword in call.keywords
        if keyword.arg in {"since", "remove_in"}
        and isinstance(keyword.value, ast.Constant)
        and isinstance(keyword.value.value, str)
    }
    return PythonMarker(
        helper, versions.get("since"), versions.get("remove_in"), call.lineno
    )


def _first_string(call: ast.Call) -> str | None:
    if (
        call.args
        and isinstance(call.args[0], ast.Constant)
        and isinstance(call.args[0].value, str)
    ):
        return call.args[0].value
    return None


def python_deprecation_markers(source: str | bytes) -> dict[str, PythonMarker]:
    """Map the ledger symbols of one Python source to their deprecation markers.

    Symbols use the ledger spelling: ``Class.method`` for ``@deprecated``,
    ``function.parameter`` for ``@deprecated_parameter``, ``Class.attribute``
    for a ``deprecated_attribute`` alias and ``__module__`` for a module that
    calls ``deprecated_module(__name__, ...)``. The source is parsed, never
    imported.

    Args:
        source: Python source text or bytes.

    Returns:
        Ledger symbol to marker, for every statically recognizable marker.

    Raises:
        SyntaxError: If ``source`` is not valid Python.
    """
    markers: dict[str, PythonMarker] = {}

    def visit(node: ast.AST, parents: tuple[str, ...]) -> None:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            parents = (*parents, node.name)
            for decorator in node.decorator_list:
                helper = _helper_call(decorator)
                if helper == "deprecated":
                    markers.setdefault(".".join(parents), _marker(helper, decorator))
                elif helper == "deprecated_parameter":
                    parameter = _first_string(decorator)
                    if parameter is not None:
                        markers.setdefault(
                            ".".join((*parents, parameter)),
                            _marker(helper, decorator),
                        )
            if isinstance(node, ast.ClassDef):
                for statement in node.body:
                    if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                        continue
                    if _helper_call(statement.value) != "deprecated_attribute":
                        continue
                    targets = (
                        statement.targets
                        if isinstance(statement, ast.Assign)
                        else [statement.target]
                    )
                    for target in targets:
                        if isinstance(target, ast.Name):
                            markers.setdefault(
                                ".".join((*parents, target.id)),
                                _marker("deprecated_attribute", statement.value),
                            )
        for child in ast.iter_child_nodes(node):
            visit(child, parents)

    module = ast.parse(source)
    for statement in module.body:
        call = getattr(statement, "value", None)
        if (
            _helper_call(call) == "deprecated_module"
            and call.args
            and isinstance(call.args[0], ast.Name)
            and call.args[0].id == "__name__"
        ):
            markers.setdefault("__module__", _marker("deprecated_module", call))
    visit(module, ())
    return markers


def _python_markers(path: Path) -> set[str]:
    return {
        symbol
        for symbol, marker in python_deprecation_markers(path.read_bytes()).items()
        if marker.remove_in == REMOVAL_RELEASE
    }


def _has_marker(path: Path, symbol: str, source: str) -> bool:
    name = re.escape(symbol)
    if path.suffix == ".kt":
        # Keep the annotation attached to this declaration. Its arguments can
        # contain nested ReplaceWith calls and span several lines.
        return bool(
            re.search(
                rf"@Deprecated\s*\((?:(?!\b(?:fun|class|val|var)\b|@Deprecated)[\s\S])*?\)\s*"
                rf"(?:(?:public|internal|suspend|override|enum|data|open)\s+)*(?:fun|class|val|var)\s+{name}\b",
                source,
            )
        )
    if path.suffix in {".ts", ".js", ".swift"}:
        if path.suffix == ".swift":
            return bool(
                re.search(
                    rf"@available\([^)]*\bdeprecated\b[^)]*\)\s*(?:(?:public|open|static|final|override)\s+)*(?:class|struct|enum|func|var|let)\s+{name}\b",
                    source,
                )
            )
        return bool(
            re.search(
                rf"/\*\*(?:(?!\*/)[\s\S])*?@deprecated\b(?:(?!\*/)[\s\S])*?\*/\s*"
                rf"(?:(?:export|declare|class|function|interface|type|const|readonly)\s+)*{name}\b",
                source,
            )
        )
    if path.suffix == ".go":
        return bool(
            re.search(
                rf"(?m)^// Deprecated:[^\n]*(?:\n//[^\n]*)*\n(?:type|func|const|var) {name}\b",
                source,
            )
        )
    if path.name == "openapi.json":
        method, route = symbol.split(" ", 1)
        operation = json.loads(source)["paths"].get(route, {}).get(method.lower(), {})
        return any(
            key.lower() == "deprecation"
            for status, response in operation.get("responses", {}).items()
            if str(status).startswith("2")
            for key in response.get("headers", {})
        )
    if path.name.endswith(".schema.json"):
        return (
            json.loads(source).get("properties", {}).get(symbol, {}).get("deprecated")
            is True
        )
    return False


def _heading_anchor(text: str) -> str:
    # Mirror the default Python-Markdown ``toc`` slug used by the MkDocs site.
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "-", text)


def _migration_anchor_issue(root: Path, anchor: object) -> str | None:
    if not isinstance(anchor, str):
        return "invalid migration anchor"
    filename, _, fragment = anchor.partition("#")
    path = (root / filename).resolve()
    if (
        not fragment
        or path.suffix != ".md"
        or not path.is_relative_to(root)
        or not path.is_file()
    ):
        return "invalid migration anchor"
    anchors = set()
    fenced = False
    for line in path.read_text().splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        heading = None if fenced else re.match(r"#{1,6}\s+(.+?)(?:\s+#+)?\s*$", line)
        if heading is None:
            continue
        title = heading.group(1)
        explicit = re.search(r"\{[^}]*#([\w-]+)[^}]*\}\s*$", title)
        if explicit:
            anchors.add(explicit.group(1))
            title = title[: explicit.start()]
        anchors.add(_heading_anchor(title))
    if fragment not in anchors:
        return "missing migration anchor"
    return None


def validate(root: Path) -> list[str]:
    """Return all missing markers, invalid entries and unlisted Python removals."""
    root = root.resolve()
    rows = json.loads((root / LEDGER).read_text())
    if not isinstance(rows, list) or not rows:
        return ["invalid removals ledger"]
    issues = []
    ids = set()
    listed = set()
    python = {
        p.relative_to(root).as_posix(): marks
        for p in (root / "openmed").rglob("*.py")
        if (marks := _python_markers(p))
    }
    for row in rows:
        if not isinstance(row, dict) or not all(
            row.get(k)
            for k in (
                "id",
                "surfaces",
                "symbols",
                "replacement",
                "status",
                "migration_anchor",
            )
        ):
            issues.append("missing ledger fields")
            continue
        key = row["id"]
        if key in ids or row["status"] not in STATUSES:
            issues.append(f"{key}: duplicate id or invalid status")
        ids.add(key)
        if "since" in row and not (
            isinstance(row["since"], str) and row["since"].strip()
        ):
            issues.append(f"{key}: invalid since version")
        if row.get("remove_in", REMOVAL_RELEASE) != REMOVAL_RELEASE:
            issues.append(f"{key}: remove_in must be {REMOVAL_RELEASE}")
        anchor_issue = _migration_anchor_issue(root, row["migration_anchor"])
        if anchor_issue:
            issues.append(f"{key}: {anchor_issue}")
        if not isinstance(row["symbols"], dict):
            issues.append(f"{key}: invalid symbols")
            continue
        for filename, symbols in row["symbols"].items():
            if row["status"] == "removed":
                if not isinstance(symbols, list) or not symbols:
                    issues.append(f"{key}: invalid source or symbols")
                    continue
                listed.update((filename, symbol) for symbol in symbols)
                continue
            path = (root / filename).resolve()
            if (
                not path.is_relative_to(root)
                or not path.is_file()
                or not isinstance(symbols, list)
                or not symbols
            ):
                issues.append(f"{key}: invalid source or symbols")
                continue
            source = path.read_text()
            for symbol in symbols:
                listed.add((filename, symbol))
                if row["status"] == "deprecated":
                    found = (
                        symbol in python.get(filename, set())
                        if path.suffix == ".py"
                        else _has_marker(path, symbol, source)
                    )
                    if not found:
                        issues.append(
                            f"{key}: missing deprecation marker for {filename}#{symbol}"
                        )
    for filename, symbols in python.items():
        for symbol in sorted(symbols):
            if (filename, symbol) not in listed:
                issues.append(f"unlisted 5.0 removal: {filename}#{symbol}")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    issues = validate(parser.parse_args().root)
    for issue in issues:
        print(issue)
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
