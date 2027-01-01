"""Require a released deprecation before a breaking major SDK change.

A removed or narrowed Python symbol is announced when a stable release of the
previous major either decorated it with ``@deprecated(remove_in=...)`` or warned
through one of the ``openmed.utils.deprecation`` helpers:

* ``deprecated_parameter`` for a removed parameter, and on a class or its
  ``__init__`` also for the attribute that stores that constructor field,
* ``deprecated_attribute`` for a removed class attribute alias,
* ``deprecated_module`` for every name of a removed module.

A helper marker counts only when the same release also listed that surface as
``deprecated`` in its removals ledger (``docs/migration/<major>.0-removals.json``)
and the marker's ``remove_in`` has arrived. A ledger entry without a released
runtime warning never counts.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

if __package__:
    from . import api_surface_diff as api
    from . import check_removals_ledger as ledger_check
else:
    import api_surface_diff as api
    import check_removals_ledger as ledger_check

_REMOVED_PARAMETER = re.compile(r"parameter '([A-Za-z_][A-Za-z0-9_]*)' was removed")


def _version(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){1,2}", value
    ):
        raise ValueError("invalid release version")
    numbers = [int(part) for part in value.split(".")]
    return (*numbers, *([0] * (3 - len(numbers))))


def previous_tags(repo: Path, major: int) -> list[str]:
    """Find stable SDK releases of the previous major, newest first."""
    tags = subprocess.check_output(
        ["git", "-C", str(repo), "tag", "--list", f"v{major - 1}.*"], text=True
    )
    stable = [
        tag
        for tag in tags.splitlines()
        if re.fullmatch(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", tag)
    ]
    if not stable:
        raise ValueError("previous_major_tags_missing")
    return sorted(stable, key=lambda tag: _version(tag[1:]), reverse=True)


class _Release:
    """Surface, helper markers and ledger of one stable tag, read lazily."""

    def __init__(self, repo: Path, tag: str, major: int) -> None:
        self.repo = repo
        self.tag = tag
        self.major = major
        self.version = _version(tag[1:])
        sources = api._sources_from_ref(repo.resolve(), tag, "openmed")
        self.surface = api.extract_surface_from_sources(sources, "openmed")
        self.sources = {path.as_posix(): source for path, source in sources.items()}
        self.paths = {api._module_name(path): path.as_posix() for path in sources}
        self._markers: dict[str, dict[str, ledger_check.PythonMarker]] = {}
        self._ledger: frozenset[tuple[str, str]] | None = None

    def markers(self, path: str) -> dict[str, ledger_check.PythonMarker]:
        if path not in self._markers:
            try:
                found = ledger_check.python_deprecation_markers(self.sources[path])
            except SyntaxError:
                found = {}
            self._markers[path] = found
        return self._markers[path]

    def ledger(self) -> frozenset[tuple[str, str]]:
        """Return ``(file, symbol)`` pairs the tag's ledger lists as deprecated."""
        if self._ledger is None:
            listed: set[tuple[str, str]] = set()
            try:
                raw = subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(self.repo),
                        "show",
                        f"{self.tag}:docs/migration/{self.major}.0-removals.json",
                    ],
                    stderr=subprocess.DEVNULL,
                )
                rows = json.loads(raw)
            except (subprocess.CalledProcessError, ValueError):
                rows = []
            for row in rows if isinstance(rows, list) else ():
                if not isinstance(row, dict) or row.get("status") != "deprecated":
                    continue
                symbols = row.get("symbols")
                if not isinstance(symbols, dict):
                    continue
                for filename, names in symbols.items():
                    if isinstance(names, list):
                        listed.update(
                            (filename, name) for name in names if isinstance(name, str)
                        )
            self._ledger = frozenset(listed)
        return self._ledger

    def announced(self, module: str, symbol: str, helper: str, target: tuple) -> bool:
        """Report whether this release warned about ``symbol`` through ``helper``."""
        path = self.paths.get(module)
        if path is None or (path, symbol) not in self.ledger():
            return False
        marker = self.markers(path).get(symbol)
        if marker is None or marker.helper != helper or not marker.remove_in:
            return False
        try:
            return _version(marker.remove_in) <= target and (
                not marker.since or _version(marker.since) <= self.version
            )
        except ValueError:
            return False

    def definition(self, symbol: api.Symbol) -> tuple[str, str]:
        """Return the module and qualified name that define ``symbol``."""
        seen = {symbol.name}
        while symbol.source_target in self.surface and symbol.source_target not in seen:
            seen.add(symbol.source_target)
            symbol = self.surface[symbol.source_target]
        if symbol.source_target is None:
            return symbol.module, symbol.qualname
        parts = symbol.source_target.split(".")
        for index in range(len(parts) - 1, 0, -1):
            module = ".".join(parts[:index])
            if module in self.paths:
                return module, ".".join(parts[index:])
        return symbol.module, symbol.qualname


def _constructor_field_announced(
    release: _Release, module: str, qualname: str, target: tuple
) -> bool:
    """Accept a deprecated constructor parameter for the attribute it stores.

    A dataclass field, or an attribute ``__init__`` stores under the parameter's
    name, is the same contract as the parameter. The release must have warned
    about that parameter with ``deprecated_parameter`` on the class or on its
    ``__init__``.
    """
    owner, attribute = qualname.rsplit(".", 1)
    symbol = release.surface.get(f"{module}.{owner}")
    if symbol is None or symbol.kind != "class":
        return False
    return any(
        release.announced(
            module, f"{owner}{suffix}.{attribute}", "deprecated_parameter", target
        )
        for suffix in ("", ".__init__")
    )


def _helper_announced(release: _Release, change: api.Change, target: tuple) -> bool:
    symbol = release.surface.get(change.symbol)
    if symbol is None:
        return False
    if release.announced(symbol.module, "__module__", "deprecated_module", target):
        return True
    module, qualname = release.definition(symbol)
    if change.change in {"removed", "renamed"}:
        if "." not in qualname:
            return False
        if release.announced(module, qualname, "deprecated_attribute", target):
            return True
        return change.change == "removed" and _constructor_field_announced(
            release, module, qualname, target
        )
    if change.change != "signature-narrowed" or not change.details:
        return False
    owners = (
        (qualname, f"{qualname}.__init__") if symbol.kind == "class" else (qualname,)
    )
    for reason in change.details:
        removed = _REMOVED_PARAMETER.fullmatch(reason)
        if removed is None or not any(
            release.announced(
                module, f"{owner}.{removed[1]}", "deprecated_parameter", target
            )
            for owner in owners
        ):
            return False
    return True


def _decorator_announced(release: _Release, name: str, target: tuple) -> bool:
    symbol = release.surface.get(name)
    if not symbol or not symbol.deprecated or not symbol.remove_in:
        return False
    try:
        due = _version(symbol.remove_in) <= target
        announced = not symbol.since or _version(symbol.since) <= release.version
    except ValueError:
        return False
    return due and announced


def python_violations(
    repo: Path, candidate: str, target: tuple, tags: list[str]
) -> list[str]:
    """Compare Python symbols with the latest tag and search released warnings."""
    baseline = _Release(repo, tags[0], target[0])
    after = api.extract_surface(repo, candidate, "openmed")
    pending: dict[str, list[api.Change]] = {}
    for change in api.diff_surfaces(baseline.surface, after).breaking:
        pending.setdefault(change.symbol, []).append(change)
    for tag in tags:
        if not pending:
            break
        release = baseline if tag == tags[0] else _Release(repo, tag, target[0])
        for name, changes in tuple(pending.items()):
            symbol = release.surface.get(name)
            # A class notice covers members only if their owner disappears.
            # Preserve any more specific removal date on a member.
            owner = name.rpartition(".")[0]
            parent = release.surface.get(owner)
            class_notice = (
                symbol is not None
                and not symbol.deprecated
                and parent is not None
                and parent.kind == "class"
                and owner not in after
                and _decorator_announced(release, owner, target)
            )
            if (
                class_notice
                or _decorator_announced(release, name, target)
                or all(_helper_announced(release, change, target) for change in changes)
            ):
                del pending[name]
    return sorted(pending)


def _openapi_surface(repo: Path, ref: str) -> dict[tuple[str, ...], bool]:
    raw = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{ref}:docs/api/openapi.json"]
    )
    document = json.loads(raw)
    if not isinstance(document.get("paths"), dict):
        raise ValueError("invalid OpenAPI paths")
    surface = {}

    def resolve(node, seen):
        if not isinstance(node, dict):
            raise ValueError("invalid OpenAPI object")
        while "$ref" in node:
            pointer = node["$ref"]
            if not isinstance(pointer, str) or not pointer.startswith("#/"):
                raise ValueError("local OpenAPI references required")
            if pointer in seen:
                return {}, seen
            seen = seen | {pointer}
            obj = document
            for segment in pointer[2:].split("/"):
                obj = obj[segment.replace("~1", "/").replace("~0", "~")]
            node = {**obj, **{k: v for k, v in node.items() if k != "$ref"}}
        return node, seen

    def properties(schema, prefix, seen=frozenset()):
        if isinstance(schema, bool):
            return
        schema, seen = resolve(schema, seen)
        for name, field in schema.get("properties", {}).items():
            key = (*prefix, name)
            obj, _ = resolve(field, seen) if not isinstance(field, bool) else ({}, seen)
            surface[key] = surface.get(key, True) and obj.get("deprecated") is True
            properties(field, key, seen)
        if "items" in schema:
            properties(schema["items"], (*prefix, "[]"), seen)
        for kind in ("allOf", "anyOf", "oneOf"):
            for part in schema.get(kind, []):
                properties(part, prefix, seen)

    for name, schema in document.get("components", {}).get("schemas", {}).items():
        properties(schema, ("schema", name))
    for path, raw_item in document["paths"].items():
        item, _ = resolve(raw_item, frozenset())
        for method in (
            "get",
            "put",
            "post",
            "delete",
            "patch",
            "options",
            "head",
            "trace",
        ):
            if method not in item:
                continue
            operation = item[method]
            key = ("operation", method.upper(), path)
            surface[key] = operation.get("deprecated") is True
            bodies = [
                ("response " + code, response)
                for code, response in operation.get("responses", {}).items()
            ]
            if "requestBody" in operation:
                bodies.append(("request", operation["requestBody"]))
            for side, body in bodies:
                obj, _ = resolve(body, frozenset())
                for media, content in obj.get("content", {}).items():
                    properties(content.get("schema", {}), (*key, side, media))
    return surface


def openapi_violations(repo: Path, candidate: str, tags: list[str]) -> list[str]:
    """Find removed operations and properties lacking a released warning."""
    baseline = _openapi_surface(repo, tags[0])
    current = _openapi_surface(repo, candidate)
    missing = baseline.keys() - current.keys()
    # Removing an operation or parent property removes its subtree. Require
    # the notice on the outermost removed contract.
    pending = {
        key
        for key in missing
        if not any(key[:i] in missing for i in range(1, len(key)))
    }
    for tag in tags:
        if not pending:
            break
        if tag == tags[0]:
            old = baseline
        else:
            files = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(repo),
                    "ls-tree",
                    "--name-only",
                    tag,
                    "--",
                    "docs/api/openapi.json",
                ]
            )
            if not files:
                continue
            old = _openapi_surface(repo, tag)
        pending.difference_update(key for key in tuple(pending) if old.get(key) is True)
    return ["REST " + " ".join(key) for key in sorted(pending)]


def run_gate(repo: Path, version: str, candidate: str) -> list[str]:
    """Return breaking symbols lacking a timely deprecation in a released tag."""
    target = _version(version)
    if target[1:] != (0, 0) or target[0] == 0:
        return []
    tags = previous_tags(repo, target[0])
    sha = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{candidate}^{{commit}}",
        ],
        text=True,
    ).strip()
    return python_violations(repo, sha, target, tags) + openapi_violations(
        repo, sha, tags
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--candidate", default="HEAD")
    args = parser.parse_args(argv)
    try:
        violations = run_gate(Path.cwd(), args.version, args.candidate)
    except (ValueError, subprocess.CalledProcessError, api.ApiSurfaceError) as exc:
        print(f"Cannot check released deprecations: {exc}", file=sys.stderr)
        return 2
    for name in violations:
        print(f"Missing released deprecation: {name}")
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
