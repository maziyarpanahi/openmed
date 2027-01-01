#!/usr/bin/env python3
"""Compare the REST OpenAPI document with the latest 4.3 release tag.

``openmed.service.api_compatibility`` compares the committed
``docs/api/openapi.json`` with the live schema at the same commit, so a pull
request can change both and pass. ``deprecation_gate.py`` catches removed
operations and properties that lacked a released deprecation, but not type or
enum changes. This script reads ``docs/api/openapi.json`` at a base Git ref (by
default the newest ``v4.3.*`` release tag) and at the candidate (the working
tree by default) and classifies every incompatible change:

* removed paths and operations;
* removed or newly required request parameters, bodies and body fields, and
  request content types that are no longer accepted;
* request values that accept fewer JSON types or enumerated values, or have a
  tighter length, range, pattern or format, and request objects that start
  rejecting unknown properties;
* removed success responses, response content types and response fields, and
  response values that may carry a JSON type they did not carry before.

Each break is reported with a controlled code, the operation
(``METHOD /path``) and a JSON Pointer under ``/paths`` that follows ``$ref``
targets as if they were inlined, so renaming a component is not a break.
Parameters are addressed as ``parameters/<in>/<name>`` because their list
order is not part of the contract. Reports never contain example, default,
enum or constant values, descriptions or any other document text.

Breaks fail the check unless ``scripts/release/openapi_break_allowlist.json``
has an entry with the same operation and pointer that names the issue and the
``docs/migration/4.3-to-5.0.md`` section explaining it. An entry that matches
no break also fails, so the allowlist cannot drift from the contract. Like
``schema_release_diff.py`` the script reads files straight from Git, never
imports the package and makes no network call.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
WORKTREE_REF = "WORKTREE"
DEFAULT_DOCUMENT = "docs/api/openapi.json"
DEFAULT_ALLOWLIST = Path(__file__).with_name("openapi_break_allowlist.json")
# The 5.x REST contract is held to the last 4.x line.
DEFAULT_BASE_SERIES = "4.3"
MIGRATION_GUIDE = "docs/migration/4.3-to-5.0.md"
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAK_CODES: dict[str, str] = {
    "path_removed": "the path and every operation on it are gone",
    "operation_removed": "the path remains but this HTTP method is gone",
    "request_body_removed": "the operation no longer accepts a request body",
    "request_body_required": "a request body is now required",
    "request_media_type_removed": "a request content type is no longer accepted",
    "request_parameter_removed": "a path, query, header or cookie parameter is gone",
    "request_parameter_required": "a parameter is now required",
    "request_field_removed": "a request body property is gone",
    "request_field_required": "a request body property is now required",
    "type_narrowed": "a request value accepts fewer JSON types",
    "enum_narrowed": "a request value accepts fewer enumerated values",
    "constraint_narrowed": "a request value has a tighter length, range, "
    "pattern or format",
    "additional_properties_closed": "a request object now rejects unknown properties",
    "response_removed": "a documented success response status is gone",
    "response_media_type_removed": "a response content type is gone",
    "response_field_removed": "a response property is gone",
    "type_changed": "a response value may carry a JSON type it did not carry before",
}

_REQUEST = "request"
_RESPONSE = "response"
_MAX_DEPTH = 64
_SERIES_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_STABLE_TAG_RE = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_ENTRY_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")
_OPERATION_RE = re.compile(
    r"(" + "|".join(method.upper() for method in HTTP_METHODS) + r") (/\S*)"
)
_ENTRY_KEYS = frozenset({"id", "operation", "pointer", "issue", "migration_anchor"})
_LOWER_BOUNDS = (
    "minLength",
    "minItems",
    "minProperties",
    "minimum",
    "exclusiveMinimum",
)
_UPPER_BOUNDS = (
    "maxLength",
    "maxItems",
    "maxProperties",
    "maximum",
    "exclusiveMaximum",
)
_EXACT_CONSTRAINTS = ("pattern", "format", "multipleOf")


class OpenApiDiffError(RuntimeError):
    """Raised when a ref, the OpenAPI document or the allowlist cannot be read."""


@dataclass(frozen=True)
class Break:
    """One incompatible change between the base and candidate documents.

    Attributes:
        code: Controlled change code, one of :data:`BREAK_CODES`.
        operation: Affected operation as ``METHOD /path``.
        pointer: JSON Pointer of the changed location under ``/paths``, with
            ``$ref`` targets inlined.
        allowed_by: Id of the allowlist entry that accepts the break, if any.
    """

    code: str
    operation: str
    pointer: str
    allowed_by: str | None = None

    @property
    def failing(self) -> bool:
        """Return whether this break fails the gate."""

        return self.allowed_by is None

    def to_dict(self) -> dict[str, Any]:
        """Return the break as a JSON-ready mapping."""

        return {
            "code": self.code,
            "operation": self.operation,
            "pointer": self.pointer,
            "allowed_by": self.allowed_by,
        }


@dataclass(frozen=True)
class AllowlistEntry:
    """A reviewed REST break that may ship.

    Attributes:
        id: Stable identifier of the entry.
        operation: Operation the break affects, as ``METHOD /path``.
        pointer: JSON Pointer of the break as this script reports it.
        issue: GitHub issue that ships the break.
        migration_anchor: Link to the migration-guide section explaining it.
    """

    id: str
    operation: str
    pointer: str
    issue: int
    migration_anchor: str

    def to_dict(self) -> dict[str, Any]:
        """Return the entry as a JSON-ready mapping."""

        return {
            "id": self.id,
            "operation": self.operation,
            "pointer": self.pointer,
            "issue": self.issue,
            "migration_anchor": self.migration_anchor,
        }


@dataclass(frozen=True)
class OpenApiReleaseDiff:
    """Comparison of the REST contract between two refs.

    Attributes:
        base_ref: Base ref, normally the latest 4.3 release tag.
        head_ref: Candidate ref or ``WORKTREE``.
        document: Repository-relative path of the OpenAPI document.
        base_operations: Number of operations at the base ref.
        head_operations: Number of operations at the candidate ref.
        breaks: Every break found, sorted by operation, pointer and code.
        stale_allowlist: Allowlist entries that matched no break.
    """

    base_ref: str
    head_ref: str
    document: str
    base_operations: int
    head_operations: int
    breaks: tuple[Break, ...]
    stale_allowlist: tuple[AllowlistEntry, ...] = ()

    @property
    def failing(self) -> tuple[Break, ...]:
        """Return the breaks no allowlist entry accepts."""

        return tuple(item for item in self.breaks if item.failing)

    @property
    def allowed(self) -> tuple[Break, ...]:
        """Return the breaks accepted by the allowlist."""

        return tuple(item for item in self.breaks if not item.failing)

    @property
    def passed(self) -> bool:
        """Return whether the gate passes."""

        return not self.failing and not self.stale_allowlist

    def to_dict(self) -> dict[str, Any]:
        """Return the stable machine-readable report."""

        codes = Counter(item.code for item in self.breaks)
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "passed" if self.passed else "failed",
            "passed": self.passed,
            "base_ref": self.base_ref,
            "head_ref": self.head_ref,
            "document": self.document,
            "summary": {
                "base_operations": self.base_operations,
                "head_operations": self.head_operations,
                "breaks": len(self.breaks),
                "allowed": len(self.allowed),
                "failing": len(self.failing),
                "stale_allowlist": len(self.stale_allowlist),
                "codes": {code: codes[code] for code in sorted(codes)},
            },
            "breaks": [item.to_dict() for item in self.breaks],
            "stale_allowlist": [entry.to_dict() for entry in self.stale_allowlist],
        }


@dataclass(frozen=True)
class _Shape:
    """The parts of one resolved schema that the comparison reads."""

    types: frozenset[str] | None
    values: frozenset[str] | None
    properties: Mapping[str, Any] = field(default_factory=dict)
    required: frozenset[str] = frozenset()
    additional: Any = True
    items: Any = None
    constraints: Mapping[str, Any] = field(default_factory=dict)
    refs: frozenset[str] = frozenset()
    descend: bool = True


def _run_git(repo_root: Path, args: Sequence[str]) -> bytes:
    command = ["git", "-C", str(repo_root), *args]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        raise OpenApiDiffError(f"git {args[0]} failed with exit {result.returncode}")
    return result.stdout


def latest_series_tag(repo_root: Path, series: str = DEFAULT_BASE_SERIES) -> str | None:
    """Return the newest stable ``v<series>.<patch>`` tag, or ``None``.

    Pre-release tags such as ``v4.3.1-rc1`` and other lines such as
    ``v4.30.0`` never match. The tag does not need to be reachable from
    ``HEAD``: a 4.3 patch on the maintenance branch still binds 5.x.

    Args:
        repo_root: Git repository root.
        series: Release line as ``MAJOR.MINOR``.

    Returns:
        The tag name, or ``None`` when the line has no stable tag yet.

    Raises:
        OpenApiDiffError: When ``series`` is not ``MAJOR.MINOR`` or the tags
            cannot be listed.
    """

    if not _SERIES_RE.fullmatch(series):
        raise OpenApiDiffError("base series must look like MAJOR.MINOR")
    listing = _run_git(repo_root, ["tag", "--list", f"v{series}.*"])
    candidates: list[tuple[int, str]] = []
    for line in listing.decode("utf-8", errors="replace").splitlines():
        match = _STABLE_TAG_RE.fullmatch(line.strip())
        if match and f"{match[1]}.{match[2]}" == series:
            candidates.append((int(match[3]), match[0]))
    return max(candidates)[1] if candidates else None


def load_document(
    repo_root: Path, ref: str, document: str = DEFAULT_DOCUMENT
) -> Mapping[str, Any]:
    """Read the OpenAPI document at ``ref``.

    Args:
        repo_root: Git repository root.
        ref: Git ref, or ``WORKTREE`` for the file on disk.
        document: Repository-relative path of the document.

    Returns:
        The parsed document.

    Raises:
        OpenApiDiffError: When the file is missing at ``ref`` or is not an
            OpenAPI object with a ``paths`` object.
    """

    if ref == WORKTREE_REF:
        try:
            raw = (repo_root / document).read_bytes()
        except OSError:
            raise OpenApiDiffError(f"{document} is missing from the worktree") from None
    else:
        try:
            raw = _run_git(repo_root, ["show", f"{ref}:{document}"])
        except OpenApiDiffError:
            raise OpenApiDiffError(f"{document} could not be read at {ref}") from None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise OpenApiDiffError(f"{document} at {ref} is not valid JSON") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("paths"), dict):
        raise OpenApiDiffError(f"{document} at {ref} has no paths object")
    return payload


def _escape(part: str) -> str:
    return part.replace("~", "~0").replace("/", "~1")


def _join(pointer: str, *parts: str) -> str:
    return pointer + "".join(f"/{_escape(str(part))}" for part in parts)


def _resolve(
    document: Mapping[str, Any], node: Any, refs: frozenset[str] = frozenset()
) -> tuple[Any, frozenset[str]]:
    """Follow local ``$ref`` links, keeping sibling keywords."""

    seen = refs
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        pointer = node["$ref"]
        if not pointer.startswith("#/"):
            raise OpenApiDiffError("only local $ref targets are supported")
        if pointer in seen:
            return {}, seen
        seen = seen | {pointer}
        target: Any = document
        for token in pointer[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise OpenApiDiffError("a $ref target is missing from the document")
            target = target[token]
        siblings = {key: value for key, value in node.items() if key != "$ref"}
        node = {**target, **siblings} if isinstance(target, Mapping) else target
    return node, seen


def _types(value: Any) -> frozenset[str] | None:
    if isinstance(value, str):
        types = {value}
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        types = set(value)
    else:
        return None
    if "number" in types:
        types.add("integer")
    return frozenset(types)


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _values(node: Mapping[str, Any]) -> frozenset[str] | None:
    if "const" in node:
        raw = [node["const"]]
    elif isinstance(node.get("enum"), list):
        raw = node["enum"]
    else:
        return None
    return frozenset(json.dumps(value, sort_keys=True) for value in raw)


def _shape(
    document: Mapping[str, Any],
    node: Any,
    refs: frozenset[str] = frozenset(),
    depth: int = 0,
) -> _Shape:
    """Reduce a schema to its types, values, fields and constraints.

    ``allOf`` members are merged. A nullable union (one non-null ``anyOf`` or
    ``oneOf`` branch) is unwrapped so the comparison sees through
    ``Optional`` fields. Other unions compare JSON types and values only.
    """

    node, refs = _resolve(document, node, refs)
    if node is True or node == {} or not isinstance(node, Mapping):
        nothing = node is False
        return _Shape(
            types=frozenset() if nothing else None,
            values=frozenset() if nothing else None,
            refs=refs,
        )
    properties = node.get("properties")
    properties = dict(properties) if isinstance(properties, Mapping) else {}
    required = node.get("required")
    required_names = (
        frozenset(name for name in required if isinstance(name, str))
        if isinstance(required, list)
        else frozenset()
    )
    types = _types(node.get("type"))
    if types is not None and node.get("nullable") is True:
        types = types | {"null"}
    shape = _Shape(
        types=types,
        values=_values(node),
        properties=properties,
        required=required_names,
        additional=node.get("additionalProperties", True),
        items=node.get("items"),
        constraints={key: node[key] for key in _constraint_keys() if key in node},
        refs=refs,
    )
    if depth > _MAX_DEPTH:
        return replace(shape, descend=False)
    members = node.get("allOf")
    if isinstance(members, list):
        for member in members:
            shape = _merge(shape, _shape(document, member, refs, depth + 1))
    for keyword in ("anyOf", "oneOf"):
        branches = node.get(keyword)
        if isinstance(branches, list) and branches:
            shape = _merge(shape, _union(document, branches, refs, depth + 1))
    return _infer_types(shape)


def _constraint_keys() -> tuple[str, ...]:
    return (*_LOWER_BOUNDS, *_UPPER_BOUNDS, *_EXACT_CONSTRAINTS, "uniqueItems")


def _union(
    document: Mapping[str, Any],
    branches: Sequence[Any],
    refs: frozenset[str],
    depth: int,
) -> _Shape:
    shapes = [_shape(document, branch, refs, depth) for branch in branches]
    null = frozenset({"null"})
    concrete = [item for item in shapes if item.types != null]
    nullable = len(concrete) < len(shapes)
    if len(concrete) == 1:
        only = concrete[0]
        types = only.types
        if nullable and types is not None:
            types = types | null
        return replace(only, types=types)
    types: frozenset[str] | None = frozenset()
    values: frozenset[str] | None = frozenset()
    for item in shapes:
        types = None if types is None or item.types is None else types | item.types
    for item in concrete:
        values = None if values is None or item.values is None else values | item.values
    return _Shape(types=types, values=values, refs=refs, descend=False)


def _merge(first: _Shape, second: _Shape) -> _Shape:
    """Combine two schemas that both apply, as ``allOf`` does."""

    if first.types is None:
        types = second.types
    elif second.types is None:
        types = first.types
    else:
        types = first.types & second.types
    if first.values is None:
        values = second.values
    elif second.values is None:
        values = first.values
    else:
        values = first.values & second.values
    if first.additional is False or second.additional is False:
        additional: Any = False
    elif isinstance(first.additional, Mapping):
        additional = first.additional
    else:
        additional = second.additional
    return _Shape(
        types=types,
        values=values,
        properties={**second.properties, **first.properties},
        required=first.required | second.required,
        additional=additional,
        items=first.items if first.items is not None else second.items,
        constraints={**second.constraints, **first.constraints},
        refs=first.refs | second.refs,
        descend=first.descend and second.descend,
    )


def _infer_types(shape: _Shape) -> _Shape:
    if shape.types is not None:
        return shape
    if shape.properties or isinstance(shape.additional, Mapping):
        return replace(shape, types=frozenset({"object"}))
    if shape.items is not None:
        return replace(shape, types=frozenset({"array"}))
    if shape.values:
        return replace(
            shape,
            types=_types(sorted({_json_type(json.loads(v)) for v in shape.values})),
        )
    return shape


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


class _Comparer:
    """Walk one operation in both documents and collect its breaks."""

    def __init__(
        self,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        operation: str,
        found: list[Break],
    ) -> None:
        self.before = before
        self.after = after
        self.operation = operation
        self.found = found

    def add(self, code: str, pointer: str) -> None:
        self.found.append(Break(code, self.operation, pointer))

    def schema(
        self,
        old: Any,
        new: Any,
        pointer: str,
        direction: str,
        seen: frozenset[tuple[frozenset[str], frozenset[str]]] = frozenset(),
        depth: int = 0,
    ) -> None:
        if depth > _MAX_DEPTH:
            return
        before = _shape(self.before, old)
        after = _shape(self.after, new)
        key = (before.refs, after.refs)
        if (before.refs or after.refs) and key in seen:
            return
        seen = seen | {key}
        disjoint = self._types(before, after, pointer, direction)
        if direction == _REQUEST:
            self._request_values(before, after, pointer)
        if disjoint or not (before.descend and after.descend):
            return
        removed = (
            "request_field_removed"
            if direction == _REQUEST
            else "response_field_removed"
        )
        for name in sorted(set(before.properties) - set(after.properties)):
            self.add(removed, _join(pointer, "properties", name))
        if direction == _REQUEST:
            for name in sorted(after.required - before.required):
                self.add("request_field_required", _join(pointer, "properties", name))
            if after.additional is False and before.additional is not False:
                self.add(
                    "additional_properties_closed",
                    _join(pointer, "additionalProperties"),
                )
        for name in sorted(set(before.properties) & set(after.properties)):
            self.schema(
                before.properties[name],
                after.properties[name],
                _join(pointer, "properties", name),
                direction,
                seen,
                depth + 1,
            )
        if isinstance(before.additional, Mapping) and isinstance(
            after.additional, Mapping
        ):
            self.schema(
                before.additional,
                after.additional,
                _join(pointer, "additionalProperties"),
                direction,
                seen,
                depth + 1,
            )
        if before.items is not None and after.items is not None:
            self.schema(
                before.items,
                after.items,
                _join(pointer, "items"),
                direction,
                seen,
                depth + 1,
            )

    def _types(
        self, before: _Shape, after: _Shape, pointer: str, direction: str
    ) -> bool:
        """Report a type break; return whether the two types share nothing."""

        if direction == _REQUEST:
            narrowed = after.types is not None and (
                before.types is None or not before.types <= after.types
            )
            if narrowed:
                self.add("type_narrowed", pointer)
        else:
            changed = before.types is not None and (
                after.types is None or not after.types <= before.types
            )
            if changed:
                self.add("type_changed", pointer)
        if before.types is None or after.types is None:
            return False
        null = frozenset({"null"})
        return not ((before.types - null) & (after.types - null))

    def _request_values(self, before: _Shape, after: _Shape, pointer: str) -> None:
        if after.values is not None and (
            before.values is None or not before.values <= after.values
        ):
            self.add("enum_narrowed", pointer)
        old = before.constraints
        new = after.constraints
        narrowed = False
        for keyword in _LOWER_BOUNDS:
            value = _number(new.get(keyword))
            if value is not None:
                previous = _number(old.get(keyword))
                narrowed |= previous is None or value > previous
        for keyword in _UPPER_BOUNDS:
            value = _number(new.get(keyword))
            if value is not None:
                previous = _number(old.get(keyword))
                narrowed |= previous is None or value < previous
        for keyword in _EXACT_CONSTRAINTS:
            if keyword in new and old.get(keyword, object()) != new[keyword]:
                narrowed = True
        if new.get("uniqueItems") is True and old.get("uniqueItems") is not True:
            narrowed = True
        if narrowed:
            self.add("constraint_narrowed", pointer)

    def operation_pair(
        self,
        old_item: Mapping[str, Any],
        new_item: Mapping[str, Any],
        method: str,
        pointer: str,
    ) -> None:
        old_op, _ = _resolve(self.before, old_item[method])
        new_op, _ = _resolve(self.after, new_item[method])
        if not isinstance(old_op, Mapping) or not isinstance(new_op, Mapping):
            raise OpenApiDiffError(f"{self.operation} is not an operation object")
        self._parameters(old_item, old_op, new_item, new_op, pointer)
        self._request_body(old_op, new_op, pointer)
        self._responses(old_op, new_op, pointer)

    def _parameters(
        self,
        old_item: Mapping[str, Any],
        old_op: Mapping[str, Any],
        new_item: Mapping[str, Any],
        new_op: Mapping[str, Any],
        pointer: str,
    ) -> None:
        old = _parameters(self.before, old_item, old_op)
        new = _parameters(self.after, new_item, new_op)
        for key in sorted(set(old) | set(new)):
            location = _join(pointer, "parameters", *key)
            if key not in new:
                self.add("request_parameter_removed", location)
                continue
            if new[key].get("required") is True and (
                key not in old or old[key].get("required") is not True
            ):
                self.add("request_parameter_required", location)
            if key in old and "schema" in old[key] and "schema" in new[key]:
                self.schema(
                    old[key]["schema"],
                    new[key]["schema"],
                    _join(location, "schema"),
                    _REQUEST,
                )

    def _request_body(
        self, old_op: Mapping[str, Any], new_op: Mapping[str, Any], pointer: str
    ) -> None:
        location = _join(pointer, "requestBody")
        old, _ = _resolve(self.before, old_op.get("requestBody"))
        new, _ = _resolve(self.after, new_op.get("requestBody"))
        old = old if isinstance(old, Mapping) else None
        new = new if isinstance(new, Mapping) else None
        if old is not None and new is None:
            self.add("request_body_removed", location)
            return
        if (
            new is not None
            and new.get("required") is True
            and (old is None or old.get("required") is not True)
        ):
            self.add("request_body_required", location)
        if old is None or new is None:
            return
        self._content(old, new, location, _REQUEST)

    def _responses(
        self, old_op: Mapping[str, Any], new_op: Mapping[str, Any], pointer: str
    ) -> None:
        old = old_op.get("responses")
        new = new_op.get("responses")
        old = old if isinstance(old, Mapping) else {}
        new = new if isinstance(new, Mapping) else {}
        for status in sorted(old, key=str):
            location = _join(pointer, "responses", str(status))
            if status not in new:
                if str(status).startswith("2"):
                    self.add("response_removed", location)
                continue
            old_response, _ = _resolve(self.before, old[status])
            new_response, _ = _resolve(self.after, new[status])
            if isinstance(old_response, Mapping) and isinstance(new_response, Mapping):
                self._content(old_response, new_response, location, _RESPONSE)

    def _content(
        self,
        old: Mapping[str, Any],
        new: Mapping[str, Any],
        pointer: str,
        direction: str,
    ) -> None:
        old_content = old.get("content")
        new_content = new.get("content")
        old_content = old_content if isinstance(old_content, Mapping) else {}
        new_content = new_content if isinstance(new_content, Mapping) else {}
        removed = (
            "request_media_type_removed"
            if direction == _REQUEST
            else "response_media_type_removed"
        )
        for media_type in sorted(old_content):
            location = _join(pointer, "content", media_type)
            if media_type not in new_content:
                self.add(removed, location)
                continue
            old_media = old_content[media_type]
            new_media = new_content[media_type]
            if (
                isinstance(old_media, Mapping)
                and isinstance(new_media, Mapping)
                and "schema" in old_media
                and "schema" in new_media
            ):
                self.schema(
                    old_media["schema"],
                    new_media["schema"],
                    _join(location, "schema"),
                    direction,
                )


def _parameters(
    document: Mapping[str, Any],
    path_item: Mapping[str, Any],
    operation: Mapping[str, Any],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Return path-level and operation-level parameters keyed by location."""

    found: dict[tuple[str, str], Mapping[str, Any]] = {}
    for source in (path_item.get("parameters"), operation.get("parameters")):
        if not isinstance(source, list):
            continue
        for raw in source:
            node, _ = _resolve(document, raw)
            if not isinstance(node, Mapping):
                continue
            name = node.get("name")
            where = node.get("in")
            if isinstance(name, str) and isinstance(where, str):
                found[(where, name.lower() if where == "header" else name)] = node
    return found


def _operations(document: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    paths = document["paths"]
    operations: dict[str, dict[str, Any]] = {}
    for route, raw_item in paths.items():
        item, _ = _resolve(document, raw_item)
        if not isinstance(route, str) or not isinstance(item, Mapping):
            raise OpenApiDiffError("the paths object has an invalid entry")
        operations[route] = {method: item for method in HTTP_METHODS if method in item}
    return operations


def diff_documents(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    base_ref: str = "base",
    head_ref: str = "head",
    document: str = DEFAULT_DOCUMENT,
    allowlist: Sequence[AllowlistEntry] = (),
) -> OpenApiReleaseDiff:
    """Classify every break between two OpenAPI documents.

    Only the stable ``paths`` object is compared; vendor extensions such as
    ``x-openmed-experimental-paths`` are not part of the contract.

    Args:
        before: Document at the base ref.
        after: Document at the candidate ref.
        base_ref: Label of the base ref.
        head_ref: Label of the candidate ref.
        document: Document path label.
        allowlist: Reviewed breaks that may ship.

    Returns:
        The comparison report.

    Raises:
        OpenApiDiffError: When either document is not a usable OpenAPI object.
    """

    for payload in (before, after):
        if not isinstance(payload, Mapping) or not isinstance(
            payload.get("paths"), Mapping
        ):
            raise OpenApiDiffError("an OpenAPI document has no paths object")
    old_ops = _operations(before)
    new_ops = _operations(after)
    found: list[Break] = []
    for route in sorted(old_ops):
        for method in sorted(old_ops[route]):
            operation = f"{method.upper()} {route}"
            pointer = _join("", "paths", route, method)
            if route not in new_ops:
                found.append(Break("path_removed", operation, pointer))
            elif method not in new_ops[route]:
                found.append(Break("operation_removed", operation, pointer))
            else:
                _Comparer(before, after, operation, found).operation_pair(
                    old_ops[route][method], new_ops[route][method], method, pointer
                )
    entries = {(entry.operation, entry.pointer): entry for entry in allowlist}
    used: set[str] = set()
    breaks: list[Break] = []
    for item in sorted(
        set(found), key=lambda value: (value.operation, value.pointer, value.code)
    ):
        entry = entries.get((item.operation, item.pointer))
        if entry is not None:
            used.add(entry.id)
            item = replace(item, allowed_by=entry.id)
        breaks.append(item)
    return OpenApiReleaseDiff(
        base_ref=base_ref,
        head_ref=head_ref,
        document=document,
        base_operations=sum(len(item) for item in old_ops.values()),
        head_operations=sum(len(item) for item in new_ops.values()),
        breaks=tuple(breaks),
        stale_allowlist=tuple(entry for entry in allowlist if entry.id not in used),
    )


def compare_refs(
    repo_root: Path,
    base_ref: str,
    head_ref: str = WORKTREE_REF,
    *,
    document: str = DEFAULT_DOCUMENT,
    allowlist: Sequence[AllowlistEntry] = (),
) -> OpenApiReleaseDiff:
    """Load and compare the OpenAPI document at two refs.

    Args:
        repo_root: Git repository root.
        base_ref: Base ref, normally the latest 4.3 release tag.
        head_ref: Candidate ref, or ``WORKTREE`` for the file on disk.
        document: Repository-relative path of the document.
        allowlist: Reviewed breaks that may ship.

    Returns:
        The comparison report.
    """

    return diff_documents(
        load_document(repo_root, base_ref, document),
        load_document(repo_root, head_ref, document),
        base_ref=base_ref,
        head_ref=head_ref,
        document=document,
        allowlist=allowlist,
    )


def load_allowlist(path: Path | None) -> tuple[AllowlistEntry, ...]:
    """Read and validate the reviewed REST break allowlist.

    The file is ``{"breaks": [...]}``. Every entry has exactly the keys
    ``id``, ``operation``, ``pointer``, ``issue`` and ``migration_anchor``.

    Args:
        path: Allowlist JSON file, or ``None`` for no allowlist.

    Returns:
        The validated entries.

    Raises:
        OpenApiDiffError: When the file is unreadable, an entry is malformed,
            its pointer is not under its operation, its anchor does not point
            into the 4.3 to 5.0 migration guide, or an id or an operation and
            pointer pair appears twice.
    """

    if path is None:
        return ()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise OpenApiDiffError("could not read the OpenAPI break allowlist") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("breaks"), list):
        raise OpenApiDiffError("the OpenAPI break allowlist needs a breaks list")
    entries: list[AllowlistEntry] = []
    for index, item in enumerate(payload["breaks"]):
        entries.append(_entry(index, item))
    for label, keys in (
        ("id", [entry.id for entry in entries]),
        (
            "operation and pointer",
            [f"{entry.operation} {entry.pointer}" for entry in entries],
        ),
    ):
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        if duplicates:
            raise OpenApiDiffError(
                f"the OpenAPI break allowlist repeats an {label}: "
                + ", ".join(duplicates)
            )
    return tuple(entries)


def _entry(index: int, item: Any) -> AllowlistEntry:
    label = f"allowlist entry {index}"
    if not isinstance(item, dict):
        raise OpenApiDiffError(f"{label} must be an object")
    if set(item) != _ENTRY_KEYS:
        missing = sorted(_ENTRY_KEYS - set(item))
        extra = sorted(set(item) - _ENTRY_KEYS)
        raise OpenApiDiffError(
            f"{label} needs exactly the keys {', '.join(sorted(_ENTRY_KEYS))}"
            f" (missing: {', '.join(missing) or 'none'};"
            f" unknown: {', '.join(extra) or 'none'})"
        )
    entry_id = item["id"]
    if not isinstance(entry_id, str) or not _ENTRY_ID_RE.fullmatch(entry_id):
        raise OpenApiDiffError(f"{label} needs a lowercase id")
    label = f"allowlist entry {entry_id}"
    operation = item["operation"]
    match = _OPERATION_RE.fullmatch(operation) if isinstance(operation, str) else None
    if match is None:
        raise OpenApiDiffError(f"{label} needs an operation like 'POST /path'")
    pointer = item["pointer"]
    prefix = _join("", "paths", match[2], match[1].lower())
    if not isinstance(pointer, str) or not (
        pointer == prefix or pointer.startswith(prefix + "/")
    ):
        raise OpenApiDiffError(f"{label} needs a pointer under its operation")
    issue = item["issue"]
    if isinstance(issue, bool) or not isinstance(issue, int) or issue <= 0:
        raise OpenApiDiffError(f"{label} needs a positive issue number")
    anchor = item["migration_anchor"]
    if not isinstance(anchor, str) or not re.fullmatch(
        re.escape(MIGRATION_GUIDE) + r"#[\w-]+", anchor
    ):
        raise OpenApiDiffError(f"{label} needs a {MIGRATION_GUIDE}#<anchor> link")
    return AllowlistEntry(entry_id, operation, pointer, issue, anchor)


def render_summary(diff: OpenApiReleaseDiff) -> str:
    """Render a concise, deterministic release-log summary.

    Args:
        diff: The comparison report.

    Returns:
        Human-readable lines naming codes, operations and pointers only.
    """

    lines = [
        f"REST contract: {diff.base_ref} -> {diff.head_ref} ({diff.document})",
        f"operations: base={diff.base_operations} head={diff.head_operations}, "
        f"breaks={len(diff.breaks)}, allowed={len(diff.allowed)}, "
        f"failing={len(diff.failing)}, stale_allowlist={len(diff.stale_allowlist)}",
    ]
    for heading, selected in (("Failing", diff.failing), ("Allowed", diff.allowed)):
        if not selected:
            continue
        lines.append(f"{heading}:")
        for item in selected:
            suffix = f" (allowlist {item.allowed_by})" if item.allowed_by else ""
            lines.append(f"  - {item.code}: {item.operation} {item.pointer}{suffix}")
    if diff.stale_allowlist:
        lines.append("Stale allowlist entries (no matching break):")
        for entry in diff.stale_allowlist:
            lines.append(f"  - {entry.id}: {entry.operation} {entry.pointer}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Compare the REST OpenAPI document with the latest 4.3 "
        "release tag and fail on breaks outside the reviewed allowlist."
    )
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Baseline Git ref (default: newest stable tag of --base-series)",
    )
    parser.add_argument(
        "--base-series",
        default=DEFAULT_BASE_SERIES,
        help=f"Release line whose newest tag is the baseline "
        f"(default: {DEFAULT_BASE_SERIES})",
    )
    parser.add_argument(
        "--skip-missing-base",
        action="store_true",
        help="Exit 0 with a notice when the base series has no stable tag yet",
    )
    parser.add_argument(
        "--head-ref",
        default=WORKTREE_REF,
        help=f"Candidate Git ref or {WORKTREE_REF} for the current files",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Git repository root (default: current directory)",
    )
    parser.add_argument(
        "--document", default=DEFAULT_DOCUMENT, help="OpenAPI document path"
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=DEFAULT_ALLOWLIST,
        help="Reviewed REST break allowlist JSON",
    )
    parser.add_argument(
        "--json",
        dest="json_destination",
        metavar="PATH",
        help="Write the machine-readable report to PATH (use - for stdout)",
    )
    return parser


def _write_json(destination: str | None, payload: Mapping[str, Any]) -> None:
    if not destination:
        return
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if destination == "-":
        sys.stdout.write(rendered)
        return
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison; exit 1 on unallowlisted or stale breaks, 2 on errors."""

    args = build_parser().parse_args(argv)
    stream = sys.stderr if args.json_destination == "-" else sys.stdout
    try:
        allowlist = load_allowlist(args.allowlist)
        base_ref = args.base_ref or latest_series_tag(args.repo_root, args.base_series)
        if base_ref is None:
            notice = (
                f"no stable v{args.base_series}.* release tag exists yet; "
                "publish the release or pass --base-ref"
            )
            if not args.skip_missing_base:
                raise OpenApiDiffError(notice)
            _write_json(
                args.json_destination,
                {
                    "schema_version": SCHEMA_VERSION,
                    "status": "skipped",
                    "passed": None,
                    "reason_code": "base_tag_missing",
                    "base_series": args.base_series,
                },
            )
            print(f"openapi-release-diff: skipped: {notice}", file=stream)
            return 0
        diff = compare_refs(
            args.repo_root,
            base_ref,
            args.head_ref,
            document=args.document,
            allowlist=allowlist,
        )
    except OpenApiDiffError as exc:
        print(f"openapi-release-diff: {exc}", file=sys.stderr)
        return 2
    _write_json(args.json_destination, diff.to_dict())
    print(render_summary(diff), file=stream)
    if diff.passed:
        return 0
    if diff.failing:
        print(
            "Unreviewed REST breaks: add an entry to "
            "scripts/release/openapi_break_allowlist.json with the issue and the "
            f"{MIGRATION_GUIDE} section, or restore the contract.",
            file=sys.stderr,
        )
    if diff.stale_allowlist:
        print(
            "Stale allowlist entries match no break: remove them or fix their "
            "operation and pointer.",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
