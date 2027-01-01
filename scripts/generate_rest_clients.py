#!/usr/bin/env python3
"""Generate the OpenMed REST clients from the committed OpenAPI document.

``docs/api/openapi.json`` is the only input. Every operation becomes exactly one
client method and every component schema becomes one type. The output depends
on nothing but the document and this file: no network, no clock, no
third-party package, so two runs give byte-identical files.

Targets:

* ``typescript``: ``clients/typescript/src/rest.generated.ts``. The generated
  ``OpenMedClient`` extends the hand-written runtime in ``src/runtime.ts``
  (transport, error envelope, NDJSON reader and workflow polling).
* ``go``: ``clients/go/client_gen.go``, gofmt-clean and standard library only.
  The generated ``Client`` methods call the hand-written ``transport.go``
  (base-URL policy, bounded reads, ``*APIError`` and the NDJSON reader).

Usage::

    python scripts/generate_rest_clients.py            # rewrite every target
    python scripts/generate_rest_clients.py --check    # exit 1 if any is stale
    python scripts/generate_rest_clients.py --target typescript

Method names come from the FastAPI operation ids: the route suffix that FastAPI
appends (``_<path>_<method>``) and a trailing ``_route`` are dropped, so
``pii_deidentify_pii_deidentify_post`` becomes ``piiDeidentify`` in TypeScript
and ``PIIDeidentify`` in Go.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OPENAPI_PATH = ROOT / "docs" / "api" / "openapi.json"
TYPESCRIPT_OUTPUT = ROOT / "clients" / "typescript" / "src" / "rest.generated.ts"
GO_OUTPUT = ROOT / "clients" / "go" / "client_gen.go"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

# Operations whose transport differs from one buffered JSON exchange. The
# OpenAPI document cannot express these bindings: the streaming routes return
# NDJSON under a generic ``application/json`` entry, and the governed workflow
# routes need the strict custody runtime. Every entry must name an operation of
# the document, and every operation tagged ``Governed workflows`` must have a
# workflow binding, or generation fails.
BINDINGS: dict[tuple[str, str], str] = {
    ("post", "/pii/deidentify/stream"): "ndjson",
    ("post", "/pii/extract/stream"): "ndjson",
    ("post", "/v1/workflows/cancel"): "workflow_mutation",
    ("post", "/v1/workflows/preflight"): "workflow_read",
    ("post", "/v1/workflows/preview"): "workflow_read",
    ("post", "/v1/workflows/review-receipts"): "workflow_mutation",
    ("post", "/v1/workflows/status"): "workflow_read",
}
WORKFLOW_TAG = "Governed workflows"

# Inline string enums that several request schemas share get one named type.
# Every occurrence must list the same values, or generation fails.
SHARED_ENUM_NAMES = {
    "aggregation_strategy": "AggregationStrategy",
    "lang": "PIILanguage",
    "method": "DeidentificationMethod",
}

# Words rendered in upper case inside PascalCase type names.
INITIALISMS = {
    "api": "API",
    "fhir": "FHIR",
    "http": "HTTP",
    "id": "ID",
    "json": "JSON",
    "jsonl": "JSONL",
    "ndjson": "NDJSON",
    "omop": "OMOP",
    "pem": "PEM",
    "pii": "PII",
    "uri": "URI",
    "url": "URL",
}

_GENERATED_NOTICE = (
    "Code generated from docs/api/openapi.json with "
    "scripts/generate_rest_clients.py. DO NOT EDIT."
)
_CONDITIONAL_KEYS = frozenset(
    {"if", "then", "else", "not", "description", "title", "$comment"}
)
_TS_IDENTIFIER = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]*$")
_TS_RESERVED = frozenset(
    {
        "break", "case", "catch", "class", "const", "continue", "debugger",
        "default", "delete", "do", "else", "enum", "export", "extends", "false",
        "finally", "for", "function", "if", "import", "in", "instanceof", "new",
        "null", "return", "super", "switch", "this", "throw", "true", "try",
        "typeof", "var", "void", "while", "with",
    }
)  # fmt: skip


class GenerationError(ValueError):
    """Raised when the OpenAPI document cannot be rendered faithfully."""


# ---------------------------------------------------------------------------
# Naming
# ---------------------------------------------------------------------------


def split_words(text: str) -> list[str]:
    """Split an identifier, title or value into words.

    Args:
        text: A snake_case, kebab-case, camelCase or free-text name.

    Returns:
        The non-empty words, in order, with their original casing.
    """
    words: list[str] = []
    for chunk in re.split(r"[^A-Za-z0-9]+", text):
        words.extend(
            part
            for part in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+", chunk)
            if part
        )
    return words


def pascal_case(text: str, *, initialisms: bool = True) -> str:
    """Return the PascalCase form of ``text``.

    Args:
        text: Name to convert.
        initialisms: Upper-case words listed in ``INITIALISMS``.

    Returns:
        The PascalCase identifier.
    """
    out = []
    for word in split_words(text):
        lowered = word.lower()
        if initialisms and lowered in INITIALISMS:
            out.append(INITIALISMS[lowered])
        elif word.isupper() and len(word) > 1:
            out.append(word)
        else:
            out.append(word[:1].upper() + word[1:])
    return "".join(out)


def camel_case(text: str) -> str:
    """Return the lowerCamelCase form of ``text`` without initialisms."""
    words = split_words(text)
    if not words:
        return ""
    head = words[0].lower()
    return head + "".join(w[:1].upper() + w[1:].lower() for w in words[1:])


def title_type_name(title: str) -> str:
    """Return a type name for a schema title, keeping each word's inner casing."""
    return "".join(
        part[:1].upper() + part[1:]
        for part in re.split(r"[^A-Za-z0-9]+", title)
        if part
    )


def operation_base_name(operation_id: str, method: str, path: str) -> str:
    """Strip the FastAPI route suffix and a trailing ``_route`` from an id.

    Args:
        operation_id: The OpenAPI ``operationId``.
        method: Lower-case HTTP method.
        path: The OpenAPI path template.

    Returns:
        The snake_case base name used for the client method.
    """
    suffix = re.sub(r"\W", "_", path) + "_" + method
    name = operation_id
    if name.endswith(suffix) and len(name) > len(suffix):
        name = name[: -len(suffix)]
    if name.endswith("_route") and len(name) > len("_route"):
        name = name[: -len("_route")]
    return name


# ---------------------------------------------------------------------------
# Document model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Parameter:
    """One query, header or path parameter of an operation."""

    name: str
    location: str
    required: bool
    schema: Mapping[str, Any]
    description: str


@dataclass
class Operation:
    """One OpenAPI operation, normalized for rendering."""

    method: str
    path: str
    operation_id: str
    base_name: str
    summary: str
    description: str
    deprecated: bool
    binding: str
    body: Mapping[str, Any] | None
    body_required: bool
    response: Mapping[str, Any] | None
    parameters: list[Parameter] = field(default_factory=list)

    @property
    def path_parameters(self) -> list[Parameter]:
        """Path parameters in template order."""
        order = re.findall(r"\{([^}]+)\}", self.path)
        by_name = {p.name: p for p in self.parameters if p.location == "path"}
        return [by_name[name] for name in order]

    @property
    def options_parameters(self) -> list[Parameter]:
        """Query parameters, then header parameters, in document order."""
        return sorted(
            (p for p in self.parameters if p.location in {"query", "header"}),
            key=lambda p: p.location != "query",
        )


def _json_content(content: Mapping[str, Any] | None, label: str) -> Any:
    if not content:
        return None
    if set(content) != {"application/json"}:
        raise GenerationError(f"unsupported media type for {label}")
    return content["application/json"].get("schema", {})


def collect_operations(document: Mapping[str, Any]) -> list[Operation]:
    """Return every operation of ``document`` sorted by path and method.

    Args:
        document: The parsed OpenAPI document.

    Returns:
        The normalized operations.

    Raises:
        GenerationError: When an operation uses a construct the clients cannot
            represent, or a transport binding is missing or stale.
    """
    operations: list[Operation] = []
    paths = document.get("paths", {})
    for path in sorted(paths):
        item = paths[path]
        shared = item.get("parameters", [])
        for method in HTTP_METHODS:
            raw = item.get(method)
            if raw is None:
                continue
            label = f"{method.upper()} {path}"
            operation_id = raw.get("operationId")
            if not operation_id:
                raise GenerationError(f"{label}: missing operationId")
            parameters = []
            for param in [*shared, *raw.get("parameters", [])]:
                if "$ref" in param:
                    raise GenerationError(
                        f"{label}: parameter references are unsupported"
                    )
                if param.get("in") not in {"path", "query", "header"}:
                    raise GenerationError(f"{label}: unsupported parameter location")
                parameters.append(
                    Parameter(
                        name=param["name"],
                        location=param["in"],
                        required=bool(param.get("required", param["in"] == "path")),
                        schema=param.get("schema", {}),
                        description=str(param.get("description", "")),
                    )
                )
            body = None
            body_required = False
            if "requestBody" in raw:
                body = _json_content(raw["requestBody"].get("content"), label)
                body_required = bool(raw["requestBody"].get("required", False))
            response = None
            successes = sorted(
                code for code in raw.get("responses", {}) if code.startswith("2")
            )
            binding = BINDINGS.get((method, path), "json")
            if successes:
                content = raw["responses"][successes[0]].get("content")
                if (
                    binding == "ndjson"
                    and content
                    and "application/x-ndjson" in content
                ):
                    if set(content) - {"application/json", "application/x-ndjson"}:
                        raise GenerationError(f"unsupported media type for {label}")
                    response = content["application/x-ndjson"].get("schema", {})
                else:
                    response = _json_content(content, label)
            if WORKFLOW_TAG in raw.get("tags", []) and not binding.startswith(
                "workflow"
            ):
                raise GenerationError(
                    f"{label}: governed workflow operation has no binding"
                )
            operations.append(
                Operation(
                    method=method,
                    path=path,
                    operation_id=operation_id,
                    base_name=operation_base_name(operation_id, method, path),
                    summary=str(raw.get("summary", "")),
                    description=str(raw.get("description", "")),
                    deprecated=bool(raw.get("deprecated", False)),
                    binding=binding,
                    body=body,
                    body_required=body_required,
                    response=response,
                    parameters=parameters,
                )
            )
    present = {(op.method, op.path) for op in operations}
    for method, path in sorted(set(BINDINGS) - present):
        raise GenerationError(f"stale transport binding {method.upper()} {path}")
    names = [op.base_name for op in operations]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise GenerationError(f"duplicate client method names: {', '.join(duplicates)}")
    return operations


def operation_docs(op: Operation) -> list[str]:
    """Return the doc paragraphs of an operation method.

    FastAPI fills ``summary`` with the title-cased handler name when a route
    sets none; such a summary repeats the method name and is dropped.
    """
    handler = op.operation_id
    suffix = re.sub(r"\W", "_", op.path) + "_" + op.method
    if handler.endswith(suffix):
        handler = handler[: -len(suffix)]
    summary = op.summary.strip()
    if summary == handler.replace("_", " ").title():
        summary = ""
    if summary and not summary.endswith("."):
        summary += "."
    return [
        summary,
        op.description,
        f"`{op.method.upper()} {op.path}` (operation `{op.operation_id}`).",
    ]


def is_conditional(schema: Any) -> bool:
    """Return whether an ``allOf`` member only adds if/then/else constraints."""
    return (
        isinstance(schema, dict) and bool(schema) and set(schema) <= _CONDITIONAL_KEYS
    )


def ref_name(ref: str) -> str:
    """Return the component name of a local ``$ref``."""
    prefix = "#/components/schemas/"
    if not ref.startswith(prefix):
        raise GenerationError("only local component references are supported")
    return ref[len(prefix) :]


def comment_lines(*texts: str) -> list[str]:
    """Return non-empty paragraphs of the given texts as comment lines."""
    lines: list[str] = []
    for text in texts:
        text = text.strip()
        if not text:
            continue
        if lines:
            lines.append("")
        lines.extend(line.rstrip() for line in text.splitlines())
    return lines


# ---------------------------------------------------------------------------
# TypeScript
# ---------------------------------------------------------------------------


def _ts_literal(value: Any) -> str:
    return json.dumps(value)


def _ts_key(name: str) -> str:
    return name if _TS_IDENTIFIER.match(name) else json.dumps(name)


def _ts_doc(lines: list[str], indent: str, *, deprecated: bool = False) -> list[str]:
    body = [line.replace("*/", "*\\/") for line in lines]
    if deprecated:
        body = [
            *body,
            *([""] if body else []),
            "@deprecated Deprecated in the OpenAPI document.",
        ]
    if not body:
        return []
    if len(body) == 1:
        return [f"{indent}/** {body[0]} */"]
    return [
        f"{indent}/**",
        *[f"{indent} *{' ' + line if line else ''}" for line in body],
        f"{indent} */",
    ]


def _ts_union(members: Iterable[str]) -> str:
    unique: list[str] = []
    for member in members:
        if member not in unique:
            unique.append(member)
    if "unknown" in unique:
        return "unknown"
    return " | ".join(unique) if unique else "never"


def _split_top_level(expression: str, separator: str) -> list[str]:
    """Split a TypeScript type expression on ``separator`` at nesting depth zero.

    String literals (with escapes) and block comments are skipped, so their
    content never counts as a bracket or separator.
    """
    parts: list[str] = []
    depth = 0
    start = 0
    index = 0
    while index < len(expression):
        char = expression[index]
        if char == '"':
            index += 1
            while index < len(expression) and expression[index] != '"':
                index += 2 if expression[index] == "\\" else 1
        elif expression.startswith("/*", index):
            close = expression.find("*/", index + 2)
            index = len(expression) if close < 0 else close + 1
        elif char in "{(<[":
            depth += 1
        elif char in "})>]":
            depth -= 1
        elif depth == 0 and expression.startswith(separator, index):
            parts.append(expression[start:index])
            index += len(separator)
            start = index
            continue
        index += 1
    parts.append(expression[start:])
    return parts


def _top_level_operator(expression: str) -> bool:
    """Return whether ``expression`` has a union or intersection at depth zero."""
    return any(len(_split_top_level(expression, op)) > 1 for op in (" | ", " & "))


def _ts_alias(name: str, expression: str) -> list[str]:
    """Return ``export type`` lines, one union member per line when long."""
    line = f"export type {name} = {expression};"
    if len(line) <= 88 or "\n" in expression:
        return [line]
    members = _split_top_level(expression, " | ")
    if len(members) == 1:
        return [line]
    return [
        f"export type {name} =",
        *[f"  | {member}" for member in members[:-1]],
        f"  | {members[-1]};",
    ]


def _ts_group(expression: str) -> str:
    return f"({expression})" if _top_level_operator(expression) else expression


class TypeScriptRenderer:
    """Render the TypeScript REST client."""

    def __init__(self, document: Mapping[str, Any]) -> None:
        self.document = document
        self.schemas: Mapping[str, Any] = document.get("components", {}).get(
            "schemas", {}
        )
        self.shared_enums: dict[str, list[Any]] = {}

    # Type expressions -----------------------------------------------------

    def type_of(self, schema: Any, indent: str, prop: str | None = None) -> str:
        """Return the TypeScript type expression for a JSON Schema."""
        if schema is True or schema is None or schema == {}:
            return "unknown"
        if schema is False:
            return "never"
        if "$ref" in schema:
            name = ref_name(schema["$ref"])
            if name not in self.schemas:
                raise GenerationError("dangling component reference")
            return name
        if "const" in schema:
            return _ts_literal(schema["const"])
        if "enum" in schema:
            return self._enum(schema["enum"], prop)
        for key in ("anyOf", "oneOf"):
            if key in schema:
                rest = {k: v for k, v in schema.items() if k != key}
                members = [
                    self.type_of({**rest, **member}, indent, prop)
                    if _merge_ok(rest, member)
                    else self.type_of(member, indent, prop)
                    for member in schema[key]
                ]
                return _ts_union(members)
        if "allOf" in schema:
            rest = {k: v for k, v in schema.items() if k != "allOf"}
            parts = [m for m in schema["allOf"] if not is_conditional(m)]
            types = []
            if _has_shape(rest):
                types.append(self.type_of(rest, indent, prop))
            types.extend(self.type_of(member, indent, prop) for member in parts)
            if not types:
                return "unknown"
            if len(types) == 1:
                return types[0]
            return " & ".join(_ts_group(t) for t in types)
        kind = schema.get("type")
        if isinstance(kind, list):
            return _ts_union(
                self.type_of({**schema, "type": k}, indent, prop) for k in kind
            )
        if kind == "string":
            return "string"
        if kind in {"integer", "number"}:
            return "number"
        if kind == "boolean":
            return "boolean"
        if kind == "null":
            return "null"
        if kind == "array":
            return f"Array<{self.type_of(schema.get('items', {}), indent, prop)}>"
        if (
            kind == "object"
            or "properties" in schema
            or "additionalProperties" in schema
        ):
            return self._object(schema, indent)
        return "unknown"

    def _enum(self, values: list[Any], prop: str | None) -> str:
        name = SHARED_ENUM_NAMES.get(prop or "")
        if name and all(isinstance(v, str) for v in values):
            known = self.shared_enums.setdefault(name, list(values))
            if known != list(values):
                raise GenerationError(f"shared enum {name} differs between schemas")
            return name
        return _ts_union(_ts_literal(v) for v in values)

    def _object(self, schema: Mapping[str, Any], indent: str) -> str:
        props: Mapping[str, Any] = schema.get("properties", {})
        extra = schema.get("additionalProperties")
        if not props:
            if extra is False:
                return "Record<string, never>"
            if extra in (None, True, {}):
                return "Record<string, unknown>"
            return f"Record<string, {self.type_of(extra, indent)}>"
        required = set(schema.get("required", []))
        inner = indent + "  "
        lines = ["{"]
        for name, prop_schema in props.items():
            if isinstance(prop_schema, dict):
                lines.extend(
                    _ts_doc(
                        comment_lines(str(prop_schema.get("description", ""))),
                        inner,
                        deprecated=bool(prop_schema.get("deprecated")),
                    )
                )
            optional = "" if name in required else "?"
            lines.append(
                f"{inner}{_ts_key(name)}{optional}: {self.type_of(prop_schema, inner, name)};"
            )
        if extra is True or isinstance(extra, dict):
            lines.append(f"{inner}[key: string]: unknown;")
        lines.append(f"{indent}}}")
        return "\n".join(lines)

    # Declarations ---------------------------------------------------------

    def declaration(self, name: str, schema: Any, docs: list[str]) -> list[str]:
        """Return an exported interface or type alias for ``schema``."""
        expression = self.type_of(schema, "")
        deprecated = isinstance(schema, dict) and bool(schema.get("deprecated"))
        lines = _ts_doc(docs, "", deprecated=deprecated)
        if expression.startswith("{"):
            lines.append(f"export interface {name} {expression}")
        else:
            lines.extend(_ts_alias(name, expression))
        return lines

    def render(self) -> str:
        """Return the complete ``rest.generated.ts`` source."""
        operations = collect_operations(self.document)
        component_blocks = []
        for name in sorted(self.schemas):
            schema = self.schemas[name]
            docs = (
                comment_lines(str(schema.get("description", "")))
                if isinstance(schema, dict)
                else []
            )
            component_blocks.append(self.declaration(name, schema, docs))

        taken = set(self.schemas)
        operation_blocks: list[list[str]] = []
        methods: list[list[str]] = []
        for op in operations:
            type_base = pascal_case(op.base_name)
            method_name = camel_case(op.base_name)
            blocks, method = self._operation(op, type_base, method_name, taken)
            operation_blocks.extend(blocks)
            methods.append(method)

        enum_blocks = [
            _ts_alias(name, _ts_union(_ts_literal(v) for v in values))
            for name, values in sorted(self.shared_enums.items())
        ]
        for name in self.shared_enums:
            if name in taken:
                raise GenerationError(f"shared enum {name} collides with another type")

        out = [
            f"// {_GENERATED_NOTICE}",
            "// Regenerate with `npm run generate` after docs/api/openapi.json changes.",
            "",
            "import {",
            "  RestClientBase,",
            "  type EventStream,",
            "  type RequestOptions,",
            '} from "./runtime.js";',
            "import type {",
            "  WorkflowMutationOptions,",
            "  WorkflowReadOptions,",
            "  WorkflowSnapshot,",
            '} from "./workflow-client.js";',
            "",
            f"/** Version of the OpenAPI document this client was rendered from. */",
            f"export const OPENAPI_VERSION = {_ts_literal(str(self.document.get('info', {}).get('version', '')))};",
            "",
            "// Shared enums",
            "",
        ]
        for block in enum_blocks:
            out.extend(block)
            out.append("")
        out.extend(["// Component schemas", ""])
        for block in component_blocks:
            out.extend(block)
            out.append("")
        out.extend(["// Operation types", ""])
        for block in operation_blocks:
            out.extend(block)
            out.append("")
        out.extend(
            [
                "/**",
                " * Client for the OpenMed REST service with one method per OpenAPI operation.",
                " *",
                " * Construct it with `new OpenMedClient({ baseUrl, fetch })`. Non-2xx",
                " * responses reject with `OpenMedApiError`; governed workflow methods reject",
                " * with `WorkflowClientError`.",
                " */",
                "export class OpenMedClient extends RestClientBase {",
            ]
        )
        for index, method in enumerate(methods):
            if index:
                out.append("")
            out.extend(method)
        out.append("}")
        return "\n".join(out) + "\n"

    def _claim(self, name: str, taken: set[str]) -> str:
        if name in taken:
            raise GenerationError(
                f"generated type name {name} collides with another type"
            )
        taken.add(name)
        return name

    def _operation(
        self, op: Operation, type_base: str, method_name: str, taken: set[str]
    ) -> tuple[list[list[str]], list[str]]:
        blocks: list[list[str]] = []
        args: list[str] = []
        request: list[str] = [f'method: "{op.method.upper()}"', f'path: "{op.path}"']

        path_params = op.path_parameters
        if path_params:
            entries = []
            for param in path_params:
                arg = camel_case(param.name)
                if arg in _TS_RESERVED:
                    arg += "Value"
                args.append(f"{arg}: {self.type_of(param.schema, '    ')}")
                entries.append(f"{_ts_key(param.name)}: {arg}")
            request.append(f"pathParams: {{ {', '.join(entries)} }}")

        body_type = None
        if op.body is not None:
            if isinstance(op.body, dict) and "$ref" in op.body:
                body_type = self.type_of(op.body, "")
            else:
                body_type = self._claim(f"{type_base}Body", taken)
                blocks.append(
                    self.declaration(
                        body_type,
                        op.body,
                        [f"Request body of `{op.method.upper()} {op.path}`."],
                    )
                )
            args.append(f"body{'' if op.body_required else '?'}: {body_type}")
            request.append("body")

        params = op.options_parameters
        if params and op.binding.startswith("workflow"):
            raise GenerationError(
                f"{op.method.upper()} {op.path}: workflow parameters are unsupported"
            )
        if params:
            params_type = self._claim(f"{type_base}Params", taken)
            lines = [
                *_ts_doc(
                    [
                        f"Query and header parameters of `{op.method.upper()} {op.path}`."
                    ],
                    "",
                ),
                f"export interface {params_type} {{",
            ]
            query_entries, header_entries = [], []
            for param in params:
                key = (
                    param.name if param.location == "query" else camel_case(param.name)
                )
                docs = comment_lines(param.description)
                if param.location == "header":
                    docs = [
                        *docs,
                        *([""] if docs else []),
                        f"Sent as the `{param.name}` header.",
                    ]
                lines.extend(_ts_doc(docs, "  "))
                optional = "" if param.required else "?"
                lines.append(
                    f"  {_ts_key(key)}{optional}: {self.type_of(param.schema, '  ', param.name)};"
                )
                accessor = (
                    f"params{'.' if any(p.required for p in params) else '?.'}{key}"
                    if _TS_IDENTIFIER.match(key)
                    else f"params?.[{json.dumps(key)}]"
                )
                (query_entries if param.location == "query" else header_entries).append(
                    f"{_ts_key(param.name)}: {accessor}"
                )
            lines.append("}")
            blocks.append(lines)
            required = any(p.required for p in params)
            args.append(f"params{'' if required else '?'}: {params_type}")
            if query_entries:
                request.append(
                    "query: {\n"
                    + "".join(f"          {e},\n" for e in query_entries)
                    + "        }"
                )
            if header_entries:
                request.append(
                    "headers: {\n"
                    + "".join(f"          {e},\n" for e in header_entries)
                    + "        }"
                )

        docs = comment_lines(*operation_docs(op))

        if op.binding == "ndjson":
            args.append("options?: RequestOptions")
            returns = "EventStream"
            call = [
                "    return this.stream(",
                "      {",
                *[f"        {r}," for r in request],
                "      },",
                "      options,",
                "    );",
            ]
        elif op.binding in {"workflow_read", "workflow_mutation"}:
            if body_type is None:
                raise GenerationError(
                    f"{op.method.upper()} {op.path}: workflow operation has no body"
                )
            options_type = (
                "WorkflowReadOptions"
                if op.binding == "workflow_read"
                else "WorkflowMutationOptions"
            )
            helper = (
                "workflowRead" if op.binding == "workflow_read" else "workflowMutate"
            )
            args.append(f"options?: {options_type}")
            returns = "WorkflowSnapshot"
            call = [f'    return this.{helper}("{op.path}", body, options);']
        else:
            args.append("options?: RequestOptions")
            returns = self._response_type(op, type_base, taken, blocks)
            call = [
                f"    return this.call<{returns}>(",
                "      {",
                *[f"        {r}," for r in request],
                "      },",
                "      options,",
                "    );",
            ]

        method = [
            *_ts_doc(docs, "  ", deprecated=op.deprecated),
            f"  async {method_name}(",
            *[f"    {a}," for a in args],
            f"  ): Promise<{returns}> {{",
            *call,
            "  }",
        ]
        return blocks, method

    def _response_type(
        self, op: Operation, type_base: str, taken: set[str], blocks: list[list[str]]
    ) -> str:
        schema = op.response
        if schema is None:
            return "null"
        if isinstance(schema, dict) and "$ref" in schema:
            return self.type_of(schema, "")
        name = self._claim(f"{type_base}Response", taken)
        label = f"Response body of `{op.method.upper()} {op.path}`."
        variants = schema.get("oneOf") if isinstance(schema, dict) else None
        if variants and all(isinstance(v, dict) and "$ref" not in v for v in variants):
            members = []
            for index, variant in enumerate(variants, start=1):
                title = str(variant.get("title", ""))
                variant_name = self._claim(
                    title_type_name(title) if title else f"{name}Variant{index}", taken
                )
                blocks.append(
                    self.declaration(
                        variant_name,
                        variant,
                        comment_lines(str(variant.get("description", "")) or title),
                    )
                )
                members.append(variant_name)
            blocks.append(
                [*_ts_doc([label], ""), f"export type {name} = {' | '.join(members)};"]
            )
            return name
        docs = comment_lines(
            label,
            str(schema.get("description", "")) if isinstance(schema, dict) else "",
        )
        blocks.append(self.declaration(name, schema, docs))
        return name


def _has_shape(schema: Mapping[str, Any]) -> bool:
    return any(
        key in schema
        for key in (
            "type",
            "properties",
            "additionalProperties",
            "items",
            "enum",
            "const",
            "$ref",
        )
    )


def _merge_ok(rest: Mapping[str, Any], member: Any) -> bool:
    # A member that only lists properties (no type) inherits the object shape of
    # its parent, for example the per-state variants of a workflow effect.
    return (
        isinstance(member, dict)
        and "$ref" not in member
        and "type" not in member
        and "properties" in member
        and rest.get("type", "object") == "object"
        and not rest.get("properties")
    )


def render_typescript(document: Mapping[str, Any]) -> str:
    """Return the generated TypeScript client for ``document``.

    Args:
        document: The parsed OpenAPI document.

    Returns:
        The source of ``clients/typescript/src/rest.generated.ts``.
    """
    return TypeScriptRenderer(document).render()


# ---------------------------------------------------------------------------
# Go
# ---------------------------------------------------------------------------

_GO_KEYWORDS = frozenset(
    {
        "break", "case", "chan", "const", "continue", "default", "defer", "else",
        "fallthrough", "for", "func", "go", "goto", "if", "import", "interface",
        "map", "package", "range", "return", "select", "struct", "switch", "type",
        "var",
    }
)  # fmt: skip
# Names the generated method bodies use for their own variables.
_GO_METHOD_LOCALS = frozenset({"c", "ctx", "body", "params", "req", "out", "err"})


@dataclass(frozen=True)
class GoType:
    """A rendered Go type and the facts the field rules need about it."""

    expr: str
    kind: str
    nullable: bool = False

    def with_null(self, nullable: bool) -> GoType:
        """Return this type with ``nullable`` added."""
        return GoType(self.expr, self.kind, self.nullable or nullable)


_GO_SCALARS = frozenset({"string", "bool", "int", "number", "enum"})
_GO_ZERO = {"string": '""', "bool": "false", "int": "0", "number": "0"}


def go_field_name(name: str) -> str:
    """Return the exported Go identifier for a JSON property or parameter."""
    ident = pascal_case(name)
    if not ident:
        raise GenerationError("property name has no identifier characters")
    if ident[0].isdigit():
        ident = "V" + ident
    return ident


def go_arg_name(name: str) -> str:
    """Return the lowerCamel Go identifier for a path parameter."""
    words = split_words(name)
    if not words:
        raise GenerationError("parameter name has no identifier characters")
    head = words[0].lower()
    rest = pascal_case("_".join(words[1:])) if len(words) > 1 else ""
    ident = head + rest
    if ident[0].isdigit():
        ident = "v" + ident
    if ident in _GO_KEYWORDS or ident in _GO_METHOD_LOCALS:
        ident += "Value"
    return ident


def go_comment(lines: Iterable[str], indent: str = "") -> list[str]:
    """Return ``//`` comment lines with leading whitespace removed per line."""
    out = []
    for line in lines:
        # gofmt turns `` and '' into typographic quotes in doc comments.
        text = line.strip().replace("``", "").replace("''", "'")
        out.append(f"{indent}// {text}" if text else f"{indent}//")
    return out


def go_aligned(
    rows: list[tuple[list[str], list[str]]], indent: str = "\t"
) -> list[str]:
    """Return struct-field or const lines aligned the way gofmt aligns them.

    ``rows`` holds ``(comment_lines, cells)`` pairs. gofmt aligns every cell but
    the last across consecutive lines; a comment line ends the run.
    """
    out: list[str] = []
    group: list[list[str]] = []

    def flush() -> None:
        if not group:
            return
        widths = [
            max(len(cells[i]) for cells in group) for i in range(len(group[0]) - 1)
        ]
        for cells in group:
            head = "".join(
                cell.ljust(widths[i]) + " " for i, cell in enumerate(cells[:-1])
            )
            out.append(f"{indent}{head}{cells[-1]}")
        group.clear()

    for comments, cells in rows:
        if comments or (group and len(cells) != len(group[0])):
            flush()
        out.extend(go_comment(comments, indent))
        group.append(cells)
    flush()
    return out


def _go_string(value: str) -> str:
    return json.dumps(value)


def _go_default_note(schema: Mapping[str, Any]) -> str:
    if "default" not in schema:
        return ""
    text = json.dumps(schema["default"])
    if len(text) > 60:
        return ""
    return f"Server default when omitted: {text}."


class GoRenderer:
    """Render the Go REST client (``clients/go/client_gen.go``)."""

    def __init__(self, document: Mapping[str, Any]) -> None:
        self.document = document
        self.schemas: Mapping[str, Any] = document.get("components", {}).get(
            "schemas", {}
        )
        self.names = {name: pascal_case(name) for name in self.schemas}
        self.taken: set[str] = set()
        self.shared_enums: dict[str, list[Any]] = {}
        self.blocks: list[list[str]] = []
        self.imports: set[str] = {"context"}

    # Names ----------------------------------------------------------------

    def _claim(self, name: str) -> str:
        if not name or name in self.taken:
            raise GenerationError(
                f"generated type name {name} collides with another type"
            )
        self.taken.add(name)
        return name

    # Type expressions -----------------------------------------------------

    def component_kind(self, name: str) -> str:
        """Return the kind of the Go type declared for a component schema."""
        schema = self.schemas[name]
        if not isinstance(schema, dict):
            return "any"
        if "enum" in schema and all(isinstance(v, str) for v in schema["enum"]):
            return "enum"
        if schema.get("properties"):
            return "struct"
        return self._expr_kind(schema)

    def _expr_kind(self, schema: Any) -> str:
        if not isinstance(schema, dict) or not schema:
            return "any"
        kind = schema.get("type")
        if kind == "array":
            return "slice"
        if kind == "object" or "additionalProperties" in schema:
            return "map"
        return {"string": "string", "boolean": "bool", "integer": "int"}.get(
            kind, "number" if kind == "number" else "any"
        )

    def type_of(
        self, schema: Any, hint: str, prop: str | None = None, origin: str = ""
    ) -> GoType:
        """Return the Go type for a JSON Schema.

        Args:
            schema: The schema.
            hint: Type name to use if the schema needs a named struct.
            prop: Property name, used to find shared enums.
            origin: Where the schema sits, for the doc comment of a struct.
        """
        if schema is True or schema is None or schema == {} or schema is False:
            return GoType("any", "any")
        if not isinstance(schema, dict):
            raise GenerationError("unsupported schema")
        if "$ref" in schema:
            name = ref_name(schema["$ref"])
            if name not in self.schemas:
                raise GenerationError("dangling component reference")
            return GoType(self.names[name], self.component_kind(name))
        if "const" in schema:
            return self._literal_type([schema["const"]])
        if "enum" in schema:
            values = list(schema["enum"])
            nullable = None in values
            values = [v for v in values if v is not None]
            shared = SHARED_ENUM_NAMES.get(prop or "")
            if shared and values and all(isinstance(v, str) for v in values):
                known = self.shared_enums.setdefault(shared, values)
                if known != values:
                    raise GenerationError(
                        f"shared enum {shared} differs between schemas"
                    )
                return GoType(shared, "enum", nullable)
            return self._literal_type(values).with_null(nullable)
        for key in ("anyOf", "oneOf"):
            if key in schema:
                return self._union(schema, key, hint, prop, origin)
        if "allOf" in schema:
            rest = {k: v for k, v in schema.items() if k != "allOf"}
            parts = [m for m in schema["allOf"] if not is_conditional(m)]
            if not parts:
                if not _has_shape(rest):
                    return GoType("any", "any")
                return self.type_of(rest, hint, prop, origin)
            if len(parts) == 1 and not _has_shape(rest):
                return self.type_of(parts[0], hint, prop, origin)
            return GoType("any", "any")
        kind = schema.get("type")
        if isinstance(kind, list):
            members = [
                {**schema, "type": k} if k != "null" else {"type": k} for k in kind
            ]
            return self._union({"anyOf": members}, "anyOf", hint, prop, origin)
        if kind == "string":
            return GoType("string", "string")
        if kind == "integer":
            return GoType("int", "int")
        if kind == "number":
            return GoType("float64", "number")
        if kind == "boolean":
            return GoType("bool", "bool")
        if kind == "null":
            return GoType("any", "any", True)
        if kind == "array":
            item = self.type_of(
                schema.get("items", {}), hint + "Item", prop, f"one element of {origin}"
            )
            return GoType("[]" + self._element(item), "slice")
        if (
            kind == "object"
            or "properties" in schema
            or "additionalProperties" in schema
        ):
            if schema.get("properties"):
                docs = comment_lines(
                    f"{hint} is {origin}.", str(schema.get("description", ""))
                )
                return GoType(self.struct(hint, schema, docs), "struct")
            extra = schema.get("additionalProperties")
            if extra in (None, True, False, {}):
                return GoType("JSONObject", "map")
            value = self.type_of(extra, hint + "Value", prop, f"one value of {origin}")
            return GoType("map[string]" + self._element(value), "map")
        return GoType("any", "any")

    def _literal_type(self, values: list[Any]) -> GoType:
        if not values:
            return GoType("any", "any")
        if all(isinstance(v, bool) for v in values):
            return GoType("bool", "bool")
        if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            return GoType("int", "int")
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            return GoType("float64", "number")
        if all(isinstance(v, str) for v in values):
            return GoType("string", "string")
        return GoType("any", "any")

    def _union(
        self,
        schema: Mapping[str, Any],
        key: str,
        hint: str,
        prop: str | None,
        origin: str,
    ) -> GoType:
        rest = {k: v for k, v in schema.items() if k != key}
        members = []
        nullable = False
        for member in schema[key]:
            if (
                isinstance(member, dict)
                and member.get("type") == "null"
                and len(set(member) - {"type", "title", "description"}) == 0
            ):
                nullable = True
                continue
            members.append({**rest, **member} if _merge_ok(rest, member) else member)
        if not members:
            return GoType("any", "any", True)
        if len(members) == 1:
            return self.type_of(members[0], hint, prop, origin).with_null(nullable)
        simple = [
            m
            for m in members
            if isinstance(m, dict)
            and not (
                {"$ref", "properties", "items", "anyOf", "oneOf", "allOf"} & set(m)
            )
            and m.get("type") not in ("object", "array")
        ]
        if len(simple) == len(members):
            types = {self.type_of(m, hint, prop) for m in members}
            exprs = {t.expr for t in types}
            if len(exprs) == 1:
                first = next(iter(types))
                return first.with_null(nullable)
        return GoType("any", "any", nullable)

    def _element(self, item: GoType) -> str:
        """Return the element type of a slice or map value."""
        if item.nullable and item.kind in _GO_SCALARS | {"struct"}:
            return "*" + item.expr
        return item.expr

    def field_type(self, item: GoType, schema: Any, required: bool) -> tuple[str, bool]:
        """Return the Go field type and whether its tag has ``omitempty``."""
        schema = schema if isinstance(schema, dict) else {}
        pointer = "*" + item.expr
        if required:
            if item.nullable and item.kind in _GO_SCALARS | {"struct"}:
                return pointer, False
            return item.expr, False
        if item.kind == "struct":
            return pointer, True
        if item.kind in {"slice", "map", "any"}:
            return item.expr, True
        if item.nullable:
            return pointer, True
        default = _schema_default(schema)
        if item.kind == "bool":
            return (item.expr, True) if default is False else (pointer, True)
        if item.kind in {"int", "number"}:
            if default == 0 or _zero_rejected(schema):
                return item.expr, True
            return pointer, True
        return item.expr, True

    # Declarations ---------------------------------------------------------

    def struct(self, name: str, schema: Mapping[str, Any], docs: list[str]) -> str:
        """Declare a struct for an object schema and return its name."""
        self._claim(name)
        slot = len(self.blocks)
        self.blocks.append([])
        props: Mapping[str, Any] = schema.get("properties", {})
        required = set(schema.get("required", []))
        rows: list[tuple[list[str], list[str]]] = []
        fields: dict[str, str] = {}
        for prop, prop_schema in props.items():
            if any(c in prop for c in '"`, '):
                raise GenerationError(f"{name}: unsupported property name")
            field_name = go_field_name(prop)
            if field_name in fields:
                raise GenerationError(f"{name}: duplicate Go field {field_name}")
            fields[field_name] = prop
            item = self.type_of(
                prop_schema, name + field_name, prop, f"the {prop} property of {name}"
            )
            expr, omitempty = self.field_type(item, prop_schema, prop in required)
            tag = f'`json:"{prop}{",omitempty" if omitempty else ""}"`'
            rows.append(
                (
                    self._field_docs(prop_schema, prop in required),
                    [field_name, expr, tag],
                )
            )
        extra = schema.get("additionalProperties")
        open_object = extra is True or (isinstance(extra, dict) and extra != {})
        if open_object:
            if "Extra" in fields:
                raise GenerationError(f"{name}: duplicate Go field Extra")
            rows.append(
                (
                    ["Extra holds the properties the schema does not declare."],
                    ["Extra", "map[string]any", '`json:"-"`'],
                )
            )
        lines = [*go_comment(docs), f"type {name} struct {{", *go_aligned(rows), "}"]
        if open_object:
            known = ", ".join(_go_string(p) for p in props)
            lines.extend(
                [
                    "",
                    "// MarshalJSON encodes the declared fields and Extra.",
                    f"func (v {name}) MarshalJSON() ([]byte, error) {{",
                    f"\ttype declared {name}",
                    "\treturn marshalWithExtra(declared(v), v.Extra)",
                    "}",
                    "",
                    "// UnmarshalJSON decodes the declared fields and keeps the rest in Extra.",
                    f"func (v *{name}) UnmarshalJSON(data []byte) error {{",
                    f"\ttype declared {name}",
                    f"\textra, err := unmarshalWithExtra(data, (*declared)(v), []string{{{known}}})",
                    "\tif err != nil {",
                    "\t\treturn err",
                    "\t}",
                    "\tv.Extra = extra",
                    "\treturn nil",
                    "}",
                ]
            )
        self.blocks[slot] = lines
        return name

    def _field_docs(self, schema: Any, required: bool) -> list[str]:
        if not isinstance(schema, dict):
            return []
        docs = comment_lines(str(schema.get("description", "")))
        notes = []
        if "const" in schema:
            notes.append(f"Always {json.dumps(schema['const'])}.")
        elif not required:
            note = _go_default_note(schema)
            if note:
                notes.append(note)
        if schema.get("deprecated"):
            notes.append("Deprecated: Deprecated in the OpenAPI document.")
        for note in notes:
            if docs:
                docs.append("")
            docs.append(note)
        return docs

    def enum(self, name: str, values: list[str], docs: list[str]) -> list[str]:
        """Return a named string type and one constant per value."""
        rows = []
        seen: set[str] = set()
        for value in values:
            suffix = pascal_case(value, initialisms=False)
            if not suffix or suffix[0].isdigit():
                suffix = "V" + re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")
            const = name + suffix
            if const in seen or const in self.taken:
                raise GenerationError(f"enum constant {const} collides")
            seen.add(const)
            rows.append(([], [const, name, f"= {_go_string(value)}"]))
        return [
            *go_comment(docs),
            f"type {name} string",
            "",
            f"// Values of {name}.",
            "const (",
            *go_aligned(rows),
            ")",
        ]

    def component(self, name: str) -> None:
        """Declare the Go type of one component schema."""
        schema = self.schemas[name]
        go_name = self.names[name]
        description = (
            str(schema.get("description", "")) if isinstance(schema, dict) else ""
        )
        intro = f"{go_name} is the {name} schema of the OpenAPI document."
        docs = comment_lines(intro, description)
        if isinstance(schema, dict) and schema.get("deprecated"):
            docs.extend(["", "Deprecated: Deprecated in the OpenAPI document."])
        kind = self.component_kind(name)
        if kind == "enum":
            self._claim(go_name)
            self.blocks.append(self.enum(go_name, list(schema["enum"]), docs))
        elif kind == "struct":
            self.struct(go_name, schema, docs)
        else:
            self._claim(go_name)
            slot = len(self.blocks)
            self.blocks.append([])
            item = self.type_of(
                schema, go_name + "Value", origin=f"a value of {go_name}"
            )
            self.blocks[slot] = [*go_comment(docs), f"type {go_name} = {item.expr}"]

    # Operations -----------------------------------------------------------

    def operation(self, op: Operation) -> list[str]:
        """Declare the types of one operation and return its method."""
        label = f"{op.method.upper()} {op.path}"
        base = pascal_case(op.base_name)
        args = ["ctx context.Context"]
        body_lines: list[str] = [
            f"\treq := newRequest({_go_string(op.method.upper())}, {_go_string(op.path)})"
        ]
        used = set(_GO_METHOD_LOCALS)
        for param in op.path_parameters:
            if self._param_kind(param, label) != "string":
                raise GenerationError(f"{label}: path parameters must be strings")
            arg = go_arg_name(param.name)
            if arg in used:
                raise GenerationError(f"{label}: duplicate parameter name {arg}")
            used.add(arg)
            args.append(f"{arg} string")
            body_lines.append(f"\treq.pathParam({_go_string(param.name)}, {arg})")

        if op.body is not None:
            body_type = self._body_type(op, base)
            if op.body_required:
                args.append(f"body {body_type}")
                body_lines.append("\treq.setBody(body)")
            else:
                args.append(f"body *{body_type}")
                body_lines.extend(
                    ["\tif body != nil {", "\t\treq.setBody(body)", "\t}"]
                )

        options = op.options_parameters
        if options:
            params_name = self._params(op, base, options)
            has_required = any(p.required for p in options)
            args.append(f"params {'' if has_required else '*'}{params_name}")
            setters = [self._param_setter(p, label) for p in options]
            if has_required:
                body_lines.extend("\t" + s for s in setters)
            else:
                body_lines.append("\tif params != nil {")
                body_lines.extend("\t\t" + s for s in setters)
                body_lines.append("\t}")

        docs = [
            f"{base} calls {label} (operation {op.operation_id}).",
            *operation_docs(op)[:2],
        ]
        if op.binding == "ndjson":
            returns = "(*EventStream, error)"
            body_lines.append("\treturn c.stream(ctx, req)")
            docs.append(
                "The response is NDJSON, read one event at a time; close the "
                "returned stream when done."
            )
        else:
            result, kind = self._response(op, base)
            if result is None:
                returns = "error"
                body_lines.append("\treturn c.call(ctx, req, nil)")
            else:
                pointer = kind == "struct"
                returns = f"({'*' if pointer else ''}{result}, error)"
                zero = "nil" if pointer or kind not in _GO_ZERO else _GO_ZERO[kind]
                body_lines.extend(
                    [
                        f"\tvar out {result}",
                        "\tif err := c.call(ctx, req, &out); err != nil {",
                        f"\t\treturn {zero}, err",
                        "\t}",
                        f"\treturn {'&' if pointer else ''}out, nil",
                    ]
                )
        if op.deprecated:
            docs.append("Deprecated: Deprecated in the OpenAPI document.")
        signature = f"func (c *Client) {base}({', '.join(args)}) {returns} {{"
        if len(signature) > 100:
            signature_lines = [
                f"func (c *Client) {base}(",
                *[f"\t{a}," for a in args],
                f") {returns} {{",
            ]
        else:
            signature_lines = [signature]
        return [
            *go_comment(comment_lines(*docs)),
            *signature_lines,
            *body_lines,
            "}",
        ]

    def _param_kind(self, param: Parameter, label: str) -> str:
        item = self.type_of(param.schema, "", param.name)
        if item.kind not in _GO_SCALARS:
            raise GenerationError(f"{label}: unsupported parameter schema")
        return "string" if item.kind == "enum" else item.kind

    def _params(self, op: Operation, base: str, options: list[Parameter]) -> str:
        name = self._claim(f"{base}Params")
        label = f"{op.method.upper()} {op.path}"
        rows = []
        seen: set[str] = set()
        for param in options:
            field_name = go_field_name(param.name)
            if field_name in seen:
                raise GenerationError(f"{label}: duplicate parameter {field_name}")
            seen.add(field_name)
            item = self.type_of(param.schema, "", param.name)
            kind = self._param_kind(param, label)
            if param.required or kind == "string":
                expr = item.expr
            else:
                expr = "*" + item.expr
            where = "header" if param.location == "header" else "query parameter"
            docs = comment_lines(
                f"{field_name} is sent as the {param.name} {where}"
                + ("." if param.required else " when set."),
                param.description,
            )
            rows.append((docs, [field_name, expr]))
        lines = [
            *go_comment([f"{name} holds the query and header parameters of {label}."]),
            f"type {name} struct {{",
        ]
        for docs, (field_name, expr) in rows:
            lines.extend(go_comment(docs, "\t"))
            lines.append(f"\t{field_name} {expr}")
        lines.append("}")
        self.blocks.append(lines)
        return name

    def _param_setter(self, param: Parameter, label: str) -> str:
        field = "params." + go_field_name(param.name)
        name = _go_string(param.name)
        kind = self._param_kind(param, label)
        item = self.type_of(param.schema, "", param.name)
        value = f"string({field})" if item.kind == "enum" else field
        if param.location == "header":
            if kind != "string":
                raise GenerationError(f"{label}: header parameters must be strings")
            return f"req.setHeader({name}, {value})"
        if param.required:
            if kind == "string":
                return f"req.queryRequired({name}, {value})"
            self.imports.add("strconv")
            formatted = {
                "int": f"strconv.Itoa({field})",
                "bool": f"strconv.FormatBool({field})",
                "number": f"strconv.FormatFloat({field}, 'g', -1, 64)",
            }[kind]
            return f"req.queryRequired({name}, {formatted})"
        if kind == "string":
            return f"req.queryString({name}, {value})"
        helper = {"int": "queryInt", "bool": "queryBool", "number": "queryNumber"}[kind]
        return f"req.{helper}({name}, {field})"

    def _body_type(self, op: Operation, base: str) -> str:
        schema = op.body
        if isinstance(schema, dict) and "$ref" in schema:
            return self.type_of(schema, "").expr
        variants = schema.get("oneOf") if isinstance(schema, dict) else None
        if variants and all(isinstance(v, dict) and "$ref" in v for v in variants):
            name = self._claim(f"{base}Body")
            marker = f"is{name}"
            members = [self.names[ref_name(v["$ref"])] for v in variants]
            lines = [
                *go_comment(
                    comment_lines(
                        f"{name} is the request body of {op.method.upper()} "
                        f"{op.path}: one of {', '.join(members)}."
                    )
                ),
                f"type {name} interface {{",
                f"\t{marker}()",
                "}",
            ]
            for member in members:
                lines.extend(
                    [
                        "",
                        f"func ({member}) {marker}() {{}}",
                    ]
                )
            self.blocks.append(lines)
            return name
        name = f"{base}Body"
        item = self.type_of(
            schema, name, origin=f"the request body of {op.method.upper()} {op.path}"
        )
        if item.kind == "struct" and item.expr == name:
            return name
        self._claim(name)
        self.blocks.append(
            [
                f"// {name} is the request body of {op.method.upper()} {op.path}.",
                f"type {name} = {item.expr}",
            ]
        )
        return name

    def _response(self, op: Operation, base: str) -> tuple[str | None, str]:
        schema = op.response
        if schema is None:
            return None, ""
        if isinstance(schema, dict) and "$ref" in schema:
            item = self.type_of(schema, "")
            return item.expr, item.kind
        name = f"{base}Response"
        label = f"the response body of {op.method.upper()} {op.path}"
        variants = schema.get("oneOf") if isinstance(schema, dict) else None
        if variants and all(isinstance(v, dict) and "$ref" not in v for v in variants):
            self._claim(name)
            slot = len(self.blocks)
            self.blocks.append([])
            members = []
            for index, variant in enumerate(variants, start=1):
                title = str(variant.get("title", ""))
                variant_name = pascal_case(title) if title else f"{name}Variant{index}"
                item = self.type_of(
                    variant, variant_name, origin=f"one shape of {label}"
                )
                if item.kind != "struct" or item.expr != variant_name:
                    raise GenerationError(f"{name}: unsupported response variant")
                members.append(variant_name)
            self.imports.add("encoding/json")
            lines = [
                *go_comment(
                    comment_lines(
                        f"{name} is {label}: one of {', '.join(members)}, in "
                        "the shape of the request that was sent. Decode it with "
                        "the As method for that shape.",
                    )
                ),
                f"type {name} struct {{",
                "\traw json.RawMessage",
                "}",
                "",
                "// MarshalJSON returns the response body unchanged.",
                f"func (v {name}) MarshalJSON() ([]byte, error) {{",
                "\treturn marshalRaw(v.raw)",
                "}",
                "",
                "// UnmarshalJSON keeps a copy of the response body.",
                f"func (v *{name}) UnmarshalJSON(data []byte) error {{",
                "\tv.raw = cloneRaw(data)",
                "\treturn nil",
                "}",
                "",
                "// Raw returns a copy of the response body.",
                f"func (v {name}) Raw() json.RawMessage {{",
                "\treturn cloneRaw(v.raw)",
                "}",
            ]
            for member in members:
                lines.extend(
                    [
                        "",
                        f"// As{member} decodes the response as {member}.",
                        f"func (v {name}) As{member}() (*{member}, error) {{",
                        f"\tvar out {member}",
                        f"\tif err := decodeVariant(v.raw, &out); err != nil {{",
                        "\t\treturn nil, err",
                        "\t}",
                        "\treturn &out, nil",
                        "}",
                    ]
                )
            self.blocks[slot] = lines
            return name, "struct"
        item = self.type_of(schema, name, origin=label)
        if item.kind == "struct" and item.expr == name:
            return name, "struct"
        self._claim(name)
        self.blocks.append([f"// {name} is {label}.", f"type {name} = {item.expr}"])
        kind = "map" if item.kind in {"map", "slice", "any"} else item.kind
        return name, kind

    # Rendering ------------------------------------------------------------

    def render(self) -> str:
        """Return the complete ``client_gen.go`` source."""
        operations = collect_operations(self.document)
        for name in sorted(self.schemas):
            self.component(name)
        component_blocks = self.blocks
        self.blocks = []
        methods = [self.operation(op) for op in operations]
        operation_blocks = self.blocks
        enum_blocks = []
        for name, values in sorted(self.shared_enums.items()):
            self._claim(name)
            enum_blocks.append(
                self.enum(
                    name,
                    values,
                    [
                        f"{name} is a value the service accepts wherever the schemas "
                        "use this list."
                    ],
                )
            )
        imports = sorted(self.imports)
        out = [
            f"// {_GENERATED_NOTICE}",
            "// Regenerate with `go generate` after docs/api/openapi.json changes.",
            "",
            "package openmed",
            "",
            "import (",
            *[f"\t{_go_string(path)}" for path in imports],
            ")",
            "",
            "// OpenAPIVersion is the version of the OpenAPI document this client was",
            "// generated from.",
            f"const OpenAPIVersion = {_go_string(str(self.document.get('info', {}).get('version', '')))}",
        ]
        for section in (enum_blocks, component_blocks, operation_blocks, methods):
            for block in section:
                if block:
                    out.append("")
                    out.extend(block)
        return "\n".join(out) + "\n"


def _schema_default(schema: Mapping[str, Any]) -> Any:
    if "default" in schema:
        return schema["default"]
    for key in ("anyOf", "oneOf"):
        for member in schema.get(key, []):
            if isinstance(member, dict) and "default" in member:
                return member["default"]
    return None


def _zero_rejected(schema: Mapping[str, Any]) -> bool:
    candidates = [schema, *schema.get("anyOf", []), *schema.get("oneOf", [])]
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        minimum = candidate.get("minimum")
        exclusive = candidate.get("exclusiveMinimum")
        if (isinstance(minimum, (int, float)) and minimum > 0) or (
            isinstance(exclusive, (int, float)) and exclusive >= 0
        ):
            return True
    return False


def render_go(document: Mapping[str, Any]) -> str:
    """Return the generated Go client for ``document``.

    Args:
        document: The parsed OpenAPI document.

    Returns:
        The source of ``clients/go/client_gen.go``.
    """
    return GoRenderer(document).render()


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

TARGETS: dict[str, tuple[Path, Callable[[Mapping[str, Any]], str]]] = {
    "go": (GO_OUTPUT, render_go),
    "typescript": (TYPESCRIPT_OUTPUT, render_typescript),
}


def load_document(path: Path = OPENAPI_PATH) -> dict[str, Any]:
    """Read and parse an OpenAPI document."""
    return json.loads(path.read_text(encoding="utf-8"))


def render_targets(
    document: Mapping[str, Any], targets: Iterable[str] | None = None
) -> dict[Path, str]:
    """Render the selected targets.

    Args:
        document: The parsed OpenAPI document.
        targets: Target names; every target when omitted.

    Returns:
        The generated source keyed by output path.
    """
    names = list(TARGETS) if targets is None else list(targets)
    return {TARGETS[name][0]: TARGETS[name][1](document) for name in names}


def stale_outputs(rendered: Mapping[Path, str]) -> list[Path]:
    """Return the outputs whose committed text differs from ``rendered``."""
    return [
        path
        for path, text in rendered.items()
        if not path.is_file() or path.read_text(encoding="utf-8") != text
    ]


def main(argv: list[str] | None = None) -> int:
    """Run the generator command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--check", action="store_true", help="fail when a generated file is stale"
    )
    parser.add_argument(
        "--target",
        action="append",
        choices=sorted(TARGETS),
        help="render only this target (repeatable)",
    )
    parser.add_argument(
        "--openapi", type=Path, default=OPENAPI_PATH, help="OpenAPI document to read"
    )
    args = parser.parse_args(argv)
    try:
        rendered = render_targets(load_document(args.openapi), args.target)
    except GenerationError as error:
        print(f"generate_rest_clients: {error}", file=sys.stderr)
        return 2
    if args.check:
        stale = stale_outputs(rendered)
        for path in stale:
            print(
                f"stale generated REST client: {path.relative_to(ROOT).as_posix()} "
                "(run `python scripts/generate_rest_clients.py`)",
                file=sys.stderr,
            )
        return 1 if stale else 0
    for path, text in rendered.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
