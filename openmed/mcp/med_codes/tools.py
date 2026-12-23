"""Tool registry and handlers for the PHI-free med-codes MCP server.

Every tool declares the ``phi_free`` data class, is read-only, idempotent and
closed-world, and takes codes or short terms only. The registry refuses any
other data class, so a PHI-capable tool can never be listed by this server.

The data class lives on :class:`MedCodesToolSpec` until the shared tool-spec
field lands; med-codes then switches to it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from openmed.core.errors import ConfigurationError

from .errors import MED_CODES_ERROR_CODES, MedCodesToolError
from .guard import MAX_TERM_CHARS, check_code, check_term
from .vocabularies import (
    SUPPORTED_SYSTEMS,
    CodeEntry,
    CodeTable,
    MedCodesVocabularies,
    canonical_system,
    normalize_code,
)

__all__ = [
    "MED_CODES_ERROR_CODES",
    "MED_CODES_REGISTRY",
    "PHI_CAPABLE",
    "PHI_FREE",
    "MedCodesToolError",
    "MedCodesToolRegistry",
    "MedCodesToolSpec",
    "call_med_codes_tool",
]

PHI_FREE = "phi_free"
PHI_CAPABLE = "phi_capable"
DATA_CLASS_META_KEY = "openmed.life/data_class"

Handler = Callable[[MedCodesVocabularies, Mapping[str, Any]], dict[str, Any]]

_LOGGER = logging.getLogger(__name__)
# Schema failures that have a more specific refusal code than
# invalid_arguments.
_SCHEMA_ERROR_CODES = {"maxLength": "input_too_long", "pattern": "invalid_code_format"}


@dataclass(frozen=True)
class MedCodesToolSpec:
    """Declaration of one med-codes tool.

    Attributes:
        name: Tool name advertised to MCP clients.
        title: Short human-readable title.
        description: What the tool does and what it accepts.
        input_schema: JSON Schema for the arguments.
        output_schema: JSON Schema for the structured result.
        data_class: ``phi_free`` for every med-codes tool.
    """

    name: str
    title: str
    description: str
    input_schema: Mapping[str, Any]
    output_schema: Mapping[str, Any]
    data_class: str = PHI_FREE
    read_only: bool = True
    destructive: bool = False
    idempotent: bool = True
    open_world: bool = False

    def annotations(self) -> dict[str, Any]:
        """Return MCP behaviour hints for this tool."""

        return {
            "title": self.title,
            "readOnlyHint": self.read_only,
            "destructiveHint": self.destructive,
            "idempotentHint": self.idempotent,
            "openWorldHint": self.open_world,
        }

    def document(self) -> dict[str, Any]:
        """Return a JSON-ready description, for listings and manifests."""

        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "data_class": self.data_class,
            "annotations": self.annotations(),
            "input_schema": deepcopy(dict(self.input_schema)),
            "output_schema": deepcopy(dict(self.output_schema)),
        }


@dataclass
class MedCodesToolRegistry:
    """Registry of med-codes tools; refuses anything that is not PHI-free."""

    _specs: dict[str, MedCodesToolSpec] = field(default_factory=dict)
    _handlers: dict[str, Handler] = field(default_factory=dict)

    def register(self, spec: MedCodesToolSpec, handler: Handler) -> None:
        """Register one tool.

        Raises:
            ConfigurationError: If the spec is not ``phi_free``, is not
                read-only and closed-world, or reuses a name.
        """

        if spec.data_class != PHI_FREE:
            raise ConfigurationError(
                "The med-codes server only registers phi_free tools.",
                details={"tool": spec.name, "data_class": spec.data_class},
            )
        if not spec.read_only or spec.destructive or spec.open_world:
            raise ConfigurationError(
                "Med-codes tools must be read-only, non-destructive and closed-world.",
                details={"tool": spec.name},
            )
        if spec.name in self._specs:
            raise ConfigurationError(
                "A med-codes tool with this name is already registered.",
                details={"tool": spec.name},
            )
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def specs(self) -> tuple[MedCodesToolSpec, ...]:
        """Return the registered specs in registration order."""

        return tuple(self._specs.values())

    def get(self, name: str) -> MedCodesToolSpec | None:
        """Return the spec registered under ``name``, if any."""

        return self._specs.get(name)

    def handler(self, name: str) -> Handler | None:
        """Return the handler registered under ``name``, if any."""

        return self._handlers.get(name)


_SYSTEM_PROPERTY = {
    "type": "string",
    "minLength": 1,
    "maxLength": 32,
    "description": (
        "Code system key: " + ", ".join(sorted(SUPPORTED_SYSTEMS)) + ". Common "
        "aliases such as ICD-10-CM are accepted."
    ),
}
_CROSSWALK_SYSTEM_PROPERTY = {
    "type": "string",
    "minLength": 1,
    "maxLength": 32,
    "description": (
        "Crosswalk code system key, for example icd10cn or chpo as a source "
        "and icd10 or hpo as a target. list_vocabularies names every one."
    ),
}
_CODE_PROPERTY = {
    "type": "string",
    "minLength": 1,
    "maxLength": 32,
    "pattern": "^[A-Za-z0-9][A-Za-z0-9:._-]*$",
    "description": "A single code, for example E11.9 or HP:0001945. Never text.",
}
_CODE_REF = {
    "type": "object",
    "additionalProperties": False,
    "required": ["code", "display"],
    "properties": {
        "code": {"type": "string"},
        "display": {"type": "string"},
        "billable": {"type": ["boolean", "null"]},
    },
}


def _object(
    properties: Mapping[str, Any], required: tuple[str, ...] = ()
) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": deepcopy(dict(properties)),
        "required": list(required),
    }


def _system_and_code_schema() -> dict[str, Any]:
    return _object(
        {"system": _SYSTEM_PROPERTY, "code": _CODE_PROPERTY}, ("system", "code")
    )


def _resolve(
    vocabularies: MedCodesVocabularies, arguments: Mapping[str, Any]
) -> tuple[CodeTable, str]:
    # The code is checked against its system's pattern before the table is
    # consulted, so a malformed code never reaches a lookup.
    key = canonical_system(arguments["system"])
    if key not in SUPPORTED_SYSTEMS:
        raise MedCodesToolError("unknown_system", details={"argument": "system"})
    code = check_code(key, normalize_code(key, arguments["code"]))
    table = vocabularies.table(key)
    if table is None:
        raise MedCodesToolError(
            "vocabulary_unavailable", details={"argument": "system", "system": key}
        )
    return table, code


def _code_ref(entry: CodeEntry) -> dict[str, Any]:
    return {"code": entry.code, "display": entry.display, "billable": entry.billable}


def _list_vocabularies(
    vocabularies: MedCodesVocabularies, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    return vocabularies.describe()


def _lookup_code(
    vocabularies: MedCodesVocabularies, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    table, code = _resolve(vocabularies, arguments)
    entry = table.entries.get(code)
    payload: dict[str, Any] = {"system": table.system, "code": code}
    if entry is None:
        return {**payload, "found": False}
    return {
        **payload,
        "found": True,
        "display": entry.display,
        "billable": entry.billable,
        "parent_codes": list(entry.parent_codes),
        "child_count": len(table.children.get(code, ())),
        "synonyms": list(entry.synonyms),
    }


def _validate_code(
    vocabularies: MedCodesVocabularies, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    table, code = _resolve(vocabularies, arguments)
    entry = table.entries.get(code)
    billable_only = bool(arguments.get("billable_only", False))
    if entry is None:
        reason = "unknown_code"
    elif billable_only and entry.billable is not True:
        reason = "not_billable"
    else:
        reason = "valid"
    return {
        "system": table.system,
        "code": code,
        "valid": reason == "valid",
        "reason": reason,
        "billable": None if entry is None else entry.billable,
    }


def _code_ancestors(
    vocabularies: MedCodesVocabularies, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    table, code = _resolve(vocabularies, arguments)
    if code not in table.entries:
        return {"system": table.system, "code": code, "found": False, "ancestors": []}
    return {
        "system": table.system,
        "code": code,
        "found": True,
        "ancestors": [
            _code_ref(entry) for entry in vocabularies.ancestors(table, code)
        ],
    }


def _code_children(
    vocabularies: MedCodesVocabularies, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    table, code = _resolve(vocabularies, arguments)
    if code not in table.entries:
        return {"system": table.system, "code": code, "found": False, "children": []}
    return {
        "system": table.system,
        "code": code,
        "found": True,
        "children": [
            _code_ref(table.entries[child]) for child in table.children.get(code, ())
        ],
    }


def _crosswalk_code(
    vocabularies: MedCodesVocabularies, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    source = canonical_system(arguments["source_system"])
    if source not in vocabularies.crosswalk_systems():
        raise MedCodesToolError("unknown_system", details={"argument": "source_system"})
    target = arguments.get("target_system")
    target_key = None if target is None else canonical_system(target)
    code = check_code(source, normalize_code(source, arguments["code"]))
    return {
        "source_system": source,
        "code": code,
        "mappings": vocabularies.map_code(source, code, target_key),
    }


def _search_terms(
    vocabularies: MedCodesVocabularies, arguments: Mapping[str, Any]
) -> dict[str, Any]:
    term = check_term(arguments["term"])
    system = arguments.get("system")
    key = None
    if system is not None:
        key = canonical_system(system)
        if key not in SUPPORTED_SYSTEMS and key not in vocabularies.crosswalk_systems():
            raise MedCodesToolError("unknown_system", details={"argument": "system"})
    matches, truncated = vocabularies.search(
        term, system=key, limit=int(arguments.get("limit", 10))
    )
    return {
        "results": [match.to_dict() for match in matches],
        "truncated": truncated,
    }


_FOUND_PROPERTIES = {
    "system": {"type": "string"},
    "code": {"type": "string"},
    "found": {"type": "boolean"},
}

_SPECS: tuple[tuple[MedCodesToolSpec, Handler], ...] = (
    (
        MedCodesToolSpec(
            name="list_vocabularies",
            title="List loaded vocabularies",
            description=(
                "List the code systems and crosswalks this server has loaded, "
                "with versions, code counts and content digests."
            ),
            input_schema=_object({}),
            output_schema=_object(
                {
                    "vocabularies": {"type": "array", "items": {"type": "object"}},
                    "crosswalks": {"type": "array", "items": {"type": "object"}},
                },
                ("vocabularies", "crosswalks"),
            ),
        ),
        _list_vocabularies,
    ),
    (
        MedCodesToolSpec(
            name="lookup_code",
            title="Look up a code",
            description=(
                "Return the display text, billable flag, parents and synonyms "
                "of one code in a loaded code system. Send a code, never text."
            ),
            input_schema=_system_and_code_schema(),
            output_schema=_object(
                {
                    **_FOUND_PROPERTIES,
                    "display": {"type": "string"},
                    "billable": {"type": ["boolean", "null"]},
                    "parent_codes": {"type": "array", "items": {"type": "string"}},
                    "child_count": {"type": "integer", "minimum": 0},
                    "synonyms": {"type": "array", "items": {"type": "string"}},
                },
                ("system", "code", "found"),
            ),
        ),
        _lookup_code,
    ),
    (
        MedCodesToolSpec(
            name="validate_code",
            title="Validate a code",
            description=(
                "Check whether a code exists in a loaded code system and, with "
                "billable_only, whether it is valid for billing."
            ),
            input_schema=_object(
                {
                    "system": _SYSTEM_PROPERTY,
                    "code": _CODE_PROPERTY,
                    "billable_only": {"type": "boolean", "default": False},
                },
                ("system", "code"),
            ),
            output_schema=_object(
                {
                    "system": {"type": "string"},
                    "code": {"type": "string"},
                    "valid": {"type": "boolean"},
                    "reason": {
                        "type": "string",
                        "enum": ["valid", "unknown_code", "not_billable"],
                    },
                    "billable": {"type": ["boolean", "null"]},
                },
                ("system", "code", "valid", "reason", "billable"),
            ),
        ),
        _validate_code,
    ),
    (
        MedCodesToolSpec(
            name="code_ancestors",
            title="List code ancestors",
            description=(
                "Return every ancestor of a code, nearest first, from the "
                "hierarchy of a loaded code system."
            ),
            input_schema=_system_and_code_schema(),
            output_schema=_object(
                {
                    **_FOUND_PROPERTIES,
                    "ancestors": {"type": "array", "items": _CODE_REF},
                },
                ("system", "code", "found", "ancestors"),
            ),
        ),
        _code_ancestors,
    ),
    (
        MedCodesToolSpec(
            name="code_children",
            title="List code children",
            description=(
                "Return the direct children of a code from the hierarchy of a "
                "loaded code system."
            ),
            input_schema=_system_and_code_schema(),
            output_schema=_object(
                {
                    **_FOUND_PROPERTIES,
                    "children": {"type": "array", "items": _CODE_REF},
                },
                ("system", "code", "found", "children"),
            ),
        ),
        _code_children,
    ),
    (
        MedCodesToolSpec(
            name="crosswalk_code",
            title="Map a code across systems",
            description=(
                "Map a source code to target codes through the bundled CC0 "
                "crosswalks, for example ICD-10 China to ICD-10 or Chinese HPO "
                "to HPO."
            ),
            input_schema=_object(
                {
                    "source_system": _CROSSWALK_SYSTEM_PROPERTY,
                    "code": _CODE_PROPERTY,
                    "target_system": _CROSSWALK_SYSTEM_PROPERTY,
                },
                ("source_system", "code"),
            ),
            output_schema=_object(
                {
                    "source_system": {"type": "string"},
                    "code": {"type": "string"},
                    "mappings": {
                        "type": "array",
                        "items": _object(
                            {
                                "target_system": {"type": "string"},
                                "target_code": {"type": "string"},
                                "target_display": {"type": "string"},
                                "crosswalk": {"type": "string"},
                                "crosswalk_version": {"type": "string"},
                            },
                            (
                                "target_system",
                                "target_code",
                                "target_display",
                                "crosswalk",
                                "crosswalk_version",
                            ),
                        ),
                    },
                },
                ("source_system", "code", "mappings"),
            ),
        ),
        _crosswalk_code,
    ),
    (
        MedCodesToolSpec(
            name="search_terms",
            title="Search code display terms",
            description=(
                "Find codes whose display text, synonyms or crosswalk aliases "
                "match a short clinical term such as 'type 2 diabetes'. Send "
                "a few words only, never a note, sentence or identifier."
            ),
            input_schema=_object(
                {
                    "term": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_TERM_CHARS,
                        "description": (
                            "A short clinical term of a few words. Notes, "
                            "sentences and identifiers are refused."
                        ),
                    },
                    "system": _SYSTEM_PROPERTY,
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 10,
                    },
                },
                ("term",),
            ),
            output_schema=_object(
                {
                    "results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["system", "code", "display", "match"],
                            "properties": {
                                "system": {"type": "string"},
                                "code": {"type": "string"},
                                "display": {"type": "string"},
                                "match": {
                                    "type": "string",
                                    "enum": ["exact", "prefix", "contains"],
                                },
                                "maps_to": {
                                    "type": "array",
                                    "items": {"type": "object"},
                                },
                            },
                        },
                    },
                    "truncated": {"type": "boolean"},
                },
                ("results", "truncated"),
            ),
        ),
        _search_terms,
    ),
)


def _default_registry() -> MedCodesToolRegistry:
    registry = MedCodesToolRegistry()
    for spec, handler in _SPECS:
        registry.register(spec, handler)
    return registry


MED_CODES_REGISTRY = _default_registry()


def call_med_codes_tool(
    vocabularies: MedCodesVocabularies,
    name: str,
    arguments: Mapping[str, Any] | None,
    *,
    registry: MedCodesToolRegistry = MED_CODES_REGISTRY,
) -> tuple[dict[str, Any], bool]:
    """Validate arguments, run one tool and return ``(payload, is_error)``.

    Error payloads are ``{"error": {"code", "message", "details"}}`` with a code
    from :data:`MED_CODES_ERROR_CODES`. Neither they nor the log lines this
    function writes include argument values.

    Args:
        vocabularies: Loaded vocabularies.
        name: Tool name.
        arguments: Tool arguments as received.
        registry: Registry to dispatch through.

    Returns:
        The structured payload and whether it is an error.
    """

    from jsonschema import Draft202012Validator

    try:
        spec = registry.get(name)
        handler = registry.handler(name)
        if spec is None or handler is None:
            raise MedCodesToolError("unknown_tool")
        payload = dict(arguments or {})
        errors = sorted(
            Draft202012Validator(dict(spec.input_schema)).iter_errors(payload),
            key=lambda error: list(error.absolute_path),
        )
        if errors:
            path = [str(part) for part in errors[0].absolute_path]
            raise MedCodesToolError(
                _SCHEMA_ERROR_CODES.get(errors[0].validator, "invalid_arguments"),
                details={"argument": path[0]} if path else {},
            )
        return handler(vocabularies, payload), False
    except MedCodesToolError as error:
        _LOGGER.info(
            "med-codes call refused: tool=%s code=%s",
            name if registry.get(name) is not None else "unregistered",
            error.code,
        )
        return {"error": error.to_dict()}, True
    except Exception as error:
        _LOGGER.warning(
            "med-codes tool failed: tool=%s error=%s", name, type(error).__name__
        )
        return {
            "error": {
                "code": "internal_error",
                "message": MED_CODES_ERROR_CODES["internal_error"],
                "details": {},
            }
        }, True
