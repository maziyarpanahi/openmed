"""The route-table file format: a registered JSON Schema with pointer errors.

Operators write route tables by hand, and a mistake there changes where
clinical text goes. The format is the bundled JSON Schema
``model_route_table.schema.json`` (``$id``
``https://openmed.life/schemas/model_route_table.schema.json``), registered in
the schema contract registry and covered by the schema fingerprint snapshots.

:func:`route_table_schema_error` checks a parsed document against the schema
and reports the first problem as a reason code plus the JSON pointer of the
offending field, for example ``("missing_field",
"/providers/1/egress_class")``. It never reports the value. Unknown keys are
named in the pointer only when the key is a plain identifier.

:meth:`openmed.service.model_router.RouteTable.from_mapping` and
:meth:`~openmed.service.model_router.RouteTable.from_file` run this check
before any semantic check, so every table that loads conforms to the schema.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final, Optional

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

if TYPE_CHECKING:
    from openmed.core.schemas.contract_registry import SchemaContractRegistry

ROUTE_TABLE_SCHEMA_NAME: Final = "model_route_table"
"""Catalog name of the route-table schema in ``SCHEMA_NAMES``."""

ROUTE_TABLE_SCHEMA_ID: Final = (
    "https://openmed.life/schemas/model_route_table.schema.json"
)
"""``$id`` of the route-table schema."""

ROUTE_TABLE_SCHEMA_PATH: Final = (
    "openmed/core/schemas/json/model_route_table.schema.json"
)
"""Package path of the bundled route-table schema."""

ROUTE_TABLE_SCHEMA_VERSION: Final = 1
"""Route-table format version declared by the schema."""

ROUTE_TABLE_SCHEMA_OWNER: Final = "model-router"
"""Owner recorded in the schema contract registry."""

SCHEMA_ERROR_CODES: Final = frozenset(
    {
        "duplicate_value",
        "invalid_type",
        "invalid_value",
        "missing_field",
        "unknown_field",
    }
)
"""Reason codes :func:`route_table_schema_error` returns."""

_SAFE_KEY_RE: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
_VALIDATOR_REASONS: Final = {
    "additionalProperties": "unknown_field",
    "required": "missing_field",
    "type": "invalid_type",
    "uniqueItems": "duplicate_value",
}


@lru_cache(maxsize=1)
def route_table_schema() -> Mapping[str, Any]:
    """Return the bundled route-table JSON Schema.

    Returns:
        The parsed schema document. Treat it as read-only.
    """

    from openmed.core.schemas import load_schema

    return load_schema(ROUTE_TABLE_SCHEMA_NAME)


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    return Draft202012Validator(route_table_schema())


def route_table_schema_error(document: Any) -> Optional[tuple[str, str]]:
    """Return the first schema problem of a route-table document, if any.

    Problems are ordered by JSON pointer, so the same document always reports
    the same problem.

    Args:
        document: Parsed route-table document, for example from TOML or JSON.

    Returns:
        ``None`` when the document conforms, otherwise a reason code from
        :data:`SCHEMA_ERROR_CODES` and the RFC 6901 JSON pointer of the
        offending field (``""`` for the document root).
    """

    errors = [_describe(error) for error in _validator().iter_errors(document)]
    if not errors:
        return None
    _, reason, pointer = min(errors)
    return reason, pointer


def json_pointer(parts: Iterable[Any]) -> str:
    """Return the RFC 6901 pointer for a path of keys and indices.

    Args:
        parts: Object keys and array indices from the document root.

    Returns:
        The pointer, ``""`` for the root.
    """

    return "".join(
        "/" + str(part).replace("~", "~0").replace("/", "~1") for part in parts
    )


def register_schema_contracts(registry: SchemaContractRegistry) -> None:
    """Register the route-table schema in a schema contract registry.

    Args:
        registry: Registry to populate, normally
            :func:`openmed.core.schemas.contract_registry.default_schema_contract_registry`.

    Raises:
        SchemaContractError: If the contract is already registered.
    """

    from openmed.core.schemas.contract_registry import SchemaContract

    registry.register(
        SchemaContract(
            name=ROUTE_TABLE_SCHEMA_NAME,
            schema_id=ROUTE_TABLE_SCHEMA_ID,
            owner=ROUTE_TABLE_SCHEMA_OWNER,
            stability="experimental",
            declared_version=str(ROUTE_TABLE_SCHEMA_VERSION),
            kind="file",
            source=ROUTE_TABLE_SCHEMA_PATH,
        )
    )


def _describe(error: ValidationError) -> tuple[tuple[Any, ...], str, str]:
    path = list(error.absolute_path)
    reason = _VALIDATOR_REASONS.get(str(error.validator), "invalid_value")
    instance = error.instance
    if reason == "missing_field" and isinstance(instance, Mapping):
        missing = [
            name for name in _strings(error.validator_value) if name not in instance
        ]
        if missing:
            path.append(missing[0])
    elif reason == "unknown_field" and isinstance(instance, Mapping):
        known = error.schema.get("properties", {})
        unknown = sorted(
            key for key in instance if isinstance(key, str) and key not in known
        )
        if unknown and _SAFE_KEY_RE.fullmatch(unknown[0]):
            path.append(unknown[0])
    sort_key = tuple(
        (0, part, "") if isinstance(part, int) else (1, 0, str(part)) for part in path
    )
    return sort_key, reason, json_pointer(path)


def _strings(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, str)]
    return []


__all__ = [
    "ROUTE_TABLE_SCHEMA_ID",
    "ROUTE_TABLE_SCHEMA_NAME",
    "ROUTE_TABLE_SCHEMA_OWNER",
    "ROUTE_TABLE_SCHEMA_PATH",
    "ROUTE_TABLE_SCHEMA_VERSION",
    "SCHEMA_ERROR_CODES",
    "json_pointer",
    "register_schema_contracts",
    "route_table_schema",
    "route_table_schema_error",
]
