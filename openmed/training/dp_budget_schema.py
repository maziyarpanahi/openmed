"""Draft 2020-12 JSON Schema for privacy-budget policy records.

:class:`~openmed.training.dp_budget_policy.DPBudgetPolicy` is the versioned
contract a coordinator commits to before a federated round starts. This module
exports its canonical record, the output of ``DPBudgetPolicy.to_dict()``, as a
deterministic, self-contained Draft 2020-12 JSON Schema, so CI gates and other
implementations can validate a policy document without importing OpenMed.

The schema is generated from the policy module's field list, enums, bounds and
schema version. It reads no file, imports no validator, contacts no registry,
and every ``$ref`` is fragment-local. It is stricter than
:func:`~openmed.training.dp_budget_policy.validate_dp_budget_policy` in one
way: it requires every field, so a document that leans on a default fails
instead of inheriting it.

JSON Schema cannot compare two fields, so two rules stay with the runtime
validator: ``delta_prime`` must be below ``max_delta``, and ``max_rounds``
must be at least ``min_rounds``. JSON Schema also counts ``1.0`` as an
integer, while the runtime requires an integer value for round bounds. A
schema-valid record can therefore still be rejected at load time, never the
other way round. See ``docs/training/dp-budget-schema.md``.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Final

from openmed.training.dp_budget_policy import (
    DP_BUDGET_MAX_EPSILON,
    DP_BUDGET_POLICY_FIELDS,
    DP_BUDGET_POLICY_SCHEMA_VERSION,
    DPAccountant,
    DPBudgetPolicyError,
    DPBudgetScope,
    DPComposition,
    DPExhaustion,
)

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

DP_BUDGET_POLICY_JSON_SCHEMA_ID: Final = (
    f"urn:openmed:training:dp_budget_policy:{DP_BUDGET_POLICY_SCHEMA_VERSION}"
)
"""``$id`` of the exported schema, following the private-training catalog."""

_JSON_SCHEMA_DIALECT: Final = "https://json-schema.org/draft/2020-12/schema"
# Same identifier grammar as the runtime, anchored at the true end of input:
# ``$`` would also match before a trailing newline in Python regular
# expressions.
_POLICY_ID_PATTERN: Final = r"^[a-z][a-z0-9_.-]{0,63}(?![\s\S])"


def _values(kind: type[Enum]) -> list[str]:
    return [member.value for member in kind]


def _definitions() -> dict[str, Any]:
    return {
        "nonNegativeNumber": {
            "description": (
                "A number that is not negative. It is written as not(x < 0) "
                "rather than minimum 0 so that NaN, which compares false with "
                "every bound, is refused by validators that accept it."
            ),
            "type": "number",
            "not": {"exclusiveMaximum": 0},
        },
        "scope": {
            "description": "Unit scope of a numeric budget bound.",
            "type": "string",
            "enum": _values(DPBudgetScope),
        },
    }


def _field_schemas() -> dict[str, dict[str, Any]]:
    return {
        "policy_id": {
            "description": "Lowercase identifier of the committed policy.",
            "type": "string",
            "pattern": _POLICY_ID_PATTERN,
        },
        "max_epsilon": {
            "description": "Finite epsilon bound the policy grants.",
            "$ref": "#/$defs/nonNegativeNumber",
            "exclusiveMinimum": 0,
            "maximum": DP_BUDGET_MAX_EPSILON,
        },
        "max_delta": {
            "description": "Finite delta bound the policy grants, below one.",
            "$ref": "#/$defs/nonNegativeNumber",
            "exclusiveMinimum": 0,
            "exclusiveMaximum": 1,
        },
        "epsilon_scope": {"$ref": "#/$defs/scope"},
        "delta_scope": {"$ref": "#/$defs/scope"},
        "accountant": {
            "description": "Closed accountant family; an unknown one fails.",
            "type": "string",
            "enum": _values(DPAccountant),
        },
        "composition": {
            "description": "Closed composition rule.",
            "type": "string",
            "enum": _values(DPComposition),
        },
        "exhaustion": {
            "description": (
                "Behavior once the budget is exhausted; the vocabulary has no "
                "permissive member."
            ),
            "type": "string",
            "enum": _values(DPExhaustion),
        },
        "delta_prime": {
            "description": (
                "Advanced-composition slack. It must also be below max_delta, "
                "which only the runtime validator can check."
            ),
            "$ref": "#/$defs/nonNegativeNumber",
            "exclusiveMaximum": 1,
        },
        "min_rounds": {
            "description": "Inclusive lower bound on the rounds covered.",
            "type": "integer",
            "minimum": 1,
        },
        "max_rounds": {
            "description": (
                "Inclusive upper bound on the rounds covered, or null for no "
                "cap. It must also be at least min_rounds, which only the "
                "runtime validator can check."
            ),
            "type": ["integer", "null"],
            "minimum": 1,
        },
        "schema_version": {
            "type": "string",
            "const": DP_BUDGET_POLICY_SCHEMA_VERSION,
        },
    }


def _cross_field_rules() -> list[dict[str, Any]]:
    per_round = DPBudgetScope.PER_ROUND.value
    advanced = DPComposition.ADVANCED.value
    return [
        {
            "description": (
                "A per-round bound caps the total loss only with a round cap, "
                "so either per-round scope requires max_rounds."
            ),
            "if": {
                "anyOf": [
                    {
                        "required": ["epsilon_scope"],
                        "properties": {"epsilon_scope": {"const": per_round}},
                    },
                    {
                        "required": ["delta_scope"],
                        "properties": {"delta_scope": {"const": per_round}},
                    },
                ]
            },
            "then": {"properties": {"max_rounds": {"type": "integer"}}},
        },
        {
            "description": (
                "Advanced composition needs a positive delta_prime; every "
                "other rule needs it to be exactly zero."
            ),
            "if": {
                "required": ["composition"],
                "properties": {"composition": {"const": advanced}},
            },
            "then": {"properties": {"delta_prime": {"exclusiveMinimum": 0}}},
            "else": {"properties": {"delta_prime": {"const": 0}}},
        },
    ]


def build_dp_budget_policy_schema() -> dict[str, Any]:
    """Build the JSON Schema for a ``DPBudgetPolicy.to_dict()`` record.

    Returns:
        A new JSON-compatible Draft 2020-12 schema mapping. It is closed to
        unknown fields and requires every policy field. Mutating the returned
        mapping cannot affect a later export.

    Raises:
        DPBudgetPolicyError: If the policy field list and the schema's field
            table disagree, which means the policy contract changed without
            the schema.
    """

    schemas = _field_schemas()
    if set(schemas) != set(DP_BUDGET_POLICY_FIELDS):
        raise DPBudgetPolicyError(
            "privacy budget schema does not cover the policy fields"
        )
    return {
        "$schema": _JSON_SCHEMA_DIALECT,
        "$id": DP_BUDGET_POLICY_JSON_SCHEMA_ID,
        "title": "OpenMed privacy-budget policy",
        "type": "object",
        "additionalProperties": False,
        "required": list(DP_BUDGET_POLICY_FIELDS),
        "properties": {field: schemas[field] for field in DP_BUDGET_POLICY_FIELDS},
        "allOf": _cross_field_rules(),
        "$defs": _definitions(),
    }


def render_dp_budget_policy_schema() -> str:
    """Render the schema as byte-stable compact JSON.

    Returns:
        Sorted-key, compact, ASCII-only JSON text without a trailing newline.
    """

    return json.dumps(
        build_dp_budget_policy_schema(),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


__all__ = [
    "DP_BUDGET_POLICY_JSON_SCHEMA_ID",
    "build_dp_budget_policy_schema",
    "render_dp_budget_policy_schema",
]
