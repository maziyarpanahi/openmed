# Privacy budget policy JSON Schema

!!! note "Experimental"
    `openmed.training.dp_budget_schema` is part of experimental private
    learning. It may change in a minor release until general availability,
    targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

A [privacy budget policy](dp-budget-policies.md) is a versioned record that a
coordinator commits to before a federated round. The record can be checked
without importing OpenMed: `build_dp_budget_policy_schema()` exports a
deterministic Draft 2020-12 JSON Schema for the canonical record that
`DPBudgetPolicy.to_dict()` emits and `DPBudgetPolicy.from_dict()` accepts.

```python
from jsonschema import Draft202012Validator

from openmed.training import (
    DPAccountant,
    DPBudgetScope,
    DPComposition,
    DPExhaustion,
    build_dp_budget_policy,
)
from openmed.training.dp_budget_schema import (
    build_dp_budget_policy_schema,
    render_dp_budget_policy_schema,
)

policy = build_dp_budget_policy(
    policy_id="round-policy",
    max_epsilon=8.0,
    max_delta=1e-5,
    epsilon_scope=DPBudgetScope.TOTAL,
    delta_scope=DPBudgetScope.TOTAL,
    accountant=DPAccountant.RENYI,
    composition=DPComposition.BASIC,
    exhaustion=DPExhaustion.REQUIRE_REVIEW,
)

validator = Draft202012Validator(build_dp_budget_policy_schema())
assert validator.is_valid(policy.to_dict())

schema_text = render_dp_budget_policy_schema()  # byte-stable, for a CI gate
```

The schema is generated from the policy module's field list, enums, bounds and
schema version, so it cannot drift from the contract silently: if a field is
added to `DP_BUDGET_POLICY_FIELDS` without a schema entry, the builder raises
`DPBudgetPolicyError`.

## What the schema binds

| Field | Schema rule |
| --- | --- |
| `policy_id` | String matching `[a-z][a-z0-9_.-]{0,63}`, anchored at the end of input. |
| `max_epsilon` | Finite number, `0 < max_epsilon <= 1e3`. |
| `max_delta` | Finite number, `0 < max_delta < 1`. |
| `epsilon_scope`, `delta_scope` | `total` or `per_round`. |
| `accountant` | `basic`, `renyi`, `zcdp` or `gaussian`; any other accountant fails. |
| `composition` | `basic` or `advanced`. |
| `exhaustion` | `fail_closed`, `refuse_round` or `require_review`; there is no permissive member. |
| `delta_prime` | Finite number, `0 <= delta_prime < 1`; positive for `advanced`, exactly zero otherwise. |
| `min_rounds` | Integer, at least 1. |
| `max_rounds` | Integer of at least 1, or `null`; it must be an integer when either scope is `per_round`. |
| `schema_version` | Exactly `openmed.training.dp_budget_policy.v1`. |

The record is closed: an unknown or identifying field fails, and every field is
required. `validate_dp_budget_policy()` fills documented defaults for omitted
optional fields; the schema does not, so a committed document states every
bound instead of inheriting one.

Booleans are never numbers. `NaN` has no JSON representation, but some parsers,
including Python's, accept it, and it compares false with every bound. The
schema therefore writes "not negative" as `not: {exclusiveMaximum: 0}`, which
`NaN` fails, and the upper bounds refuse both infinities.

## What stays with the runtime validator

JSON Schema cannot compare two fields, so `delta_prime < max_delta` and
`max_rounds >= min_rounds` are checked only by `validate_dp_budget_policy()`.
JSON Schema also counts `1.0` as an integer, while the runtime requires an
integer value for round bounds. A schema-valid record can therefore still be
rejected at load time, never the other way round; the focused tests compare
the schema with the runtime validator over a grid of valid and invalid records
to hold both directions.

## Determinism and references

`render_dp_budget_policy_schema()` emits sorted-key, compact, ASCII-only JSON,
and the focused tests pin its SHA-256 digest. The `$id` is
`urn:openmed:training:dp_budget_policy:openmed.training.dp_budget_policy.v1`,
following the [private-training schema catalog](private-training-schemas.md).
Every `$ref` points inside the document, so validation needs no network and no
schema registry.

This schema describes the coordinator's `DPBudgetPolicy` contract. The
committed epsilon-policy configuration of synthetic-data release keeps its own
schemas in `openmed.risk.privacy_budget_schema`.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/test_dp_budget_schema.py -q
```
