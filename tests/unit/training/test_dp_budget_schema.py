"""Offline tests for the privacy-budget policy JSON Schema export (#3121)."""

from __future__ import annotations

import copy
import hashlib
import json
import socket
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry

from openmed.training import dp_budget_schema as schema_module
from openmed.training.dp_budget_policy import (
    DP_BUDGET_MAX_EPSILON,
    DP_BUDGET_POLICY_FIELDS,
    DP_BUDGET_POLICY_SCHEMA_VERSION,
    DPAccountant,
    DPBudgetPolicyError,
    DPBudgetScope,
    DPComposition,
    DPExhaustion,
    build_dp_budget_policy,
    validate_dp_budget_policy,
)
from openmed.training.dp_budget_schema import (
    DP_BUDGET_POLICY_JSON_SCHEMA_ID,
    build_dp_budget_policy_schema,
    render_dp_budget_policy_schema,
)
from openmed.utils.stability import read_module_stability
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

_GOLDEN_SCHEMA_SHA256 = (
    "01a3cb6d3b3bdf4f34ecd0a1fc5d63c28e4b7af56771485d57b1b16f68f61c5b"
)
_NUMERIC_FIELDS = ("max_epsilon", "max_delta", "delta_prime")


def _validator() -> Draft202012Validator:
    # An empty registry with no retrieval: any non-local reference would fail.
    return Draft202012Validator(build_dp_budget_policy_schema(), registry=Registry())


def _schema_valid(payload: object) -> bool:
    return _validator().is_valid(payload)


def _policy(**changes: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "policy_id": "round-policy",
        "max_epsilon": 8.0,
        "max_delta": 1e-5,
        "epsilon_scope": DPBudgetScope.TOTAL,
        "delta_scope": DPBudgetScope.TOTAL,
        "accountant": DPAccountant.RENYI,
        "composition": DPComposition.BASIC,
        "exhaustion": DPExhaustion.FAIL_CLOSED,
    }
    values.update(changes)
    return build_dp_budget_policy(**values).to_dict()


def _cannot_reach_network(*args: object, **kwargs: object) -> None:
    raise AssertionError("network access attempted")


VALID_POLICIES = {
    "total_basic": {},
    "per_round_capped": {
        "epsilon_scope": DPBudgetScope.PER_ROUND,
        "delta_scope": DPBudgetScope.PER_ROUND,
        "min_rounds": 2,
        "max_rounds": 50,
    },
    "advanced_composition": {
        "composition": DPComposition.ADVANCED,
        "delta_prime": 1e-6,
        "accountant": DPAccountant.GAUSSIAN,
    },
    "boundary": {
        "max_epsilon": DP_BUDGET_MAX_EPSILON,
        "max_delta": 0.999999,
        "accountant": DPAccountant.ZCDP,
        "exhaustion": DPExhaustion.REQUIRE_REVIEW,
        "max_rounds": 1,
    },
    "integer_epsilon": {"max_epsilon": 3, "exhaustion": DPExhaustion.REFUSE_ROUND},
}


# --- the schema document ----------------------------------------------------


def test_schema_is_a_valid_draft_2020_12_document() -> None:
    schema = build_dp_budget_policy_schema()
    Draft202012Validator.check_schema(schema)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["$id"] == DP_BUDGET_POLICY_JSON_SCHEMA_ID
    assert DP_BUDGET_POLICY_JSON_SCHEMA_ID == (
        "urn:openmed:training:dp_budget_policy:openmed.training.dp_budget_policy.v1"
    )
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False


def test_rendering_is_byte_stable_and_pinned() -> None:
    text = render_dp_budget_policy_schema()
    assert text == render_dp_budget_policy_schema()
    assert text == json.dumps(
        build_dp_budget_policy_schema(),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    assert text.isascii()
    assert hashlib.sha256(text.encode("ascii")).hexdigest() == _GOLDEN_SCHEMA_SHA256


def test_every_build_is_a_fresh_mapping() -> None:
    first = build_dp_budget_policy_schema()
    first["properties"]["accountant"]["enum"].append("permissive")
    first["required"].clear()
    assert build_dp_budget_policy_schema() != first
    assert (
        "permissive"
        not in build_dp_budget_policy_schema()["properties"]["accountant"]["enum"]
    )


def _refs(node: object) -> list[str]:
    if isinstance(node, dict):
        found = [node["$ref"]] if "$ref" in node else []
        return found + [ref for value in node.values() for ref in _refs(value)]
    if isinstance(node, list):
        return [ref for value in node for ref in _refs(value)]
    return []


def test_every_reference_resolves_inside_the_document() -> None:
    schema = build_dp_budget_policy_schema()
    refs = _refs(schema)
    assert refs
    for ref in refs:
        assert ref.startswith("#/")
        target: Any = schema
        for part in ref[2:].split("/"):
            target = target[part]
        assert isinstance(target, dict)
    text = render_dp_budget_policy_schema()
    assert text.count("https://") == 1  # the dialect identifier only
    assert "http://" not in text


def test_validation_is_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "socket", _cannot_reach_network)
    monkeypatch.setattr(socket, "create_connection", _cannot_reach_network)
    assert _schema_valid(_policy())
    assert not _schema_valid({**_policy(), "accountant": "unknown"})


def test_module_declares_the_experimental_marker() -> None:
    assert read_module_stability(Path(schema_module.__file__)) == {
        "level": "experimental",
        "feature": "private_learning",
        "ga_target": "7.0",
    }
    assert set(schema_module.__all__) == {
        "DP_BUDGET_POLICY_JSON_SCHEMA_ID",
        "build_dp_budget_policy_schema",
        "render_dp_budget_policy_schema",
    }


# --- drift against the policy contract --------------------------------------


def test_schema_is_generated_from_the_policy_contract() -> None:
    schema = build_dp_budget_policy_schema()
    properties = schema["properties"]
    assert list(properties) == list(DP_BUDGET_POLICY_FIELDS)
    assert schema["required"] == list(DP_BUDGET_POLICY_FIELDS)
    assert properties["schema_version"]["const"] == DP_BUDGET_POLICY_SCHEMA_VERSION
    assert properties["accountant"]["enum"] == [item.value for item in DPAccountant]
    assert properties["composition"]["enum"] == [item.value for item in DPComposition]
    assert properties["exhaustion"]["enum"] == [item.value for item in DPExhaustion]
    assert schema["$defs"]["scope"]["enum"] == [item.value for item in DPBudgetScope]
    assert properties["max_epsilon"]["maximum"] == DP_BUDGET_MAX_EPSILON


def test_a_new_policy_field_without_a_schema_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Negative control for the drift guard: the policy contract gains a
    # field the schema does not describe.
    monkeypatch.setattr(
        schema_module,
        "DP_BUDGET_POLICY_FIELDS",
        (*DP_BUDGET_POLICY_FIELDS, "synthetic_new_field"),
    )
    with pytest.raises(DPBudgetPolicyError) as caught:
        build_dp_budget_policy_schema()
    assert "synthetic_new_field" not in str(caught.value)


def _candidates() -> list[tuple[str, dict[str, Any]]]:
    base = _policy()
    rows: list[tuple[str, dict[str, Any]]] = [("base", base)]
    changes: list[dict[str, Any]] = [
        {"max_epsilon": value}
        for value in (0, -1, 1e-9, 8, DP_BUDGET_MAX_EPSILON, 1000.0001, True, "8")
    ]
    changes += [
        {"max_delta": value}
        for value in (0, 1e-12, 0.5, 0.999, 1, 1.5, -0.1, False, None)
    ]
    changes += [{"delta_prime": value} for value in (0, 0.0, -0.0, 1e-7, -1e-7, 1, "0")]
    changes += [
        {"composition": "advanced", "delta_prime": value}
        for value in (0, 1e-7, 1e-6, 9.9e-6, 1e-5, 2e-5)
    ]
    changes += [{"min_rounds": value} for value in (0, 1, 2, -3, True, "1", None)]
    changes += [{"min_rounds": 5, "max_rounds": value} for value in (3, 5, 6)]
    changes += [
        {"max_rounds": value} for value in (None, 0, 1, 7, 10**30, True, "3", -2)
    ]
    changes += [
        {scope: "per_round", "max_rounds": rounds}
        for scope in ("epsilon_scope", "delta_scope")
        for rounds in (None, 1, 100)
    ]
    changes += [
        {field: value}
        for field in ("epsilon_scope", "delta_scope")
        for value in ("all", "", None, "TOTAL")
    ]
    changes += [{"accountant": value} for value in ("moments", "", None, "RENYI", 1)]
    changes += [{"composition": value} for value in ("optimal", None)]
    changes += [
        {"exhaustion": value} for value in ("continue", "warn", "ignore", "allow", None)
    ]
    changes += [
        {"policy_id": value}
        for value in ("a", "Round", "1round", "a" * 64, "a" * 65, "a\n", "", 7)
    ]
    changes += [
        {"schema_version": value}
        for value in ("openmed.training.dp_budget_policy.v2", None)
    ]
    for change in changes:
        row = dict(base)
        row.update(change)
        rows.append((json.dumps(change, sort_keys=True, default=str), row))
    return rows


def _cross_field_only(payload: dict[str, Any]) -> bool:
    """Return whether the runtime may reject ``payload`` for a documented reason."""

    numbers = (int, float)
    delta_prime = payload.get("delta_prime")
    max_delta = payload.get("max_delta")
    if (
        type(delta_prime) in numbers
        and type(max_delta) in numbers
        and delta_prime >= max_delta
    ):
        return True
    min_rounds = payload.get("min_rounds")
    max_rounds = payload.get("max_rounds")
    return (
        type(min_rounds) is int and type(max_rounds) is int and max_rounds < min_rounds
    )


def test_schema_agrees_with_the_runtime_validator() -> None:
    validator = _validator()
    checked = documented = 0
    for label, payload in _candidates():
        runtime_valid = validate_dp_budget_policy(payload).valid
        schema_valid = validator.is_valid(payload)
        # The schema never rejects a complete policy the runtime accepts ...
        if runtime_valid:
            assert schema_valid, label
        # ... and accepts nothing more than the documented cross-field rules.
        if schema_valid and not runtime_valid:
            assert _cross_field_only(payload), label
        checked += 1
        documented += schema_valid and not runtime_valid
    assert checked > 80
    assert documented >= 3  # the cross-field candidates above


# --- acceptance cases -------------------------------------------------------


@pytest.mark.parametrize("name", sorted(VALID_POLICIES))
def test_valid_policies_pass(name: str) -> None:
    payload = _policy(**VALID_POLICIES[name])
    assert validate_dp_budget_policy(payload).valid
    assert _schema_valid(payload)
    assert _schema_valid(json.loads(json.dumps(payload)))


@pytest.mark.parametrize("field", _NUMERIC_FIELDS)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_fail(field: str, value: float) -> None:
    payload = _policy(composition=DPComposition.ADVANCED, delta_prime=1e-6)
    payload[field] = value
    assert not validate_dp_budget_policy(payload).valid
    assert not _schema_valid(payload)


@pytest.mark.parametrize("field", DP_BUDGET_POLICY_FIELDS)
def test_omitting_any_field_fails_instead_of_taking_a_default(field: str) -> None:
    payload = _policy()
    del payload[field]
    assert not _schema_valid(payload)


@pytest.mark.parametrize(
    "changes",
    [
        {"epsilon_scope": "per_round", "max_rounds": None},
        {"delta_scope": "per_round", "max_rounds": None},
        {"exhaustion": "continue"},
        {"exhaustion": "warn"},
        {"exhaustion": "ignore"},
    ],
)
def test_permissive_defaults_fail(changes: dict[str, Any]) -> None:
    payload = _policy()
    payload.update(changes)
    assert not validate_dp_budget_policy(payload).valid
    assert not _schema_valid(payload)


@pytest.mark.parametrize("accountant", ["moments", "prv", "RENYI", "", None])
def test_unknown_accountants_fail(accountant: object) -> None:
    payload = _policy()
    payload["accountant"] = accountant
    assert not validate_dp_budget_policy(payload).valid
    assert not _schema_valid(payload)


@pytest.mark.parametrize(
    "case",
    FORBIDDEN_FIELD_CASES,
    ids=[case.reason_code for case in FORBIDDEN_FIELD_CASES],
)
def test_extra_fields_fail(case: Any) -> None:
    payload = _policy()
    payload[case.field] = copy.deepcopy(case.value)
    assert not validate_dp_budget_policy(payload).valid
    assert not _schema_valid(payload)


@pytest.mark.parametrize(
    "changes",
    [
        {"max_epsilon": "8.0"},
        {"max_epsilon": True},
        {"max_epsilon": 0},
        {"max_epsilon": DP_BUDGET_MAX_EPSILON * 2},
        {"max_delta": 1},
        {"max_delta": 0},
        {"delta_prime": 1e-9},
        {"composition": "advanced", "delta_prime": 0},
        {"min_rounds": 0},
        {"min_rounds": True},
        {"max_rounds": 0},
        {"max_rounds": "10"},
        {"policy_id": "Round-Policy"},
        {"policy_id": "round-policy\n"},
        {"policy_id": "r" * 65},
        {"schema_version": "openmed.training.dp_budget_policy.v2"},
        {"epsilon_scope": "lifetime"},
    ],
)
def test_malformed_policies_fail(changes: dict[str, Any]) -> None:
    payload = _policy()
    payload.update(changes)
    assert not validate_dp_budget_policy(payload).valid
    assert not _schema_valid(payload)


@pytest.mark.parametrize("payload", [None, [], "policy", 8.0, True])
def test_non_object_documents_fail(payload: object) -> None:
    assert not _schema_valid(payload)


def test_cross_field_rules_stay_with_the_runtime() -> None:
    # Documented gap: JSON Schema cannot compare two fields.
    payload = _policy(composition=DPComposition.ADVANCED, delta_prime=1e-6)
    payload["delta_prime"] = payload["max_delta"]
    assert _schema_valid(payload)
    assert not validate_dp_budget_policy(payload).valid
    rounds = _policy(min_rounds=5, max_rounds=6)
    rounds["max_rounds"] = 4
    assert _schema_valid(rounds)
    assert not validate_dp_budget_policy(rounds).valid
