"""Offline tests for the public schema contract registry."""

from __future__ import annotations

import doctest
import json
from dataclasses import replace
from typing import Any

import pytest

from openmed.core.schemas import contract_registry
from openmed.core.schemas.contract_registry import (
    CONTRACT_REASONS,
    STABILITY_LEVELS,
    ContractFinding,
    SchemaContract,
    SchemaContractError,
    SchemaContractRegistry,
    normalize_schema_version,
    resolve_schema_contract,
)

PACKAGED_PATH = "openmed/core/schemas/json/clinical_evidence_packet.schema.json"
PACKAGED_ID = "https://openmed.life/schemas/clinical_evidence_packet.schema.json"
CANARY = "SYNTHETIC-PRIVATE-CANARY"


def synthetic_schema() -> dict[str, Any]:
    return {
        "$id": "urn:openmed:synthetic:note:openmed.synthetic_note.v1",
        "type": "object",
        "properties": {
            "schema_version": {"type": "string", "const": "openmed.synthetic_note.v1"}
        },
    }


def _contract(**overrides: Any) -> SchemaContract:
    fields: dict[str, Any] = {
        "name": "synthetic_note",
        "schema_id": "urn:openmed:synthetic:note:openmed.synthetic_note.v1",
        "owner": "synthetic-team",
        "stability": "experimental",
        "declared_version": "openmed.synthetic_note.v1",
        "kind": "code",
        "source": f"{__name__}:synthetic_schema",
    }
    fields.update(overrides)
    return SchemaContract(**fields)


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        (1, "1.0.0"),
        ("2", "2.0.0"),
        ("1.2.0", "1.2.0"),
        ("openmed.training.federated_round.v1", "1.0.0"),
        ("openmed.reviewer_disagreement.v3", "3.0.0"),
    ],
)
def test_declared_versions_normalise_to_semver(declared: Any, expected: str) -> None:
    assert normalize_schema_version(declared) == expected


@pytest.mark.parametrize(
    "declared", [True, -1, "", "1.2", "v1", "openmed.note.version1", CANARY, None]
)
def test_unrecognised_versions_are_refused_without_echo(declared: Any) -> None:
    with pytest.raises(SchemaContractError) as caught:
        normalize_schema_version(declared)

    assert caught.value.reason == "invalid_version"
    assert CANARY not in str(caught.value) + repr(caught.value.details)


def test_contract_derives_semver_and_serialises_value_free() -> None:
    contract = _contract()

    assert contract.version == "1.0.0"
    assert contract.ids == (contract.schema_id,)
    assert contract.to_dict() == {
        "name": "synthetic_note",
        "schema_id": "urn:openmed:synthetic:note:openmed.synthetic_note.v1",
        "legacy_ids": [],
        "owner": "synthetic-team",
        "stability": "experimental",
        "version": "1.0.0",
        "declared_version": "openmed.synthetic_note.v1",
        "kind": "code",
        "source": f"{__name__}:synthetic_schema",
    }


def test_label_contract_may_record_a_minor_but_not_another_major() -> None:
    assert _contract(version="1.2.0").version == "1.2.0"
    with pytest.raises(SchemaContractError) as caught:
        _contract(version="2.0.0")
    assert caught.value.reason == "invalid_version"
    assert caught.value.name == "synthetic_note"


def test_semver_contract_version_must_match_exactly() -> None:
    exact = _contract(declared_version="1.1.0")
    assert exact.version == "1.1.0"
    with pytest.raises(SchemaContractError) as caught:
        _contract(declared_version="1.1.0", version="1.2.0")
    assert caught.value.reason == "invalid_version"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"name": "Bad Name"}, "invalid_contract"),
        ({"owner": "Private Learning"}, "invalid_contract"),
        ({"stability": "beta"}, "invalid_contract"),
        ({"kind": "remote"}, "invalid_contract"),
        ({"source": "not a callable"}, "invalid_contract"),
        (
            {"kind": "file", "source": "openmed/../secrets.schema.json"},
            "invalid_contract",
        ),
        ({"schema_id": "https://example.org/schemas/note.json"}, "invalid_id"),
        ({"schema_id": "https://openmed.life/schemas/note.json?x=1"}, "invalid_id"),
        ({"schema_id": f"urn:openmed:{CANARY}"}, "invalid_id"),
        ({"legacy_ids": ["urn:openmed:synthetic:old"]}, "invalid_id"),
        (
            {"legacy_ids": ("urn:openmed:synthetic:note:openmed.synthetic_note.v1",)},
            "duplicate_id",
        ),
        ({"declared_version": 1}, "invalid_version"),
    ],
)
def test_malformed_contracts_fail_with_controlled_reasons(
    overrides: dict[str, Any], reason: str
) -> None:
    with pytest.raises(SchemaContractError) as caught:
        _contract(**overrides)

    assert caught.value.reason == reason
    assert caught.value.reason in CONTRACT_REASONS
    assert caught.value.code == "schema_contract_error"
    assert CANARY not in str(caught.value) + repr(caught.value.details)


def test_registry_resolves_current_and_legacy_ids() -> None:
    registry = SchemaContractRegistry()
    legacy = "urn:openmed:synthetic:note:openmed.synthetic_note.v0"
    contract = registry.register(_contract(legacy_ids=(legacy,)))

    assert registry.resolve(contract.schema_id) is contract
    assert registry.resolve(legacy) is contract
    assert registry.contract("synthetic_note") is contract
    assert resolve_schema_contract(legacy, registry=registry) is contract
    assert list(registry) == [contract]
    assert len(registry) == 1
    assert registry.owners() == ("synthetic-team",)


@pytest.mark.parametrize(
    ("second", "reason"),
    [
        ({"schema_id": "urn:openmed:synthetic:other:v1"}, "duplicate_name"),
        ({"name": "other_note"}, "duplicate_id"),
        (
            {
                "name": "other_note",
                "schema_id": "urn:openmed:synthetic:other:v1",
                "legacy_ids": ("urn:openmed:synthetic:note:openmed.synthetic_note.v1",),
            },
            "duplicate_id",
        ),
    ],
)
def test_registry_refuses_duplicate_names_and_ids(
    second: dict[str, Any], reason: str
) -> None:
    registry = SchemaContractRegistry()
    registry.register(_contract())

    with pytest.raises(SchemaContractError) as caught:
        registry.register(_contract(**second))

    assert caught.value.reason == reason
    assert len(registry) == 1


def test_registry_refuses_non_contracts_and_unknown_lookups() -> None:
    registry = SchemaContractRegistry()

    with pytest.raises(SchemaContractError) as refused:
        registry.register({"name": "synthetic_note"})  # type: ignore[arg-type]
    assert refused.value.reason == "invalid_contract"

    for lookup in (registry.resolve, registry.contract):
        with pytest.raises(SchemaContractError) as caught:
            lookup(CANARY)
        assert caught.value.reason == "unknown_schema"
        assert CANARY not in str(caught.value) + repr(caught.value.details)


def test_contracts_filter_by_owner_and_document_counts() -> None:
    registry = SchemaContractRegistry()
    registry.register(_contract())
    registry.register(
        _contract(
            name="synthetic_packet",
            schema_id=PACKAGED_ID,
            owner="clinical-review",
            stability="stable",
            declared_version="2",
            kind="file",
            source=PACKAGED_PATH,
        )
    )

    assert [item.name for item in registry.contracts(owner="synthetic-team")] == [
        "synthetic_note"
    ]
    document = registry.to_dict()
    assert document["schema_version"] == "1.0.0"
    assert [item["name"] for item in document["contracts"]] == [
        "synthetic_note",
        "synthetic_packet",
    ]
    assert document["summary"] == {
        "total": 2,
        "by_owner": {"clinical-review": 1, "synthetic-team": 1},
        "by_stability": {"stable": 1, "experimental": 1, "deprecated": 0},
    }
    assert set(document["summary"]["by_stability"]) == set(STABILITY_LEVELS)
    json.dumps(document, allow_nan=False)


def test_check_agrees_for_code_and_packaged_contracts() -> None:
    registry = SchemaContractRegistry()
    registry.register(_contract())
    packaged = registry.register(
        _contract(
            name="synthetic_packet",
            schema_id=PACKAGED_ID,
            owner="clinical-review",
            stability="stable",
            declared_version="2",
            kind="file",
            source=PACKAGED_PATH,
        )
    )

    assert registry.check() == ()
    assert packaged.load_schema()["$id"] == PACKAGED_ID


def test_check_reports_id_version_and_load_disagreements() -> None:
    registry = SchemaContractRegistry()
    registry.register(_contract(schema_id="urn:openmed:synthetic:note:drifted"))
    registry.register(
        _contract(
            name="synthetic_version",
            schema_id="urn:openmed:synthetic:version:v2",
            declared_version="openmed.synthetic_note.v2",
            source=f"{__name__}:_version_drift_schema",
        )
    )
    registry.register(
        _contract(
            name="synthetic_missing",
            schema_id="urn:openmed:synthetic:missing:v1",
            source=f"{__name__}:no_such_builder",
        )
    )

    assert registry.check() == (
        ContractFinding("synthetic_missing", "load_failed"),
        ContractFinding("synthetic_note", "schema_id_mismatch"),
        ContractFinding("synthetic_version", "declared_version_mismatch"),
    )
    assert ContractFinding("synthetic_note", "schema_id_mismatch").to_dict() == {
        "name": "synthetic_note",
        "reason": "schema_id_mismatch",
    }


def _version_drift_schema() -> dict[str, Any]:
    schema = synthetic_schema()
    schema["$id"] = "urn:openmed:synthetic:version:v2"
    return schema


def test_load_failure_does_not_leak_builder_errors() -> None:
    contract = replace(_contract(), source=f"{__name__}:_leaky_builder")

    with pytest.raises(SchemaContractError) as caught:
        contract.load_schema()

    assert caught.value.reason == "load_failed"
    assert caught.value.__cause__ is None
    assert CANARY not in str(caught.value) + repr(caught.value.details)


def _leaky_builder() -> dict[str, Any]:
    raise RuntimeError(CANARY)


def test_default_registry_loads_builtins_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[SchemaContractRegistry] = []

    class Builtins:
        @staticmethod
        def register_schema_contracts(registry: SchemaContractRegistry) -> None:
            calls.append(registry)
            registry.register(_contract())

    monkeypatch.setattr(contract_registry, "_DEFAULT_REGISTRY", None)
    monkeypatch.setattr(
        contract_registry, "_BUILTIN_REGISTRATIONS", ("synthetic.builtins",)
    )
    monkeypatch.setattr(
        contract_registry.importlib, "import_module", lambda name: Builtins
    )

    first = contract_registry.default_schema_contract_registry()
    second = contract_registry.default_schema_contract_registry()

    assert first is second
    assert calls == [first]
    assert first.contract("synthetic_note").owner == "synthetic-team"


def test_module_docstring_example_runs() -> None:
    result = doctest.testmod(contract_registry, optionflags=doctest.ELLIPSIS)

    assert result.attempted > 0
    assert result.failed == 0
