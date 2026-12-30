"""Agreement between the private-training schema catalog and the registries."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from openmed.core.record_migrations import (
    MigratorRegistry,
    RecordMigrationRefused,
    default_registry,
)
from openmed.core.schemas import load_packaged_schemas
from openmed.core.schemas.contract_registry import (
    ContractFinding,
    SchemaContractRegistry,
    default_schema_contract_registry,
)
from openmed.training import private_training_schemas as catalog
from openmed.training.federated_round import (
    FEDERATED_ROUND_SCHEMA_VERSION,
    FederatedRoundLifecycle,
)
from openmed.training.private_training_schemas import (
    EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS,
    PRIVATE_TRAINING_SCHEMA_BUILDERS,
    PRIVATE_TRAINING_SCHEMA_OWNER,
    PRIVATE_TRAINING_SCHEMA_REGISTRATIONS,
    PrivateTrainingSchemaError,
    register_record_migrations,
    register_schema_contracts,
    render_private_training_schemas,
)

ROOT = Path(__file__).resolve().parents[3]
# Digest of the catalog rendering released in v3.1; registration must not
# change a single byte of it, and the stable registrations must still render it.
# The experimental v4.2 schemas are cataloged outside that render.
RELEASED_RENDER_SHA256 = (
    "39baf45336aa417a4d17576cf7f61eaa24cccd4051e604bef76a0984815c2be8"
)
RELEASED_SCHEMAS = frozenset(
    {
        "federated_round_lifecycle",
        "federated_round_schedule",
        "federated_round_status",
        "federated_update_metadata",
        "federated_aggregate_metric",
    }
)
# Cataloged later versions of a released record family, identified as that
# family rather than registered as a family of their own.
LATER_FAMILY_VERSIONS = {"federated_round_schedule_v2": "federated_round_schedule"}
ALL_BUILDERS = {
    **PRIVATE_TRAINING_SCHEMA_BUILDERS,
    **EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS,
}


def _isolated_contracts() -> SchemaContractRegistry:
    registry = SchemaContractRegistry()
    register_schema_contracts(registry)
    return registry


def _released_render() -> str:
    released = {
        name: PRIVATE_TRAINING_SCHEMA_BUILDERS[name]()
        for name, registration in PRIVATE_TRAINING_SCHEMA_REGISTRATIONS.items()
        if registration.stability == "stable"
    }
    return json.dumps(
        released, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )


def _extra_builder() -> dict[str, Any]:
    return {"$id": "urn:openmed:training:synthetic_extra:v1"}


def test_every_catalog_schema_is_registered_once_with_owner_version_stability():
    registry = default_schema_contract_registry()
    contracts = registry.contracts(owner=PRIVATE_TRAINING_SCHEMA_OWNER)

    assert [item.name for item in contracts] == sorted(ALL_BUILDERS)
    for contract in contracts:
        schema = ALL_BUILDERS[contract.name]()
        assert registry.resolve(schema["$id"]) is contract
        assert contract.schema_id == schema["$id"]
        assert contract.schema_id.startswith("urn:openmed:training:")
        assert contract.owner == "private-learning"
        assert contract.stability == (
            "stable"
            if contract.name in PRIVATE_TRAINING_SCHEMA_BUILDERS
            else "experimental"
        )
        assert (contract.name in RELEASED_SCHEMAS) is (
            contract.name in PRIVATE_TRAINING_SCHEMA_BUILDERS
        )
        assert contract.version == (
            "2.0.0" if contract.name == "federated_round_schedule_v2" else "1.0.0"
        )
        assert (
            contract.declared_version == schema["properties"]["schema_version"]["const"]
        )
        assert contract.kind == "code"
        assert contract.legacy_ids == ()
    assert [item.name for item in registry.contracts()].count(
        "federated_round_lifecycle"
    ) == 1


def test_registry_and_catalog_agree() -> None:
    registry = _isolated_contracts()

    assert set(PRIVATE_TRAINING_SCHEMA_REGISTRATIONS) == set(ALL_BUILDERS)
    assert registry.check() == ()
    assert default_schema_contract_registry().check() == ()


@pytest.mark.parametrize(
    "mapping",
    [
        "PRIVATE_TRAINING_SCHEMA_BUILDERS",
        "EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS",
    ],
)
def test_builder_without_registration_fails_the_agreement(
    monkeypatch: pytest.MonkeyPatch, mapping: str
) -> None:
    monkeypatch.setattr(
        catalog,
        mapping,
        MappingProxyType(
            {**getattr(catalog, mapping), "synthetic_extra": _extra_builder}
        ),
    )

    with pytest.raises(PrivateTrainingSchemaError):
        catalog.register_schema_contracts(SchemaContractRegistry())
    with pytest.raises(PrivateTrainingSchemaError):
        catalog.register_record_migrations(MigratorRegistry())


def test_registration_without_builder_fails_the_agreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builders = dict(PRIVATE_TRAINING_SCHEMA_BUILDERS)
    builders.pop("federated_round_schedule")
    monkeypatch.setattr(
        catalog, "PRIVATE_TRAINING_SCHEMA_BUILDERS", MappingProxyType(builders)
    )

    with pytest.raises(PrivateTrainingSchemaError) as caught:
        catalog.register_schema_contracts(SchemaContractRegistry())
    assert "federated_round_schedule" not in str(caught.value)


def test_builder_whose_id_drifts_from_its_registration_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released = catalog.build_federated_round_lifecycle_schema

    def drifted() -> dict[str, Any]:
        schema = released()
        schema["$id"] = "urn:openmed:training:federated_round_lifecycle:v2"
        return schema

    registry = _isolated_contracts()
    monkeypatch.setattr(catalog, "build_federated_round_lifecycle_schema", drifted)

    assert registry.check() == (
        ContractFinding("federated_round_lifecycle", "schema_id_mismatch"),
    )


def test_builder_whose_version_drifts_from_its_registration_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released = catalog.build_federated_round_status_schema

    def drifted() -> dict[str, Any]:
        schema = released()
        schema["properties"]["schema_version"]["const"] = (
            "openmed.training.federated_status.v2"
        )
        return schema

    registry = _isolated_contracts()
    monkeypatch.setattr(catalog, "build_federated_round_status_schema", drifted)

    assert registry.check() == (
        ContractFinding("federated_round_status", "declared_version_mismatch"),
    )


def test_registration_leaves_the_rendered_catalog_byte_identical() -> None:
    before = render_private_training_schemas()
    _isolated_contracts()
    register_record_migrations(MigratorRegistry())

    assert render_private_training_schemas() == before
    assert hashlib.sha256(before.encode("ascii")).hexdigest() == (
        RELEASED_RENDER_SHA256
    )
    stable = {
        name
        for name, registration in PRIVATE_TRAINING_SCHEMA_REGISTRATIONS.items()
        if registration.stability == "stable"
    }
    assert stable == RELEASED_SCHEMAS
    assert hashlib.sha256(_released_render().encode("ascii")).hexdigest() == (
        RELEASED_RENDER_SHA256
    )


def test_contract_ids_do_not_collide_with_packaged_schema_ids() -> None:
    packaged = {
        schema.get("$id")
        for schema in load_packaged_schemas().values()
        if isinstance(schema, dict)
    }
    registry = default_schema_contract_registry()

    for contract in registry.contracts():
        if contract.kind == "file":
            # File contracts deliberately register a packaged schema's own ID.
            assert contract.load_schema()["$id"] == contract.schema_id
            assert contract.schema_id in packaged
            assert not set(contract.legacy_ids) & packaged
        else:
            assert not set(contract.ids) & packaged


def test_catalog_schemas_are_record_families_at_their_declared_version() -> None:
    registry = default_registry()

    for name, registration in PRIVATE_TRAINING_SCHEMA_REGISTRATIONS.items():
        if name in LATER_FAMILY_VERSIONS:
            with pytest.raises(RecordMigrationRefused) as caught:
                registry.schema(name)
            assert caught.value.refusal.reason == "unknown_schema"
            continue
        schema = registry.schema(name)
        assert schema.current_version == registration.declared_version
        assert schema.matcher is not None
        assert registry.migration_path(name, registration.declared_version) == ()
        assert registry.edges(name) == ()


def test_runtime_records_are_identified_without_ambiguity() -> None:
    registry = default_registry()
    lifecycle = FederatedRoundLifecycle().to_dict()

    identity = registry.identify(lifecycle)
    assert identity.schema_id == "federated_round_lifecycle"
    assert identity.version == FEDERATED_ROUND_SCHEMA_VERSION
    for name, registration in PRIVATE_TRAINING_SCHEMA_REGISTRATIONS.items():
        family = LATER_FAMILY_VERSIONS.get(name, name)
        record = {"schema_version": registration.declared_version}
        identity = registry.identify(record)
        assert identity.schema_id == family
        assert identity.version == registration.declared_version
        future = {"schema_version": registration.declared_version[:-1] + "3"}
        assert registry.identify(future).schema_id == family


@pytest.mark.parametrize(
    "version",
    [
        "openmed.training.federated_round.v",
        "openmed.training.federated_round.v1.extra",
        "openmed.training.federated_rounds.v1",
        "openmed.training.federated_round.V1",
        1,
    ],
)
def test_lookalike_versions_are_not_identified(version: Any) -> None:
    with pytest.raises(RecordMigrationRefused) as caught:
        default_registry().identify({"schema_version": version, "state": "held"})

    assert caught.value.refusal.reason == "unknown_schema"


def test_record_family_registration_is_refused_twice() -> None:
    registry = MigratorRegistry()
    register_record_migrations(registry)

    with pytest.raises(Exception) as caught:
        register_record_migrations(registry)
    assert getattr(caught.value, "reason", None) == "duplicate_schema"


def test_catalog_import_stays_light_and_does_not_load_the_registries() -> None:
    script = (
        "import sys\n"
        "import openmed.training.private_training_schemas\n"
        "print(sorted(name for name in sys.modules if name.startswith("
        "('openmed.core', 'numpy'))))\n"
    )
    pythonpath = os.pathsep.join(
        filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))
    )
    env = {**os.environ, "PYTHONPATH": pythonpath}
    env.pop("HF_TOKEN", None)

    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=True,
        cwd=ROOT,
        env=env,
        text=True,
    )

    assert completed.stdout.strip() == "[]"
