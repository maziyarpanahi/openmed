"""Offline tests for the private-learning compatibility and migration matrix."""

from __future__ import annotations

import copy
import dataclasses
import importlib
import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import pytest

from openmed.core.errors import OpenMedError
from openmed.core.record_migrations import MigratorRegistry, record_digest
from openmed.training.federated import compatibility, round_manifest
from openmed.training.federated.capabilities import (
    FederatedPrivacyLimits,
    FederatedTrainingBackend,
)
from openmed.training.federated.compatibility import (
    DEFAULT_FEDERATED_COMPATIBILITY_MATRIX,
    FEDERATED_COMPATIBILITY_REASON_CODES,
    FEDERATED_MIGRATORS,
    PROTOCOL_DECISION_SUBJECT,
    FederatedAccountantSupport,
    FederatedCompatibilityError,
    FederatedCompatibilityMatrix,
    FederatedMajorVersionDecision,
    FederatedMigrationDeclaration,
    FederatedMigrationDirection,
    FederatedSchemaFamily,
    FederatedSchemaVersion,
    check_artifact_import,
    check_enrollment_compatibility,
    compute_structure_digest,
    detect_schema_drift,
    federated_migration_registry,
    federated_schema_fields,
    migrate_federated_record,
    negotiate_compatibility,
    register_federated_migrations,
)
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedCryptographicPrimitive,
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated.rdp_accountant import RDP_ACCOUNTANT_SCHEMA_VERSION
from openmed.training.federated.round_manifest import FederatedRoundPrivacy
from openmed.training.private_training_schemas import PRIVATE_TRAINING_SCHEMA_BUILDERS
from openmed.utils import stability
from openmed.utils.stability import OpenMedExperimentalWarning
from tests.fixtures.federated_round_manifests import (
    synthetic_round_manifest,
    synthetic_update_policy,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES
from tests.fixtures.training.federated_compatibility import (
    GOLDEN_RECORD_DIGESTS,
    SYNTHETIC_FAMILY,
    SYNTHETIC_MIGRATION_FIXTURES,
    SYNTHETIC_MIGRATORS,
    SYNTHETIC_V1,
    SYNTHETIC_V2,
    SYNTHETIC_V3,
    golden_family_records,
    synthetic_capabilities,
    synthetic_decisions,
    synthetic_family,
    synthetic_migration_matrix,
    synthetic_migrations,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

ROOT = Path(__file__).resolve().parents[4]
GOLDEN_MATRIX_DIGEST = (
    "sha256:328db80b2daaf865e224d9daa31b6057541157b380822aca466df8a6b1a38311"
)
EXPERIMENTAL_FAMILIES = {
    "federated_client_capabilities": "FEDERATED_CLIENT_CAPABILITIES_SCHEMA_VERSION",
    "federated_protocol_profile": "FEDERATED_PROTOCOL_PROFILE_SCHEMA_VERSION",
    "federated_round_manifest": "FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION",
}
STABLE_FAMILIES = {
    "federated_aggregate_metric": "FEDERATED_METRIC_SCHEMA_VERSION",
    "federated_round_lifecycle": "FEDERATED_ROUND_SCHEMA_VERSION",
    "federated_round_schedule": "FEDERATED_SCHEDULE_SCHEMA_VERSION",
    "federated_round_status": "FEDERATED_ROUND_STATUS_SCHEMA_VERSION",
    "federated_update_metadata": "FEDERATED_UPDATE_METADATA_SCHEMA_VERSION",
}
MATRIX = DEFAULT_FEDERATED_COMPATIBILITY_MATRIX


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _error(call, *args, **kwargs) -> FederatedCompatibilityError:
    with pytest.raises(FederatedCompatibilityError) as caught:
        call(*args, **kwargs)
    assert caught.value.code in FEDERATED_COMPATIBILITY_REASON_CODES
    assert set(caught.value.codes) <= FEDERATED_COMPATIBILITY_REASON_CODES
    return caught.value


def _enroll(**changes: Any):
    values: dict[str, Any] = {
        "profile": DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        "manifest": synthetic_round_manifest(),
        "accountant_schema_version": RDP_ACCOUNTANT_SCHEMA_VERSION,
    }
    capabilities = changes.pop("capabilities", synthetic_capabilities())
    values.update(changes)
    return check_enrollment_compatibility(capabilities, **values)


# Matrix publication ---------------------------------------------------------


def test_default_matrix_is_canonical_byte_stable_and_digest_pinned() -> None:
    assert MATRIX.digest == GOLDEN_MATRIX_DIGEST
    assert MATRIX.to_json() == MATRIX.to_json()
    assert json.loads(MATRIX.to_json()) == MATRIX.to_dict()
    restored = FederatedCompatibilityMatrix.from_json(MATRIX.to_json())
    assert restored == MATRIX
    assert restored.digest == MATRIX.digest
    shuffled = dataclasses.replace(
        MATRIX,
        families=tuple(reversed(MATRIX.families)),
        runtimes=tuple(reversed(MATRIX.runtimes)),
    )
    assert shuffled.digest == MATRIX.digest


def test_matrix_covers_released_catalog_and_experimental_envelopes() -> None:
    names = {family.name for family in MATRIX.families}
    assert set(PRIVATE_TRAINING_SCHEMA_BUILDERS) <= names
    assert names == set(STABLE_FAMILIES) | set(EXPERIMENTAL_FAMILIES)
    for name in STABLE_FAMILIES:
        assert MATRIX.family(name).stability.value == "stable"
    for name in EXPERIMENTAL_FAMILIES:
        assert MATRIX.family(name).stability.value == "experimental"


@pytest.mark.parametrize(
    ("name", "constant"),
    sorted({**STABLE_FAMILIES, **EXPERIMENTAL_FAMILIES}.items()),
)
def test_family_versions_match_the_owning_module(name: str, constant: str) -> None:
    family = MATRIX.family(name)
    module = importlib.import_module(family.module)
    assert family.current_version == getattr(module, constant)
    assert [item.version for item in family.versions] == [family.current_version]


def test_pinned_fields_and_structure_match_the_live_validators() -> None:
    assert detect_schema_drift() == ()
    for family in MATRIX.families:
        assert family.current.fields == federated_schema_fields(family.name)
        assert family.current.structure_digest == compute_structure_digest(family.name)


def test_structure_change_without_a_new_version_is_detected(monkeypatch) -> None:
    monkeypatch.setattr(
        round_manifest,
        "_COHORT_FIELDS",
        round_manifest._COHORT_FIELDS | {"site_count"},
    )
    assert detect_schema_drift() == ("federated_round_manifest",)


def test_released_catalog_change_is_detected(monkeypatch) -> None:
    original = compatibility._STRUCTURES["federated_round_lifecycle"]

    def changed() -> dict[str, Any]:
        schema = original()
        schema["properties"]["state"]["enum"].append("paused")
        return schema

    structures = dict(compatibility._STRUCTURES)
    structures["federated_round_lifecycle"] = changed
    monkeypatch.setattr(compatibility, "_STRUCTURES", structures)
    assert detect_schema_drift() == ("federated_round_lifecycle",)


def test_default_matrix_declares_no_migrations_yet() -> None:
    assert MATRIX.migrations == ()
    assert MATRIX.decisions == ()
    assert dict(FEDERATED_MIGRATORS) == {}
    for item in MATRIX.migrations:
        before, after = (
            ROOT / "tests/fixtures/migrations" / item.fixture / name
            for name in ("before.json", "after.json")
        )
        assert before.is_file() and after.is_file()


def test_default_runtime_and_crypto_rows() -> None:
    torch = next(
        item
        for item in MATRIX.runtimes
        if item.backend is FederatedTrainingBackend.TORCH
    )
    assert torch.update_dtypes == ("bfloat16", "float16", "float32", "float64")
    assert [item.mechanism for item in MATRIX.cryptographic_primitives] == [
        FederatedMechanism.ED25519_SIGNATURE,
        FederatedMechanism.SHA256_DIGEST,
    ]
    assert [item.schema_version for item in MATRIX.accountants] == [
        RDP_ACCOUNTANT_SCHEMA_VERSION
    ]


# Artifact import ------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(GOLDEN_RECORD_DIGESTS))
def test_golden_records_import_with_pinned_digests(name: str) -> None:
    record = golden_family_records()[name]
    assert record_digest(record) == GOLDEN_RECORD_DIGESTS[name]
    for family in (None, name):
        report = check_artifact_import(record, family=family)
        assert report.accepted
        assert report.reason_codes == ()
        assert (report.family, report.version) == (
            name,
            MATRIX.family(name).current_version,
        )
        assert report.record_digest == GOLDEN_RECORD_DIGESTS[name]
        assert report.matrix_digest == GOLDEN_MATRIX_DIGEST
    report.require()


@pytest.mark.parametrize(
    ("record", "family", "code"),
    [
        ("not a record", None, "invalid_record"),
        ({1: "x"}, None, "invalid_record"),
        ({"schema_version": {1, 2}}, None, "invalid_record"),
        ({"schema_version": "openmed.unknown.v1"}, None, "unknown_family"),
        ({}, None, "unknown_family"),
        ({"schema_version": "openmed.training.federated_round.v1"}, "nope", None),
    ],
)
def test_unknown_records_fail_before_import(record, family, code) -> None:
    report = check_artifact_import(record, family=family)
    assert not report.accepted
    assert report.reason_codes == ((code,) if code else ("unknown_family",))
    assert report.family is None and report.version is None


def test_label_from_another_family_is_an_unknown_version() -> None:
    record = golden_family_records()["federated_round_lifecycle"]
    report = check_artifact_import(record, family="federated_round_schedule")
    assert report.reason_codes == ("unknown_version",)
    assert report.family == "federated_round_schedule"
    assert report.version is None


def test_newer_unknown_version_is_refused_not_guessed() -> None:
    record = golden_family_records()["federated_round_manifest"]
    record["schema_version"] = "openmed.training.federated.round_manifest.v2"
    report = check_artifact_import(record, family="federated_round_manifest")
    assert report.reason_codes == ("unknown_version",)
    with pytest.raises(FederatedCompatibilityError) as caught:
        report.require()
    assert caught.value.code == "unknown_version"


@pytest.mark.parametrize("case", FORBIDDEN_FIELD_CASES, ids=lambda case: case.field)
@pytest.mark.parametrize("name", sorted(GOLDEN_RECORD_DIGESTS))
def test_extra_identifying_fields_fail_value_free(case, name: str) -> None:
    record = golden_family_records()[name]
    record[case.field] = copy.deepcopy(case.value)
    report = check_artifact_import(record)
    assert report.reason_codes == ("field_set_mismatch",)
    rendered = report.to_json()
    assert case.field not in rendered
    if case.marker is not None:
        assert case.marker not in rendered
    with pytest.raises(FederatedCompatibilityError) as caught:
        report.require()
    assert case.field not in str(caught.value)


def test_missing_field_fails_before_import() -> None:
    record = golden_family_records()["federated_round_status"]
    del record["reason_code"]
    assert check_artifact_import(record).reason_codes == ("field_set_mismatch",)


def test_older_declared_version_requires_migration() -> None:
    matrix = synthetic_migration_matrix()
    before, _ = SYNTHETIC_MIGRATION_FIXTURES[(SYNTHETIC_V1, SYNTHETIC_V2)]
    report = check_artifact_import(before, matrix=matrix)
    assert report.reason_codes == ("migration_required",)
    assert (report.family, report.version) == (SYNTHETIC_FAMILY, SYNTHETIC_V1)


# Enrollment -----------------------------------------------------------------


def test_supported_combination_is_accepted() -> None:
    report = _enroll()
    assert report.accepted
    assert report.reason_codes == ()
    assert report.check == "enrollment"
    report.require()


def test_threshold_only_round_needs_no_accountant() -> None:
    manifest = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(minimum_group_size=10, clipping_norm=1.0)
    )
    capabilities = synthetic_capabilities(
        privacy_limits=FederatedPrivacyLimits(
            minimum_group_size=10, requires_clipping=True, requires_dp_noise=False
        )
    )
    report = _enroll(
        capabilities=capabilities, manifest=manifest, accountant_schema_version=None
    )
    assert report.accepted


def _narrow_profile() -> FederatedProtocolProfile:
    return dataclasses.replace(
        DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        mechanisms=tuple(
            item
            for item in FederatedMechanism
            if item is not FederatedMechanism.GAUSSIAN_DP_NOISE
        ),
    )


@pytest.mark.parametrize(
    ("changes", "codes"),
    [
        ({"accountant_schema_version": None}, {"privacy_accountant_required"}),
        (
            {"accountant_schema_version": "openmed.unknown_accountant.v1"},
            {"unsupported_privacy_accountant"},
        ),
        (
            {
                "manifest": synthetic_round_manifest(
                    protocol_profile_digest="sha256:" + "9" * 64
                )
            },
            {"profile_mismatch"},
        ),
        (
            {"capabilities": synthetic_capabilities(protocol_versions=("v2",))},
            {"unsupported_protocol_version"},
        ),
        (
            {
                "capabilities": synthetic_capabilities(
                    training_backends=(FederatedTrainingBackend.COREML,)
                ),
                "manifest": synthetic_round_manifest(
                    update_policy=synthetic_update_policy(
                        parameters=(
                            round_manifest.FederatedParameterMetadata(
                                "adapter.lora_A.weight", (4, 16), "float64"
                            ),
                        ),
                        max_total_elements=64,
                    )
                ),
            },
            {"unsupported_runtime_combination"},
        ),
        (
            {
                "capabilities": synthetic_capabilities(
                    privacy_limits=FederatedPrivacyLimits(
                        minimum_group_size=20,
                        requires_clipping=True,
                        requires_dp_noise=True,
                        max_epsilon=8.0,
                        max_delta=1e-5,
                    )
                )
            },
            {"privacy_limits_not_met"},
        ),
        (
            {
                "capabilities": synthetic_capabilities(
                    privacy_limits=FederatedPrivacyLimits(
                        minimum_group_size=10,
                        requires_clipping=True,
                        requires_dp_noise=True,
                        max_epsilon=1.0,
                        max_delta=1e-5,
                    )
                )
            },
            {"privacy_limits_not_met"},
        ),
    ],
)
def test_unsupported_or_unsafe_combinations_fail_before_enrollment(
    changes: dict[str, Any], codes: set[str]
) -> None:
    report = _enroll(**changes)
    assert not report.accepted
    assert set(report.reason_codes) == codes
    with pytest.raises(FederatedCompatibilityError) as caught:
        report.require()
    assert caught.value.codes == report.reason_codes


def test_profile_without_noise_cannot_run_a_noised_round() -> None:
    profile = _narrow_profile()
    manifest = synthetic_round_manifest(protocol_profile_digest=profile.digest)
    report = _enroll(profile=profile, manifest=manifest)
    assert set(report.reason_codes) == {
        "privacy_limits_not_allowed",
        "profile_disallows_mechanism",
    }


def test_noise_required_by_client_but_absent_from_round() -> None:
    manifest = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(minimum_group_size=10, clipping_norm=1.0)
    )
    report = _enroll(manifest=manifest, accountant_schema_version=None)
    assert report.reason_codes == ("privacy_limits_not_met",)


def test_narrower_matrix_refuses_crypto_schema_and_accountant() -> None:
    pinned = FederatedCryptographicPrimitive(
        FederatedMechanism.ED25519_SIGNATURE,
        "cryptography.hazmat.primitives.asymmetric.ed25519",
        "cryptography>=51,<52",
        "Apache-2.0 OR BSD-3-Clause",
    )
    narrowed = dataclasses.replace(
        MATRIX,
        families=tuple(
            item for item in MATRIX.families if item.name != "federated_round_manifest"
        ),
        cryptographic_primitives=(
            pinned,
            next(
                item
                for item in MATRIX.cryptographic_primitives
                if item.mechanism is FederatedMechanism.SHA256_DIGEST
            ),
        ),
        accountants=(),
    )
    report = _enroll(matrix=narrowed)
    assert set(report.reason_codes) == {
        "cryptographic_profile_mismatch",
        "unsupported_privacy_accountant",
        "unsupported_schema_version",
    }
    assert report.matrix_digest == narrowed.digest


def test_enrollment_rejects_wrong_argument_types() -> None:
    with pytest.raises(TypeError):
        check_enrollment_compatibility(
            synthetic_capabilities().to_dict(),
            profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
            manifest=synthetic_round_manifest(),
        )
    with pytest.raises(TypeError):
        _enroll(matrix=MATRIX.to_dict())


# Matrix construction --------------------------------------------------------


def test_migration_without_a_major_version_decision_is_refused() -> None:
    error = _error(synthetic_migration_matrix, decisions=())
    assert error.code == "missing_major_version_decision"


def test_protocol_version_change_needs_a_decision() -> None:
    error = _error(dataclasses.replace, MATRIX, protocol_versions=("v1", "v2"))
    assert error.code == "missing_major_version_decision"
    decision = FederatedMajorVersionDecision(
        subject=PROTOCOL_DECISION_SUBJECT,
        from_version="v1",
        to_version="v2",
        decision_ref="sha256:" + "7" * 64,
    )
    matrix = dataclasses.replace(
        MATRIX, protocol_versions=("v2", "v1"), decisions=(decision,)
    )
    assert matrix.protocol_versions == ("v1", "v2")


def test_unreachable_version_and_downgrade_edges_are_refused() -> None:
    error = _error(synthetic_migration_matrix, migrations=synthetic_migrations()[:1])
    assert error.code == "unreachable_version"
    backwards = FederatedMigrationDeclaration(
        family=SYNTHETIC_FAMILY,
        from_version=SYNTHETIC_V3,
        to_version=SYNTHETIC_V2,
        lossless=True,
        reversible=False,
        fixture="synthetic_federated_note/v3-to-v2",
    )
    error = _error(
        synthetic_migration_matrix,
        migrations=synthetic_migrations() + (backwards,),
    )
    assert error.code == "invalid_matrix"


@pytest.mark.parametrize(
    "build",
    [
        lambda: FederatedMigrationDeclaration(
            family=SYNTHETIC_FAMILY,
            from_version=SYNTHETIC_V2,
            to_version=SYNTHETIC_V3,
            lossless=False,
            reversible=True,
            fixture="x/y",
        ),
        lambda: synthetic_family(
            FederatedSchemaVersion(
                version="x.v1", fields=("state",), structure_digest="sha256:" + "0" * 64
            )
        ),
        lambda: dataclasses.replace(
            MATRIX, families=MATRIX.families + (MATRIX.families[0],)
        ),
        lambda: dataclasses.replace(
            MATRIX,
            families=MATRIX.families
            + (
                dataclasses.replace(
                    synthetic_family(), versions=(MATRIX.families[0].current,)
                ),
            ),
        ),
        lambda: FederatedMajorVersionDecision(
            subject="protocol", from_version="v1", to_version="v2", decision_ref="x"
        ),
        lambda: dataclasses.replace(MATRIX, runtimes=()),
        lambda: dataclasses.replace(MATRIX, protocol_versions=("1",)),
    ],
)
def test_malformed_matrix_parts_fail_closed(build) -> None:
    assert _error(build).code == "invalid_matrix"


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda payload: payload.update(extra=[]), "invalid_fields"),
        (lambda payload: payload["families"][0].update(path="x"), "invalid_fields"),
        (lambda payload: payload.update(schema_version="x.v9"), "unsupported_schema"),
        (
            lambda payload: payload["runtimes"][0].update(backend="tpu"),
            "invalid_matrix",
        ),
    ],
)
def test_matrix_parsing_is_strict(mutate, code: str) -> None:
    payload = MATRIX.to_dict()
    mutate(payload)
    assert _error(FederatedCompatibilityMatrix.from_dict, payload).code == code


@pytest.mark.parametrize(
    "text",
    [
        '{"schema_version": 1}',
        '{"a": "x", "a": "y"}',
        "[",
        "x" * (256 * 1024 + 1),
    ],
)
def test_matrix_json_rejects_numbers_duplicates_and_oversize(text: str) -> None:
    assert _error(FederatedCompatibilityMatrix.from_json, text).code == "invalid_json"


# Migrations -----------------------------------------------------------------


def _fixture(source: str, target: str) -> tuple[dict[str, Any], dict[str, Any]]:
    before, after = SYNTHETIC_MIGRATION_FIXTURES[(source, target)]
    return copy.deepcopy(before), copy.deepcopy(after)


@pytest.mark.parametrize("edge", synthetic_migrations(), ids=lambda edge: edge.fixture)
def test_every_declared_edge_matches_its_golden_fixture(edge) -> None:
    matrix = synthetic_migration_matrix()
    before, after = _fixture(edge.from_version, edge.to_version)
    result = migrate_federated_record(
        before,
        family=SYNTHETIC_FAMILY,
        to_version=edge.to_version,
        matrix=matrix,
        migrators=SYNTHETIC_MIGRATORS,
    )
    assert result.record == after
    assert result.report.lossy is not edge.lossless
    assert [step.fixture for step in result.report.steps] == [edge.fixture]
    if edge.reversible:
        back = migrate_federated_record(
            after,
            family=SYNTHETIC_FAMILY,
            to_version=edge.from_version,
            matrix=matrix,
            migrators=SYNTHETIC_MIGRATORS,
        )
        assert back.record == before
        assert not back.report.lossy


def test_migration_is_deterministic_copying_and_value_free() -> None:
    matrix = synthetic_migration_matrix()
    before, _ = _fixture(SYNTHETIC_V1, SYNTHETIC_V2)
    snapshot = copy.deepcopy(before)
    first = migrate_federated_record(
        before, family=SYNTHETIC_FAMILY, matrix=matrix, migrators=SYNTHETIC_MIGRATORS
    )
    second = migrate_federated_record(
        before, family=SYNTHETIC_FAMILY, matrix=matrix, migrators=SYNTHETIC_MIGRATORS
    )
    assert before == snapshot
    assert first.record == second.record
    assert first.report.to_dict() == second.report.to_dict()
    assert first.record["schema_version"] == SYNTHETIC_V3
    assert [step.to_version for step in first.report.steps] == [
        SYNTHETIC_V2,
        SYNTHETIC_V3,
    ]
    rendered = json.dumps(first.report.to_dict())
    assert "held" not in rendered
    assert before["round_ref"] not in rendered.replace(
        first.report.source_digest, ""
    ).replace(first.report.target_digest, "")


def test_lossy_step_cannot_be_downgraded() -> None:
    matrix = synthetic_migration_matrix()
    _, after = _fixture(SYNTHETIC_V2, SYNTHETIC_V3)
    error = _error(
        migrate_federated_record,
        after,
        family=SYNTHETIC_FAMILY,
        to_version=SYNTHETIC_V1,
        matrix=matrix,
        migrators=SYNTHETIC_MIGRATORS,
    )
    assert error.code == "migration_not_declared"


def test_migrator_table_must_match_the_declarations() -> None:
    matrix = synthetic_migration_matrix()
    missing = dict(SYNTHETIC_MIGRATORS)
    del missing[(SYNTHETIC_FAMILY, SYNTHETIC_V2, SYNTHETIC_V1)]
    error = _error(
        federated_migration_registry,
        matrix=matrix,
        migrators=missing,
        direction=FederatedMigrationDirection.DOWNGRADE,
    )
    assert error.code == "missing_migrator"
    extra = {
        **SYNTHETIC_MIGRATORS,
        (SYNTHETIC_FAMILY, SYNTHETIC_V1, SYNTHETIC_V3): dict,
    }
    error = _error(federated_migration_registry, matrix=matrix, migrators=extra)
    assert error.code == "migration_not_declared"


def test_migrator_with_wrong_output_is_refused() -> None:
    matrix = synthetic_migration_matrix()
    broken = {
        **SYNTHETIC_MIGRATORS,
        (SYNTHETIC_FAMILY, SYNTHETIC_V2, SYNTHETIC_V3): lambda record: {
            **record,
            "schema_version": SYNTHETIC_V3,
        },
    }
    before, _ = _fixture(SYNTHETIC_V2, SYNTHETIC_V3)
    error = _error(
        migrate_federated_record,
        before,
        family=SYNTHETIC_FAMILY,
        matrix=matrix,
        migrators=broken,
    )
    assert error.code == "migration_refused"

    def raises(record: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("placeholder-site-id")

    error = _error(
        migrate_federated_record,
        before,
        family=SYNTHETIC_FAMILY,
        matrix=matrix,
        migrators={
            **SYNTHETIC_MIGRATORS,
            (SYNTHETIC_FAMILY, SYNTHETIC_V2, SYNTHETIC_V3): raises,
        },
    )
    assert error.code == "migration_refused"
    assert "placeholder-site-id" not in str(error)


def test_current_record_migrates_with_no_steps() -> None:
    record = golden_family_records()["federated_round_manifest"]
    result = migrate_federated_record(record, family="federated_round_manifest")
    assert result.record == record
    assert result.report.steps == ()
    assert result.report.status == "current"


def test_migration_refuses_unknown_target_and_bad_source() -> None:
    record = golden_family_records()["federated_round_lifecycle"]
    error = _error(
        migrate_federated_record,
        record,
        family="federated_round_lifecycle",
        to_version="openmed.training.federated_round.v2",
    )
    assert error.code == "unknown_version"
    record["site_id"] = "placeholder-site-id"
    error = _error(migrate_federated_record, record, family="federated_round_lifecycle")
    assert error.code == "field_set_mismatch"


def test_registration_composes_with_an_existing_registry() -> None:
    registry = MigratorRegistry()
    registry.register_schema(
        "federated_round_lifecycle",
        current_version="openmed.training.federated_round.v1",
    )
    edges = register_federated_migrations(registry)
    assert edges == ()
    assert {schema.schema_id for schema in registry.schemas()} == {
        family.name for family in MATRIX.families
    }
    other = MigratorRegistry()
    other.register_schema(
        "federated_round_lifecycle",
        current_version="openmed.training.federated_round.v0",
    )
    assert _error(register_federated_migrations, other).code == "invalid_matrix"
    with pytest.raises(TypeError):
        register_federated_migrations(object())


def test_upgrade_registry_identifies_records_by_label() -> None:
    matrix = synthetic_migration_matrix()
    registry = federated_migration_registry(
        matrix=matrix, migrators=SYNTHETIC_MIGRATORS
    )
    before, _ = _fixture(SYNTHETIC_V1, SYNTHETIC_V2)
    identity = registry.identify(before)
    assert (identity.schema_id, identity.version) == (SYNTHETIC_FAMILY, SYNTHETIC_V1)
    assert [edge.to_dict()["fixture"] for edge in registry.edges(SYNTHETIC_FAMILY)] == [
        "synthetic_federated_note/v1-to-v2",
        "synthetic_federated_note/v2-to-v3",
    ]


# Negotiation ----------------------------------------------------------------


def test_identical_matrices_agree_on_everything() -> None:
    remote = FederatedCompatibilityMatrix.from_json(MATRIX.to_json())
    agreement = negotiate_compatibility(MATRIX, remote)
    assert agreement.accepted
    agreement.require()
    assert agreement.protocol_versions == ("v1",)
    assert dict(agreement.family_versions) == {
        family.name: (family.current_version,) for family in MATRIX.families
    }
    assert agreement.accountants == (RDP_ACCOUNTANT_SCHEMA_VERSION,)
    assert json.loads(agreement.to_json())["local_digest"] == GOLDEN_MATRIX_DIGEST


def _with_family(matrix, family: FederatedSchemaFamily) -> FederatedCompatibilityMatrix:
    return dataclasses.replace(
        matrix,
        families=tuple(item for item in matrix.families if item.name != family.name)
        + (family,),
    )


def test_same_label_with_different_structure_is_refused() -> None:
    family = MATRIX.family("federated_round_manifest")
    changed = dataclasses.replace(
        family,
        versions=(
            dataclasses.replace(family.current, structure_digest="sha256:" + "8" * 64),
        ),
    )
    agreement = negotiate_compatibility(MATRIX, _with_family(MATRIX, changed))
    assert set(agreement.reason_codes) == {
        "family_structure_mismatch",
        "no_common_family_version",
    }
    with pytest.raises(FederatedCompatibilityError):
        agreement.require()


def test_peer_without_common_protocol_family_crypto_or_accountant() -> None:
    decision = FederatedMajorVersionDecision(
        subject=PROTOCOL_DECISION_SUBJECT,
        from_version="v1",
        to_version="v2",
        decision_ref="sha256:" + "7" * 64,
    )
    v2_only = dataclasses.replace(
        MATRIX, protocol_versions=("v2",), decisions=(decision,)
    )
    assert negotiate_compatibility(MATRIX, v2_only).reason_codes == (
        "no_common_protocol_version",
    )
    remote = dataclasses.replace(
        MATRIX,
        families=tuple(
            item for item in MATRIX.families if item.name != "federated_round_manifest"
        ),
        cryptographic_primitives=MATRIX.cryptographic_primitives[:1],
        accountants=(
            FederatedAccountantSupport(
                schema_version="openmed.other_accountant.v1",
                mechanisms=(FederatedMechanism.GAUSSIAN_DP_NOISE,),
            ),
        ),
    )
    agreement = negotiate_compatibility(MATRIX, remote)
    assert set(agreement.reason_codes) == {
        "cryptographic_profile_mismatch",
        "no_common_family_version",
        "unsupported_privacy_accountant",
    }
    with pytest.raises(TypeError):
        negotiate_compatibility(MATRIX, MATRIX.to_dict())


# Errors and warnings --------------------------------------------------------


def test_error_is_rooted_and_pickles_with_its_codes() -> None:
    error = FederatedCompatibilityError(
        "profile_mismatch", "check failed", codes=("profile_mismatch", "schema_drift")
    )
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.to_dict()["code"] == "profile_mismatch"
    restored = pickle.loads(pickle.dumps(error))
    assert (restored.code, restored.codes, str(restored)) == (
        error.code,
        error.codes,
        str(error),
    )


def test_checks_warn_once_per_process() -> None:
    stability._reset_experimental_warnings()
    record = golden_family_records()["federated_round_lifecycle"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_artifact_import(record)
        check_artifact_import(record)
    assert [item.category for item in caught] == [OpenMedExperimentalWarning]


def test_synthetic_scenario_shapes() -> None:
    family = synthetic_family()
    assert family.current_version == SYNTHETIC_V3
    assert len(synthetic_decisions()) == 2
    assert compatibility.FederatedMigrationDirection("downgrade") is (
        FederatedMigrationDirection.DOWNGRADE
    )
