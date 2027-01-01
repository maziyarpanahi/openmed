"""Synthetic fixtures for the private-learning compatibility matrix.

Golden records are built with the real builders from placeholder values: every
digest is a repeated hex character and nothing refers to a real federation,
site, model or dataset. The ``synthetic_federated_note`` family exists only in
these tests; it exercises declared upgrades, a reversible downgrade and a
lossy step, because every shipped private-learning family is still at its
first version.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Final

from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
)
from openmed.training.federated.compatibility import (
    DEFAULT_FEDERATED_COMPATIBILITY_MATRIX,
    FederatedCompatibilityMatrix,
    FederatedMajorVersionDecision,
    FederatedMigrationDeclaration,
    FederatedSchemaFamily,
    FederatedSchemaRole,
    FederatedSchemaStability,
    FederatedSchemaVersion,
)
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
)
from openmed.training.federated_metrics import (
    FederatedMetricKind,
    FederatedPrivacyMechanism,
    build_federated_metric_envelope,
)
from openmed.training.federated_round import (
    FederatedRoundLifecycle,
    FederatedRoundState,
)
from openmed.training.federated_status import build_federated_round_status
from openmed.training.federated_update_metadata import FederatedUpdateMetadata
from tests.fixtures.federated_round_manifests import (
    synthetic_round_manifest,
    synthetic_schedule,
    synthetic_update_policy,
)

SYNTHETIC_UPDATE_DIGEST: Final = "sha256:" + "e" * 64
SYNTHETIC_AGGREGATE_DIGEST: Final = "sha256:" + "f" * 64


def synthetic_capabilities(**changes: Any) -> FederatedClientCapabilities:
    """Return a torch client that requires clipping and DP noise."""

    values: dict[str, Any] = {
        "protocol_versions": ("v1",),
        "mechanisms": tuple(FederatedMechanism),
        "training_backends": (FederatedTrainingBackend.TORCH,),
        "adapter_formats": (FederatedAdapterFormat.DENSE,),
        "resource_class": FederatedResourceClass.MEDIUM,
        "deterministic_kernels": True,
        "example_count_band": FederatedExampleCountBand.FROM_1000_TO_9999,
        "privacy_limits": FederatedPrivacyLimits(
            minimum_group_size=10,
            requires_clipping=True,
            requires_dp_noise=True,
            max_epsilon=8.0,
            max_delta=1e-5,
        ),
    }
    values.update(changes)
    return FederatedClientCapabilities(**values)


def golden_family_records() -> dict[str, dict[str, Any]]:
    """Return one current-version record per family in the default matrix."""

    policy = synthetic_update_policy()
    return {
        "federated_aggregate_metric": build_federated_metric_envelope(
            metric_id="safe_completion_rate",
            metric_kind=FederatedMetricKind.RATE,
            aggregate_value=0.75,
            clipping_lower_bound=0.0,
            clipping_upper_bound=1.0,
            privacy_mechanism=FederatedPrivacyMechanism.THRESHOLD_ONLY,
            privacy_mechanism_version="v1",
            participant_count=12,
            minimum_group_size=10,
        ).to_dict(),
        "federated_client_capabilities": synthetic_capabilities().to_dict(),
        "federated_protocol_profile": DEFAULT_FEDERATED_PROTOCOL_PROFILE.to_dict(),
        "federated_round_lifecycle": FederatedRoundLifecycle(
            state=FederatedRoundState.COLLECTING
        ).to_dict(),
        "federated_round_manifest": synthetic_round_manifest().to_dict(),
        "federated_round_schedule": synthetic_schedule().to_dict(),
        "federated_round_status": build_federated_round_status(
            state=FederatedRoundState.EVALUATING,
            participant_count=12,
            completed_participant_count=12,
            required_quorum=10,
            minimum_group_size=10,
            aggregate_digest_refs=(SYNTHETIC_AGGREGATE_DIGEST,),
        ).to_dict(),
        "federated_update_metadata": FederatedUpdateMetadata(
            model_digest=policy.model_digest,
            adapter_format="dense",
            parameters=policy.parameters,
            total_elements=128,
            update_digest=SYNTHETIC_UPDATE_DIGEST,
            clipped=True,
            policy=policy,
        ).to_dict(),
    }


GOLDEN_RECORD_DIGESTS: Final = {
    "federated_aggregate_metric": (
        "sha256:05b310c3729ab88ba092204e8f6d3ebeba2367b617c1475060336bc2facb9d7a"
    ),
    "federated_client_capabilities": (
        "sha256:83a0f9c23666bfc096e156708437a3003904d46d4417eb972af7994bf455e67a"
    ),
    "federated_protocol_profile": (
        "sha256:95e42be234c6cf1587183c6dd6fca32b07ba6e540bd160bacda2554dc6139c0e"
    ),
    "federated_round_lifecycle": (
        "sha256:78ef4fbe0b64f376a20e3391920029cc018b8e427dbbc5f88792918ab95e0052"
    ),
    "federated_round_manifest": (
        "sha256:21d13a5d46cc79dd8b465134f68071b0665c623e236bc8d9df98f72903c75a57"
    ),
    "federated_round_schedule": (
        "sha256:bc7d65f4c36cfdfbb258a533826c4a1fbb5c46fec3fcc0cc52a1527c35c6152b"
    ),
    "federated_round_status": (
        "sha256:bdcbc781bb460c1c4e764b872443ff55b290cd832f8094dada79696500e8adf7"
    ),
    "federated_update_metadata": (
        "sha256:ec7e7752da54808d7afbf902f2cf34fc47dc30af9292d296cdadc9e91e2a4d3e"
    ),
}
"""Pinned canonical digests of :func:`golden_family_records`."""


SYNTHETIC_FAMILY: Final = "synthetic_federated_note"
SYNTHETIC_V1: Final = "openmed.tests.synthetic_federated_note.v1"
SYNTHETIC_V2: Final = "openmed.tests.synthetic_federated_note.v2"
SYNTHETIC_V3: Final = "openmed.tests.synthetic_federated_note.v3"
SYNTHETIC_ROUND_REF: Final = "sha256:" + "2" * 64
SYNTHETIC_DECISION_REF: Final = "sha256:" + "3" * 64


def _note_v1_to_v2(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SYNTHETIC_V2,
        "round_ref": record["round_ref"],
        "lifecycle_state": record["state"],
    }


def _note_v2_to_v1(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SYNTHETIC_V1,
        "round_ref": record["round_ref"],
        "state": record["lifecycle_state"],
    }


def _note_v2_to_v3(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SYNTHETIC_V3,
        "lifecycle_state": record["lifecycle_state"],
    }


SYNTHETIC_MIGRATORS: Final = {
    (SYNTHETIC_FAMILY, SYNTHETIC_V1, SYNTHETIC_V2): _note_v1_to_v2,
    (SYNTHETIC_FAMILY, SYNTHETIC_V2, SYNTHETIC_V1): _note_v2_to_v1,
    (SYNTHETIC_FAMILY, SYNTHETIC_V2, SYNTHETIC_V3): _note_v2_to_v3,
}
"""Upgrade and downgrade migrators for the synthetic family."""

SYNTHETIC_MIGRATION_FIXTURES: Final = {
    (SYNTHETIC_V1, SYNTHETIC_V2): (
        {
            "schema_version": SYNTHETIC_V1,
            "round_ref": SYNTHETIC_ROUND_REF,
            "state": "held",
        },
        {
            "schema_version": SYNTHETIC_V2,
            "round_ref": SYNTHETIC_ROUND_REF,
            "lifecycle_state": "held",
        },
    ),
    (SYNTHETIC_V2, SYNTHETIC_V3): (
        {
            "schema_version": SYNTHETIC_V2,
            "round_ref": SYNTHETIC_ROUND_REF,
            "lifecycle_state": "held",
        },
        {"schema_version": SYNTHETIC_V3, "lifecycle_state": "held"},
    ),
}
"""Golden ``(before, after)`` pairs by ``(from_version, to_version)``."""


def _version(
    label: str, fields: tuple[str, ...], marker: str
) -> FederatedSchemaVersion:
    return FederatedSchemaVersion(
        version=label, fields=fields, structure_digest="sha256:" + marker * 64
    )


def synthetic_family(*versions: FederatedSchemaVersion) -> FederatedSchemaFamily:
    """Return the synthetic family with the given versions, or all three."""

    return FederatedSchemaFamily(
        name=SYNTHETIC_FAMILY,
        module="tests.fixtures.training.federated_compatibility",
        role=FederatedSchemaRole.EVIDENCE,
        stability=FederatedSchemaStability.EXPERIMENTAL,
        versions=versions
        or (
            _version(SYNTHETIC_V1, ("round_ref", "schema_version", "state"), "4"),
            _version(
                SYNTHETIC_V2, ("lifecycle_state", "round_ref", "schema_version"), "5"
            ),
            _version(SYNTHETIC_V3, ("lifecycle_state", "schema_version"), "6"),
        ),
    )


def synthetic_migrations() -> tuple[FederatedMigrationDeclaration, ...]:
    """Return a reversible lossless upgrade followed by a lossy one."""

    return (
        FederatedMigrationDeclaration(
            family=SYNTHETIC_FAMILY,
            from_version=SYNTHETIC_V1,
            to_version=SYNTHETIC_V2,
            lossless=True,
            reversible=True,
            fixture="synthetic_federated_note/v1-to-v2",
        ),
        FederatedMigrationDeclaration(
            family=SYNTHETIC_FAMILY,
            from_version=SYNTHETIC_V2,
            to_version=SYNTHETIC_V3,
            lossless=False,
            reversible=False,
            fixture="synthetic_federated_note/v2-to-v3",
        ),
    )


def synthetic_decisions() -> tuple[FederatedMajorVersionDecision, ...]:
    """Return the major-version decisions behind the synthetic migrations."""

    return tuple(
        FederatedMajorVersionDecision(
            subject=SYNTHETIC_FAMILY,
            from_version=source,
            to_version=target,
            decision_ref=SYNTHETIC_DECISION_REF,
        )
        for source, target in (
            (SYNTHETIC_V1, SYNTHETIC_V2),
            (SYNTHETIC_V2, SYNTHETIC_V3),
        )
    )


def synthetic_migration_matrix(**changes: Any) -> FederatedCompatibilityMatrix:
    """Return the default matrix plus the synthetic family and its migrations."""

    values: dict[str, Any] = {
        "families": DEFAULT_FEDERATED_COMPATIBILITY_MATRIX.families
        + (synthetic_family(),),
        "migrations": synthetic_migrations(),
        "decisions": synthetic_decisions(),
    }
    values.update(changes)
    return dataclasses.replace(DEFAULT_FEDERATED_COMPATIBILITY_MATRIX, **values)
