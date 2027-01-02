"""Synthetic federated round manifests shared by private-learning tests.

Every digest is a placeholder built from a repeated hex character, and no
value refers to a real federation, site, model or dataset.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from openmed.training.federated.capabilities import FederatedExampleCountBand
from openmed.training.federated.protocol import DEFAULT_FEDERATED_PROTOCOL_PROFILE
from openmed.training.federated.round_manifest import (
    FederatedCohortPolicy,
    FederatedOptimizer,
    FederatedOptimizerSettings,
    FederatedRoundManifest,
    FederatedRoundPrivacy,
)
from openmed.training.federated_schedule import FederatedRoundSchedule
from openmed.training.federated_update_metadata import (
    FederatedParameterMetadata,
    FederatedUpdatePolicy,
)

SYNTHETIC_FEDERATION_REF = "sha256:" + "1" * 64
SYNTHETIC_MODEL_DIGEST = "sha256:" + "a" * 64
SYNTHETIC_REQUIREMENTS_DIGEST = "sha256:" + "c" * 64
SYNTHETIC_ROUND_START = datetime(2026, 9, 1, tzinfo=timezone.utc)


def synthetic_update_policy(**changes: Any) -> FederatedUpdatePolicy:
    """Return a two-parameter LoRA-style dense update policy."""

    values: dict[str, Any] = {
        "model_digest": SYNTHETIC_MODEL_DIGEST,
        "parameters": (
            FederatedParameterMetadata("adapter.lora_A.weight", (4, 16), "float32"),
            FederatedParameterMetadata("adapter.lora_B.weight", (16, 4), "float32"),
        ),
        "max_total_elements": 128,
    }
    values.update(changes)
    return FederatedUpdatePolicy(**values)


def synthetic_schedule() -> FederatedRoundSchedule:
    """Return four consecutive one-hour phases."""

    start = SYNTHETIC_ROUND_START
    return FederatedRoundSchedule(
        enrollment_starts_at=start,
        update_submission_starts_at=start + timedelta(hours=1),
        aggregation_starts_at=start + timedelta(hours=2),
        evaluation_starts_at=start + timedelta(hours=3),
        finishes_at=start + timedelta(hours=4),
    )


def synthetic_round_manifest(**changes: Any) -> FederatedRoundManifest:
    """Return a valid first-round manifest, with optional field overrides."""

    values: dict[str, Any] = {
        "federation_ref": SYNTHETIC_FEDERATION_REF,
        "round_index": 0,
        "previous_manifest_digest": None,
        "protocol_profile_digest": DEFAULT_FEDERATED_PROTOCOL_PROFILE.digest,
        "capability_requirements_digest": SYNTHETIC_REQUIREMENTS_DIGEST,
        "update_policy": synthetic_update_policy(),
        "optimizer": FederatedOptimizerSettings(
            name=FederatedOptimizer.ADAMW,
            learning_rate=0.001,
            weight_decay=0.01,
            local_epochs=1,
            batch_size=16,
        ),
        "privacy": FederatedRoundPrivacy(
            minimum_group_size=10,
            clipping_norm=1.0,
            noise_multiplier=1.1,
            target_epsilon=8.0,
            target_delta=1e-6,
        ),
        "cohort": FederatedCohortPolicy(
            minimum_participants=10,
            maximum_participants=50,
            minimum_example_count_band=FederatedExampleCountBand.FROM_100_TO_999,
        ),
        "schedule": synthetic_schedule(),
        "expected_metrics": ("safe_completion_rate", "direct_id_recall"),
    }
    values.update(changes)
    return FederatedRoundManifest(**values)
