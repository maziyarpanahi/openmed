"""Synthetic round-replay fixtures and their recorded golden transcripts.

The replay seed is the SHA-256 of a fixed label, the manifest is the shared
synthetic round manifest with a cohort of 5 to 12, and every client is
synthetic. The golden transcripts in ``federated_round_transcripts/`` were
recorded from these inputs. When a protocol change is intended, regenerate
them and review the diff::

    python -m tests.fixtures.federated_round_replays
"""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path
from typing import Any, Final

from openmed.training.federated.capabilities import FederatedExampleCountBand
from openmed.training.federated.round_manifest import (
    FederatedCohortPolicy,
    FederatedRoundManifest,
    FederatedRoundPrivacy,
)
from openmed.training.federated.round_replay import (
    FederatedReplayFailure,
    FederatedReplayScenario,
    record_round_transcript,
)
from tests.fixtures.federated_round_manifests import synthetic_round_manifest

REPLAY_SEED: Final = hashlib.sha256(b"openmed-synthetic-round-replay-v1").digest()
TRANSCRIPT_DIR: Final = Path(__file__).resolve().parent / "federated_round_transcripts"

F = FederatedReplayFailure
GOLDEN_SCENARIOS: Final = {
    "plain_full_round": FederatedReplayScenario(participant_count=6),
    "recovery_with_failures": FederatedReplayScenario(
        participant_count=9,
        dropout_recovery=True,
        failures=(
            (1, F.BEFORE_SHARING),
            (3, F.BEFORE_SUBMISSION),
            (5, F.BEFORE_UNMASKING),
            (7, F.DUPLICATE_SUBMISSION),
        ),
    ),
}


def replay_manifest(**changes: Any) -> FederatedRoundManifest:
    """Return the synthetic replay manifest, with optional field overrides."""

    values: dict[str, Any] = dict(
        privacy=FederatedRoundPrivacy(
            minimum_group_size=5,
            clipping_norm=1.0,
            noise_multiplier=1.1,
            target_epsilon=8.0,
            target_delta=1e-6,
        ),
        cohort=FederatedCohortPolicy(
            minimum_participants=5,
            maximum_participants=12,
            minimum_example_count_band=FederatedExampleCountBand.FROM_100_TO_999,
        ),
    )
    values.update(changes)
    return synthetic_round_manifest(**values)


def golden_path(name: str) -> Path:
    """Return the path of one recorded golden transcript."""

    return TRANSCRIPT_DIR / f"{name}.json"


def write_golden_transcripts() -> None:
    """Record every golden scenario again and overwrite its transcript."""

    manifest = replay_manifest()
    TRANSCRIPT_DIR.mkdir(exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, scenario in GOLDEN_SCENARIOS.items():
            transcript = record_round_transcript(manifest, scenario, seed=REPLAY_SEED)
            golden_path(name).write_text(transcript.to_json(), encoding="utf-8")


if __name__ == "__main__":
    write_golden_transcripts()
