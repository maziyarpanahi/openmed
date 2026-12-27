"""Offline tests for replaying federated rounds with synthetic clients."""

from __future__ import annotations

import hashlib
import json
import pickle
import warnings
from importlib.util import find_spec

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.federated import secure_shares
from openmed.training.federated.dropout_recovery import DropoutRecoveryCoordinator
from openmed.training.federated.round_manifest import FederatedRoundPrivacy
from openmed.training.federated.round_replay import (
    FEDERATED_ROUND_REPLAY_ERROR_CODES,
    FederatedReplayComparison,
    FederatedReplayFailure,
    FederatedReplayOutcome,
    FederatedReplayParticipant,
    FederatedReplayPhase,
    FederatedReplayScenario,
    FederatedRoundReplayError,
    FederatedRoundTranscript,
    record_round_transcript,
    replay_round,
    replay_seed_digest,
)
from openmed.training.federated.secure_shares import (
    MaskedUpdate,
    SecureAggregationCoordinator,
    SecureAggregationError,
)
from openmed.training.federated_round import FederatedRoundState
from openmed.utils import stability
from openmed.utils.stability import OpenMedExperimentalWarning
from tests.fixtures.federated_round_replays import (
    GOLDEN_SCENARIOS,
    REPLAY_SEED,
    golden_path,
    replay_manifest,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)
requires_cryptography = pytest.mark.skipif(
    find_spec("cryptography") is None,
    reason='requires the cryptography package from "openmed[federated]"',
)

F = FederatedReplayFailure
S = FederatedRoundState
OTHER_SEED = hashlib.sha256(b"openmed-synthetic-round-replay-other").digest()


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _record(scenario: FederatedReplayScenario, **kwargs) -> FederatedRoundTranscript:
    return record_round_transcript(
        replay_manifest(), scenario, seed=kwargs.pop("seed", REPLAY_SEED), **kwargs
    )


def _participant(transcript: FederatedRoundTranscript, index: int) -> dict:
    return transcript.participants[index].to_dict()


def _keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _keys(item)}
    return set()


# --- Recording -------------------------------------------------------------------


@requires_cryptography
def test_full_plain_round_is_released_and_committed() -> None:
    transcript = _record(FederatedReplayScenario(participant_count=6))
    assert transcript.outcome is FederatedReplayOutcome.RELEASED
    assert transcript.lifecycle == (
        S.PLANNED,
        S.PREFLIGHT,
        S.COLLECTING,
        S.AGGREGATING,
        S.EVALUATING,
    )
    assert transcript.abort_phase is None and transcript.abort_code is None
    assert dict(transcript.counts) == {
        "enrolled": 6,
        "sharing_roster": None,
        "masking_roster": 6,
        "submitted": 6,
        "answered": 6,
        "contributors": 6,
        "recovered": 0,
        "excluded": 0,
    }
    assert all(transcript.checks.values())
    assert transcript.digests["sharing_roster"] is None
    assert all(
        transcript.digests[key]
        for key in ("masking_roster", "unmask_request", "aggregate", "commitment")
    )
    assert transcript.privacy_charge == (8.0, 1e-6)
    assert all(_participant(transcript, index)["in_aggregate"] for index in range(6))


@requires_cryptography
def test_recovery_round_replays_every_failure_kind() -> None:
    scenario = GOLDEN_SCENARIOS["recovery_with_failures"]
    transcript = _record(scenario)
    assert transcript.outcome is FederatedReplayOutcome.RELEASED
    assert transcript.counts["sharing_roster"] == 9
    assert transcript.counts["masking_roster"] == 8
    assert transcript.counts["submitted"] == 7
    assert transcript.counts["answered"] == 6
    assert transcript.counts["contributors"] == 7
    assert transcript.counts["recovered"] == 1
    assert transcript.counts["excluded"] == 1
    assert transcript.rejections == (("duplicate_message", 1),)
    assert all(transcript.checks.values())
    assert _participant(transcript, 1)["in_masking_roster"] is False
    assert _participant(transcript, 3) == {
        "index": 3,
        "enrolled": True,
        "in_sharing_roster": True,
        "in_masking_roster": True,
        "submitted": False,
        "in_aggregate": False,
        "recovered": True,
    }
    assert _participant(transcript, 5)["in_aggregate"] is True


@requires_cryptography
@pytest.mark.parametrize(
    ("scenario", "phase", "code", "lifecycle"),
    [
        (
            FederatedReplayScenario(
                participant_count=6,
                failures=((0, F.BEFORE_ENROLLMENT), (1, F.BEFORE_ENROLLMENT)),
            ),
            FederatedReplayPhase.ENROLLMENT,
            "quorum_not_reached",
            (S.PLANNED, S.PREFLIGHT, S.COLLECTING, S.ABORTED),
        ),
        (
            FederatedReplayScenario(
                participant_count=6, failures=((2, F.BEFORE_SUBMISSION),)
            ),
            FederatedReplayPhase.UNMASKING,
            "dropout_recovery_required",
            (S.PLANNED, S.PREFLIGHT, S.COLLECTING, S.AGGREGATING, S.ABORTED),
        ),
        (
            FederatedReplayScenario(
                participant_count=6, failures=((4, F.BEFORE_UNMASKING),)
            ),
            FederatedReplayPhase.FINALIZATION,
            "reveal_mismatch",
            (S.PLANNED, S.PREFLIGHT, S.COLLECTING, S.AGGREGATING, S.ABORTED),
        ),
        (
            FederatedReplayScenario(participant_count=10, dropout_recovery=True),
            FederatedReplayPhase.ENROLLMENT,
            "threshold_too_low",
            (S.PLANNED, S.PREFLIGHT, S.COLLECTING, S.ABORTED),
        ),
        (
            FederatedReplayScenario(
                participant_count=6,
                dropout_recovery=True,
                failures=((1, F.BEFORE_SUBMISSION), (2, F.BEFORE_UNMASKING)),
            ),
            FederatedReplayPhase.FINALIZATION,
            "insufficient_shares",
            (S.PLANNED, S.PREFLIGHT, S.COLLECTING, S.AGGREGATING, S.ABORTED),
        ),
        (
            FederatedReplayScenario(
                participant_count=6,
                failures=((0, F.BEFORE_SUBMISSION), (1, F.BEFORE_SUBMISSION)),
            ),
            FederatedReplayPhase.UNMASKING,
            "quorum_not_reached",
            (S.PLANNED, S.PREFLIGHT, S.COLLECTING, S.AGGREGATING, S.ABORTED),
        ),
    ],
)
def test_quorum_and_failure_aborts_are_recorded(
    scenario: FederatedReplayScenario,
    phase: FederatedReplayPhase,
    code: str,
    lifecycle: tuple[FederatedRoundState, ...],
) -> None:
    transcript = _record(scenario)
    assert transcript.outcome is FederatedReplayOutcome.ABORTED
    assert (transcript.abort_phase, transcript.abort_code) == (phase, code)
    assert transcript.lifecycle == lifecycle
    assert transcript.privacy_charge is None
    assert transcript.digests["aggregate"] is None
    assert transcript.digests["commitment"] is None
    assert transcript.counts["contributors"] is None
    assert all(item.in_aggregate is None for item in transcript.participants)
    assert replay_round(replay_manifest(), transcript, seed=REPLAY_SEED).matches


@requires_cryptography
def test_rounds_without_noise_charge_no_privacy_budget() -> None:
    quiet = replay_manifest(
        privacy=FederatedRoundPrivacy(minimum_group_size=5, clipping_norm=1.0)
    )
    transcript = record_round_transcript(
        quiet, FederatedReplayScenario(participant_count=5), seed=REPLAY_SEED
    )
    assert transcript.outcome is FederatedReplayOutcome.RELEASED
    assert transcript.privacy_charge is None


# --- Determinism and replay ---------------------------------------------------------


@requires_cryptography
def test_recording_is_deterministic_from_manifest_and_seed() -> None:
    scenario = GOLDEN_SCENARIOS["recovery_with_failures"]
    first = _record(scenario)
    second = _record(scenario)
    assert first.to_json() == second.to_json()
    assert first.digest == second.digest
    other = _record(scenario, seed=OTHER_SEED)
    assert other.digests["commitment"] != first.digests["commitment"]
    assert other.digests["aggregate"] != first.digests["aggregate"]
    assert other.participants == first.participants
    assert other.counts == first.counts


@requires_cryptography
@pytest.mark.parametrize("name", sorted(GOLDEN_SCENARIOS))
def test_golden_transcripts_replay_exactly(name: str) -> None:
    recorded = FederatedRoundTranscript.from_json(
        golden_path(name).read_text(encoding="utf-8")
    )
    assert recorded.scenario == GOLDEN_SCENARIOS[name]
    comparison = replay_round(replay_manifest(), recorded, seed=REPLAY_SEED)
    assert comparison.matches, comparison.mismatched_fields
    assert comparison.replayed.digests["commitment"] == recorded.digests["commitment"]
    assert comparison.replayed.to_json() == golden_path(name).read_text(
        encoding="utf-8"
    )


@requires_cryptography
def test_replay_reproduces_the_recorded_aggregate_commitment() -> None:
    recorded = _record(GOLDEN_SCENARIOS["recovery_with_failures"])
    comparison = replay_round(replay_manifest(), recorded, seed=REPLAY_SEED)
    assert comparison.matches
    assert comparison.replayed.digests == recorded.digests
    payload = comparison.to_dict()
    assert payload == {
        "schema_version": "openmed.training.federated.replay_comparison.v1",
        "manifest_digest": replay_manifest().digest,
        "recorded_digest": recorded.digest,
        "replayed_digest": recorded.digest,
        "matches": True,
        "mismatched_fields": [],
    }
    assert json.loads(comparison.to_json()) == payload


class _DroppingCoordinator(DropoutRecoveryCoordinator):
    """A coordinator change that silently discards one client's update."""

    def add_masked_update(self, update: MaskedUpdate, *, sender: str) -> None:
        if sender == "synthetic-0002":
            return
        super().add_masked_update(update, sender=sender)


class _LenientCoordinator(SecureAggregationCoordinator):
    """A coordinator change that stops rejecting duplicate submissions."""

    def add_masked_update(self, update: MaskedUpdate, *, sender: str) -> None:
        try:
            super().add_masked_update(update, sender=sender)
        except SecureAggregationError as error:
            if error.code != "duplicate_message":
                raise


@requires_cryptography
def test_replay_flags_a_coordinator_that_drops_an_update() -> None:
    recorded = FederatedRoundTranscript.from_json(
        golden_path("recovery_with_failures").read_text(encoding="utf-8")
    )
    comparison = replay_round(
        replay_manifest(),
        recorded,
        seed=REPLAY_SEED,
        coordinator_factory=_DroppingCoordinator,
    )
    assert not comparison.matches
    assert {
        "digests.aggregate",
        "digests.commitment",
        "digests.unmask_request",
        "counts.contributors",
        "counts.recovered",
        "participants.2.in_aggregate",
        "participants.2.recovered",
    } <= set(comparison.mismatched_fields)
    assert comparison.to_dict()["matches"] is False


@requires_cryptography
def test_replay_flags_a_coordinator_that_accepts_duplicates() -> None:
    recorded = _record(
        FederatedReplayScenario(
            participant_count=6, failures=((2, F.DUPLICATE_SUBMISSION),)
        )
    )
    assert recorded.rejections == (("duplicate_message", 1),)
    comparison = replay_round(
        replay_manifest(),
        recorded,
        seed=REPLAY_SEED,
        coordinator_factory=_LenientCoordinator,
    )
    assert comparison.mismatched_fields == (
        "rejections",
        "rejections.0.code",
        "rejections.0.count",
    )


@requires_cryptography
def test_tampered_transcript_reports_field_names_only() -> None:
    recorded = _record(FederatedReplayScenario(participant_count=6))
    payload = recorded.to_dict()
    payload["digests"]["commitment"] = "sha256:" + "0" * 64
    payload["counts"]["excluded"] = 3
    tampered = FederatedRoundTranscript.from_dict(payload)
    comparison = replay_round(replay_manifest(), tampered, seed=REPLAY_SEED)
    assert comparison.mismatched_fields == ("counts.excluded", "digests.commitment")
    assert recorded.digests["commitment"] not in comparison.to_json()


@requires_cryptography
def test_replay_refuses_another_manifest_or_seed() -> None:
    recorded = _record(FederatedReplayScenario(participant_count=6))
    other = replay_manifest(expected_metrics=("direct_id_recall",))
    with pytest.raises(FederatedRoundReplayError) as manifest_error:
        replay_round(other, recorded, seed=REPLAY_SEED)
    assert manifest_error.value.code == "manifest_mismatch"
    with pytest.raises(FederatedRoundReplayError) as seed_error:
        replay_round(replay_manifest(), recorded, seed=OTHER_SEED)
    assert seed_error.value.code == "seed_mismatch"
    for bad in (b"short", bytearray(REPLAY_SEED), REPLAY_SEED.hex()):
        with pytest.raises(FederatedRoundReplayError) as invalid:
            replay_round(replay_manifest(), recorded, seed=bad)  # type: ignore[arg-type]
        assert invalid.value.code == "invalid_seed"
    with pytest.raises(TypeError):
        replay_round(replay_manifest(), recorded.to_dict(), seed=REPLAY_SEED)  # type: ignore[arg-type]


@requires_cryptography
def test_coordinator_factory_must_fit_the_scenario() -> None:
    manifest = replay_manifest()
    plain = FederatedReplayScenario(participant_count=6)
    recovery = FederatedReplayScenario(participant_count=6, dropout_recovery=True)
    for scenario, factory in (
        (plain, DropoutRecoveryCoordinator),
        (recovery, SecureAggregationCoordinator),
        (plain, lambda parameters: object()),
    ):
        with pytest.raises(FederatedRoundReplayError) as caught:
            record_round_transcript(
                manifest, scenario, seed=REPLAY_SEED, coordinator_factory=factory
            )
        assert caught.value.code == "invalid_coordinator"


def test_missing_cryptography_is_a_stable_error(monkeypatch) -> None:
    def unavailable():
        raise SecureAggregationError(
            "cryptography_unavailable", "cryptography is not installed"
        )

    monkeypatch.setattr(secure_shares, "_load_cryptography", unavailable)
    with pytest.raises(FederatedRoundReplayError) as caught:
        _record(FederatedReplayScenario(participant_count=6))
    assert caught.value.code == "cryptography_unavailable"
    assert "openmed[federated]" in str(caught.value)


# --- Transcript format ----------------------------------------------------------


@requires_cryptography
def test_transcript_round_trips_and_is_non_sensitive() -> None:
    transcript = _record(GOLDEN_SCENARIOS["recovery_with_failures"])
    text = transcript.to_json()
    assert FederatedRoundTranscript.from_json(text) == transcript
    assert text.endswith("\n")
    assert transcript.seed_digest == replay_seed_digest(
        replay_manifest().digest, REPLAY_SEED
    )
    assert REPLAY_SEED.hex() not in text
    assert "synthetic-" not in text
    forbidden = {case.field for case in FORBIDDEN_FIELD_CASES}
    assert not forbidden & _keys(json.loads(text))
    assert set(json.loads(text)) == {
        "schema_version",
        "manifest_digest",
        "seed_digest",
        "scenario",
        "parameters_digest",
        "lifecycle",
        "outcome",
        "abort",
        "digests",
        "counts",
        "rejections",
        "privacy_charge",
        "participants",
        "checks",
    }


@requires_cryptography
def test_transcript_digest_binds_every_field() -> None:
    transcript = _record(FederatedReplayScenario(participant_count=6))
    payload = transcript.to_dict()
    payload["checks"]["receipts_verified"] = False
    assert FederatedRoundTranscript.from_dict(payload).digest != transcript.digest


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("not json", "invalid_json"),
        ('{"a": 1, "a": 2}', "invalid_json"),
        ('{"a": NaN}', "invalid_json"),
        ("[]", "invalid_transcript"),
        (7, "invalid_json"),
        ("x" * (4 * 1024 * 1024 + 1), "invalid_json"),
    ],
)
def test_transcript_json_is_parsed_strictly(text: object, code: str) -> None:
    with pytest.raises(FederatedRoundReplayError) as caught:
        FederatedRoundTranscript.from_json(text)  # type: ignore[arg-type]
    assert caught.value.code == code


@requires_cryptography
@pytest.mark.parametrize(
    ("path", "value", "code"),
    [
        (
            ("schema_version",),
            "openmed.training.federated.round_transcript.v0",
            "unsupported_schema",
        ),
        (("manifest_digest",), "placeholder-site-id", "invalid_transcript"),
        (("lifecycle",), ["planned", "evaluating"], "invalid_transcript"),
        (
            ("lifecycle",),
            ["planned", "preflight", "collecting", "aborted"],
            "invalid_transcript",
        ),
        (("outcome",), "promoted", "invalid_transcript"),
        (
            ("abort",),
            {"phase": "unmasking", "code": "quorum_not_reached"},
            "invalid_transcript",
        ),
        (("digests", "commitment"), "placeholder-site-id", "invalid_transcript"),
        (("counts", "enrolled"), -1, "invalid_transcript"),
        (("counts", "enrolled"), True, "invalid_transcript"),
        (("checks", "commitment_verified"), "yes", "invalid_transcript"),
        (("rejections",), [{"code": "Bad Code", "count": 1}], "invalid_transcript"),
        (
            ("rejections",),
            [{"code": "b", "count": 1}, {"code": "a", "count": 1}],
            "invalid_transcript",
        ),
        (("privacy_charge",), {"epsilon": 8, "delta": 1e-6}, "invalid_transcript"),
        (("participants",), [], "invalid_transcript"),
        (("scenario", "participant_count"), 1, "invalid_scenario"),
        (("site_id",), "placeholder-site-id", "invalid_transcript"),
    ],
)
def test_transcript_fields_are_validated(
    path: tuple[str, ...], value: object, code: str
) -> None:
    payload = _record(FederatedReplayScenario(participant_count=6)).to_dict()
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(FederatedRoundReplayError) as caught:
        FederatedRoundTranscript.from_json(json.dumps(payload))
    assert caught.value.code == code
    assert "placeholder-site-id" not in str(caught.value)


def test_aborted_transcript_requires_a_known_phase_and_code() -> None:
    participants = tuple(
        FederatedReplayParticipant(index=index, enrolled=False) for index in range(2)
    )
    values = {
        "manifest_digest": "sha256:" + "1" * 64,
        "seed_digest": "sha256:" + "2" * 64,
        "scenario": FederatedReplayScenario(participant_count=2),
        "parameters_digest": "sha256:" + "3" * 64,
        "lifecycle": (S.PLANNED, S.PREFLIGHT, S.COLLECTING, S.ABORTED),
        "outcome": FederatedReplayOutcome.ABORTED,
        "abort_phase": FederatedReplayPhase.ENROLLMENT,
        "abort_code": "quorum_not_reached",
        "digests": dict.fromkeys(
            (
                "sharing_roster",
                "masking_roster",
                "unmask_request",
                "aggregate",
                "commitment",
                "merkle_root",
            )
        ),
        "counts": dict.fromkeys(
            (
                "enrolled",
                "sharing_roster",
                "masking_roster",
                "submitted",
                "answered",
                "contributors",
                "recovered",
                "excluded",
            )
        ),
        "rejections": (),
        "privacy_charge": None,
        "participants": participants,
        "checks": dict.fromkeys(
            (
                "aggregate_matches_synthetic_sum",
                "commitment_verified",
                "receipts_verified",
            )
        ),
    }
    transcript = FederatedRoundTranscript(**values)
    assert transcript.counts["enrolled"] is None
    with pytest.raises(TypeError):
        transcript.counts["enrolled"] = 1  # type: ignore[index]
    for changes in (
        {"abort_code": None},
        {"abort_code": "Not A Code"},
        {"abort_phase": "promotion"},
        {"digests": {"aggregate": None}},
        {"participants": participants[:1]},
    ):
        with pytest.raises(FederatedRoundReplayError) as caught:
            FederatedRoundTranscript(**{**values, **changes})
        assert caught.value.code == "invalid_transcript"


# --- Scenario ------------------------------------------------------------------------


def test_scenario_round_trips() -> None:
    scenario = GOLDEN_SCENARIOS["recovery_with_failures"]
    assert FederatedReplayScenario.from_dict(scenario.to_dict()) == scenario
    assert scenario.failure_of(3) is F.BEFORE_SUBMISSION
    assert scenario.failure_of(0) is None
    coerced = FederatedReplayScenario(
        participant_count=3, failures=((1, "before_submission"),)
    )
    assert coerced.failures == ((1, F.BEFORE_SUBMISSION),)


@pytest.mark.parametrize(
    "changes",
    [
        {"participant_count": 1},
        {"participant_count": 1025},
        {"participant_count": True},
        {"modulus_bits": 12},
        {"modulus_bits": 36},
        {"modulus_bits": 136},
        {"update_bound": 0},
        {"modulus_bits": 16, "update_bound": 6000},
        {"dropout_recovery": 1},
        {"threshold": 1},
        {"threshold": 7},
        {"failures": [(0, F.BEFORE_SUBMISSION)]},
        {"failures": ((6, F.BEFORE_SUBMISSION),)},
        {"failures": ((1, F.BEFORE_SUBMISSION), (1, F.BEFORE_UNMASKING))},
        {"failures": ((2, F.BEFORE_SUBMISSION), (1, F.BEFORE_UNMASKING))},
        {"failures": ((1, "placeholder-site-id"),)},
        {"failures": ((1,),)},
        {"failures": ((1, F.BEFORE_SHARING),)},
        {"schema_version": "openmed.training.federated.replay_scenario.v0"},
    ],
)
def test_scenario_is_validated(changes: dict[str, object]) -> None:
    values: dict[str, object] = {"participant_count": 6, **changes}
    with pytest.raises(FederatedRoundReplayError) as caught:
        FederatedReplayScenario(**values)  # type: ignore[arg-type]
    assert caught.value.code in {"invalid_scenario", "unsupported_schema"}
    assert "placeholder-site-id" not in str(caught.value)


def test_scenario_must_fit_the_manifest() -> None:
    manifest = replay_manifest()
    for scenario in (
        FederatedReplayScenario(participant_count=13),
        FederatedReplayScenario(participant_count=6, threshold=4),
    ):
        with pytest.raises(FederatedRoundReplayError) as caught:
            record_round_transcript(manifest, scenario, seed=REPLAY_SEED)
        assert caught.value.code == "invalid_scenario"
    with pytest.raises(TypeError):
        record_round_transcript(
            manifest.to_dict(),  # type: ignore[arg-type]
            FederatedReplayScenario(participant_count=6),
            seed=REPLAY_SEED,
        )
    with pytest.raises(TypeError):
        record_round_transcript(
            manifest,
            {"participant_count": 6},  # type: ignore[arg-type]
            seed=REPLAY_SEED,
        )


# --- Errors and stability -----------------------------------------------------------


def test_error_is_rooted_and_keeps_its_code() -> None:
    error = FederatedRoundReplayError("seed_mismatch", "seed does not match")
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.to_dict()["code"] == "seed_mismatch"
    restored = pickle.loads(pickle.dumps(error))
    assert (restored.code, str(restored)) == (error.code, str(error))
    assert error.code in FEDERATED_ROUND_REPLAY_ERROR_CODES


def test_comparison_reports_no_values() -> None:
    comparison = FederatedReplayComparison(
        manifest_digest="sha256:" + "1" * 64,
        recorded_digest="sha256:" + "2" * 64,
        replayed=FederatedRoundTranscript.from_json(
            golden_path("plain_full_round").read_text(encoding="utf-8")
        ),
        mismatched_fields=("digests.commitment",),
    )
    assert comparison.matches is False
    assert set(comparison.to_dict()) == {
        "schema_version",
        "manifest_digest",
        "recorded_digest",
        "replayed_digest",
        "matches",
        "mismatched_fields",
    }


@requires_cryptography
def test_recording_warns_once_per_process() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _record(FederatedReplayScenario(participant_count=5))
        _record(FederatedReplayScenario(participant_count=5))
    experimental = [
        item for item in caught if item.category is OpenMedExperimentalWarning
    ]
    assert len(experimental) == 1
