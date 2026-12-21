"""Replay federated rounds with deterministic synthetic clients.

Historical client updates cannot be retained or shared, so a coordinator
change cannot be validated against real rounds. This module records and
replays rounds with synthetic clients instead. A :class:`FederatedReplayScenario`
names the synthetic cohort and its failures: who never enrolls, who stops
before sharing, before submitting or before unmasking, and who submits twice.
:func:`record_round_transcript` derives every client seed and every synthetic
update from the verified round manifest and one replay seed. It then drives the
real secure-aggregation coordinator (#2828), with dropout recovery (#2829)
when the scenario asks for it, and commits to the aggregate (#2830).

The result is a :class:`FederatedRoundTranscript`. It records the lifecycle
states the round passed through, its outcome and abort code, the roster,
request, aggregate and commitment digests, the participation counts and
privacy charge, per-client coordinator decisions by synthetic index, and the
self-checks. It holds no seed, no update value and no pseudonym, only a digest
binding the seed. :func:`replay_round` rebuilds the round from the recorded
manifest, the transcript's scenario and the same seed, and reports which
fields differ, by name only. With unchanged code the replay reproduces the
recorded aggregate commitment exactly.

Every message crosses its canonical wire encoding, as it would over a
transport. Every rejection raises :class:`FederatedRoundReplayError` with a
stable ``code`` and a value-free message.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, NoReturn

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.aggregate_commitment import (
    AggregateCommitmentError,
    AggregateCommitmentTree,
    accepted_update_digests,
    verify_aggregate_commitment,
    verify_exclusion_receipt,
    verify_inclusion_receipt,
)
from openmed.training.federated.dropout_recovery import (
    DropoutRecoveryCoordinator,
    EncryptedShare,
    RecoverableSecureAggregationClient,
    RecoveryShareReveal,
    ShareKeyAdvertisement,
)
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated.secure_shares import (
    MAX_SECURE_AGGREGATION_MODULUS_BITS,
    MIN_SECURE_AGGREGATION_MODULUS_BITS,
    MaskedUpdate,
    MaskingKeyAdvertisement,
    MaskingRoster,
    SecureAggregate,
    SecureAggregationClient,
    SecureAggregationCoordinator,
    SecureAggregationError,
    SecureAggregationParameters,
    SelfMaskReveal,
)
from openmed.training.federated_round import (
    FederatedRoundLifecycle,
    FederatedRoundState,
    can_transition_round,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_ROUND_TRANSCRIPT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.round_transcript.v1"
)
FEDERATED_REPLAY_SCENARIO_SCHEMA_VERSION: Final = (
    "openmed.training.federated.replay_scenario.v1"
)
FEDERATED_REPLAY_COMPARISON_SCHEMA_VERSION: Final = (
    "openmed.training.federated.replay_comparison.v1"
)
MAX_REPLAY_PARTICIPANTS: Final = 1024
MAX_REPLAY_UPDATE_BOUND: Final = 1 << 64
REPLAY_SEED_BYTES: Final = 32

FEDERATED_ROUND_REPLAY_ERROR_CODES: Final = frozenset(
    {
        "invalid_scenario",
        "invalid_seed",
        "invalid_transcript",
        "invalid_json",
        "unsupported_schema",
        "invalid_coordinator",
        "manifest_mismatch",
        "seed_mismatch",
        "cryptography_unavailable",
    }
)
"""Closed set of stable error codes."""

_SEED_DOMAIN: Final = b"openmed.training.federated.replay_seed.v1\0"
_CLIENT_DOMAIN: Final = b"openmed.training.federated.replay_client.v1\0"
_UPDATE_DOMAIN: Final = b"openmed.training.federated.replay_update.v1\0"
_TRANSCRIPT_DOMAIN: Final = b"openmed.training.federated.round_transcript.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_CODE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_MAX_JSON_CHARACTERS: Final = 4 * 1024 * 1024
_DIGEST_KEYS: Final = (
    "sharing_roster",
    "masking_roster",
    "unmask_request",
    "aggregate",
    "commitment",
    "merkle_root",
)
_COUNT_KEYS: Final = (
    "enrolled",
    "sharing_roster",
    "masking_roster",
    "submitted",
    "answered",
    "contributors",
    "recovered",
    "excluded",
)
_CHECK_KEYS: Final = (
    "aggregate_matches_synthetic_sum",
    "commitment_verified",
    "receipts_verified",
)
_SCENARIO_FIELDS: Final = frozenset(
    {
        "schema_version",
        "participant_count",
        "modulus_bits",
        "update_bound",
        "dropout_recovery",
        "threshold",
        "failures",
    }
)
_TRANSCRIPT_FIELDS: Final = frozenset(
    {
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
)
_PARTICIPANT_FIELDS: Final = frozenset(
    {
        "index",
        "enrolled",
        "in_sharing_roster",
        "in_masking_roster",
        "submitted",
        "in_aggregate",
        "recovered",
    }
)


class FederatedRoundReplayError(ValueError, LegacyRootedError):
    """Raised for invalid replay input without echoing submitted values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable code from :data:`FEDERATED_ROUND_REPLAY_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


class FederatedReplayFailure(str, Enum):
    """How one synthetic client deviates from the happy path."""

    BEFORE_ENROLLMENT = "before_enrollment"
    BEFORE_SHARING = "before_sharing"
    BEFORE_SUBMISSION = "before_submission"
    BEFORE_UNMASKING = "before_unmasking"
    DUPLICATE_SUBMISSION = "duplicate_submission"

    def __str__(self) -> str:
        return self.value


class FederatedReplayPhase(str, Enum):
    """Protocol phases a replay drives, in order."""

    ENROLLMENT = "enrollment"
    SHARING = "sharing"
    SUBMISSION = "submission"
    UNMASKING = "unmasking"
    FINALIZATION = "finalization"
    COMMITMENT = "commitment"

    def __str__(self) -> str:
        return self.value


class FederatedReplayOutcome(str, Enum):
    """Whether the round released an aggregate."""

    RELEASED = "released"
    ABORTED = "aborted"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedReplayScenario:
    """The synthetic cohort and failure plan of one replayed round.

    Args:
        participant_count: Synthetic clients, from 2 to 1,024 and at most the
            manifest's maximum participants. Client ``i`` uses the pseudonym
            ``synthetic-`` followed by ``i`` as four digits.
        modulus_bits: Secure-aggregation ring size, a multiple of 8 from 16
            to 128.
        update_bound: Largest absolute synthetic update element. The cohort
            sum must fit the signed ring: ``participant_count *
            update_bound < 2**(modulus_bits - 1)``.
        dropout_recovery: Run the #2829 recovery protocol instead of plain
            secure aggregation.
        threshold: Optional quorum above the manifest's cohort minimum.
        failures: ``(index, failure)`` pairs, sorted by unique index.
            ``before_sharing`` needs dropout recovery.
        schema_version: Exact supported scenario schema identifier.

    Raises:
        FederatedRoundReplayError: With ``invalid_scenario`` or
            ``unsupported_schema``.
    """

    participant_count: int
    modulus_bits: int = 32
    update_bound: int = 1000
    dropout_recovery: bool = False
    threshold: int | None = None
    failures: tuple[tuple[int, FederatedReplayFailure], ...] = ()
    schema_version: str = FEDERATED_REPLAY_SCENARIO_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_REPLAY_SCENARIO_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported replay scenario schema")
        _integer(self.participant_count, 2, MAX_REPLAY_PARTICIPANTS, "invalid_scenario")
        _integer(
            self.modulus_bits,
            MIN_SECURE_AGGREGATION_MODULUS_BITS,
            MAX_SECURE_AGGREGATION_MODULUS_BITS,
            "invalid_scenario",
        )
        if self.modulus_bits % 8:
            _fail("invalid_scenario", "modulus bits must be a multiple of 8")
        _integer(self.update_bound, 1, MAX_REPLAY_UPDATE_BOUND, "invalid_scenario")
        if self.participant_count * self.update_bound >= 1 << (self.modulus_bits - 1):
            _fail("invalid_scenario", "synthetic cohort sum does not fit the ring")
        if type(self.dropout_recovery) is not bool:
            _fail("invalid_scenario", "invalid dropout recovery setting")
        if self.threshold is not None:
            _integer(self.threshold, 2, self.participant_count, "invalid_scenario")
        if type(self.failures) is not tuple:
            _fail("invalid_scenario", "failures must be a tuple")
        failures = []
        for item in self.failures:
            if type(item) is not tuple or len(item) != 2:
                _fail("invalid_scenario", "invalid failure entry")
            index, failure = item
            _integer(index, 0, self.participant_count - 1, "invalid_scenario")
            failure = _member(failure, FederatedReplayFailure, "invalid_scenario")
            if (
                failure is FederatedReplayFailure.BEFORE_SHARING
                and not self.dropout_recovery
            ):
                _fail("invalid_scenario", "sharing failures need dropout recovery")
            failures.append((index, failure))
        indexes = [index for index, _ in failures]
        if indexes != sorted(set(indexes)):
            _fail("invalid_scenario", "failures must be sorted by unique index")
        object.__setattr__(self, "failures", tuple(failures))

    def failure_of(self, index: int) -> FederatedReplayFailure | None:
        """Return the failure planned for synthetic client ``index``."""

        return dict(self.failures).get(index)

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "participant_count": self.participant_count,
            "modulus_bits": self.modulus_bits,
            "update_bound": self.update_bound,
            "dropout_recovery": self.dropout_recovery,
            "threshold": self.threshold,
            "failures": [
                {"index": index, "failure": failure.value}
                for index, failure in self.failures
            ],
        }

    @classmethod
    def from_dict(cls, payload: object) -> FederatedReplayScenario:
        """Validate a JSON-style mapping with exactly the scenario fields.

        Raises:
            FederatedRoundReplayError: With ``invalid_scenario`` or
                ``unsupported_schema``.
        """

        data = _require_fields(payload, _SCENARIO_FIELDS, "invalid_scenario")
        failures = data["failures"]
        if type(failures) is not list:
            _fail("invalid_scenario", "failures must be a list")
        data["failures"] = tuple(
            (entry["index"], entry["failure"])
            for entry in (
                _require_fields(
                    item, frozenset({"index", "failure"}), "invalid_scenario"
                )
                for item in failures
            )
        )
        return cls(**data)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedReplayParticipant:
    """Coordinator decisions about one synthetic client.

    A field is ``None`` when the round ended before that decision was made.

    Attributes:
        index: Synthetic client index.
        enrolled: The coordinator accepted its key advertisement.
        in_sharing_roster: It is on the dropout-recovery sharing roster.
        in_masking_roster: It is on the masking roster.
        submitted: The coordinator accepted its masked update.
        in_aggregate: Its input is in the released aggregate.
        recovered: Its pairwise masks were reconstructed after it dropped.
    """

    index: int
    enrolled: bool
    in_sharing_roster: bool | None = None
    in_masking_roster: bool | None = None
    submitted: bool | None = None
    in_aggregate: bool | None = None
    recovered: bool | None = None

    def __post_init__(self) -> None:
        _integer(self.index, 0, MAX_REPLAY_PARTICIPANTS - 1, "invalid_transcript")
        if type(self.enrolled) is not bool:
            _fail("invalid_transcript", "invalid participant decision")
        for name in (
            "in_sharing_roster",
            "in_masking_roster",
            "submitted",
            "in_aggregate",
            "recovered",
        ):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                _fail("invalid_transcript", "invalid participant decision")

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping."""

        return {
            "index": self.index,
            "enrolled": self.enrolled,
            "in_sharing_roster": self.in_sharing_roster,
            "in_masking_roster": self.in_masking_roster,
            "submitted": self.submitted,
            "in_aggregate": self.in_aggregate,
            "recovered": self.recovered,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedRoundTranscript:
    """Non-sensitive record of one synthetic round, for later replay.

    Args:
        manifest_digest: Digest of the verified round manifest.
        seed_digest: :func:`replay_seed_digest` of the replay seed.
        scenario: The synthetic cohort and failure plan.
        parameters_digest: Digest of the secure-aggregation parameters.
        lifecycle: Lifecycle states the round passed through, from
            ``planned`` to ``evaluating`` or ``aborted``.
        outcome: ``released`` or ``aborted``.
        abort_phase: Phase that aborted the round, or ``None``.
        abort_code: Stable protocol error code that aborted it, or ``None``.
        digests: ``sha256:`` references by key (``sharing_roster``,
            ``masking_roster``, ``unmask_request``, ``aggregate``,
            ``commitment``, ``merkle_root``), ``None`` when not reached.
        counts: Participation counts by key (``enrolled``,
            ``sharing_roster``, ``masking_roster``, ``submitted``,
            ``answered``, ``contributors``, ``recovered``, ``excluded``).
        rejections: Sorted ``(code, count)`` pairs of rejected messages that
            did not abort the round.
        privacy_charge: Per-contributor ``(epsilon, delta)`` the manifest
            targets, when an aggregate was released under DP noise.
        participants: Decisions for every synthetic client, by index.
        checks: Self-checks by key (``aggregate_matches_synthetic_sum``,
            ``commitment_verified``, ``receipts_verified``).
        schema_version: Exact supported transcript schema identifier.

    Raises:
        FederatedRoundReplayError: With ``invalid_transcript`` or
            ``unsupported_schema``.
    """

    manifest_digest: str
    seed_digest: str
    scenario: FederatedReplayScenario
    parameters_digest: str
    lifecycle: tuple[FederatedRoundState, ...]
    outcome: FederatedReplayOutcome
    abort_phase: FederatedReplayPhase | None
    abort_code: str | None
    digests: Mapping[str, str | None]
    counts: Mapping[str, int | None]
    rejections: tuple[tuple[str, int], ...]
    privacy_charge: tuple[float, float] | None
    participants: tuple[FederatedReplayParticipant, ...]
    checks: Mapping[str, bool | None]
    schema_version: str = FEDERATED_ROUND_TRANSCRIPT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_ROUND_TRANSCRIPT_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported round transcript schema")
        for value in (self.manifest_digest, self.seed_digest, self.parameters_digest):
            _require_digest(value)
        if type(self.scenario) is not FederatedReplayScenario:
            _fail("invalid_transcript", "invalid replay scenario")
        lifecycle = tuple(
            _member(state, FederatedRoundState, "invalid_transcript")
            for state in _require_tuple(self.lifecycle)
        )
        outcome = _member(self.outcome, FederatedReplayOutcome, "invalid_transcript")
        terminal = (
            FederatedRoundState.EVALUATING
            if outcome is FederatedReplayOutcome.RELEASED
            else FederatedRoundState.ABORTED
        )
        if (
            not lifecycle
            or lifecycle[0] is not FederatedRoundState.PLANNED
            or lifecycle[-1] is not terminal
            or not all(
                can_transition_round(current, target)
                for current, target in zip(lifecycle, lifecycle[1:])
            )
        ):
            _fail("invalid_transcript", "invalid lifecycle path")
        object.__setattr__(self, "lifecycle", lifecycle)
        object.__setattr__(self, "outcome", outcome)
        if outcome is FederatedReplayOutcome.RELEASED:
            if self.abort_phase is not None or self.abort_code is not None:
                _fail("invalid_transcript", "a released round has no abort")
        else:
            object.__setattr__(
                self,
                "abort_phase",
                _member(self.abort_phase, FederatedReplayPhase, "invalid_transcript"),
            )
            if type(self.abort_code) is not str or not _CODE.fullmatch(self.abort_code):
                _fail("invalid_transcript", "invalid abort code")
        digests = _require_mapping(self.digests, _DIGEST_KEYS)
        for value in digests.values():
            if value is not None:
                _require_digest(value)
        counts = _require_mapping(self.counts, _COUNT_KEYS)
        for value in counts.values():
            if value is not None:
                _integer(value, 0, MAX_REPLAY_PARTICIPANTS, "invalid_transcript")
        checks = _require_mapping(self.checks, _CHECK_KEYS)
        if any(
            value is not None and type(value) is not bool for value in checks.values()
        ):
            _fail("invalid_transcript", "invalid check result")
        object.__setattr__(self, "digests", digests)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "checks", checks)
        rejections = _require_tuple(self.rejections)
        codes = []
        for item in rejections:
            if (
                type(item) is not tuple
                or len(item) != 2
                or type(item[0]) is not str
                or not _CODE.fullmatch(item[0])
            ):
                _fail("invalid_transcript", "invalid rejection entry")
            _integer(item[1], 1, MAX_REPLAY_PARTICIPANTS, "invalid_transcript")
            codes.append(item[0])
        if codes != sorted(set(codes)):
            _fail("invalid_transcript", "rejections must be sorted by unique code")
        if self.privacy_charge is not None:
            charge = self.privacy_charge
            if (
                type(charge) is not tuple
                or len(charge) != 2
                or any(
                    type(item) is not float or not math.isfinite(item) or item < 0
                    for item in charge
                )
            ):
                _fail("invalid_transcript", "invalid privacy charge")
        participants = _require_tuple(self.participants)
        if len(participants) != self.scenario.participant_count or any(
            type(item) is not FederatedReplayParticipant or item.index != position
            for position, item in enumerate(participants)
        ):
            _fail("invalid_transcript", "participants must cover the scenario")

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the transcript."""

        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        return "sha256:" + hashlib.sha256(_TRANSCRIPT_DOMAIN + canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned, value-free mapping."""

        return {
            "schema_version": self.schema_version,
            "manifest_digest": self.manifest_digest,
            "seed_digest": self.seed_digest,
            "scenario": self.scenario.to_dict(),
            "parameters_digest": self.parameters_digest,
            "lifecycle": [state.value for state in self.lifecycle],
            "outcome": self.outcome.value,
            "abort": None
            if self.abort_phase is None
            else {"phase": self.abort_phase.value, "code": self.abort_code},
            "digests": dict(self.digests),
            "counts": dict(self.counts),
            "rejections": [
                {"code": code, "count": count} for code, count in self.rejections
            ],
            "privacy_charge": None
            if self.privacy_charge is None
            else {
                "epsilon": self.privacy_charge[0],
                "delta": self.privacy_charge[1],
            },
            "participants": [item.to_dict() for item in self.participants],
            "checks": dict(self.checks),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return (
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

    @classmethod
    def from_dict(cls, payload: object) -> FederatedRoundTranscript:
        """Validate a JSON-style mapping with exactly the transcript fields.

        Raises:
            FederatedRoundReplayError: With ``invalid_transcript``,
                ``invalid_scenario`` or ``unsupported_schema``.
        """

        data = _require_fields(payload, _TRANSCRIPT_FIELDS, "invalid_transcript")
        abort = data.pop("abort")
        if abort is None:
            data["abort_phase"] = data["abort_code"] = None
        else:
            abort = _require_fields(
                abort, frozenset({"phase", "code"}), "invalid_transcript"
            )
            data["abort_phase"], data["abort_code"] = abort["phase"], abort["code"]
        charge = data["privacy_charge"]
        if charge is not None:
            charge = _require_fields(
                charge, frozenset({"epsilon", "delta"}), "invalid_transcript"
            )
            data["privacy_charge"] = (charge["epsilon"], charge["delta"])
        for name in ("lifecycle", "rejections", "participants"):
            if type(data[name]) is not list:
                _fail("invalid_transcript", "transcript lists are required")
        data["lifecycle"] = tuple(data["lifecycle"])
        data["rejections"] = tuple(
            (entry["code"], entry["count"])
            for entry in (
                _require_fields(
                    item, frozenset({"code", "count"}), "invalid_transcript"
                )
                for item in data["rejections"]
            )
        )
        data["participants"] = tuple(
            FederatedReplayParticipant(
                **_require_fields(item, _PARTICIPANT_FIELDS, "invalid_transcript")
            )
            for item in data["participants"]
        )
        data["scenario"] = FederatedReplayScenario.from_dict(data["scenario"])
        return cls(**data)

    @classmethod
    def from_json(cls, payload: str) -> FederatedRoundTranscript:
        """Parse bounded JSON, rejecting duplicate keys and non-finite numbers.

        Raises:
            FederatedRoundReplayError: With ``invalid_json`` or any
                :meth:`from_dict` code.
        """

        if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
            _fail("invalid_json", "invalid round transcript JSON")
        try:
            decoded = json.loads(
                payload,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
        except FederatedRoundReplayError:
            raise
        except (ValueError, RecursionError):
            decoded = None
        if decoded is None:
            _fail("invalid_json", "invalid round transcript JSON")
        return cls.from_dict(decoded)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedReplayComparison:
    """Value-free result of replaying a recorded transcript.

    Attributes:
        manifest_digest: Digest of the round manifest.
        recorded_digest: Digest of the recorded transcript.
        replayed: The transcript the replay produced.
        mismatched_fields: Sorted dotted paths of fields that differ, such as
            ``digests.commitment`` or ``participants.3.submitted``.
    """

    manifest_digest: str
    recorded_digest: str
    replayed: FederatedRoundTranscript
    mismatched_fields: tuple[str, ...]

    @property
    def matches(self) -> bool:
        """Return whether the replay reproduced every recorded field."""

        return not self.mismatched_fields

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned, value-free mapping."""

        return {
            "schema_version": FEDERATED_REPLAY_COMPARISON_SCHEMA_VERSION,
            "manifest_digest": self.manifest_digest,
            "recorded_digest": self.recorded_digest,
            "replayed_digest": self.replayed.digest,
            "matches": self.matches,
            "mismatched_fields": list(self.mismatched_fields),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


CoordinatorFactory = Callable[
    [SecureAggregationParameters], SecureAggregationCoordinator
]
"""Builds the coordinator under test from the round's parameters."""


def replay_seed_digest(manifest_digest: str, seed: bytes) -> str:
    """Return the digest that binds a replay seed to one round manifest.

    Raises:
        FederatedRoundReplayError: With ``invalid_seed`` or
            ``invalid_transcript`` for a malformed digest.
    """

    _require_digest(manifest_digest)
    seed = _require_seed(seed)
    material = _SEED_DOMAIN + manifest_digest.encode("ascii") + b"\0" + seed
    return "sha256:" + hashlib.sha256(material).hexdigest()


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def record_round_transcript(
    manifest: FederatedRoundManifest,
    scenario: FederatedReplayScenario,
    *,
    seed: bytes,
    coordinator_factory: CoordinatorFactory | None = None,
) -> FederatedRoundTranscript:
    """Run one synthetic round and record its non-sensitive transcript.

    Every client seed and synthetic update is derived from ``seed`` and the
    manifest digest, so the same inputs always produce the same transcript.

    Args:
        manifest: Round manifest verified against its trusted digest.
        scenario: Synthetic cohort and failure plan.
        seed: 32-byte replay seed. Keep it with the transcript; the
            transcript only holds its digest.
        coordinator_factory: Optional builder of the coordinator under test.
            It must return a :class:`DropoutRecoveryCoordinator` for recovery
            scenarios and a :class:`SecureAggregationCoordinator` otherwise.

    Returns:
        The transcript. A protocol rejection that ends the round is recorded
        as an ``aborted`` outcome with its phase and stable code.

    Raises:
        FederatedRoundReplayError: With ``invalid_scenario``,
            ``invalid_seed``, ``invalid_coordinator`` or
            ``cryptography_unavailable``.
        TypeError: If ``manifest`` or ``scenario`` has the wrong type.
    """

    return _RoundDriver(manifest, scenario, seed, coordinator_factory).run()


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def replay_round(
    manifest: FederatedRoundManifest,
    transcript: FederatedRoundTranscript,
    *,
    seed: bytes,
    coordinator_factory: CoordinatorFactory | None = None,
) -> FederatedReplayComparison:
    """Replay a recorded transcript and report every field that differs.

    Args:
        manifest: The recorded round manifest; its digest must match.
        transcript: The recorded transcript.
        seed: The replay seed the transcript was recorded with.
        coordinator_factory: Optional builder of the coordinator under test.

    Returns:
        A value-free comparison; ``matches`` is true when the replay
        reproduced the transcript, including the aggregate commitment.

    Raises:
        FederatedRoundReplayError: With ``manifest_mismatch`` or
            ``seed_mismatch`` before anything runs, or any
            :func:`record_round_transcript` code.
        TypeError: If an argument has the wrong type.
    """

    if type(manifest) is not FederatedRoundManifest:
        raise TypeError("manifest must be FederatedRoundManifest")
    if type(transcript) is not FederatedRoundTranscript:
        raise TypeError("transcript must be FederatedRoundTranscript")
    if not hmac.compare_digest(manifest.digest, transcript.manifest_digest):
        _fail("manifest_mismatch", "manifest does not match the transcript")
    if not hmac.compare_digest(
        replay_seed_digest(manifest.digest, seed), transcript.seed_digest
    ):
        _fail("seed_mismatch", "seed does not match the transcript")
    replayed = _RoundDriver(
        manifest, transcript.scenario, seed, coordinator_factory
    ).run()
    recorded = _flatten(transcript.to_dict())
    actual = _flatten(replayed.to_dict())
    mismatched = tuple(
        sorted(
            path
            for path in set(recorded) | set(actual)
            if recorded.get(path, _MISSING) != actual.get(path, _MISSING)
        )
    )
    return FederatedReplayComparison(
        manifest_digest=transcript.manifest_digest,
        recorded_digest=transcript.digest,
        replayed=replayed,
        mismatched_fields=mismatched,
    )


class _RoundDriver:
    """Drives one synthetic round through the real protocol objects."""

    def __init__(
        self,
        manifest: FederatedRoundManifest,
        scenario: FederatedReplayScenario,
        seed: bytes,
        coordinator_factory: CoordinatorFactory | None,
    ) -> None:
        if type(manifest) is not FederatedRoundManifest:
            raise TypeError("manifest must be FederatedRoundManifest")
        if type(scenario) is not FederatedReplayScenario:
            raise TypeError("scenario must be FederatedReplayScenario")
        self.seed = _require_seed(seed)
        if scenario.participant_count > manifest.cohort.maximum_participants:
            _fail("invalid_scenario", "more synthetic clients than the cohort")
        parameters = None
        try:
            parameters = SecureAggregationParameters.from_round_manifest(
                manifest,
                modulus_bits=scenario.modulus_bits,
                threshold=scenario.threshold,
            )
        except SecureAggregationError:
            parameters = None
        if parameters is None:
            _fail("invalid_scenario", "scenario does not fit the manifest")
        self.parameters: SecureAggregationParameters = parameters
        self.manifest = manifest
        self.manifest_digest = manifest.digest
        self.scenario = scenario
        self.factory = coordinator_factory
        self.names = tuple(
            f"synthetic-{index:04d}" for index in range(scenario.participant_count)
        )
        self.inputs = {name: self._synthetic_update(name) for name in self.names}
        self.lifecycle = [FederatedRoundLifecycle()]
        self.digests: dict[str, str | None] = dict.fromkeys(_DIGEST_KEYS)
        self.counts: dict[str, int | None] = dict.fromkeys(_COUNT_KEYS)
        self.checks: dict[str, bool | None] = dict.fromkeys(_CHECK_KEYS)
        self.rejections: Counter[str] = Counter()
        self.enrolled: set[str] = set()
        self.sharing: tuple[str, ...] | None = None
        self.roster: MaskingRoster | None = None
        self.submitted: set[str] | None = None
        self.accepted: dict[str, str] = {}
        self.aggregate: SecureAggregate | None = None

    def _derive(self, name: str, label: str) -> bytes:
        material = b"\0".join(
            (
                self.manifest_digest.encode("ascii"),
                name.encode("ascii"),
                label.encode("ascii"),
            )
        )
        return hashlib.sha256(_CLIENT_DOMAIN + self.seed + material).digest()

    def _synthetic_update(self, name: str) -> tuple[int, ...]:
        length = self.parameters.vector_length
        stream = hashlib.shake_256(
            _UPDATE_DOMAIN
            + self.seed
            + self.manifest_digest.encode("ascii")
            + b"\0"
            + name.encode("ascii")
        ).digest(8 * length)
        bound = self.scenario.update_bound
        span = 2 * bound + 1
        return tuple(
            int.from_bytes(stream[8 * index : 8 * index + 8], "big") % span - bound
            for index in range(length)
        )

    def _advance(self, target: FederatedRoundState) -> None:
        self.lifecycle.append(self.lifecycle[-1].transition_to(target))

    def _client(self, name: str) -> SecureAggregationClient:
        seeds = {
            "masking_seed": self._derive(name, "masking"),
            "self_mask_seed": self._derive(name, "self_mask"),
        }
        if self.scenario.dropout_recovery:
            return RecoverableSecureAggregationClient(
                self.parameters,
                name,
                share_seed=self._derive(name, "share"),
                coefficient_seed=self._derive(name, "coefficients"),
                **seeds,
            )
        return SecureAggregationClient(self.parameters, name, **seeds)

    def _coordinator(self) -> SecureAggregationCoordinator:
        recovery = self.scenario.dropout_recovery
        if self.factory is None:
            return (
                DropoutRecoveryCoordinator(self.parameters)
                if recovery
                else SecureAggregationCoordinator(self.parameters)
            )
        coordinator = self.factory(self.parameters)
        fits = (
            isinstance(coordinator, DropoutRecoveryCoordinator)
            if recovery
            else isinstance(coordinator, SecureAggregationCoordinator)
            and not isinstance(coordinator, DropoutRecoveryCoordinator)
        )
        if not fits or coordinator.parameters.digest != self.parameters.digest:
            _fail("invalid_coordinator", "coordinator does not fit the scenario")
        return coordinator

    def run(self) -> FederatedRoundTranscript:
        self._advance(FederatedRoundState.PREFLIGHT)
        clients: dict[str, SecureAggregationClient] = {}
        unavailable = False
        try:
            clients = {name: self._client(name) for name in self.names}
        except SecureAggregationError as error:
            unavailable = error.code == "cryptography_unavailable"
            if not unavailable:
                raise
        if unavailable:
            _fail(
                "cryptography_unavailable",
                'round replay requires the "openmed[federated]" extra',
            )
        coordinator = self._coordinator()
        phase = FederatedReplayPhase.ENROLLMENT
        abort: tuple[FederatedReplayPhase, str] | None = None
        self._advance(FederatedRoundState.COLLECTING)
        try:
            for phase, step in self._steps(clients, coordinator):
                step()
        except (SecureAggregationError, AggregateCommitmentError) as error:
            abort = (phase, error.code)
        finally:
            for client in clients.values():
                client.erase()
        if abort is not None:
            coordinator.abort()
            self._advance(FederatedRoundState.ABORTED)
        else:
            self._advance(FederatedRoundState.EVALUATING)
        return self._transcript(abort)

    def _steps(
        self,
        clients: Mapping[str, SecureAggregationClient],
        coordinator: SecureAggregationCoordinator,
    ):
        phases = FederatedReplayPhase
        yield phases.ENROLLMENT, lambda: self._enroll(clients, coordinator)
        if self.scenario.dropout_recovery:
            yield phases.SHARING, lambda: self._share(clients, coordinator)
        else:
            yield phases.ENROLLMENT, lambda: self._close_roster(coordinator)
        yield phases.SUBMISSION, lambda: self._submit(clients, coordinator)
        yield phases.UNMASKING, lambda: self._unmask(clients, coordinator)
        yield phases.FINALIZATION, lambda: self._finalize(coordinator)
        yield phases.COMMITMENT, self._commit

    def _failure(self, name: str) -> FederatedReplayFailure | None:
        return self.scenario.failure_of(self.names.index(name))

    def _enroll(
        self,
        clients: Mapping[str, SecureAggregationClient],
        coordinator: SecureAggregationCoordinator,
    ) -> None:
        for name in self.names:
            if self._failure(name) is FederatedReplayFailure.BEFORE_ENROLLMENT:
                continue
            client = clients[name]
            coordinator.add_advertisement(
                MaskingKeyAdvertisement.from_json(client.advertisement.to_json()),
                sender=name,
            )
            if isinstance(client, RecoverableSecureAggregationClient):
                assert isinstance(coordinator, DropoutRecoveryCoordinator)
                coordinator.add_share_advertisement(
                    ShareKeyAdvertisement.from_json(
                        client.share_advertisement.to_json()
                    ),
                    sender=name,
                )
            self.enrolled.add(name)
        self.counts["enrolled"] = len(self.enrolled)
        if self.scenario.dropout_recovery:
            assert isinstance(coordinator, DropoutRecoveryCoordinator)
            sharing = coordinator.close_sharing_roster()
            self.sharing = sharing.participants
            self.digests["sharing_roster"] = sharing.digest
            self.counts["sharing_roster"] = len(sharing.participants)

    def _close_roster(self, coordinator: SecureAggregationCoordinator) -> None:
        self._record_roster(coordinator.close_roster())

    def _record_roster(self, roster: MaskingRoster) -> None:
        self.roster = roster
        self.digests["masking_roster"] = roster.digest
        self.counts["masking_roster"] = len(roster.participants)

    def _share(
        self,
        clients: Mapping[str, SecureAggregationClient],
        coordinator: SecureAggregationCoordinator,
    ) -> None:
        assert isinstance(coordinator, DropoutRecoveryCoordinator)
        sharing = coordinator.sharing_roster
        for name in sharing.participants:
            if self._failure(name) is FederatedReplayFailure.BEFORE_SHARING:
                continue
            client = clients[name]
            assert isinstance(client, RecoverableSecureAggregationClient)
            for share in client.share_secrets(sharing):
                coordinator.add_encrypted_share(
                    EncryptedShare.from_json(share.to_json()), sender=name
                )
        roster = coordinator.close_masking_roster()
        for name in roster.participants:
            client = clients[name]
            assert isinstance(client, RecoverableSecureAggregationClient)
            client.receive_shares(
                EncryptedShare.from_json(share.to_json())
                for share in coordinator.shares_for(name)
            )
        self._record_roster(roster)

    def _submit(
        self,
        clients: Mapping[str, SecureAggregationClient],
        coordinator: SecureAggregationCoordinator,
    ) -> None:
        assert self.roster is not None
        modulus = self.parameters.modulus
        for name in self.roster.participants:
            failure = self._failure(name)
            if failure is FederatedReplayFailure.BEFORE_SUBMISSION:
                continue
            update = clients[name].mask(
                [value % modulus for value in self.inputs[name]], self.roster
            )
            wire = MaskedUpdate.from_bytes(
                update.to_bytes(), parameters=self.parameters
            )
            coordinator.add_masked_update(wire, sender=name)
            if failure is FederatedReplayFailure.DUPLICATE_SUBMISSION:
                try:
                    coordinator.add_masked_update(wire, sender=name)
                except SecureAggregationError as error:
                    self.rejections[error.code] += 1
        # Decisions come from what the coordinator accepted, not from what
        # the synthetic clients sent.
        self.accepted = accepted_update_digests(coordinator.masked_updates)
        self.submitted = set(self.accepted)
        self.counts["submitted"] = len(self.accepted)
        self._advance(FederatedRoundState.AGGREGATING)

    def _unmask(
        self,
        clients: Mapping[str, SecureAggregationClient],
        coordinator: SecureAggregationCoordinator,
    ) -> None:
        request = coordinator.unmask_request()
        self.digests["unmask_request"] = request.digest
        answered = 0
        for name in request.survivors:
            if self._failure(name) is FederatedReplayFailure.BEFORE_UNMASKING:
                continue
            client = clients[name]
            if isinstance(client, RecoverableSecureAggregationClient):
                assert isinstance(coordinator, DropoutRecoveryCoordinator)
                reveal = client.reveal_shares(request)
                coordinator.add_share_reveal(
                    RecoveryShareReveal.from_json(reveal.to_json()), sender=name
                )
            else:
                plain = client.reveal(request)
                coordinator.add_reveal(
                    SelfMaskReveal.from_json(plain.to_json()), sender=name
                )
            answered += 1
        self.counts["answered"] = answered

    def _finalize(self, coordinator: SecureAggregationCoordinator) -> None:
        aggregate = coordinator.finalize()
        self.aggregate = aggregate
        self.digests["aggregate"] = aggregate.digest
        self.counts["contributors"] = aggregate.contributor_count
        self.counts["recovered"] = len(aggregate.recovered)
        modulus = self.parameters.modulus
        expected = [
            sum(self.inputs[name][index] for name in aggregate.survivors)
            for index in range(self.parameters.vector_length)
        ]
        decoded = [
            value - modulus if value >= modulus // 2 else value
            for value in aggregate.values
        ]
        self.checks["aggregate_matches_synthetic_sum"] = decoded == expected

    def _commit(self) -> None:
        assert self.roster is not None and self.aggregate is not None
        tree = AggregateCommitmentTree.build(
            parameters=self.parameters,
            roster=self.roster,
            accepted=self.accepted,
            aggregate=self.aggregate,
        )
        commitment = tree.commitment
        self.digests["commitment"] = commitment.digest
        self.digests["merkle_root"] = commitment.merkle_root
        self.counts["excluded"] = commitment.excluded_count
        try:
            verify_aggregate_commitment(
                commitment,
                parameters=self.parameters,
                roster=self.roster,
                accepted=self.accepted,
                aggregate=self.aggregate,
            )
            verified = True
        except AggregateCommitmentError:
            verified = False
        self.checks["commitment_verified"] = verified
        receipts = True
        for name in self.roster.participants:
            try:
                if name in self.accepted:
                    verify_inclusion_receipt(
                        tree.inclusion_receipt(name),
                        commitment=commitment,
                        participant_id=name,
                        update_digest=self.accepted[name],
                    )
                else:
                    verify_exclusion_receipt(
                        tree.exclusion_receipt(name),
                        commitment=commitment,
                        participant_id=name,
                    )
            except AggregateCommitmentError:
                receipts = False
        self.checks["receipts_verified"] = receipts

    def _transcript(
        self, abort: tuple[FederatedReplayPhase, str] | None
    ) -> FederatedRoundTranscript:
        released = abort is None
        privacy = self.manifest.privacy
        charge = None
        if released and privacy.noise_multiplier is not None:
            assert privacy.target_epsilon is not None
            assert privacy.target_delta is not None
            charge = (float(privacy.target_epsilon), float(privacy.target_delta))
        return FederatedRoundTranscript(
            manifest_digest=self.manifest_digest,
            seed_digest=replay_seed_digest(self.manifest_digest, self.seed),
            scenario=self.scenario,
            parameters_digest=self.parameters.digest,
            lifecycle=tuple(item.state for item in self.lifecycle),
            outcome=FederatedReplayOutcome.RELEASED
            if released
            else FederatedReplayOutcome.ABORTED,
            abort_phase=None if abort is None else abort[0],
            abort_code=None if abort is None else abort[1],
            digests=self.digests,
            counts=self.counts,
            rejections=tuple(sorted(self.rejections.items())),
            privacy_charge=charge,
            participants=tuple(
                self._participant(index, name) for index, name in enumerate(self.names)
            ),
            checks=self.checks,
        )

    def _participant(self, index: int, name: str) -> FederatedReplayParticipant:
        aggregate = self.aggregate
        return FederatedReplayParticipant(
            index=index,
            enrolled=name in self.enrolled,
            in_sharing_roster=None if self.sharing is None else name in self.sharing,
            in_masking_roster=None
            if self.roster is None
            else name in self.roster.participants,
            submitted=None if self.submitted is None else name in self.submitted,
            in_aggregate=None if aggregate is None else name in aggregate.survivors,
            recovered=None if aggregate is None else name in aggregate.recovered,
        )


_MISSING: Final = object()


def _flatten(value: object, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        items: list[tuple[str, object]] = [
            (str(key), item) for key, item in value.items()
        ]
    elif isinstance(value, list):
        items = [(str(index), item) for index, item in enumerate(value)]
    else:
        return {prefix: value}
    flat: dict[str, object] = {}
    if not items:
        flat[prefix] = type(value)()
    for key, item in items:
        flat.update(_flatten(item, f"{prefix}.{key}" if prefix else key))
    return flat


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedRoundReplayError(code, message)


def _require_digest(value: object) -> None:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        _fail("invalid_transcript", "invalid sha256 digest reference")


def _require_seed(value: object) -> bytes:
    if type(value) is not bytes or len(value) != REPLAY_SEED_BYTES:
        _fail("invalid_seed", "replay seed must be 32 bytes")
    return value


def _integer(value: object, minimum: int, maximum: int, code: str) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        _fail(code, "integer field is out of range")


def _member(value: object, kind: type[Enum], code: str) -> Any:
    if type(value) is kind:
        return value
    known = {member.value: member for member in kind}
    if type(value) is not str or value not in known:
        _fail(code, "unknown enumeration value")
    return known[value]


def _require_tuple(value: object) -> tuple[Any, ...]:
    if type(value) is not tuple:
        _fail("invalid_transcript", "transcript field must be a tuple")
    return value  # type: ignore[return-value]


def _require_mapping(value: object, keys: tuple[str, ...]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != set(keys):
        _fail("invalid_transcript", "transcript mapping has unexpected keys")
    return MappingProxyType({key: value[key] for key in keys})


def _require_fields(
    payload: object, expected: frozenset[str], code: str
) -> dict[str, Any]:
    if (
        type(payload) is not dict
        or any(type(key) is not str for key in payload)
        or payload.keys() != expected
    ):
        _fail(code, "unexpected fields")
    return dict(payload)


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_json", "duplicate round transcript fields")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    _fail("invalid_json", "non-finite round transcript number")


__all__ = [
    "FEDERATED_REPLAY_COMPARISON_SCHEMA_VERSION",
    "FEDERATED_REPLAY_SCENARIO_SCHEMA_VERSION",
    "FEDERATED_ROUND_REPLAY_ERROR_CODES",
    "FEDERATED_ROUND_TRANSCRIPT_SCHEMA_VERSION",
    "MAX_REPLAY_PARTICIPANTS",
    "MAX_REPLAY_UPDATE_BOUND",
    "REPLAY_SEED_BYTES",
    "CoordinatorFactory",
    "FederatedReplayComparison",
    "FederatedReplayFailure",
    "FederatedReplayOutcome",
    "FederatedReplayParticipant",
    "FederatedReplayPhase",
    "FederatedReplayScenario",
    "FederatedRoundReplayError",
    "FederatedRoundTranscript",
    "record_round_transcript",
    "replay_round",
    "replay_seed_digest",
]
