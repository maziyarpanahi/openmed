"""Durable single-coordinator execution of one experimental federated round.

:class:`FederatedRoundCoordinator` drives one round, described by a verified
:class:`~openmed.training.federated.round_manifest.FederatedRoundManifest`,
through the released lifecycle (``openmed.training.federated_round``) inside
the released schedule windows (``openmed.training.federated_schedule``).
It owns execution only. Enrollment, training dispatch, transport, site
budgets, privacy accounting, dropout recovery, secure aggregation,
commitments, evaluation, evidence and promotion are injected ports
(:class:`typing.Protocol` classes below), so cryptography, networking and
model training stay with the modules that implement them.

State lives in an append-only, hash-chained JSON Lines journal in a
caller-supplied directory. Every entry is flushed and ``fsync``-ed before the
coordinator acts on it, the derived lifecycle record is replaced by atomic
rename, and replaying the journal rebuilds exactly the same state. Every port
call is bracketed by a started and a committed entry and carries a
deterministic operation id and the coordinator's fencing epoch, so after a
crash the coordinator replays an unfinished call with the same id before it
admits new work. A port must treat a repeated operation id as the same
operation. If the outcome of a started call cannot be established, the round
is suspended with ``unknown_committed_state``: nothing is refunded, retried
under a new id or promoted.

Each open takes a new fencing epoch. A coordinator whose journal was
extended by a later opener is a stale writer and is refused before it writes.
The coordinator reads time only from the injected clock, opens no network
connection, and its journal, status and errors carry codes, counts, opaque
``sha256:`` references and digests only. See
``docs/training/federated-round-coordinator.md``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Final, NoReturn, Protocol

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.protocol import (
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated_round import (
    FederatedRoundLifecycle,
    FederatedRoundState,
    can_transition_round,
)
from openmed.training.federated_schedule import FederatedSchedulePhase
from openmed.training.federated_status import (
    FederatedRoundReasonCode,
    FederatedRoundStatus,
    build_federated_round_status,
)
from openmed.training.federated_update_metadata import (
    FederatedUpdateMetadata,
    FederatedUpdateMetadataError,
)
from openmed.utils.stability import experimental

# Windows opens descriptors in text mode unless O_BINARY is set, which would
# turn every written newline into CRLF; POSIX has no such flag.
_O_BINARY: Final = getattr(os, "O_BINARY", 0)

try:  # POSIX advisory locks close the race between two writers.
    import fcntl
except ImportError:  # pragma: no cover - exercised only on Windows
    fcntl = None  # type: ignore[assignment]

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_COORDINATOR_JOURNAL_SCHEMA_VERSION: Final = (
    "openmed.training.federated.coordinator_journal.v1"
)
JOURNAL_FILE_NAME: Final = "journal.jsonl"
LIFECYCLE_FILE_NAME: Final = "lifecycle.json"
LOCK_FILE_NAME: Final = "coordinator.lock"
MAX_COLLECTION_BATCH: Final = 1024
MAX_JOURNAL_ENTRIES: Final = 1_000_000

FEDERATED_COORDINATOR_ERROR_CODES: Final = frozenset(
    {
        "invalid_argument",
        "invalid_clock",
        "invalid_directory",
        "journal_mismatch",
        "stale_writer",
        "round_suspended",
        "round_quarantined",
        "round_terminal",
        "invalid_operator_action",
        "promotion_unavailable",
        "promotion_not_ready",
        "transport_failed",
        "journal_write_failed",
    }
)
"""Stable codes carried by :class:`FederatedCoordinatorError`."""

FEDERATED_CONTRIBUTION_REJECTION_CODES: Final = frozenset(
    {
        "invalid_contribution",
        "wrong_round",
        "not_enrolled",
        "invalid_metadata",
        "duplicate_contribution",
        "conflicting_contribution",
        "collection_full",
        "early_contribution",
        "late_contribution",
    }
)
"""Stable reasons a contribution is not accepted."""

FEDERATED_COORDINATOR_DETAIL_CODES: Final = frozenset(
    {
        "operator",
        "quorum_not_met",
        "enrollment_refused",
        "enrollment_missed",
        "dispatch_refused",
        "dropout_recovery_failed",
        "site_budget_exhausted",
        "privacy_budget_exhausted",
        "accountant_unavailable",
        "aggregation_refused",
        "commitment_failed",
        "evaluation_review_required",
        "evaluation_failed",
        "aggregation_deadline_expired",
        "evaluation_deadline_expired",
        "unknown_committed_state",
        "journal_corrupt",
    }
)
"""Value-free details recorded next to a released reason code."""

_DOMAIN: Final = b"openmed.training.federated.coordinator_journal.v1\0"
_OPERATION_DOMAIN: Final = b"openmed.training.federated.coordinator_operation.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_ENTRY_FIELDS: Final = frozenset(
    {"schema_version", "seq", "epoch", "kind", "data", "prev", "digest"}
)
_HOLD_CODES: Final = frozenset(
    {
        FederatedRoundReasonCode.PRIVACY_REVIEW_REQUIRED,
        FederatedRoundReasonCode.QUALITY_REVIEW_REQUIRED,
        FederatedRoundReasonCode.POLICY_REVIEW_REQUIRED,
    }
)
_ABORT_CODES: Final = frozenset(
    {
        FederatedRoundReasonCode.QUORUM_NOT_MET,
        FederatedRoundReasonCode.PRIVACY_GATE_FAILED,
        FederatedRoundReasonCode.QUALITY_GATE_FAILED,
        FederatedRoundReasonCode.POLICY_GATE_FAILED,
        FederatedRoundReasonCode.OPERATOR_CANCELLED,
        FederatedRoundReasonCode.ROUND_ERROR,
    }
)
_PORT_REASON: Final = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")


class FederatedCoordinatorError(RuntimeError, LegacyRootedError):
    """Raised when the coordinator refuses an action, without echoing values.

    It is a :class:`RuntimeError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable code from :data:`FEDERATED_COORDINATOR_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


class FederatedCoordinatorOperation(str, Enum):
    """Port operations, in the order a round performs them."""

    ENROLLMENT = "enrollment"
    DISPATCH = "dispatch"
    DROPOUT_RECOVERY = "dropout_recovery"
    SITE_BUDGET = "site_budget"
    ACCOUNTING = "accounting"
    AGGREGATION = "aggregation"
    COMMITMENT = "commitment"
    EVALUATION = "evaluation"
    EVIDENCE = "evidence"
    PROMOTION = "promotion"

    def __str__(self) -> str:
        return self.value


class FederatedPortStatus(str, Enum):
    """Whether a port performed an operation or refused it."""

    COMPLETED = "completed"
    REFUSED = "refused"

    def __str__(self) -> str:
        return self.value


class FederatedEvaluationOutcome(str, Enum):
    """The evaluation port's verdict on an aggregate."""

    PASSED = "passed"
    REVIEW_REQUIRED = "review_required"
    FAILED = "failed"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedPortRequest:
    """Metadata-only input handed to every port.

    Attributes:
        operation: The requested operation.
        operation_id: Deterministic ``sha256:`` idempotency key. A repeated
            id is the same operation and must return the same result.
        epoch: The coordinator's fencing epoch; reject a lower epoch than
            one already seen for the round.
        manifest_digest: Digest of the round manifest.
        round_index: Round number within the federation.
        participant_refs: Opaque ``sha256:`` participant references, sorted:
            enrolled participants for dispatch and dropout recovery, accepted
            contributors for budget, accounting and aggregation.
        contribution_digests: Accepted update digests, sorted.
        dropped_refs: Enrolled participants that did not contribute.
        aggregate_digest: Digest of the aggregate, once there is one.
        decision_ref: Promotion decision reference, for promotion only.
    """

    operation: FederatedCoordinatorOperation
    operation_id: str
    epoch: int
    manifest_digest: str
    round_index: int
    participant_refs: tuple[str, ...] = ()
    contribution_digests: tuple[str, ...] = ()
    dropped_refs: tuple[str, ...] = ()
    aggregate_digest: str | None = None
    decision_ref: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedPortResult:
    """A port's value-free account of one operation.

    Attributes:
        status: Completed or refused.
        evidence_digest: ``sha256:`` digest of what the port committed, for
            example a ledger entry, the aggregate or an evaluation report.
            Required for a completed aggregation.
        reason: Short controlled code explaining a refusal.
    """

    status: FederatedPortStatus
    evidence_digest: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedEnrollmentResult:
    """The enrollment port's answer.

    Attributes:
        status: Completed or refused.
        participant_refs: Opaque ``sha256:`` references of enrolled
            participants; never a site name, address or count of examples.
        evidence_digest: Digest of the enrollment record.
    """

    status: FederatedPortStatus
    participant_refs: tuple[str, ...] = ()
    evidence_digest: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedEvaluationResult:
    """The evaluation port's verdict.

    Attributes:
        outcome: Passed, review required or failed.
        evidence_digest: Digest of the evaluation report.
    """

    outcome: FederatedEvaluationOutcome
    evidence_digest: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedCollectionRequest:
    """Input to one bounded transport poll.

    Attributes:
        manifest_digest: Digest of the round manifest.
        round_index: Round number within the federation.
        epoch: The coordinator's fencing epoch.
        limit: Most contributions the poll may return.
    """

    manifest_digest: str
    round_index: int
    epoch: int
    limit: int


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedContribution:
    """One client contribution as the transport delivers it.

    Attributes:
        participant_ref: Opaque ``sha256:`` reference of the contributor.
        manifest_digest: Digest of the manifest the client trained under.
        update: Update metadata; the coordinator re-validates it against the
            manifest's update policy. Tensor values never pass through here.
    """

    participant_ref: str
    manifest_digest: str
    update: FederatedUpdateMetadata


class FederatedEnrollmentPort(Protocol):
    """Enrolls compatible participants (site identity and enrollment)."""

    def enroll(self, request: FederatedPortRequest) -> FederatedEnrollmentResult:
        """Return the participants enrolled for the round."""


class FederatedTrainingPort(Protocol):
    """Tells enrolled clients to train locally under the manifest."""

    def dispatch(self, request: FederatedPortRequest) -> FederatedPortResult:
        """Hand the round to the enrolled clients' local trainers."""


class FederatedTransportPort(Protocol):
    """Delivers client contributions; the coordinator never opens sockets."""

    def poll(
        self, request: FederatedCollectionRequest
    ) -> tuple[FederatedContribution, ...]:
        """Return at most ``request.limit`` pending contributions."""


class FederatedDropoutRecoveryPort(Protocol):
    """Recovers secure-aggregation state for enrolled clients that dropped."""

    def recover(self, request: FederatedPortRequest) -> FederatedPortResult:
        """Recover the masks of ``request.dropped_refs``."""


class FederatedSiteBudgetPort(Protocol):
    """Reserves each contributing site's privacy budget."""

    def reserve(self, request: FederatedPortRequest) -> FederatedPortResult:
        """Reserve budget for ``request.participant_refs`` or refuse."""


class FederatedAccountingPort(Protocol):
    """Charges the round's privacy expenditure to the accountant's ledger."""

    def charge(self, request: FederatedPortRequest) -> FederatedPortResult:
        """Commit the round's spend, or refuse when the budget is exhausted."""


class FederatedAggregationPort(Protocol):
    """Aggregates accepted contributions, for example by secure aggregation."""

    def aggregate(self, request: FederatedPortRequest) -> FederatedPortResult:
        """Return the aggregate digest as ``evidence_digest``."""


class FederatedCommitmentPort(Protocol):
    """Verifies the commitment of an aggregate."""

    def verify(self, request: FederatedPortRequest) -> FederatedPortResult:
        """Verify ``request.aggregate_digest`` against client commitments."""


class FederatedEvaluationPort(Protocol):
    """Evaluates an aggregate before any promotion decision."""

    def evaluate(self, request: FederatedPortRequest) -> FederatedEvaluationResult:
        """Return the verdict for ``request.aggregate_digest``."""


class FederatedEvidencePort(Protocol):
    """Records round evidence."""

    def record(self, request: FederatedPortRequest) -> FederatedPortResult:
        """Record evidence for the round and return its digest."""


class FederatedPromotionPort(Protocol):
    """Authorises promotion against an explicit promotion decision."""

    def authorize(self, request: FederatedPortRequest) -> FederatedPortResult:
        """Complete only when ``request.decision_ref`` approves the aggregate."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedCoordinatorPorts:
    """Ports injected into a coordinator.

    Attributes:
        enrollment: Required.
        transport: Required; the only path contributions arrive by.
        aggregation: Required.
        evaluation: Required.
        accounting: Required when the manifest adds DP noise.
        training: Optional; without it clients start from the manifest alone.
        dropout_recovery: Optional; called when enrolled clients drop.
        site_budget: Optional per-site budget reservation.
        commitment: Optional aggregate commitment verification.
        evidence: Optional round evidence recorder.
        promotion: Optional; without it :meth:`FederatedRoundCoordinator.promote`
            is refused.
    """

    enrollment: FederatedEnrollmentPort
    transport: FederatedTransportPort
    aggregation: FederatedAggregationPort
    evaluation: FederatedEvaluationPort
    accounting: FederatedAccountingPort | None = None
    training: FederatedTrainingPort | None = None
    dropout_recovery: FederatedDropoutRecoveryPort | None = None
    site_budget: FederatedSiteBudgetPort | None = None
    commitment: FederatedCommitmentPort | None = None
    evidence: FederatedEvidencePort | None = None
    promotion: FederatedPromotionPort | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedCollectionReport:
    """Value-free result of one collection pass.

    Attributes:
        accepted: Contributions accepted in this pass.
        rejected: ``(code, count)`` pairs, sorted by code.
        accepted_total: Contributions accepted for the round so far.
    """

    accepted: int
    rejected: tuple[tuple[str, int], ...]
    accepted_total: int

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the report."""

        return {
            "accepted": self.accepted,
            "rejected": {code: count for code, count in self.rejected},
            "accepted_total": self.accepted_total,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedCoordinatorStatus:
    """Value-free view of the coordinator's replayed state.

    Attributes:
        state: Lifecycle state.
        suspended: Whether the round is suspended and admits no work.
        quarantined: Whether the journal could not be trusted; the round is
            held read-only and nothing is written.
        reason_code: Released reason code of a held, aborted or suspended round.
        detail: Coordinator detail code from
            :data:`FEDERATED_COORDINATOR_DETAIL_CODES`.
        epoch: Fencing epoch of this coordinator.
        journal_entries: Number of committed journal entries.
        journal_head: Digest of the last journal entry.
        enrolled_count: Enrolled participants.
        accepted_count: Accepted contributions.
        aggregate_digest: Aggregate digest, once aggregated.
        evaluation: Evaluation verdict, once evaluated.
        privacy_charged: Whether privacy expenditure was committed.
        pending_operations: Started operations without a committed result.
    """

    state: FederatedRoundState
    suspended: bool
    quarantined: bool
    reason_code: FederatedRoundReasonCode | None
    detail: str | None
    epoch: int
    journal_entries: int
    journal_head: str | None
    enrolled_count: int
    accepted_count: int
    aggregate_digest: str | None
    evaluation: FederatedEvaluationOutcome | None
    privacy_charged: bool
    pending_operations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, JSON-compatible mapping."""

        return {
            "state": self.state.value,
            "suspended": self.suspended,
            "quarantined": self.quarantined,
            "reason_code": self.reason_code.value if self.reason_code else None,
            "detail": self.detail,
            "epoch": self.epoch,
            "journal_entries": self.journal_entries,
            "journal_head": self.journal_head,
            "enrolled_count": self.enrolled_count,
            "accepted_count": self.accepted_count,
            "aggregate_digest": self.aggregate_digest,
            "evaluation": self.evaluation.value if self.evaluation else None,
            "privacy_charged": self.privacy_charged,
            "pending_operations": list(self.pending_operations),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


@dataclass
class _State:
    """Replayed coordinator state; mutated only by :func:`_apply`."""

    manifest_digest: str | None = None
    epoch: int = 0
    lifecycle: FederatedRoundLifecycle = field(default_factory=FederatedRoundLifecycle)
    reason_code: FederatedRoundReasonCode | None = None
    detail: str | None = None
    suspended: bool = False
    suspension_code: FederatedRoundReasonCode | None = None
    suspension_detail: str | None = None
    pending: dict[str, dict[str, Any]] = field(default_factory=dict)
    committed: dict[str, dict[str, Any]] = field(default_factory=dict)
    enrolled: tuple[str, ...] = ()
    accepted: dict[str, str] = field(default_factory=dict)
    reviewed: bool = False


class _JournalError(Exception):
    """Internal: the journal cannot be trusted."""


class FederatedRoundCoordinator:
    """Durable, single-writer coordinator for one federated round.

    Build one with :meth:`open`. Every public method reads the injected clock
    once, refuses work while the round is suspended, quarantined or
    terminal, and journals each effect before acting on it.
    """

    def __init__(
        self,
        *,
        directory: Path,
        manifest: FederatedRoundManifest,
        profile: FederatedProtocolProfile,
        ports: FederatedCoordinatorPorts,
        clock: Callable[[], datetime],
        _token: object,
    ) -> None:
        if _token is not _OPEN_TOKEN:
            raise FederatedCoordinatorError(
                "invalid_argument", "use FederatedRoundCoordinator.open"
            )
        self._directory = directory
        self._manifest = manifest
        self._manifest_digest = manifest.digest
        self._profile = profile
        self._ports = ports
        self._clock = clock
        self._state = _State()
        self._entries = 0
        self._head: str | None = None
        self._size = 0
        self._epoch = 0
        self._quarantine: str | None = None
        self._fenced = False
        self._broken = False

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def open(
        cls,
        directory: str | os.PathLike[str],
        *,
        manifest: FederatedRoundManifest,
        profile: FederatedProtocolProfile,
        ports: FederatedCoordinatorPorts,
        clock: Callable[[], datetime],
    ) -> FederatedRoundCoordinator:
        """Open or resume the coordinator journal in ``directory``.

        A new journal is bound to the manifest's digest. An existing journal
        is replayed and verified entry by entry; a torn final line left by a
        crash is discarded. The coordinator then takes a new fencing epoch
        and reconciles every started but uncommitted operation by replaying
        it with the same operation id before it admits new work.

        A journal that fails verification, or holds an entry this build does
        not know, opens quarantined: the round is held read-only and nothing
        is written or refunded.

        Args:
            directory: Existing directory owned by this round.
            manifest: The verified round manifest.
            profile: The verified protocol profile the manifest names.
            ports: Injected ports.
            clock: Returns the current timezone-aware UTC time.

        Returns:
            The coordinator.

        Raises:
            FederatedCoordinatorError: With ``invalid_argument``,
                ``invalid_directory`` or ``journal_mismatch``.
        """

        if type(manifest) is not FederatedRoundManifest:
            raise TypeError("manifest must be FederatedRoundManifest")
        if type(profile) is not FederatedProtocolProfile:
            raise TypeError("profile must be FederatedProtocolProfile")
        if type(ports) is not FederatedCoordinatorPorts:
            raise TypeError("ports must be FederatedCoordinatorPorts")
        if not callable(clock):
            raise TypeError("clock must be callable")
        if profile.digest != manifest.protocol_profile_digest:
            _fail("invalid_argument", "profile does not match the manifest")
        if (
            FederatedMechanism.GAUSSIAN_DP_NOISE in manifest.privacy.mechanisms
            and ports.accounting is None
        ):
            _fail("invalid_argument", "a noised round needs an accounting port")
        path = Path(directory)
        if not path.is_dir():
            _fail("invalid_directory", "coordinator directory does not exist")
        coordinator = cls(
            directory=path,
            manifest=manifest,
            profile=profile,
            ports=ports,
            clock=clock,
            _token=_OPEN_TOKEN,
        )
        coordinator._load()
        return coordinator

    # -- Read-only views -------------------------------------------------------

    @property
    def manifest(self) -> FederatedRoundManifest:
        """Return the manifest this coordinator runs."""

        return self._manifest

    @property
    def lifecycle(self) -> FederatedRoundLifecycle:
        """Return the released lifecycle record of the round."""

        return self._state.lifecycle

    def status(self) -> FederatedCoordinatorStatus:
        """Return the value-free coordinator status."""

        state = self._state
        suspended = state.suspended or self._quarantine is not None
        if self._quarantine is not None:
            reason: FederatedRoundReasonCode | None = (
                FederatedRoundReasonCode.PRIVACY_REVIEW_REQUIRED
            )
            detail: str | None = self._quarantine
        elif state.suspended:
            reason, detail = state.suspension_code, state.suspension_detail
        else:
            reason, detail = state.reason_code, state.detail
        committed = state.committed
        aggregation = committed.get(FederatedCoordinatorOperation.AGGREGATION.value)
        evaluation = committed.get(FederatedCoordinatorOperation.EVALUATION.value)
        accounting = committed.get(FederatedCoordinatorOperation.ACCOUNTING.value)
        return FederatedCoordinatorStatus(
            state=state.lifecycle.state,
            suspended=suspended,
            quarantined=self._quarantine is not None,
            reason_code=reason,
            detail=detail,
            epoch=self._epoch,
            journal_entries=self._entries,
            journal_head=self._head,
            enrolled_count=len(state.enrolled),
            accepted_count=len(state.accepted),
            aggregate_digest=(
                aggregation["evidence_digest"]
                if aggregation and aggregation["status"] == "completed"
                else None
            ),
            evaluation=(
                FederatedEvaluationOutcome(evaluation["status"]) if evaluation else None
            ),
            privacy_charged=bool(accounting and accounting["status"] == "completed"),
            pending_operations=tuple(sorted(state.pending)),
        )

    def round_status(self) -> FederatedRoundStatus:
        """Return the released, threshold-suppressed operator summary."""

        status = self.status()
        state = status.state
        reason = (
            status.reason_code
            if state in (FederatedRoundState.HELD, FederatedRoundState.ABORTED)
            else None
        )
        return build_federated_round_status(
            state=state,
            participant_count=status.enrolled_count,
            completed_participant_count=min(
                status.accepted_count, status.enrolled_count
            ),
            required_quorum=self._manifest.cohort.minimum_participants,
            minimum_group_size=self._manifest.privacy.minimum_group_size,
            aggregate_digest_refs=(
                (status.aggregate_digest,) if status.aggregate_digest else ()
            ),
            reason_code=reason,
        )

    # -- Round progress --------------------------------------------------------

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def advance(self) -> FederatedCoordinatorStatus:
        """Perform every step the lifecycle and the clock allow now.

        The coordinator moves ``planned`` to ``preflight`` once enrollment
        opens, enrolls participants, dispatches training and starts
        collecting when the submission window opens, closes collection when
        it ends, then charges privacy, aggregates, verifies commitments and
        evaluates inside their windows. A missed deadline aborts the round
        without refunding anything already charged. A passed evaluation
        stops at ``evaluating``: promotion is only ever explicit.

        Returns:
            The status after the steps.

        Raises:
            FederatedCoordinatorError: With ``round_suspended``,
                ``round_quarantined``, ``round_terminal``, ``stale_writer`` or
                ``invalid_clock``.
        """

        now = self._admit()
        while not self._state.lifecycle.is_terminal and not self._state.suspended:
            before = (self._state.lifecycle.state, self._entries)
            self._step(now)
            if (self._state.lifecycle.state, self._entries) == before:
                break
        return self.status()

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def collect(self) -> FederatedCollectionReport:
        """Poll the transport once and journal every accepted contribution.

        Collection runs only while the round is ``collecting``. A
        contribution is accepted at most once per enrolled participant,
        only inside the update-submission window, up to the cohort's maximum,
        and only when its metadata matches the manifest's update policy.
        Everything else is counted under a stable rejection code.

        Returns:
            A value-free report.

        Raises:
            FederatedCoordinatorError: With ``invalid_operator_action`` when
                the round is not collecting, or as :meth:`advance`.
        """

        now = self._admit()
        if self._state.lifecycle.state is not FederatedRoundState.COLLECTING:
            _fail("invalid_operator_action", "the round is not collecting")
        capacity = self._manifest.cohort.maximum_participants - len(
            self._state.accepted
        )
        request = FederatedCollectionRequest(
            manifest_digest=self._manifest_digest,
            round_index=self._manifest.round_index,
            epoch=self._epoch,
            limit=max(1, min(MAX_COLLECTION_BATCH, capacity)),
        )
        rejected: dict[str, int] = {}
        accepted = 0
        # The poll hands contributions over, so a stale coordinator must be
        # fenced before it polls, and a newer opener must not take over
        # between the poll and the journal entries: the lock is held until
        # every accepted contribution is journaled.
        with self._locked():
            self._require_current_writer()
            # The port's exception may carry values, so it is not chained:
            # the replacement is raised after the except block.
            polled = False
            try:
                delivered = self._ports.transport.poll(request)
                polled = True
            except Exception:
                pass
            if not polled:
                _fail("transport_failed", "the transport poll failed")
            if type(delivered) is not tuple:
                _fail("transport_failed", "the transport returned an invalid batch")
            if len(delivered) > request.limit:
                rejected["collection_full"] = len(delivered) - request.limit
                delivered = delivered[: request.limit]
            for contribution in delivered:
                code = self._screen(contribution, now)
                if code is None:
                    self._append_locked(
                        "contribution_accepted",
                        {
                            "participant_ref": contribution.participant_ref,
                            "update_digest": contribution.update.update_digest,
                        },
                        epoch=self._epoch,
                    )
                    accepted += 1
                else:
                    rejected[code] = rejected.get(code, 0) + 1
        return FederatedCollectionReport(
            accepted=accepted,
            rejected=tuple(sorted(rejected.items())),
            accepted_total=len(self._state.accepted),
        )

    # -- Operator controls -----------------------------------------------------

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def hold(
        self,
        reason_code: FederatedRoundReasonCode = (
            FederatedRoundReasonCode.POLICY_REVIEW_REQUIRED
        ),
    ) -> FederatedCoordinatorStatus:
        """Hold the round for review.

        An ``evaluating`` round moves to the released ``held`` state. In any
        other non-terminal state the round is suspended: its lifecycle state
        is kept and no work is admitted until :meth:`release`.

        Args:
            reason_code: A released hold reason.

        Raises:
            FederatedCoordinatorError: With ``invalid_operator_action`` for a
                non-hold reason, or as :meth:`advance`.
        """

        if reason_code not in _HOLD_CODES:
            _fail("invalid_operator_action", "hold needs a hold reason code")
        self._admit()
        if self._state.lifecycle.state is FederatedRoundState.EVALUATING:
            self._transition(FederatedRoundState.HELD, reason_code, "operator")
        elif self._state.lifecycle.state is not FederatedRoundState.HELD:
            self._append(
                "suspended", {"reason_code": reason_code.value, "detail": "operator"}
            )
        return self.status()

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def release(self) -> FederatedCoordinatorStatus:
        """Release a hold or suspension after review.

        A ``held`` round returns to ``evaluating``. A suspended round first
        replays every started operation with its original id; it stays
        suspended while any outcome is still unknown.

        Raises:
            FederatedCoordinatorError: With ``invalid_operator_action`` when
                nothing is held, or ``round_quarantined``, ``stale_writer``,
                ``round_terminal`` or ``invalid_clock``.
        """

        self._admit(allow_suspended=True)
        if self._state.suspended:
            self._append("released", {})
            self._reconcile()
        elif self._state.lifecycle.state is FederatedRoundState.HELD:
            self._transition(FederatedRoundState.EVALUATING, None, None)
        else:
            _fail("invalid_operator_action", "the round is not held")
        return self.status()

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def abort(
        self,
        reason_code: FederatedRoundReasonCode = (
            FederatedRoundReasonCode.OPERATOR_CANCELLED
        ),
    ) -> FederatedCoordinatorStatus:
        """Abort the round, also from a suspension.

        Aborting never refunds privacy expenditure or budget already charged
        and never contacts a port.

        Raises:
            FederatedCoordinatorError: With ``invalid_operator_action`` for a
                non-abort reason, or as :meth:`release`.
        """

        if reason_code not in _ABORT_CODES:
            _fail("invalid_operator_action", "abort needs an abort reason code")
        self._admit(allow_suspended=True)
        self._transition(FederatedRoundState.ABORTED, reason_code, "operator")
        return self.status()

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def promote(self, decision_ref: str) -> FederatedCoordinatorStatus:
        """Promote the aggregate under an explicit promotion decision.

        Promotion needs a passed evaluation, a promotion port and that port's
        approval of ``decision_ref`` for this aggregate. Nothing else ever
        promotes a round.

        Args:
            decision_ref: ``sha256:`` reference of the promotion decision.

        Raises:
            FederatedCoordinatorError: With ``promotion_unavailable``,
                ``promotion_not_ready``, ``invalid_argument`` or as
                :meth:`advance`.
        """

        if type(decision_ref) is not str or _DIGEST.fullmatch(decision_ref) is None:
            _fail("invalid_argument", "invalid promotion decision reference")
        self._admit()
        status = self.status()
        ready = status.evaluation is FederatedEvaluationOutcome.PASSED or (
            status.evaluation is FederatedEvaluationOutcome.REVIEW_REQUIRED
            and self._state.reviewed
        )
        if status.state is not FederatedRoundState.EVALUATING or not ready:
            _fail("promotion_not_ready", "the round has no passed evaluation")
        port = self._ports.promotion
        if port is None:
            _fail("promotion_unavailable", "no promotion port is configured")
        result = self._operation(
            FederatedCoordinatorOperation.PROMOTION,
            port.authorize,
            decision_ref=decision_ref,
        )
        if result is None:
            return self.status()
        if result["status"] == "completed":
            self._transition(FederatedRoundState.PROMOTED, None, None)
        return self.status()

    # -- Steps -----------------------------------------------------------------

    def _step(self, now: datetime) -> None:
        state = self._state.lifecycle.state
        schedule = self._manifest.schedule
        if state is FederatedRoundState.PLANNED:
            if now >= schedule.enrollment_starts_at:
                self._transition(FederatedRoundState.PREFLIGHT, None, None)
        elif state is FederatedRoundState.PREFLIGHT:
            self._step_preflight(now)
        elif state is FederatedRoundState.COLLECTING:
            if now >= schedule.aggregation_starts_at:
                self._close_collection()
        elif state is FederatedRoundState.AGGREGATING:
            self._step_aggregating(now)
        elif state is FederatedRoundState.EVALUATING:
            self._step_evaluating(now)

    def _step_preflight(self, now: datetime) -> None:
        schedule = self._manifest.schedule
        enrolled = FederatedCoordinatorOperation.ENROLLMENT.value in (
            self._state.committed
        )
        if not enrolled:
            if now >= schedule.update_submission_starts_at:
                self._abort(
                    FederatedRoundReasonCode.QUORUM_NOT_MET, "enrollment_missed"
                )
                return
            result = self._operation(
                FederatedCoordinatorOperation.ENROLLMENT, self._ports.enrollment.enroll
            )
            if result is None:
                return
            if result["status"] != "completed":
                self._abort(
                    FederatedRoundReasonCode.QUORUM_NOT_MET, "enrollment_refused"
                )
                return
        if now < schedule.update_submission_starts_at:
            return
        if now >= schedule.aggregation_starts_at:
            self._abort(FederatedRoundReasonCode.QUORUM_NOT_MET, "enrollment_missed")
            return
        if len(self._state.enrolled) < self._manifest.cohort.minimum_participants:
            self._abort(FederatedRoundReasonCode.QUORUM_NOT_MET, "quorum_not_met")
            return
        if self._ports.training is not None:
            result = self._operation(
                FederatedCoordinatorOperation.DISPATCH, self._ports.training.dispatch
            )
            if result is None:
                return
            if result["status"] != "completed":
                self._abort(FederatedRoundReasonCode.ROUND_ERROR, "dispatch_refused")
                return
        self._transition(FederatedRoundState.COLLECTING, None, None)

    def _close_collection(self) -> None:
        if len(self._state.accepted) < self._manifest.cohort.minimum_participants:
            self._abort(FederatedRoundReasonCode.QUORUM_NOT_MET, "quorum_not_met")
            return
        self._transition(FederatedRoundState.AGGREGATING, None, None)

    def _step_aggregating(self, now: datetime) -> None:
        if now >= self._manifest.schedule.evaluation_starts_at:
            self._abort(
                FederatedRoundReasonCode.ROUND_ERROR, "aggregation_deadline_expired"
            )
            return
        ports = self._ports
        steps: list[
            tuple[FederatedCoordinatorOperation, Any, FederatedRoundReasonCode, str]
        ] = []
        if self._dropped() and ports.dropout_recovery is not None:
            steps.append(
                (
                    FederatedCoordinatorOperation.DROPOUT_RECOVERY,
                    ports.dropout_recovery.recover,
                    FederatedRoundReasonCode.QUORUM_NOT_MET,
                    "dropout_recovery_failed",
                )
            )
        if ports.site_budget is not None:
            steps.append(
                (
                    FederatedCoordinatorOperation.SITE_BUDGET,
                    ports.site_budget.reserve,
                    FederatedRoundReasonCode.PRIVACY_GATE_FAILED,
                    "site_budget_exhausted",
                )
            )
        if ports.accounting is not None:
            steps.append(
                (
                    FederatedCoordinatorOperation.ACCOUNTING,
                    ports.accounting.charge,
                    FederatedRoundReasonCode.PRIVACY_GATE_FAILED,
                    "privacy_budget_exhausted",
                )
            )
        steps.append(
            (
                FederatedCoordinatorOperation.AGGREGATION,
                ports.aggregation.aggregate,
                FederatedRoundReasonCode.ROUND_ERROR,
                "aggregation_refused",
            )
        )
        if ports.commitment is not None:
            steps.append(
                (
                    FederatedCoordinatorOperation.COMMITMENT,
                    ports.commitment.verify,
                    FederatedRoundReasonCode.ROUND_ERROR,
                    "commitment_failed",
                )
            )
        for operation, call, reason, detail in steps:
            result = self._operation(operation, call)
            if result is None:
                return
            if result["status"] != "completed":
                self._abort(reason, detail)
                return
        self._transition(FederatedRoundState.EVALUATING, None, None)

    def _step_evaluating(self, now: datetime) -> None:
        committed = self._state.committed
        if FederatedCoordinatorOperation.EVALUATION.value not in committed:
            if now < self._manifest.schedule.evaluation_starts_at:
                return
            if now >= self._manifest.schedule.finishes_at:
                self._abort(
                    FederatedRoundReasonCode.ROUND_ERROR, "evaluation_deadline_expired"
                )
                return
            result = self._operation(
                FederatedCoordinatorOperation.EVALUATION,
                self._ports.evaluation.evaluate,
            )
            if result is None:
                return
        if (
            self._ports.evidence is not None
            and FederatedCoordinatorOperation.EVIDENCE.value not in committed
        ):
            if (
                self._operation(
                    FederatedCoordinatorOperation.EVIDENCE, self._ports.evidence.record
                )
                is None
            ):
                return
        verdict = committed[FederatedCoordinatorOperation.EVALUATION.value]["status"]
        if (
            verdict == FederatedEvaluationOutcome.REVIEW_REQUIRED.value
            and not self._state.reviewed
        ):
            self._transition(
                FederatedRoundState.HELD,
                FederatedRoundReasonCode.QUALITY_REVIEW_REQUIRED,
                "evaluation_review_required",
            )
        elif verdict == FederatedEvaluationOutcome.FAILED.value:
            self._abort(
                FederatedRoundReasonCode.QUALITY_GATE_FAILED, "evaluation_failed"
            )

    # -- Operations ------------------------------------------------------------

    def _operation(
        self,
        operation: FederatedCoordinatorOperation,
        call: Callable[[FederatedPortRequest], Any],
        *,
        decision_ref: str | None = None,
    ) -> dict[str, Any] | None:
        """Run one port call exactly once per operation id.

        Returns the committed result, or ``None`` after suspending the round
        because the outcome is unknown.
        """

        name = operation.value
        if name in self._state.committed:
            return self._state.committed[name]
        operation_id = self._operation_id(operation)
        pending = self._state.pending.get(name)
        if pending is None:
            self._append(
                "operation_started",
                {
                    "operation": name,
                    "operation_id": operation_id,
                    "decision_ref": decision_ref,
                },
            )
        else:
            decision_ref = pending["decision_ref"]
        request = self._request(operation, operation_id, decision_ref)
        try:
            answer = call(request)
            result = _result_record(operation, answer, self._manifest)
        except Exception:
            result = None
        if result is None:
            self._suspend_unknown()
            return None
        self._append(
            "operation_committed",
            {"operation": name, "operation_id": operation_id, **result},
        )
        return self._state.committed[name]

    def _request(
        self,
        operation: FederatedCoordinatorOperation,
        operation_id: str,
        decision_ref: str | None,
    ) -> FederatedPortRequest:
        state = self._state
        aggregation = state.committed.get(
            FederatedCoordinatorOperation.AGGREGATION.value
        )
        if operation in (
            FederatedCoordinatorOperation.DISPATCH,
            FederatedCoordinatorOperation.DROPOUT_RECOVERY,
        ):
            participants = state.enrolled
        elif operation is FederatedCoordinatorOperation.ENROLLMENT:
            participants = ()
        else:
            participants = tuple(sorted(state.accepted))
        return FederatedPortRequest(
            operation=operation,
            operation_id=operation_id,
            epoch=self._epoch,
            manifest_digest=self._manifest_digest,
            round_index=self._manifest.round_index,
            participant_refs=participants,
            contribution_digests=tuple(sorted(state.accepted.values())),
            dropped_refs=self._dropped(),
            aggregate_digest=(
                aggregation["evidence_digest"]
                if aggregation and aggregation["status"] == "completed"
                else None
            ),
            decision_ref=decision_ref,
        )

    def _operation_id(self, operation: FederatedCoordinatorOperation) -> str:
        material = f"{self._manifest_digest}\0{operation.value}".encode("ascii")
        return "sha256:" + hashlib.sha256(_OPERATION_DOMAIN + material).hexdigest()

    def _reconcile(self) -> None:
        """Replay started operations with their original ids."""

        calls = self._calls()
        for name in sorted(self._state.pending, key=_OPERATION_ORDER.index):
            call = calls.get(name)
            if call is None:
                self._suspend_unknown()
                return
            operation = FederatedCoordinatorOperation(name)
            result = self._operation(operation, call)
            if result is None:
                return
            if (
                operation is FederatedCoordinatorOperation.PROMOTION
                and result["status"] == "completed"
                and self._state.lifecycle.state is FederatedRoundState.EVALUATING
            ):
                self._transition(FederatedRoundState.PROMOTED, None, None)

    def _calls(self) -> dict[str, Callable[[FederatedPortRequest], Any]]:
        ports = self._ports
        table: dict[str, Callable[[FederatedPortRequest], Any] | None] = {
            "enrollment": ports.enrollment.enroll,
            "dispatch": ports.training.dispatch if ports.training else None,
            "dropout_recovery": (
                ports.dropout_recovery.recover if ports.dropout_recovery else None
            ),
            "site_budget": ports.site_budget.reserve if ports.site_budget else None,
            "accounting": ports.accounting.charge if ports.accounting else None,
            "aggregation": ports.aggregation.aggregate,
            "commitment": ports.commitment.verify if ports.commitment else None,
            "evaluation": ports.evaluation.evaluate,
            "evidence": ports.evidence.record if ports.evidence else None,
            "promotion": ports.promotion.authorize if ports.promotion else None,
        }
        return {name: call for name, call in table.items() if call is not None}

    def _dropped(self) -> tuple[str, ...]:
        return tuple(
            ref for ref in self._state.enrolled if ref not in self._state.accepted
        )

    def _screen(self, contribution: object, now: datetime) -> str | None:
        if type(contribution) is not FederatedContribution:
            return "invalid_contribution"
        if contribution.manifest_digest != self._manifest_digest:
            return "wrong_round"
        phase = self._manifest.schedule.active_phase_at(now)
        if phase is not FederatedSchedulePhase.UPDATE_SUBMISSION:
            if now < self._manifest.schedule.update_submission_starts_at:
                return "early_contribution"
            return "late_contribution"
        ref = contribution.participant_ref
        if type(ref) is not str or ref not in self._state.enrolled:
            return "not_enrolled"
        update = contribution.update
        try:
            if type(update) is not FederatedUpdateMetadata:
                raise FederatedUpdateMetadataError("invalid update")
            FederatedUpdateMetadata.from_dict(
                update.to_dict(), policy=self._manifest.update_policy
            )
        except FederatedUpdateMetadataError:
            return "invalid_metadata"
        existing = self._state.accepted.get(ref)
        if existing is not None:
            if existing == update.update_digest:
                return "duplicate_contribution"
            return "conflicting_contribution"
        if len(self._state.accepted) >= self._manifest.cohort.maximum_participants:
            return "collection_full"
        return None

    # -- Transitions and holds -------------------------------------------------

    def _transition(
        self,
        target: FederatedRoundState,
        reason_code: FederatedRoundReasonCode | None,
        detail: str | None,
    ) -> None:
        current = self._state.lifecycle.state
        if not can_transition_round(current, target):
            _fail("invalid_operator_action", "the lifecycle does not allow this")
        self._append(
            "transition",
            {
                "from": current.value,
                "to": target.value,
                "reason_code": reason_code.value if reason_code else None,
                "detail": detail,
            },
        )
        self._write_lifecycle()

    def _abort(self, reason_code: FederatedRoundReasonCode, detail: str) -> None:
        self._transition(FederatedRoundState.ABORTED, reason_code, detail)

    def _suspend_unknown(self) -> None:
        if not self._state.suspended:
            reason = FederatedRoundReasonCode.PRIVACY_REVIEW_REQUIRED
            self._append(
                "suspended",
                {"reason_code": reason.value, "detail": "unknown_committed_state"},
            )

    def _admit(self, *, allow_suspended: bool = False) -> datetime:
        if self._quarantine is not None:
            _fail("round_quarantined", "the journal cannot be trusted")
        if self._fenced:
            _fail("stale_writer", "a newer coordinator owns the round")
        if self._broken:
            _fail("journal_write_failed", "reopen the coordinator to recover")
        if self._state.lifecycle.is_terminal:
            _fail("round_terminal", "the round has finished")
        if self._state.suspended and not allow_suspended:
            _fail("round_suspended", "the round is suspended")
        now = self._clock()
        if (
            not isinstance(now, datetime)
            or now.tzinfo is None
            or now.utcoffset() != timedelta(0)
        ):
            _fail("invalid_clock", "the clock must return a UTC datetime")
        return now

    # -- Journal ---------------------------------------------------------------

    def _load(self) -> None:
        journal = self._directory / JOURNAL_FILE_NAME
        with self._locked():
            if not journal.exists():
                fd = os.open(
                    journal, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600
                )
                os.close(fd)
                _fsync_directory(self._directory)
            try:
                lines, size = _read_lines(journal)
                for line in lines:
                    entry = _verify_line(line, self._entries, self._head)
                    _apply(self._state, entry)
                    self._entries += 1
                    self._head = entry["digest"]
            except _JournalError as error:
                self._quarantine = str(error)
                return
            if self._entries == 0:
                self._size = size
                self._append_locked(
                    "opened",
                    {
                        "manifest_digest": self._manifest_digest,
                        "protocol_profile_digest": self._profile.digest,
                        "federation_ref": self._manifest.federation_ref,
                        "round_index": self._manifest.round_index,
                    },
                    epoch=0,
                )
            elif self._state.manifest_digest != self._manifest_digest:
                _fail("journal_mismatch", "the journal belongs to another round")
            else:
                self._size = size
            self._epoch = self._state.epoch + 1
            self._append_locked("epoch", {"epoch": self._epoch}, epoch=self._epoch)
        self._write_lifecycle()
        if self._state.pending and not self._state.lifecycle.is_terminal:
            if self._state.suspended:
                return
            self._reconcile()

    def _append(self, kind: str, data: dict[str, Any]) -> None:
        if self._fenced:
            _fail("stale_writer", "a newer coordinator owns the round")
        if self._broken:
            _fail("journal_write_failed", "reopen the coordinator to recover")
        with self._locked():
            self._append_locked(kind, data, epoch=self._epoch)

    def _require_current_writer(self) -> None:
        # Call with the lock held: nobody else may have extended the journal.
        journal = self._directory / JOURNAL_FILE_NAME
        if journal.stat().st_size != self._size:
            self._fenced = True
            _fail("stale_writer", "a newer coordinator owns the round")

    def _append_locked(self, kind: str, data: dict[str, Any], *, epoch: int) -> None:
        journal = self._directory / JOURNAL_FILE_NAME
        self._require_current_writer()
        if self._entries >= MAX_JOURNAL_ENTRIES:
            _fail("invalid_argument", "the journal is full")
        entry: dict[str, Any] = {
            "schema_version": FEDERATED_COORDINATOR_JOURNAL_SCHEMA_VERSION,
            "seq": self._entries,
            "epoch": epoch,
            "kind": kind,
            "data": data,
            "prev": self._head,
        }
        entry["digest"] = _entry_digest(entry)
        line = (_canonical(entry) + "\n").encode("ascii")
        # OSError messages carry the journal path, so the error is raised
        # after the except block and nothing is chained onto it.
        written = False
        try:
            fd = os.open(journal, os.O_WRONLY | os.O_APPEND | _O_BINARY)
            try:
                if os.write(fd, line) != len(line):
                    raise OSError("short journal write")
                os.fsync(fd)
            finally:
                os.close(fd)
            written = True
        except OSError:
            self._broken = True
        if not written:
            _fail("journal_write_failed", "the journal entry was not committed")
        self._size += len(line)
        self._entries += 1
        self._head = entry["digest"]
        try:
            _apply(self._state, entry)
        except _JournalError as error:
            self._quarantine = str(error)
            _fail("round_quarantined", "the journal cannot be trusted")

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        path = self._directory / LOCK_FILE_NAME
        fd = os.open(path, os.O_RDWR | os.O_CREAT | _O_BINARY, 0o600)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _write_lifecycle(self) -> None:
        target = self._directory / LIFECYCLE_FILE_NAME
        temporary = self._directory / f".{LIFECYCLE_FILE_NAME}.tmp"
        payload = self._state.lifecycle.to_json().encode("ascii")
        fd = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _O_BINARY, 0o600
        )
        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, target)
        _fsync_directory(self._directory)


_OPEN_TOKEN: Final = object()
_OPERATION_ORDER: Final = tuple(item.value for item in FederatedCoordinatorOperation)
_KINDS: Final = frozenset(
    {
        "opened",
        "epoch",
        "transition",
        "operation_started",
        "operation_committed",
        "contribution_accepted",
        "suspended",
        "released",
    }
)


def _apply(state: _State, entry: Mapping[str, Any]) -> None:
    """Apply one verified entry; the only place state changes."""

    kind = entry["kind"]
    data = entry["data"]
    if kind == "opened":
        if state.manifest_digest is not None:
            raise _JournalError("journal_corrupt")
        state.manifest_digest = _digest_field(data, "manifest_digest")
        return
    if state.manifest_digest is None:
        raise _JournalError("journal_corrupt")
    if kind == "epoch":
        epoch = data.get("epoch")
        if (
            type(epoch) is not int
            or epoch != state.epoch + 1
            or entry["epoch"] != epoch
        ):
            raise _JournalError("journal_corrupt")
        state.epoch = epoch
        return
    if entry["epoch"] != state.epoch:
        raise _JournalError("journal_corrupt")
    if kind == "transition":
        _apply_transition(state, data)
    elif kind == "operation_started":
        name = data.get("operation")
        decision = data.get("decision_ref")
        if (
            name not in _OPERATION_ORDER
            or name in state.committed
            or name in state.pending
            or data.keys() != {"operation", "operation_id", "decision_ref"}
            or (decision is not None and _DIGEST.fullmatch(str(decision)) is None)
        ):
            raise _JournalError("journal_corrupt")
        state.pending[name] = {
            "operation_id": _digest_field(data, "operation_id"),
            "decision_ref": decision,
        }
    elif kind == "operation_committed":
        name = data.get("operation")
        pending = state.pending.get(name)
        if pending is None or pending["operation_id"] != data.get("operation_id"):
            raise _JournalError("journal_corrupt")
        del state.pending[name]
        record = {key: value for key, value in data.items() if key != "operation_id"}
        _check_committed(name, record)
        state.committed[name] = record
        if name == FederatedCoordinatorOperation.ENROLLMENT.value:
            refs = record.get("participant_refs")
            if type(refs) is not list:
                raise _JournalError("journal_corrupt")
            state.enrolled = tuple(refs)
    elif kind == "contribution_accepted":
        ref = data.get("participant_ref")
        if (
            state.lifecycle.state is not FederatedRoundState.COLLECTING
            or ref not in state.enrolled
            or ref in state.accepted
        ):
            raise _JournalError("journal_corrupt")
        state.accepted[ref] = _digest_field(data, "update_digest")
    elif kind == "suspended":
        if state.suspended:
            raise _JournalError("journal_corrupt")
        state.suspended = True
        state.suspension_code = _reason(data.get("reason_code"))
        state.suspension_detail = _detail(data.get("detail"))
    elif kind == "released":
        if not state.suspended:
            raise _JournalError("journal_corrupt")
        state.suspended = False
        state.suspension_code = None
        state.suspension_detail = None
    else:
        raise _JournalError("unknown_committed_state")


_PORT_STATUSES: Final = frozenset(item.value for item in FederatedPortStatus)
_EVALUATION_STATUSES: Final = frozenset(
    item.value for item in FederatedEvaluationOutcome
)


def _check_committed(name: str, record: Mapping[str, Any]) -> None:
    expected = {"operation", "status", "evidence_digest", "reason"}
    if name == FederatedCoordinatorOperation.ENROLLMENT.value:
        expected.add("participant_refs")
        refs = record.get("participant_refs")
        if (
            type(refs) is not list
            or refs != sorted(set(refs))
            or not all(type(ref) is str and _DIGEST.fullmatch(ref) for ref in refs)
        ):
            raise _JournalError("journal_corrupt")
    statuses = (
        _EVALUATION_STATUSES
        if name == FederatedCoordinatorOperation.EVALUATION.value
        else _PORT_STATUSES
    )
    reason = record.get("reason")
    if (
        record.keys() != expected
        or record.get("status") not in statuses
        or not _optional_digest(record.get("evidence_digest"))
        or (
            reason is not None
            and (type(reason) is not str or not _PORT_REASON.fullmatch(reason))
        )
    ):
        raise _JournalError("journal_corrupt")


def _apply_transition(state: _State, data: Mapping[str, Any]) -> None:
    try:
        source = FederatedRoundState(data.get("from"))
        target = FederatedRoundState(data.get("to"))
    except ValueError:
        raise _JournalError("journal_corrupt") from None
    if source is not state.lifecycle.state or not can_transition_round(source, target):
        raise _JournalError("journal_corrupt")
    reason = data.get("reason_code")
    if source is FederatedRoundState.HELD and target is FederatedRoundState.EVALUATING:
        state.reviewed = True
    state.lifecycle = state.lifecycle.transition_to(target)
    state.reason_code = None if reason is None else _reason(reason)
    state.detail = None if data.get("detail") is None else _detail(data["detail"])
    if target is FederatedRoundState.ABORTED:
        state.suspended = False


def _result_record(
    operation: FederatedCoordinatorOperation,
    answer: object,
    manifest: FederatedRoundManifest,
) -> dict[str, Any] | None:
    """Validate a port answer into a journal record, or ``None``."""

    if operation is FederatedCoordinatorOperation.ENROLLMENT:
        if type(answer) is not FederatedEnrollmentResult:
            return None
        refs = answer.participant_refs
        if (
            type(answer.status) is not FederatedPortStatus
            or type(refs) is not tuple
            or len(refs) > manifest.cohort.maximum_participants
            or any(
                type(ref) is not str or _DIGEST.fullmatch(ref) is None for ref in refs
            )
            or len(set(refs)) != len(refs)
            or not _optional_digest(answer.evidence_digest)
        ):
            return None
        return {
            "status": answer.status.value,
            "evidence_digest": answer.evidence_digest,
            "reason": None,
            "participant_refs": sorted(refs),
        }
    if operation is FederatedCoordinatorOperation.EVALUATION:
        if (
            type(answer) is not FederatedEvaluationResult
            or type(answer.outcome) is not FederatedEvaluationOutcome
            or not _optional_digest(answer.evidence_digest)
        ):
            return None
        return {
            "status": answer.outcome.value,
            "evidence_digest": answer.evidence_digest,
            "reason": None,
        }
    if (
        type(answer) is not FederatedPortResult
        or type(answer.status) is not FederatedPortStatus
        or not _optional_digest(answer.evidence_digest)
        or (
            answer.reason is not None
            and (
                type(answer.reason) is not str
                or not _PORT_REASON.fullmatch(answer.reason)
            )
        )
    ):
        return None
    if (
        operation is FederatedCoordinatorOperation.AGGREGATION
        and answer.status is FederatedPortStatus.COMPLETED
        and answer.evidence_digest is None
    ):
        return None
    return {
        "status": answer.status.value,
        "evidence_digest": answer.evidence_digest,
        "reason": answer.reason,
    }


def _read_lines(path: Path) -> tuple[list[bytes], int]:
    """Return complete journal lines, discarding a torn final line."""

    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n") + 1
        fd = os.open(path, os.O_WRONLY | _O_BINARY)
        try:
            os.ftruncate(fd, cut)
            os.fsync(fd)
        finally:
            os.close(fd)
        raw = raw[:cut]
    lines = raw.split(b"\n")[:-1] if raw else []
    if len(lines) > MAX_JOURNAL_ENTRIES:
        raise _JournalError("journal_corrupt")
    return lines, len(raw)


def _verify_line(line: bytes, seq: int, prev: str | None) -> dict[str, Any]:
    try:
        entry = json.loads(
            line.decode("ascii"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except (ValueError, UnicodeDecodeError, _JournalError):
        raise _JournalError("journal_corrupt") from None
    if type(entry) is not dict or entry.keys() != _ENTRY_FIELDS:
        raise _JournalError("journal_corrupt")
    if entry["schema_version"] != FEDERATED_COORDINATOR_JOURNAL_SCHEMA_VERSION:
        raise _JournalError("unknown_committed_state")
    if (
        entry["seq"] != seq
        or type(entry["seq"]) is not int
        or type(entry["epoch"]) is not int
        or entry["prev"] != prev
        or type(entry["data"]) is not dict
        or type(entry["kind"]) is not str
    ):
        raise _JournalError("journal_corrupt")
    expected = _entry_digest(
        {key: value for key, value in entry.items() if key != "digest"}
    )
    if entry["digest"] != expected:
        raise _JournalError("journal_corrupt")
    if entry["kind"] not in _KINDS:
        raise _JournalError("unknown_committed_state")
    return entry


def _entry_digest(entry: Mapping[str, Any]) -> str:
    body = {key: value for key, value in entry.items() if key != "digest"}
    return (
        "sha256:"
        + hashlib.sha256(_DOMAIN + _canonical(body).encode("ascii")).hexdigest()
    )


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _JournalError("journal_corrupt")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise _JournalError("journal_corrupt")


def _digest_field(data: Mapping[str, Any], name: str) -> str:
    value = data.get(name)
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        raise _JournalError("journal_corrupt")
    return value


def _reason(value: object) -> FederatedRoundReasonCode:
    try:
        return FederatedRoundReasonCode(value)
    except ValueError:
        raise _JournalError("journal_corrupt") from None


def _detail(value: object) -> str:
    if value not in FEDERATED_COORDINATOR_DETAIL_CODES:
        raise _JournalError("journal_corrupt")
    return value  # type: ignore[return-value]


def _optional_digest(value: object) -> bool:
    return value is None or (
        type(value) is str and _DIGEST.fullmatch(value) is not None
    )


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # pragma: no cover - directories cannot be opened on Windows
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - some filesystems refuse directory fsync
        pass
    finally:
        os.close(fd)


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedCoordinatorError(code, message)


__all__ = [
    "FEDERATED_CONTRIBUTION_REJECTION_CODES",
    "FEDERATED_COORDINATOR_DETAIL_CODES",
    "FEDERATED_COORDINATOR_ERROR_CODES",
    "FEDERATED_COORDINATOR_JOURNAL_SCHEMA_VERSION",
    "JOURNAL_FILE_NAME",
    "LIFECYCLE_FILE_NAME",
    "LOCK_FILE_NAME",
    "MAX_COLLECTION_BATCH",
    "MAX_JOURNAL_ENTRIES",
    "FederatedAccountingPort",
    "FederatedAggregationPort",
    "FederatedCollectionReport",
    "FederatedCollectionRequest",
    "FederatedCommitmentPort",
    "FederatedContribution",
    "FederatedCoordinatorError",
    "FederatedCoordinatorOperation",
    "FederatedCoordinatorPorts",
    "FederatedCoordinatorStatus",
    "FederatedDropoutRecoveryPort",
    "FederatedEnrollmentPort",
    "FederatedEnrollmentResult",
    "FederatedEvaluationOutcome",
    "FederatedEvaluationPort",
    "FederatedEvaluationResult",
    "FederatedEvidencePort",
    "FederatedPortRequest",
    "FederatedPortResult",
    "FederatedPortStatus",
    "FederatedPromotionPort",
    "FederatedRoundCoordinator",
    "FederatedSiteBudgetPort",
    "FederatedTrainingPort",
    "FederatedTransportPort",
]
