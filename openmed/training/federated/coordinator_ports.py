"""Adapters that back round-coordinator ports with existing private-learning parts.

:class:`~openmed.training.federated.coordinator.FederatedRoundCoordinator`
reaches privacy accounting and promotion through injected ports. This module
binds two of them to components that already exist:

* :class:`CheckpointedAccountingPort` is the coordinator's accounting port,
  backed by a durable
  :class:`~openmed.training.federated_accountant_checkpoint.CheckpointedAccountant`.
  The round is reserved, and so charged, once per round manifest. A repeated
  request, including a replay with the same operation id after a crash,
  returns the stored reservation instead of reserving again. Only the
  manifest's mechanism parameters reach the accountant; participant
  references never do.
* :class:`PurgeGatedPromotionPort` wraps a promotion port so it authorises
  promotion only after the round's coordinator purge
  (:mod:`openmed.training.federated_artifact_purge`) completed for the
  recorded aggregate commitment, and :func:`promote_after_purge` checks the
  same gate before the coordinator journals a promotion attempt.

Results carry closed codes and ``sha256:`` digests only, and the module opens
no network connection.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Mapping
from typing import Any, Final

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.coordinator import (
    FederatedCoordinatorOperation,
    FederatedCoordinatorStatus,
    FederatedPortRequest,
    FederatedPortResult,
    FederatedPortStatus,
    FederatedPromotionPort,
    FederatedRoundCoordinator,
)
from openmed.training.federated.rdp_adapters import RENYI_CHECKPOINT_MECHANISM
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated_accountant_checkpoint import (
    AccountantCheckpointError,
    AccountantMechanism,
    AccountantReceipt,
    AccountantReservation,
    CheckpointedAccountant,
)
from openmed.training.federated_artifact_purge import (
    FederatedArtifactPurge,
    FederatedPurgeError,
    FederatedPurgeSide,
    FederatedPurgeTrigger,
    finalize_federated_round,
)
from openmed.training.federated_round import FederatedRoundState
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

COORDINATOR_PORT_ERROR_CODES: Final = frozenset(
    {
        "invalid_argument",
        "manifest_without_noise",
        "round_not_finished",
        "settlement_conflict",
    }
)
"""Stable codes carried by :class:`FederatedCoordinatorPortError`."""

ACCOUNTING_REFUSAL_REASONS: Final = frozenset(
    {
        "budget_exceeded",
        "history_limit_reached",
        "manifest_mismatch",
        "request_invalid",
        "reservation_abandoned",
        "reservation_conflict",
        "uncertain_spend_unreconciled",
    }
)
"""Reasons :class:`CheckpointedAccountingPort` refuses a charge with."""

_ROUND_DOMAIN: Final = b"openmed.training.federated.accounting_round.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
# Checkpoint codes that are definite refusals: nothing was written.
_DEFINITE_REFUSALS: Final = frozenset(
    {"budget_exceeded", "history_limit_reached", "uncertain_spend_unreconciled"}
)
_SETTLED_OUTCOMES: Final = frozenset({"committed", "abandoned"})


class FederatedCoordinatorPortError(ValueError, LegacyRootedError):
    """Raised with a closed code when a coordinator port adapter is misused.

    It is a :class:`ValueError` rooted under ``OpenMedError``. The message is
    derived from the code only.

    Attributes:
        code: Stable code from :data:`COORDINATOR_PORT_ERROR_CODES`.
    """

    def __init__(self, code: str) -> None:
        if code not in COORDINATOR_PORT_ERROR_CODES:
            code = "invalid_argument"
        self.code = code
        super().__init__(f"coordinator port refused: {code}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code,))


def accounting_round_digest(manifest_digest: str) -> str:
    """Return the accountant's round reference for one round manifest.

    Each manifest describes one round, so the reference is a domain-separated
    digest of the manifest digest. The accountant never sees the manifest.

    Args:
        manifest_digest: ``sha256:`` digest of the round manifest.

    Returns:
        A ``sha256:`` round reference.

    Raises:
        FederatedCoordinatorPortError: ``invalid_argument`` for a malformed
            digest.
    """

    if type(manifest_digest) is not str or _DIGEST.fullmatch(manifest_digest) is None:
        raise FederatedCoordinatorPortError("invalid_argument")
    return (
        "sha256:" + hashlib.sha256(_ROUND_DOMAIN + manifest_digest.encode()).hexdigest()
    )


def _refused(reason: str) -> FederatedPortResult:
    return FederatedPortResult(status=FederatedPortStatus.REFUSED, reason=reason)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class CheckpointedAccountingPort:
    """The coordinator's accounting port, backed by a durable accountant.

    ``charge`` reserves the round in the checkpoint before aggregation runs,
    which charges it. A reservation that already exists for the round is
    returned as the same completed result, with the reservation event's chain
    digest as evidence, so a crash between the reservation and the
    coordinator's journal entry never charges twice. A definite refusal
    (budget exhausted, an earlier round not yet settled, the history full)
    returns a refused result; a failure whose outcome is unknown, such as a
    store error, is raised so the coordinator suspends the round.

    Call :meth:`settle` once the round has finished: a promoted round is
    reconciled as committed and an aborted one as abandoned. Until then the
    checkpoint refuses the next round with ``uncertain_spend_unreconciled``.

    Args:
        accountant: The durable checkpointed accountant session.
        manifest_digest: Digest of the round manifest this port serves.
        mechanism: Mechanism kind recorded for the round.
        parameters: Finite mechanism parameters recorded for the round.

    Raises:
        FederatedCoordinatorPortError: ``invalid_argument`` for a wrong type
            or a malformed digest.
        AccountantCheckpointError: ``mechanism_invalid`` for an invalid
            mechanism or parameters.
    """

    def __init__(
        self,
        accountant: CheckpointedAccountant,
        *,
        manifest_digest: str,
        mechanism: str,
        parameters: Mapping[str, float],
    ) -> None:
        if not isinstance(accountant, CheckpointedAccountant):
            raise FederatedCoordinatorPortError("invalid_argument")
        round_digest = accounting_round_digest(manifest_digest)
        self._mechanism = AccountantMechanism(
            round_digest=round_digest, mechanism=mechanism, parameters=parameters
        )
        self._accountant = accountant
        self._manifest_digest = manifest_digest
        self._round_digest = round_digest
        self._lock = threading.Lock()

    @classmethod
    def for_manifest(
        cls,
        accountant: CheckpointedAccountant,
        manifest: FederatedRoundManifest,
        *,
        sampling_rate: float,
    ) -> CheckpointedAccountingPort:
        """Build the port for a noised round, for the Renyi checkpoint accountant.

        The round is recorded as ``subsampled_gaussian`` with the manifest's
        clipping norm and noise multiplier and the given sampling rate, which
        :class:`~openmed.training.federated.rdp_adapters.RenyiCheckpointAccountant`
        composes.

        Args:
            accountant: The durable checkpointed accountant session.
            manifest: The verified round manifest.
            sampling_rate: Probability that a given participant takes part in
                the round, in ``(0, 1]``.

        Returns:
            The accounting port for the round.

        Raises:
            FederatedCoordinatorPortError: ``manifest_without_noise`` when the
                manifest adds no Gaussian noise, or ``invalid_argument``.
            AccountantCheckpointError: ``mechanism_invalid`` for an invalid
                sampling rate.
        """

        if type(manifest) is not FederatedRoundManifest:
            raise FederatedCoordinatorPortError("invalid_argument")
        privacy = manifest.privacy
        if privacy.noise_multiplier is None or privacy.clipping_norm is None:
            raise FederatedCoordinatorPortError("manifest_without_noise")
        return cls(
            accountant,
            manifest_digest=manifest.digest,
            mechanism=RENYI_CHECKPOINT_MECHANISM,
            parameters={
                "sampling_rate": sampling_rate,
                "clipping_norm": privacy.clipping_norm,
                "noise_multiplier": privacy.noise_multiplier,
            },
        )

    def __repr__(self) -> str:
        return f"CheckpointedAccountingPort(mechanism={self._mechanism.mechanism!r})"

    @property
    def round_digest(self) -> str:
        """Return the accountant's reference for this round."""

        return self._round_digest

    def charge(self, request: FederatedPortRequest) -> FederatedPortResult:
        """Reserve and charge the round, or return the stored reservation.

        Args:
            request: The coordinator's accounting request.

        Returns:
            A completed result whose evidence digest is the reservation's
            chain digest, or a refused result with a reason from
            :data:`ACCOUNTING_REFUSAL_REASONS`.

        Raises:
            AccountantCheckpointError: When the checkpoint outcome is unknown,
                for example a store failure or a fenced writer.
        """

        if (
            type(request) is not FederatedPortRequest
            or request.operation is not FederatedCoordinatorOperation.ACCOUNTING
        ):
            return _refused("request_invalid")
        if request.manifest_digest != self._manifest_digest:
            return _refused("manifest_mismatch")
        with self._lock:
            existing = self._accountant.reservation(self._round_digest)
            if existing is not None:
                return self._replay(existing)
            try:
                receipt = self._accountant.begin_round(
                    self._round_digest,
                    mechanism=self._mechanism.mechanism,
                    parameters=self._mechanism.parameters,
                )
            except AccountantCheckpointError as error:
                if error.code in _DEFINITE_REFUSALS:
                    return _refused(error.code)
                raise
        return FederatedPortResult(
            status=FederatedPortStatus.COMPLETED, evidence_digest=receipt.head_digest
        )

    def settle(self, *, outcome: str) -> AccountantReceipt | None:
        """Reconcile the round's reservation once the round has finished.

        Settling is idempotent: a round that was never charged, or that is
        already settled with the same outcome, returns ``None``.

        Args:
            outcome: ``"committed"`` when the round's output was released
                (promoted), ``"abandoned"`` otherwise. The charge is kept
                either way.

        Returns:
            The checkpoint receipt for the reconciliation, or ``None``.

        Raises:
            FederatedCoordinatorPortError: ``invalid_argument`` for another
                outcome or ``settlement_conflict`` when the round was already
                settled differently.
        """

        if type(outcome) is not str or outcome not in _SETTLED_OUTCOMES:
            raise FederatedCoordinatorPortError("invalid_argument")
        with self._lock:
            existing = self._accountant.reservation(self._round_digest)
            if existing is None:
                return None
            if existing.outcome is not None:
                if existing.outcome != outcome:
                    raise FederatedCoordinatorPortError("settlement_conflict")
                return None
            return self._accountant.reconcile_round(self._round_digest, outcome=outcome)

    def settle_finished_round(
        self, status: FederatedCoordinatorStatus
    ) -> AccountantReceipt | None:
        """Settle from the coordinator's status of a finished round.

        Args:
            status: The coordinator's status; its state must be ``promoted``
                (settled as committed) or ``aborted`` (settled as abandoned).

        Returns:
            As :meth:`settle`.

        Raises:
            FederatedCoordinatorPortError: ``round_not_finished`` for any
                other state, ``invalid_argument`` or ``settlement_conflict``.
        """

        if type(status) is not FederatedCoordinatorStatus:
            raise FederatedCoordinatorPortError("invalid_argument")
        if status.state is FederatedRoundState.PROMOTED:
            return self.settle(outcome="committed")
        if status.state is FederatedRoundState.ABORTED:
            return self.settle(outcome="abandoned")
        raise FederatedCoordinatorPortError("round_not_finished")

    def _replay(self, existing: AccountantReservation) -> FederatedPortResult:
        recorded = existing.mechanism
        if recorded.mechanism != self._mechanism.mechanism or dict(
            recorded.parameters
        ) != dict(self._mechanism.parameters):
            return _refused("reservation_conflict")
        if existing.outcome == "abandoned":
            # The round was given up; its output must not be released now.
            return _refused("reservation_abandoned")
        return FederatedPortResult(
            status=FederatedPortStatus.COMPLETED,
            evidence_digest=existing.reservation_digest,
        )


def _purge_blocked_reason(purge: FederatedArtifactPurge) -> str | None:
    try:
        purge.require_purge_complete()
    except FederatedPurgeError as error:
        return error.code
    return None


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class PurgeGatedPromotionPort:
    """A promotion port that authorises only after the coordinator purge.

    Before it consults ``inner`` it requires the round's coordinator purge to
    be complete under the ``commitment_recorded`` trigger, the same gate as
    :func:`~openmed.training.federated_artifact_purge.finalize_federated_round`.
    Otherwise it refuses with ``purge_awaiting_trigger``, ``purge_pending``,
    ``purge_failed`` or ``round_finalization_invalid``. The coordinator makes
    one promotion attempt per round, so a refusal here is final for the
    round: promote through :func:`promote_after_purge`, which checks the gate
    before any attempt is journaled.

    Args:
        inner: The promotion port that checks the promotion decision.
        purge: The round's coordinator-side purge.

    Raises:
        FederatedCoordinatorPortError: ``invalid_argument`` for a client-side
            purge or a port without ``authorize``.
    """

    def __init__(
        self, inner: FederatedPromotionPort, purge: FederatedArtifactPurge
    ) -> None:
        if not callable(getattr(inner, "authorize", None)) or not isinstance(
            purge, FederatedArtifactPurge
        ):
            raise FederatedCoordinatorPortError("invalid_argument")
        if purge.side is not FederatedPurgeSide.COORDINATOR:
            raise FederatedCoordinatorPortError("invalid_argument")
        self._inner = inner
        self._purge = purge

    def __repr__(self) -> str:
        return "PurgeGatedPromotionPort()"

    def authorize(self, request: FederatedPortRequest) -> FederatedPortResult:
        """Refuse while the purge gate is closed, else ask the inner port.

        Args:
            request: The coordinator's promotion request.

        Returns:
            A refused result naming the purge gate, or the inner port's result.
        """

        if (
            type(request) is not FederatedPortRequest
            or request.operation is not FederatedCoordinatorOperation.PROMOTION
        ):
            return _refused("request_invalid")
        blocked = _purge_blocked_reason(self._purge)
        if blocked is not None:
            return _refused(blocked)
        if self._purge.trigger is not FederatedPurgeTrigger.COMMITMENT_RECORDED:
            return _refused("round_finalization_invalid")
        return self._inner.authorize(request)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def promote_after_purge(
    coordinator: FederatedRoundCoordinator,
    purge: FederatedArtifactPurge,
    decision_ref: str,
) -> FederatedCoordinatorStatus:
    """Promote a round only once its coordinator purge has completed.

    The gate is
    :func:`~openmed.training.federated_artifact_purge.finalize_federated_round`
    applied to the coordinator's lifecycle, so the round must be evaluating
    and the purge complete under ``commitment_recorded``. It runs before the
    coordinator journals a promotion attempt, so a round blocked on its purge
    can still be promoted once the purge finishes.

    Args:
        coordinator: The round's coordinator.
        purge: The round's coordinator-side purge.
        decision_ref: ``sha256:`` reference of the promotion decision.

    Returns:
        The coordinator status after the promotion attempt.

    Raises:
        FederatedPurgeBlockedError: While the purge awaits its trigger, is
            pending or has failed; the coordinator is not called.
        FederatedPurgeError: ``round_finalization_invalid`` for a client
            purge or another trigger.
        FederatedRoundTransitionError: When the round is not evaluating.
        FederatedCoordinatorError: As
            :meth:`~openmed.training.federated.coordinator.FederatedRoundCoordinator.promote`.
    """

    if not isinstance(coordinator, FederatedRoundCoordinator):
        raise FederatedCoordinatorPortError("invalid_argument")
    finalize_federated_round(coordinator.lifecycle, purge)
    return coordinator.promote(decision_ref)


__all__ = [
    "ACCOUNTING_REFUSAL_REASONS",
    "COORDINATOR_PORT_ERROR_CODES",
    "CheckpointedAccountingPort",
    "FederatedCoordinatorPortError",
    "PurgeGatedPromotionPort",
    "accounting_round_digest",
    "promote_after_purge",
]
