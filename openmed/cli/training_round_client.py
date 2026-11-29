"""Bind the federated client runner to ``openmed training round run-client``.

:class:`FederatedClientRunnerPort` is the client service the operator
commands in :mod:`openmed.cli.training_rounds` expect
(``FederatedClientPort``), backed by
:class:`~openmed.training.federated_client_runner.FederatedClientRunner`.

The command hands the service a lifecycle, a schedule digest, validated update
metadata and the operator's egress decision; the runner needs the round offer
it received from the coordinator. The embedding application supplies that
offer through ``offer_for``. Before any work the port checks that the schedule
and update policy the operator inspected are the offer's, and reads the
runner's stored status for a declined budget or a drifted manifest.

``run-client`` without ``--allow-egress`` means *train but do not submit*.
The port builds the runner around a submission gate that stays closed unless
the operator allowed egress for that run, so the runner seals its update and
stops with ``submission_failed``; a later run with ``--allow-egress`` resends
the same sealed bytes. Client outcomes map to command outcomes: a submitted
update is ``completed``, a resumable round is ``interrupted`` and a declined,
aborted or expired round is ``aborted``. A site never moves the federation's
lifecycle, so the reported state is always the state the operator approved.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Final

from openmed.cli.training_rounds import (
    RoundAction,
    RoundOperationRequest,
    RoundOperationResult,
    RoundOutcome,
    RoundPreflight,
)
from openmed.core.errors import LegacyRootedError
from openmed.training.federated_client_runner import (
    FederatedCancellationSource,
    FederatedCapabilityChecker,
    FederatedCheckpointStore,
    FederatedClientReasonCode,
    FederatedClientResourceLimits,
    FederatedClientRoundOffer,
    FederatedClientRoundState,
    FederatedClientRoundStatus,
    FederatedClientRunner,
    FederatedClock,
    FederatedDataUsePolicy,
    FederatedLocalTrainer,
    FederatedManifestVerifier,
    FederatedPrivacyMechanism,
    FederatedUpdateClipper,
    FederatedUpdateEncoder,
    FederatedUpdateSubmitter,
)
from openmed.training.federated_round import FederatedRoundState
from openmed.training.federated_update_metadata import (
    FederatedUpdateMetadata,
    FederatedUpdateMetadataError,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

CLIENT_PORT_ERROR_CODES: Final = frozenset(
    {"invalid_request", "invalid_configuration", "egress_unaccounted"}
)
"""Stable codes carried by :class:`FederatedClientPortError`."""

OfferResolver = Callable[[RoundOperationRequest], FederatedClientRoundOffer]

_C = FederatedClientRoundState
_ABORTED: Final = frozenset({_C.DECLINED, _C.ABORTED, _C.EXPIRED})
_STALE_REASONS: Final = frozenset(
    {
        FederatedClientReasonCode.MANIFEST_DIGEST_DRIFT,
        FederatedClientReasonCode.MANIFEST_UNVERIFIED,
    }
)


class FederatedClientPortError(ValueError, LegacyRootedError):
    """Raised with a closed code when the client port is misused.

    It is a :class:`ValueError` rooted under ``OpenMedError``. The message is
    derived from the code only.

    Attributes:
        code: Stable code from :data:`CLIENT_PORT_ERROR_CODES`.
    """

    def __init__(self, code: str) -> None:
        if code not in CLIENT_PORT_ERROR_CODES:
            code = "invalid_request"
        self.code = code
        super().__init__(f"federated client port refused: {code}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code,))


class _SubmissionWithheld(Exception):
    """Raised by the closed gate; the runner records ``submission_failed``."""


class _SubmissionGate:
    """A submitter that forwards only while a run has allowed egress."""

    def __init__(self, submitter: FederatedUpdateSubmitter) -> None:
        self._submitter = submitter
        self._open = False
        self.submissions = 0

    def round_state(self, offer: FederatedClientRoundOffer) -> FederatedRoundState:
        return self._submitter.round_state(offer)

    def submit(
        self, offer: FederatedClientRoundOffer, payload: bytes, update_digest: str
    ) -> None:
        if not self._open:
            raise _SubmissionWithheld()
        self._submitter.submit(offer, payload, update_digest)
        self.submissions += 1

    @contextlib.contextmanager
    def window(self, allow_egress: bool) -> Iterator[None]:
        self._open = allow_egress is True
        self.submissions = 0
        try:
            yield
        finally:
            self._open = False


def schedule_digest(offer: FederatedClientRoundOffer) -> str:
    """Return the schedule digest ``openmed training round`` reports for an offer.

    It is the ``sha256:`` digest of the schedule's canonical JSON, the
    ``schedule_digest`` the commands put on a request.

    Args:
        offer: The round offer.

    Returns:
        A ``sha256:`` digest.
    """

    encoded = json.dumps(
        offer.schedule.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class FederatedClientRunnerPort:
    """The ``run-client`` service, backed by a federated client runner.

    The port builds the runner itself so that every submission passes through
    its egress gate. All keyword arguments other than ``offer_for`` are the
    runner's ports and limits.

    Args:
        offer_for: Returns the round offer the site received for the round
            the operator approved. Any failure reports the adapter as
            unavailable.
        submitter: The coordinator state and submission port.
        manifest_verifier: Manifest verification port.
        capability: Capability compatibility port.
        data_use_policy: Data-use policy port.
        trainer: Local training port.
        clipper: Update clipping port.
        privacy_mechanism: Site privacy budget and mechanism port.
        encoder: Update encoding port.
        clock: UTC clock port.
        store: Durable checkpoint store port.
        limits: Declared site resource limits.
        cancellation: Optional cooperative cancellation port.

    Raises:
        FederatedClientPortError: ``invalid_configuration`` when
            ``offer_for`` is not callable or the submitter lacks a method.
        FederatedClientRunnerError: As the runner's constructor.
    """

    def __init__(
        self,
        *,
        offer_for: OfferResolver,
        submitter: FederatedUpdateSubmitter,
        manifest_verifier: FederatedManifestVerifier,
        capability: FederatedCapabilityChecker,
        data_use_policy: FederatedDataUsePolicy,
        trainer: FederatedLocalTrainer,
        clipper: FederatedUpdateClipper,
        privacy_mechanism: FederatedPrivacyMechanism,
        encoder: FederatedUpdateEncoder,
        clock: FederatedClock,
        store: FederatedCheckpointStore,
        limits: FederatedClientResourceLimits,
        cancellation: FederatedCancellationSource | None = None,
    ) -> None:
        if not callable(offer_for) or not all(
            callable(getattr(submitter, name, None))
            for name in ("round_state", "submit")
        ):
            raise FederatedClientPortError("invalid_configuration")
        self._offer_for = offer_for
        self._gate = _SubmissionGate(submitter)
        self._runner = FederatedClientRunner(
            manifest_verifier=manifest_verifier,
            capability=capability,
            data_use_policy=data_use_policy,
            trainer=trainer,
            clipper=clipper,
            privacy_mechanism=privacy_mechanism,
            encoder=encoder,
            submitter=self._gate,
            clock=clock,
            store=store,
            limits=limits,
            cancellation=cancellation,
        )
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return "FederatedClientRunnerPort()"

    def status(
        self, request: RoundOperationRequest
    ) -> FederatedClientRoundStatus | None:
        """Return the runner's stored status for the request's round.

        Args:
            request: A ``run-client`` request.

        Returns:
            The persisted client status, or ``None`` for a new round.

        Raises:
            FederatedClientPortError: ``invalid_request``.
        """

        return self._runner.status(self._offer(request))

    def preflight(self, request: RoundOperationRequest) -> RoundPreflight:
        """Check the offer, the inspected inputs and the stored client status.

        Args:
            request: A ``run-client`` request.

        Returns:
            ``adapter_unavailable`` when no offer can be resolved,
            ``manifest_stale`` when the inspected schedule or update policy is
            not the offer's or the stored round saw manifest drift,
            ``budget_exhausted`` when the site declined for its budget, and
            ``ready`` otherwise.

        Raises:
            FederatedClientPortError: ``invalid_request`` for another action.
            FederatedClientRunnerError: For an unreadable checkpoint.
        """

        _require_request(request)
        try:
            offer = self._offer(request)
        except FederatedClientPortError:
            return RoundPreflight("adapter_unavailable")
        if request.schedule_digest != schedule_digest(offer):
            return RoundPreflight("manifest_stale")
        if request.update is not None and not _policy_accepts(offer, request.update):
            return RoundPreflight("manifest_stale")
        stored = self._runner.status(offer)
        if stored is not None and stored.reason_code in _STALE_REASONS:
            return RoundPreflight("manifest_stale")
        if (
            stored is not None
            and stored.reason_code is FederatedClientReasonCode.SITE_BUDGET_EXHAUSTED
        ):
            return RoundPreflight("budget_exhausted")
        return RoundPreflight("ready")

    def run(self, request: RoundOperationRequest) -> RoundOperationResult:
        """Run the client step of the round and report it to the command.

        Args:
            request: A ``run-client`` request that passed :meth:`preflight`.

        Returns:
            ``completed`` once the update is submitted, ``interrupted`` while
            the round can continue (including a sealed update the operator
            did not allow to leave), or ``aborted`` for a declined, aborted or
            expired client round. The state is always the approved state.

        Raises:
            FederatedClientPortError: ``invalid_request``, or
                ``egress_unaccounted`` if a submission happened outside the
                gate.
            FederatedClientRunnerError: For invalid offers, clocks or
                checkpoints.
        """

        _require_request(request)
        offer = self._offer(request)
        with self._lock:
            before = self._runner.status(offer)
            with self._gate.window(request.allow_egress):
                status = self._runner.run_round(offer)
                submissions = self._gate.submissions
        newly_submitted = status.state is _C.SUBMITTED and (
            before is None or before.state is not _C.SUBMITTED
        )
        if newly_submitted != (submissions == 1) or submissions > 1:
            raise FederatedClientPortError("egress_unaccounted")
        state = request.lifecycle.state
        if status.state is _C.SUBMITTED:
            outcome = RoundOutcome.COMPLETED
        elif status.state in _ABORTED:
            outcome = RoundOutcome.ABORTED
        else:
            outcome = RoundOutcome.INTERRUPTED
        return RoundOperationResult(
            outcome=outcome, state=state, egress_count=submissions
        )

    def _offer(self, request: RoundOperationRequest) -> FederatedClientRoundOffer:
        try:
            offer = self._offer_for(request)
        except Exception:  # noqa: BLE001 - the resolver is caller-supplied.
            offer = None
        if type(offer) is not FederatedClientRoundOffer:
            raise FederatedClientPortError("invalid_request")
        return offer


def _require_request(request: object) -> None:
    if (
        type(request) is not RoundOperationRequest
        or request.action is not RoundAction.RUN_CLIENT
    ):
        raise FederatedClientPortError("invalid_request")


def _policy_accepts(
    offer: FederatedClientRoundOffer, update: FederatedUpdateMetadata
) -> bool:
    try:
        payload: Mapping[str, Any] = update.to_dict()
        FederatedUpdateMetadata.from_dict(payload, policy=offer.update_policy)
    except (FederatedUpdateMetadataError, AttributeError, TypeError, ValueError):
        return False
    return True


__all__ = [
    "CLIENT_PORT_ERROR_CODES",
    "FederatedClientPortError",
    "FederatedClientRunnerPort",
    "OfferResolver",
    "schedule_digest",
]
