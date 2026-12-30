"""Gate dropout-recovery share reveals behind the client-side roster guard.

:class:`~openmed.training.federated.dropout_recovery.RecoverableSecureAggregationClient`
answers at most one unmask request, but it cannot tell whether the
coordinator showed every client the same survivor set.
:class:`~openmed.training.federated_roster.FederatedRosterGuard` can: it
admits one enrollment roster before the masked update is submitted, co-signs
one survivor set, and releases recovery shares only when a threshold of
distinct survivors co-signed that same set, aborting on any validly signed
conflicting set.

:class:`RosterGuardedRecoveryClient` puts the guard in front of the client:

1. :meth:`~RosterGuardedRecoveryClient.mask` admits the masking roster as the
   guard's enrollment roster, then masks the update.
2. :meth:`~RosterGuardedRecoveryClient.cosign` co-signs the unmask request's
   survivor set.
3. :meth:`~RosterGuardedRecoveryClient.reveal_shares` runs every guard check
   first. Only then does it ask the client for its answer, which carries the
   survivors' self-mask shares and the dropped members' masking shares (the
   guard's ``self_mask`` and ``pairwise_mask`` kinds).

Participant pseudonyms are the guard's keys, the parameters' ``round_id``
(normally the verified round manifest digest) is the guard's round digest, and
the parameters' threshold is the roster threshold. Signatures and operator
attestations stay injected ports; no key or share leaves this module except
in the client's own answer.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from typing import Any

from openmed.training.federated.dropout_recovery import (
    RecoverableSecureAggregationClient,
    RecoveryShareReveal,
)
from openmed.training.federated.secure_shares import (
    MaskedUpdate,
    MaskingRoster,
    SecureAggregationParameters,
    UnmaskRequest,
)
from openmed.training.federated_roster import (
    FederatedMaskShareKind,
    FederatedRoster,
    FederatedRosterCommitment,
    FederatedRosterCosignature,
    FederatedRosterError,
    FederatedRosterEvidence,
    FederatedRosterGuard,
    FederatedRosterReasonCode,
    FederatedShareRequest,
    OperatorAttestationRegistry,
    RosterSignatureVerifier,
    RosterSigner,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}


class _AnswerSource:
    """Asks the client for its answer only when the guard reads a share."""

    def __init__(
        self, client: RecoverableSecureAggregationClient, request: UnmaskRequest
    ) -> None:
        self._client = client
        self._request = request
        self.answer: RecoveryShareReveal | None = None
        self._shares: dict[FederatedMaskShareKind, Mapping[str, str]] = {}

    def share_for(self, peer_key: str, kind: FederatedMaskShareKind) -> bytes:
        if self.answer is None:
            answer = self._client.reveal_shares(self._request)
            self.answer = answer
            self._shares = {
                FederatedMaskShareKind.SELF_MASK: dict(answer.self_mask_shares),
                FederatedMaskShareKind.PAIRWISE_MASK: dict(answer.masking_shares),
            }
        return bytes.fromhex(self._shares[kind][peer_key])


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class RosterGuardedRecoveryClient:
    """A recoverable secure-aggregation client whose unmask answer is roster-checked.

    The adapter builds its own :class:`FederatedRosterGuard` for the client's
    pseudonym, so the guard and the client always describe the same
    participant and round.

    Args:
        client: The recoverable client for this round.
        parameters: The secure-aggregation parameters the client was built
            with.
        coordinator_keys: Pseudonyms the coordinator controls; they never
            count toward the attested floor or the co-signature threshold.
        minimum_attested_peers: Minimum operator-attested enrolled peers.
        verifier: Co-signature verifier.
        attestations: Operator attestation registry.

    Raises:
        FederatedRosterError: ``invalid_roster`` when the parameters are not
            the client's or the guard configuration is invalid.
    """

    def __init__(
        self,
        client: RecoverableSecureAggregationClient,
        *,
        parameters: SecureAggregationParameters,
        coordinator_keys: Iterable[str],
        minimum_attested_peers: int,
        verifier: RosterSignatureVerifier,
        attestations: OperatorAttestationRegistry,
    ) -> None:
        if (
            type(client) is not RecoverableSecureAggregationClient
            or type(parameters) is not SecureAggregationParameters
            or client.advertisement.parameters_digest != parameters.digest
        ):
            raise FederatedRosterError(FederatedRosterReasonCode.INVALID_ROSTER)
        self._client = client
        self._parameters = parameters
        self._guard = FederatedRosterGuard(
            round_digest=parameters.round_id,
            local_key=client.participant_id,
            coordinator_keys=coordinator_keys,
            minimum_attested_peers=minimum_attested_peers,
            verifier=verifier,
            attestations=attestations,
        )
        self._roster: FederatedRoster | None = None
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"RosterGuardedRecoveryClient(state={self._guard.state.value!r})"

    @property
    def client(self) -> RecoverableSecureAggregationClient:
        """Return the wrapped client, for its advertisements and shares."""

        return self._client

    def evidence(self) -> FederatedRosterEvidence:
        """Return the guard's metadata-only evidence for the round."""

        return self._guard.evidence()

    def mask(self, values: Any, roster: MaskingRoster) -> MaskedUpdate:
        """Admit the masking roster with the guard, then mask the update.

        Args:
            values: The encoded update.
            roster: The closed masking roster.

        Returns:
            The client's masked update.

        Raises:
            FederatedRosterError: When the guard refuses the roster, for
                example too few attested peers or a second, different roster.
            DropoutRecoveryError: As the client's ``mask``.
        """

        if type(roster) is not MaskingRoster:
            raise FederatedRosterError(FederatedRosterReasonCode.INVALID_ROSTER)
        if roster.parameters_digest != self._parameters.digest:
            raise FederatedRosterError(FederatedRosterReasonCode.ROUND_MISMATCH)
        enrollment = FederatedRoster(
            round_digest=self._parameters.round_id,
            enrolled_keys=roster.participants,
            threshold=self._parameters.threshold,
        )
        with self._lock:
            self._guard.authorize_submission(enrollment)
            self._roster = enrollment
            return self._client.mask(values, roster)

    def cosign(
        self, request: UnmaskRequest, signer: RosterSigner
    ) -> FederatedRosterCosignature:
        """Co-sign the survivor set of an unmask request, once per round.

        Args:
            request: The coordinator's unmask request.
            signer: Signer for the local pseudonym.

        Returns:
            The local co-signature over the survivor set.

        Raises:
            FederatedRosterError: When the guard refuses, for example a
                different survivor set than the one already co-signed.
        """

        with self._lock:
            return self._guard.cosign(self._commitment(request), signer)

    def reveal_shares(
        self,
        request: UnmaskRequest,
        cosignatures: Iterable[FederatedRosterCosignature],
    ) -> RecoveryShareReveal:
        """Answer an unmask request only under one consistent, co-signed roster.

        Every guard check runs before the client is asked for its answer, so
        a refused request reveals nothing.

        Args:
            request: The coordinator's unmask request.
            cosignatures: Co-signatures the coordinator collected.

        Returns:
            The client's share reveal for the request.

        Raises:
            FederatedRosterError: When the guard refuses or aborts the round,
                including ``port_failure`` when the client refuses to answer.
        """

        with self._lock:
            commitment = self._commitment(request)
            local = self._client.participant_id
            requests = tuple(
                FederatedShareRequest(peer, FederatedMaskShareKind.SELF_MASK)
                for peer in request.survivors
                if peer != local
            ) + tuple(
                FederatedShareRequest(peer, FederatedMaskShareKind.PAIRWISE_MASK)
                for peer in request.dropped
            )
            source = _AnswerSource(self._client, request)
            self._guard.release_shares(commitment, cosignatures, requests, source)
            if source.answer is None:
                raise FederatedRosterError(FederatedRosterReasonCode.PORT_FAILURE)
            return source.answer

    def _commitment(self, request: UnmaskRequest) -> FederatedRosterCommitment:
        if type(request) is not UnmaskRequest:
            raise FederatedRosterError(FederatedRosterReasonCode.INVALID_REQUEST)
        if request.parameters_digest != self._parameters.digest:
            raise FederatedRosterError(FederatedRosterReasonCode.ROUND_MISMATCH)
        if self._roster is None:
            raise FederatedRosterError(FederatedRosterReasonCode.OUT_OF_ORDER)
        return FederatedRosterCommitment(
            roster=self._roster, survivor_keys=request.survivors
        )


__all__ = ["RosterGuardedRecoveryClient"]
