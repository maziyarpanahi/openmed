"""Dropout recovery answers only under a consistent, co-signed survivor set."""

from __future__ import annotations

import hashlib
import hmac
import random
from importlib.util import find_spec

import pytest

from openmed.training.federated.dropout_recovery import (
    DropoutRecoveryCoordinator,
    EncryptedShare,
    RecoverableSecureAggregationClient,
    RecoveryShareReveal,
    ShareKeyAdvertisement,
)
from openmed.training.federated.roster_recovery import RosterGuardedRecoveryClient
from openmed.training.federated.secure_shares import (
    MaskedUpdate,
    SecureAggregationParameters,
    UnmaskRequest,
)
from openmed.training.federated_roster import (
    FederatedRosterError,
    FederatedRosterGuardState,
    FederatedRosterReasonCode,
)

pytestmark = [
    pytest.mark.filterwarnings(
        "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
    ),
    pytest.mark.skipif(
        find_spec("cryptography") is None,
        reason='requires the cryptography package from "openmed[federated]"',
    ),
]

Reason = FederatedRosterReasonCode
ROUND = "sha256:" + hashlib.sha256(b"synthetic-guarded-round").hexdigest()
PARTICIPANTS = tuple(f"rp-{index:032x}" for index in range(1, 6))
COORDINATOR = "coordinator-0"


def _parameters() -> SecureAggregationParameters:
    return SecureAggregationParameters(
        round_id=ROUND,
        modulus_bits=32,
        vector_length=4,
        threshold=3,
        max_participants=5,
    )


def _seed(label: str) -> bytes:
    return hashlib.sha256(f"synthetic-guarded-seed/{label}".encode()).digest()


class _Keys:
    """Test-only keyed signatures: each pseudonym signs with its own key."""

    @staticmethod
    def _key(name: str) -> bytes:
        return hashlib.sha256(f"synthetic-signing-key/{name}".encode()).digest()

    def signer(self, name: str):
        key = self._key(name)

        class _Signer:
            def sign(self, message: bytes) -> bytes:
                return hmac.new(key, message, hashlib.sha256).digest()

        return _Signer()

    def verify(self, signer_key: str, message: bytes, signature: bytes) -> bool:
        expected = hmac.new(self._key(signer_key), message, hashlib.sha256).digest()
        return hmac.compare_digest(expected, signature)


class _Attested:
    def __init__(self, names) -> None:
        self.names = frozenset(names)

    def is_operator_attested(self, participant_key: str) -> bool:
        return participant_key in self.names


class GuardedRound:
    def __init__(self, *, attested=PARTICIPANTS, floor: int = 3) -> None:
        self.parameters = _parameters()
        self.keys = _Keys()
        self.coordinator = DropoutRecoveryCoordinator(self.parameters)
        self.clients = {}
        for name in PARTICIPANTS:
            client = RecoverableSecureAggregationClient(
                self.parameters,
                name,
                masking_seed=_seed(f"{name}/masking"),
                self_mask_seed=_seed(f"{name}/self"),
                share_seed=_seed(f"{name}/share"),
                coefficient_seed=_seed(f"{name}/coefficients"),
            )
            self.clients[name] = RosterGuardedRecoveryClient(
                client,
                parameters=self.parameters,
                coordinator_keys=(COORDINATOR,),
                minimum_attested_peers=floor,
                verifier=self.keys,
                attestations=_Attested(attested),
            )
        rng = random.Random(7)
        self.inputs = {
            name: [rng.randrange(self.parameters.modulus) for _ in range(4)]
            for name in PARTICIPANTS
        }

    def share(self):
        for name, guarded in self.clients.items():
            client = guarded.client
            self.coordinator.add_advertisement(client.advertisement, sender=name)
            self.coordinator.add_share_advertisement(
                ShareKeyAdvertisement.from_json(client.share_advertisement.to_json()),
                sender=name,
            )
        sharing = self.coordinator.close_sharing_roster()
        for name, guarded in self.clients.items():
            for share in guarded.client.share_secrets(sharing):
                self.coordinator.add_encrypted_share(
                    EncryptedShare.from_json(share.to_json()), sender=name
                )
        roster = self.coordinator.close_masking_roster()
        for name in roster.participants:
            self.clients[name].client.receive_shares(self.coordinator.shares_for(name))
        return roster

    def submit(self, roster, *dropped: str) -> None:
        for name in roster.participants:
            if name in dropped:
                continue
            update = self.clients[name].mask(self.inputs[name], roster)
            self.coordinator.add_masked_update(
                MaskedUpdate.from_bytes(update.to_bytes(), parameters=self.parameters),
                sender=name,
            )

    def cosign(self, request: UnmaskRequest, names=None):
        names = request.survivors if names is None else names
        return [
            self.clients[name].cosign(request, self.keys.signer(name)) for name in names
        ]

    def expected(self, survivors) -> list[int]:
        return [
            sum(self.inputs[name][index] for name in survivors)
            % self.parameters.modulus
            for index in range(4)
        ]


def test_co_signed_recovery_reveals_the_survivors_sum() -> None:
    round_ = GuardedRound()
    roster = round_.share()
    dropped = PARTICIPANTS[1]
    round_.submit(roster, dropped)
    request = round_.coordinator.unmask_request()
    cosignatures = round_.cosign(request)

    for name in request.survivors:
        reveal = round_.clients[name].reveal_shares(request, cosignatures)
        round_.coordinator.add_share_reveal(
            RecoveryShareReveal.from_json(reveal.to_json()), sender=name
        )
    aggregate = round_.coordinator.finalize()

    survivors = tuple(name for name in PARTICIPANTS if name != dropped)
    assert list(aggregate.values) == round_.expected(survivors)
    assert aggregate.recovered == (dropped,)
    evidence = round_.clients[survivors[0]].evidence()
    assert evidence.state is FederatedRosterGuardState.RELEASED
    assert evidence.released_share_count == len(PARTICIPANTS) - 1
    for name in PARTICIPANTS:
        assert name not in repr(round_.clients[name])
        assert name not in evidence.to_json()


def _conflicting(request: UnmaskRequest, moved: str) -> UnmaskRequest:
    survivors = tuple(name for name in request.survivors if name != moved)
    return UnmaskRequest(
        parameters_digest=request.parameters_digest,
        roster_digest=request.roster_digest,
        survivors=survivors,
        dropped=tuple(sorted((*request.dropped, moved))),
    )


def test_a_validly_signed_conflicting_survivor_set_aborts_without_a_reveal() -> None:
    round_ = GuardedRound()
    roster = round_.share()
    round_.submit(roster)
    request = round_.coordinator.unmask_request()
    victim, other = PARTICIPANTS[0], PARTICIPANTS[1]
    honest = round_.cosign(request, names=PARTICIPANTS[1:])
    # The coordinator shows the victim a set that drops another survivor, and
    # gets it co-signed; the victim is then asked to reveal for the real set.
    forked = _conflicting(request, PARTICIPANTS[4])
    fork_signature = round_.clients[victim].cosign(forked, round_.keys.signer(victim))

    with pytest.raises(FederatedRosterError) as caught:
        round_.clients[other].reveal_shares(request, [*honest, fork_signature])

    assert caught.value.reason is Reason.SURVIVOR_SET_EQUIVOCATION
    evidence = round_.clients[other].evidence()
    assert evidence.state is FederatedRosterGuardState.ABORTED
    assert evidence.released_share_count == 0
    with pytest.raises(FederatedRosterError) as caught:
        round_.clients[other].reveal_shares(request, honest)
    assert caught.value.reason is Reason.ROUND_ABORTED
    # The client was never asked: it has not answered any request yet, so it
    # can still answer a different one (an earlier answer would refuse it).
    assert round_.clients[other].client.reveal_shares(forked).request_digest == (
        forked.digest
    )


def test_too_few_co_signatures_refuse_until_the_threshold_is_met() -> None:
    round_ = GuardedRound()
    roster = round_.share()
    round_.submit(roster)
    request = round_.coordinator.unmask_request()
    cosignatures = round_.cosign(request)
    name = request.survivors[0]

    with pytest.raises(FederatedRosterError) as caught:
        round_.clients[name].reveal_shares(request, cosignatures[:2])
    assert caught.value.reason is Reason.INSUFFICIENT_COSIGNATURES
    assert round_.clients[name].evidence().released_share_count == 0

    reveal = round_.clients[name].reveal_shares(request, cosignatures)
    assert reveal.participant_id == name
    assert reveal == round_.clients[name].reveal_shares(request, cosignatures)


def test_unattested_padding_stops_the_client_before_it_masks() -> None:
    round_ = GuardedRound(attested=PARTICIPANTS[:2], floor=3)
    roster = round_.share()
    name = PARTICIPANTS[0]

    with pytest.raises(FederatedRosterError) as caught:
        round_.clients[name].mask(round_.inputs[name], roster)

    assert caught.value.reason is Reason.ATTESTED_FLOOR_NOT_MET
    # The client never masked, so it can still be erased with nothing sent.
    assert round_.clients[name].evidence().state is FederatedRosterGuardState.ABORTED


def test_unguarded_client_would_answer_the_forked_set() -> None:
    # Negative control: the bare client has no view of other clients'
    # signatures, so only the guard detects the fork above.
    round_ = GuardedRound()
    roster = round_.share()
    round_.submit(roster)
    request = round_.coordinator.unmask_request()
    forked = _conflicting(request, PARTICIPANTS[4])

    reveal = round_.clients[PARTICIPANTS[0]].client.reveal_shares(forked)
    assert reveal.request_digest == forked.digest


def test_parameters_must_be_the_clients_and_requests_their_round() -> None:
    round_ = GuardedRound()
    client = round_.clients[PARTICIPANTS[0]].client
    other = SecureAggregationParameters(
        round_id="sha256:" + "0" * 64,
        modulus_bits=32,
        vector_length=4,
        threshold=3,
        max_participants=5,
    )
    with pytest.raises(FederatedRosterError) as caught:
        RosterGuardedRecoveryClient(
            client,
            parameters=other,
            coordinator_keys=(),
            minimum_attested_peers=1,
            verifier=round_.keys,
            attestations=_Attested(PARTICIPANTS),
        )
    assert caught.value.reason is Reason.INVALID_ROSTER
    with pytest.raises(FederatedRosterError) as caught:
        round_.clients[PARTICIPANTS[0]].cosign(
            object(),  # type: ignore[arg-type]
            round_.keys.signer(PARTICIPANTS[0]),
        )
    assert caught.value.reason is Reason.INVALID_REQUEST
