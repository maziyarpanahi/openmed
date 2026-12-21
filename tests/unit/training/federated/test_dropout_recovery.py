"""Offline tests for secure-aggregation dropout recovery.

Clients use fixed synthetic seeds for every key, mask and Shamir polynomial,
so each round is reproducible. Inputs are synthetic ring residues.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
import subprocess
import sys
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.federated import dropout_recovery
from openmed.training.federated.dropout_recovery import (
    DROPOUT_RECOVERY_ERROR_CODES,
    SHAMIR_PRIME,
    DropoutRecoveryCoordinator,
    DropoutRecoveryError,
    EncryptedShare,
    RecoverableSecureAggregationClient,
    RecoveryRoster,
    RecoveryShareReveal,
    ShareKeyAdvertisement,
    reconstruct_secret,
    split_secret,
)
from openmed.training.federated.secure_shares import (
    MaskedUpdate,
    SecureAggregationError,
    SecureAggregationParameters,
    SelfMaskReveal,
    UnmaskRequest,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)
requires_cryptography = pytest.mark.skipif(
    find_spec("cryptography") is None,
    reason='requires the cryptography package from "openmed[federated]"',
)

ROOT = Path(__file__).resolve().parents[4]
ROUND = "sha256:" + hashlib.sha256(b"synthetic-recovery-round").hexdigest()
PARTICIPANTS = tuple(f"rp-{index:032x}" for index in range(1, 6))
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


def _parameters(**changes: object) -> SecureAggregationParameters:
    values: dict[str, object] = {
        "round_id": ROUND,
        "modulus_bits": 32,
        "vector_length": 6,
        "threshold": 3,
        "max_participants": 5,
    }
    values.update(changes)
    return SecureAggregationParameters(**values)


def _seed(label: str) -> bytes:
    return hashlib.sha256(f"synthetic-recovery-seed/{label}".encode()).digest()


def _client(
    parameters: SecureAggregationParameters, name: str
) -> RecoverableSecureAggregationClient:
    return RecoverableSecureAggregationClient(
        parameters,
        name,
        masking_seed=_seed(f"{name}/masking"),
        self_mask_seed=_seed(f"{name}/self"),
        share_seed=_seed(f"{name}/share"),
        coefficient_seed=_seed(f"{name}/coefficients"),
    )


class Round:
    """A synthetic recovery round driven step by step."""

    def __init__(
        self,
        parameters: SecureAggregationParameters | None = None,
        participants: tuple[str, ...] = PARTICIPANTS,
    ) -> None:
        self.parameters = parameters or _parameters()
        self.participants = participants
        self.clients = {name: _client(self.parameters, name) for name in participants}
        self.coordinator = DropoutRecoveryCoordinator(self.parameters)
        rng = random.Random(99)
        self.inputs = {
            name: [
                rng.randrange(self.parameters.modulus)
                for _ in range(self.parameters.vector_length)
            ]
            for name in participants
        }

    def advertise(self) -> RecoveryRoster:
        for name, client in self.clients.items():
            self.coordinator.add_advertisement(client.advertisement, sender=name)
            self.coordinator.add_share_advertisement(
                ShareKeyAdvertisement.from_json(client.share_advertisement.to_json()),
                sender=name,
            )
        return self.coordinator.close_sharing_roster()

    def share(self, *silent: str):
        sharing = self.advertise()
        for name, client in self.clients.items():
            sealed = client.share_secrets(sharing)
            if name in silent:
                continue
            for share in sealed:
                self.coordinator.add_encrypted_share(
                    EncryptedShare.from_json(share.to_json()), sender=name
                )
        roster = self.coordinator.close_masking_roster()
        for name in roster.participants:
            self.clients[name].receive_shares(self.coordinator.shares_for(name))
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

    def answer(self, *silent: str) -> UnmaskRequest:
        request = self.coordinator.unmask_request()
        for name in request.survivors:
            if name in silent:
                continue
            reveal = self.clients[name].reveal_shares(request)
            self.coordinator.add_share_reveal(
                RecoveryShareReveal.from_json(reveal.to_json()), sender=name
            )
        return request

    def expected(self, survivors) -> list[int]:
        return [
            sum(self.inputs[name][index] for name in survivors)
            % self.parameters.modulus
            for index in range(self.parameters.vector_length)
        ]


def _reject(
    code: str, action: Callable[[], object], *, values: tuple[str, ...] = ()
) -> SecureAggregationError:
    with pytest.raises(SecureAggregationError) as caught:
        action()
    error = caught.value
    assert error.code == code
    assert error.code in DROPOUT_RECOVERY_ERROR_CODES
    message = str(error)
    for value in (*values, *PARTICIPANTS, ROUND, *_MARKERS):
        assert value not in message
    return error


def test_any_threshold_shares_reconstruct_and_fewer_do_not() -> None:
    secret = _seed("secret")
    draws = iter(range(10**6, 10**6 + 10))
    shares = split_secret(
        secret, threshold=3, holders=(1, 2, 3, 4, 5), randomness=lambda: next(draws)
    )
    assert set(shares) == {1, 2, 3, 4, 5}
    for subset in ((1, 2, 3), (2, 4, 5), (1, 3, 5), (1, 2, 3, 4, 5)):
        assert reconstruct_secret({x: shares[x] for x in subset}, threshold=3) == secret
    _reject(
        "insufficient_shares",
        lambda: reconstruct_secret({1: shares[1], 2: shares[2]}, threshold=3),
    )
    # Two shares are consistent with every possible secret.
    assert reconstruct_secret({1: shares[1], 2: shares[2]}, threshold=2) != secret
    tampered = {**shares, 5: (shares[5] + 1) % SHAMIR_PRIME}
    _reject("recovery_mismatch", lambda: reconstruct_secret(tampered, threshold=3))

    random_shares = split_secret(secret, threshold=3, holders=(1, 2, 3))
    assert reconstruct_secret(random_shares, threshold=3) == secret
    assert random_shares != split_secret(secret, threshold=3, holders=(1, 2, 3))
    for bad in (
        lambda: split_secret(b"short", threshold=2, holders=(1, 2)),
        lambda: split_secret(secret, threshold=1, holders=(1, 2)),
        lambda: split_secret(secret, threshold=3, holders=(1, 2)),
        lambda: split_secret(secret, threshold=2, holders=(0, 1)),
        lambda: split_secret(secret, threshold=2, holders=(1, 1)),
    ):
        with pytest.raises(DropoutRecoveryError):
            bad()


@requires_cryptography
def test_round_without_dropout_reveals_the_full_sum() -> None:
    round_ = Round()
    roster = round_.share()
    assert roster.participants == PARTICIPANTS
    round_.submit(roster)
    round_.answer()
    aggregate = round_.coordinator.finalize()
    assert list(aggregate.values) == round_.expected(PARTICIPANTS)
    assert aggregate.recovered == ()


@requires_cryptography
@pytest.mark.parametrize(
    "dropped",
    [(PARTICIPANTS[2],), (PARTICIPANTS[0], PARTICIPANTS[4])],
)
def test_dropped_members_masks_are_recovered(dropped: tuple[str, ...]) -> None:
    round_ = Round()
    roster = round_.share()
    round_.submit(roster, *dropped)
    request = round_.answer()
    assert request.dropped == tuple(sorted(dropped))
    aggregate = round_.coordinator.finalize()
    survivors = tuple(name for name in PARTICIPANTS if name not in dropped)
    assert aggregate.survivors == survivors
    assert aggregate.recovered == tuple(sorted(dropped))
    assert list(aggregate.values) == round_.expected(survivors)
    assert round_.coordinator.state == "finalized"
    assert round_.coordinator.masked_updates == ()
    assert round_.coordinator._share_reveals == {}


@requires_cryptography
def test_silent_survivors_self_masks_are_reconstructed_from_shares() -> None:
    round_ = Round()
    roster = round_.share()
    round_.submit(roster, PARTICIPANTS[1])
    round_.answer(PARTICIPANTS[3])
    aggregate = round_.coordinator.finalize()
    survivors = tuple(name for name in PARTICIPANTS if name != PARTICIPANTS[1])
    assert list(aggregate.values) == round_.expected(survivors)


@requires_cryptography
def test_members_that_do_not_share_are_excluded_before_masking() -> None:
    round_ = Round()
    roster = round_.share(PARTICIPANTS[4])
    assert PARTICIPANTS[4] not in roster.participants
    excluded = round_.clients[PARTICIPANTS[4]]
    _reject(
        "roster_mismatch",
        lambda: excluded.mask(round_.inputs[PARTICIPANTS[4]], roster),
    )
    round_.submit(roster)
    round_.answer()
    aggregate = round_.coordinator.finalize()
    assert list(aggregate.values) == round_.expected(roster.participants)


@requires_cryptography
def test_quorum_failures_abort_without_revealing_survivors() -> None:
    round_ = Round()
    roster = round_.share()
    round_.submit(roster, *PARTICIPANTS[2:])
    _reject("quorum_not_reached", round_.coordinator.unmask_request)
    round_.coordinator.abort()
    assert round_.coordinator.masked_updates == ()
    _reject("round_aborted", round_.coordinator.finalize)

    second = Round()
    roster = second.share()
    second.submit(roster, PARTICIPANTS[0])
    second.answer(*PARTICIPANTS[2:])
    _reject("insufficient_shares", second.coordinator.finalize)
    assert second.coordinator.state == "unmasking"

    lonely = Round()
    sharing = lonely.advertise()
    for name, client in lonely.clients.items():
        sealed = client.share_secrets(sharing)
        if name in PARTICIPANTS[:2]:
            for share in sealed:
                lonely.coordinator.add_encrypted_share(share, sender=name)
    _reject("quorum_not_reached", lonely.coordinator.close_masking_roster)


@requires_cryptography
def test_threshold_must_exceed_half_the_sharing_roster() -> None:
    round_ = Round(_parameters(threshold=2))
    _reject("threshold_too_low", round_.advertise)
    roster = RecoveryRoster(
        parameters_digest=round_.parameters.digest,
        participants=PARTICIPANTS,
        masking_keys=tuple(
            round_.clients[name].advertisement.masking_key for name in PARTICIPANTS
        ),
        share_keys=tuple(
            round_.clients[name].share_advertisement.share_key for name in PARTICIPANTS
        ),
    )
    _reject(
        "threshold_too_low",
        lambda: round_.clients[PARTICIPANTS[0]].share_secrets(roster),
    )


@requires_cryptography
def test_clients_refuse_double_reveal_and_conflicting_requests() -> None:
    round_ = Round()
    roster = round_.share()
    round_.submit(roster, PARTICIPANTS[4])
    request = round_.coordinator.unmask_request()
    client = round_.clients[PARTICIPANTS[0]]
    answer = client.reveal_shares(request)
    assert client.reveal_shares(request) is answer
    owners = [owner for owner, _ in answer.self_mask_shares]
    assert owners == list(request.survivors)
    assert [owner for owner, _ in answer.masking_shares] == [PARTICIPANTS[4]]
    assert "shares" not in repr(answer).replace("RecoveryShareReveal", "")

    flipped = UnmaskRequest(
        parameters_digest=request.parameters_digest,
        roster_digest=request.roster_digest,
        survivors=(PARTICIPANTS[0], PARTICIPANTS[2], PARTICIPANTS[3]),
        dropped=(PARTICIPANTS[1], PARTICIPANTS[4]),
    )
    _reject("double_reveal", lambda: client.reveal_shares(flipped))
    reordered = UnmaskRequest(
        parameters_digest=request.parameters_digest,
        roster_digest="sha256:" + "e" * 64,
        survivors=request.survivors,
        dropped=request.dropped,
    )
    _reject("conflicting_request", lambda: client.reveal_shares(reordered))

    other = round_.clients[PARTICIPANTS[1]]
    _reject("not_a_survivor", lambda: other.reveal_shares(flipped))
    _reject("invalid_state", lambda: other.reveal(request))
    forged = RecoveryShareReveal(
        request_digest=request.digest,
        participant_id=PARTICIPANTS[1],
        self_mask_shares=answer.self_mask_shares,
        masking_shares=answer.masking_shares,
    )
    round_.coordinator.add_share_reveal(answer, sender=PARTICIPANTS[0])
    _reject(
        "duplicate_message",
        lambda: round_.coordinator.add_share_reveal(answer, sender=PARTICIPANTS[0]),
    )
    _reject(
        "sender_mismatch",
        lambda: round_.coordinator.add_share_reveal(forged, sender=PARTICIPANTS[2]),
    )
    both = (answer.self_mask_shares[0],)
    _reject(
        "double_reveal",
        lambda: RecoveryShareReveal(
            request_digest=request.digest,
            participant_id=PARTICIPANTS[1],
            self_mask_shares=both,
            masking_shares=both,
        ),
    )
    _reject(
        "invalid_state",
        lambda: round_.coordinator.add_reveal(
            SelfMaskReveal(
                request_digest=request.digest,
                participant_id=PARTICIPANTS[1],
                self_mask_seed=_seed("x").hex(),
            ),
            sender=PARTICIPANTS[1],
        ),
    )


@requires_cryptography
def test_late_updates_from_dropped_members_are_rejected() -> None:
    round_ = Round()
    roster = round_.share()
    round_.submit(roster, PARTICIPANTS[2])
    round_.coordinator.unmask_request()
    late = round_.clients[PARTICIPANTS[2]].mask(round_.inputs[PARTICIPANTS[2]], roster)
    _reject(
        "invalid_state",
        lambda: round_.coordinator.add_masked_update(late, sender=PARTICIPANTS[2]),
    )


@requires_cryptography
def test_inconsistent_shares_abort_the_round() -> None:
    round_ = Round()
    roster = round_.share()
    round_.submit(roster, PARTICIPANTS[4])
    request = round_.coordinator.unmask_request()
    for name in request.survivors:
        answer = round_.clients[name].reveal_shares(request)
        if name == PARTICIPANTS[0]:
            owner, share = answer.masking_shares[0]
            bad = format((int(share, 16) + 1) % SHAMIR_PRIME, "0132x")
            answer = RecoveryShareReveal(
                request_digest=answer.request_digest,
                participant_id=answer.participant_id,
                self_mask_shares=answer.self_mask_shares,
                masking_shares=((owner, bad),),
            )
        round_.coordinator.add_share_reveal(answer, sender=name)
    _reject("recovery_mismatch", round_.coordinator.finalize)
    assert round_.coordinator.state == "aborted"
    assert round_.coordinator.masked_updates == ()


@requires_cryptography
def test_encrypted_shares_are_bound_and_authenticated() -> None:
    round_ = Round()
    sharing = round_.advertise()
    sealed = {
        name: client.share_secrets(sharing) for name, client in round_.clients.items()
    }
    first, second = PARTICIPANTS[0], PARTICIPANTS[1]
    to_second = next(share for share in sealed[first] if share.recipient == second)
    assert "ciphertext" not in repr(to_second)
    receiver = round_.clients[second]

    tampered = EncryptedShare(
        parameters_digest=to_second.parameters_digest,
        roster_digest=to_second.roster_digest,
        sender=PARTICIPANTS[2],
        recipient=second,
        ciphertext=to_second.ciphertext,
    )
    _reject("share_decryption_failed", lambda: receiver.receive_shares([tampered]))
    misaddressed = next(share for share in sealed[first] if share.recipient != second)
    _reject("invalid_share", lambda: receiver.receive_shares([misaddressed]))
    receiver.receive_shares([to_second])
    _reject("duplicate_message", lambda: receiver.receive_shares([to_second]))
    _reject(
        "sender_mismatch",
        lambda: round_.coordinator.add_encrypted_share(to_second, sender=second),
    )
    round_.coordinator.add_encrypted_share(to_second, sender=first)
    _reject(
        "duplicate_message",
        lambda: round_.coordinator.add_encrypted_share(to_second, sender=first),
    )
    _reject("invalid_state", round_.coordinator.close_roster)
    _reject("invalid_state", lambda: round_.clients[first].share_secrets(sharing))

    incomplete = round_.coordinator
    for name, shares in sealed.items():
        for share in shares:
            if (share.sender, share.recipient) != (first, second):
                incomplete.add_encrypted_share(share, sender=name)
    roster = incomplete.close_masking_roster()
    lagging = round_.clients[PARTICIPANTS[3]]
    _reject(
        "sharing_incomplete",
        lambda: lagging.mask(round_.inputs[PARTICIPANTS[3]], roster),
    )


@requires_cryptography
def test_wire_formats_are_strict_and_value_free() -> None:
    round_ = Round()
    roster = round_.share()
    sharing = round_.coordinator.sharing_roster
    assert RecoveryRoster.from_json(sharing.to_json()) == sharing
    round_.submit(roster, PARTICIPANTS[4])
    request = round_.coordinator.unmask_request()
    answer = round_.clients[PARTICIPANTS[0]].reveal_shares(request)
    assert RecoveryShareReveal.from_json(answer.to_json()) == answer
    secrets_hex = [share for _, share in answer.self_mask_shares]
    for case in FORBIDDEN_FIELD_CASES:
        for kind, payload in (
            (RecoveryShareReveal, answer.to_dict()),
            (RecoveryRoster, sharing.to_dict()),
            (
                ShareKeyAdvertisement,
                round_.clients[PARTICIPANTS[1]].share_advertisement.to_dict(),
            ),
        ):
            _reject(
                "invalid_message",
                lambda kind=kind, payload=payload, case=case: kind.from_json(
                    json.dumps({**payload, case.field: case.value})
                ),
                values=tuple(secrets_hex),
            )
    out_of_field = answer.to_dict()
    out_of_field["masking_shares"] = [[PARTICIPANTS[4], "f" * 132]]
    _reject(
        "invalid_share",
        lambda: RecoveryShareReveal.from_json(json.dumps(out_of_field)),
        values=("f" * 132,),
    )


def test_errors_are_rooted_and_pickle_with_their_code() -> None:
    error = DropoutRecoveryError("double_reveal", "request would reveal")
    assert isinstance(error, SecureAggregationError)
    assert isinstance(error, ValueError) and isinstance(error, OpenMedError)
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is DropoutRecoveryError
    assert restored.code == "double_reveal"


def test_module_imports_without_cryptography_and_fails_closed() -> None:
    script = """
import importlib.abc
import sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'cryptography':
            raise ImportError('blocked for the test')

sys.meta_path.insert(0, Block())
import openmed.training.federated.dropout_recovery as recovery
assert 'cryptography' not in sys.modules
secret = bytes(range(32))
shares = recovery.split_secret(secret, threshold=2, holders=(1, 2, 3))
assert recovery.reconstruct_secret(shares, threshold=2) == secret
from openmed.training.federated.secure_shares import SecureAggregationParameters
parameters = SecureAggregationParameters(
    round_id='sha256:' + 'a' * 64,
    modulus_bits=32,
    vector_length=4,
    threshold=2,
    max_participants=3,
)
try:
    recovery.RecoverableSecureAggregationClient(parameters, 'rp-' + '1' * 32)
except recovery.SecureAggregationError as error:
    print(error.code)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONWARNINGS": "ignore"},
    )
    assert result.stdout.strip() == "cryptography_unavailable"


def test_module_exports_resolve() -> None:
    assert len(dropout_recovery.__all__) == len(set(dropout_recovery.__all__))
    for name in dropout_recovery.__all__:
        assert hasattr(dropout_recovery, name), name
