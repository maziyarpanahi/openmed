"""Offline tests for pairwise masked secure-aggregation shares.

Every client uses fixed synthetic seeds, so masked updates and aggregates are
reproducible. Inputs are synthetic ring residues; no real update, site or
participant is involved.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import random
import socket
import subprocess
import sys
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.federated import secure_shares
from openmed.training.federated.secure_shares import (
    SECURE_AGGREGATION_ERROR_CODES,
    MaskedUpdate,
    MaskingKeyAdvertisement,
    MaskingRoster,
    SecureAggregationClient,
    SecureAggregationCoordinator,
    SecureAggregationError,
    SecureAggregationParameters,
    SelfMaskReveal,
    UnmaskRequest,
    unmask_aggregate,
)
from tests.fixtures.federated_round_manifests import synthetic_round_manifest
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)
requires_cryptography = pytest.mark.skipif(
    find_spec("cryptography") is None,
    reason='requires the cryptography package from "openmed[federated]"',
)

ROOT = Path(__file__).resolve().parents[4]
ROUND = "sha256:" + hashlib.sha256(b"synthetic-secure-round").hexdigest()
PARTICIPANTS = tuple(f"rp-{index:032x}" for index in range(1, 6))
# Pins the masking format: X25519 + HKDF-SHA256 seeds, ChaCha20 masks,
# little-endian packing and the canonical encoding.
REFERENCE_MASKED_UPDATE_DIGEST = (
    "sha256:b23eeb7e78e4a8764ac49999983281b39d16adda537d8f0a393c1ee748cbda36"
)
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


def _parameters(**changes: object) -> SecureAggregationParameters:
    values: dict[str, object] = {
        "round_id": ROUND,
        "modulus_bits": 32,
        "vector_length": 8,
        "threshold": 3,
        "max_participants": 5,
    }
    values.update(changes)
    return SecureAggregationParameters(**values)


def _seed(label: str) -> bytes:
    return hashlib.sha256(f"synthetic-secure-seed/{label}".encode()).digest()


def _client(
    parameters: SecureAggregationParameters, participant: str
) -> SecureAggregationClient:
    return SecureAggregationClient(
        parameters,
        participant,
        masking_seed=_seed(f"{participant}/masking"),
        self_mask_seed=_seed(f"{participant}/self"),
    )


def _inputs(
    parameters: SecureAggregationParameters, participants: tuple[str, ...]
) -> dict[str, list[int]]:
    rng = random.Random(1234)
    return {
        participant: [
            rng.randrange(parameters.modulus) for _ in range(parameters.vector_length)
        ]
        for participant in participants
    }


def _sum(
    parameters: SecureAggregationParameters,
    inputs: dict[str, list[int]],
    participants: tuple[str, ...],
) -> list[int]:
    return [
        sum(inputs[participant][index] for participant in participants)
        % parameters.modulus
        for index in range(parameters.vector_length)
    ]


class Round:
    """A synthetic round with an honest coordinator and clients."""

    def __init__(
        self,
        parameters: SecureAggregationParameters | None = None,
        participants: tuple[str, ...] = PARTICIPANTS,
    ) -> None:
        self.parameters = parameters or _parameters()
        self.participants = participants
        self.clients = {name: _client(self.parameters, name) for name in participants}
        self.coordinator = SecureAggregationCoordinator(self.parameters)
        self.inputs = _inputs(self.parameters, participants)
        for name, client in self.clients.items():
            self.coordinator.add_advertisement(client.advertisement, sender=name)
        self.roster = self.coordinator.close_roster()
        self.updates: dict[str, MaskedUpdate] = {}

    def submit(self, *names: str) -> None:
        for name in names or self.participants:
            update = self.clients[name].mask(self.inputs[name], self.roster)
            wire = update.to_bytes()
            received = MaskedUpdate.from_bytes(wire, parameters=self.parameters)
            self.coordinator.add_masked_update(received, sender=name)
            self.updates[name] = update

    def reveal_all(self) -> UnmaskRequest:
        request = self.coordinator.unmask_request()
        for name in request.survivors:
            reveal = self.clients[name].reveal(request)
            self.coordinator.add_reveal(
                SelfMaskReveal.from_json(reveal.to_json()), sender=name
            )
        return request


def _reject(
    code: str, action: Callable[[], object], *, values: tuple[str, ...] = ()
) -> SecureAggregationError:
    with pytest.raises(SecureAggregationError) as caught:
        action()
    error = caught.value
    assert error.code == code
    assert error.code in SECURE_AGGREGATION_ERROR_CODES
    message = str(error)
    for value in (*values, *PARTICIPANTS, ROUND, *_MARKERS):
        assert value not in message
    return error


def test_parameters_declare_a_bounded_power_of_two_ring() -> None:
    parameters = _parameters()
    assert parameters.modulus == 2**32
    assert parameters.element_bytes == 4
    assert parameters.suite.value == "x25519-hkdf-sha256-chacha20"
    assert SecureAggregationParameters.from_json(parameters.to_json()) == parameters
    assert parameters.digest.startswith("sha256:")
    for change in (
        {"modulus_bits": 64},
        {"vector_length": 9},
        {"threshold": 4},
        {"max_participants": 6},
        {"round_id": "sha256:" + "f" * 64},
    ):
        assert _parameters(**change).digest != parameters.digest

    for change in (
        {"modulus_bits": 8},
        {"modulus_bits": 20},
        {"modulus_bits": 136},
        {"modulus_bits": True},
        {"vector_length": 0},
        {"threshold": 1},
        {"threshold": 6},
        {"max_participants": 1},
        {"round_id": "round-1"},
        {"suite": "custom-prg"},
    ):
        _reject("invalid_parameters", lambda change=change: _parameters(**change))
    for case in FORBIDDEN_FIELD_CASES:
        _reject(
            "invalid_parameters",
            lambda case=case: SecureAggregationParameters.from_dict(
                {**parameters.to_dict(), case.field: case.value}
            ),
        )
    _reject(
        "invalid_json",
        lambda: SecureAggregationParameters.from_json(
            parameters.to_json().replace('"threshold": 3', '"threshold": 3.0')
        ),
    )


def test_parameters_derive_from_a_verified_round_manifest() -> None:
    manifest = synthetic_round_manifest()
    parameters = SecureAggregationParameters.from_round_manifest(
        manifest, modulus_bits=64
    )
    assert parameters.round_id == manifest.digest
    assert parameters.vector_length == 128
    assert parameters.threshold == manifest.cohort.minimum_participants
    assert parameters.max_participants == manifest.cohort.maximum_participants
    stricter = SecureAggregationParameters.from_round_manifest(
        manifest, modulus_bits=64, threshold=26
    )
    assert stricter.threshold == 26
    _reject(
        "invalid_parameters",
        lambda: SecureAggregationParameters.from_round_manifest(
            manifest, modulus_bits=64, threshold=9
        ),
    )


@requires_cryptography
@pytest.mark.parametrize("modulus_bits", [16, 24, 32, 64, 128])
def test_aggregate_equals_the_modular_sum_of_inputs(modulus_bits: int) -> None:
    round_ = Round(_parameters(modulus_bits=modulus_bits))
    round_.submit()
    round_.reveal_all()
    aggregate = round_.coordinator.finalize()

    assert list(aggregate.values) == _sum(
        round_.parameters, round_.inputs, PARTICIPANTS
    )
    assert aggregate.survivors == PARTICIPANTS
    assert aggregate.recovered == ()
    assert aggregate.contributor_count == len(PARTICIPANTS)
    assert aggregate.modulus_bits == modulus_bits
    assert "values" not in repr(aggregate)


@requires_cryptography
def test_masked_updates_hide_inputs_and_are_deterministic() -> None:
    first, second = Round(), Round()
    first.submit()
    second.submit()
    for name in PARTICIPANTS:
        update = first.updates[name]
        assert list(update.values) != first.inputs[name]
        assert update.to_bytes() == second.updates[name].to_bytes()
        assert update.digest == second.updates[name].digest
        assert "values" not in repr(update)
    assert first.updates[PARTICIPANTS[0]].digest == REFERENCE_MASKED_UPDATE_DIGEST

    # Equal inputs still produce unrelated masked vectors.
    same = Round()
    for name in PARTICIPANTS:
        same.inputs[name] = [7] * same.parameters.vector_length
    same.submit()
    vectors = {same.updates[name].values for name in PARTICIPANTS}
    assert len(vectors) == len(PARTICIPANTS)

    # Summing masked updates without the self-mask seeds reveals nothing.
    modulus = first.parameters.modulus
    raw_sum = [
        sum(first.updates[name].values[index] for name in PARTICIPANTS) % modulus
        for index in range(first.parameters.vector_length)
    ]
    assert raw_sum != _sum(first.parameters, first.inputs, PARTICIPANTS)


@requires_cryptography
def test_aggregate_is_revealed_only_at_quorum() -> None:
    parameters = _parameters(threshold=3)
    coordinator = SecureAggregationCoordinator(parameters)
    for name in PARTICIPANTS[:2]:
        coordinator.add_advertisement(
            _client(parameters, name).advertisement, sender=name
        )
    _reject("quorum_not_reached", coordinator.close_roster)

    round_ = Round(parameters)
    round_.submit(*PARTICIPANTS[:2])
    _reject("quorum_not_reached", round_.coordinator.unmask_request)

    round_.submit(PARTICIPANTS[2])
    request = round_.coordinator.unmask_request()
    assert request.survivors == PARTICIPANTS[:3]
    assert request.dropped == PARTICIPANTS[3:]
    _reject(
        "dropout_recovery_required",
        lambda: round_.clients[PARTICIPANTS[0]].reveal(request),
    )
    _reject("dropout_recovery_required", round_.coordinator.finalize)

    small = UnmaskRequest(
        parameters_digest=parameters.digest,
        roster_digest=round_.roster.digest,
        survivors=PARTICIPANTS[:2],
        dropped=PARTICIPANTS[2:],
    )
    _reject("quorum_not_reached", lambda: round_.clients[PARTICIPANTS[0]].reveal(small))

    round_.coordinator.abort()
    assert round_.coordinator.state == "aborted"
    assert round_.coordinator.masked_updates == ()
    _reject("round_aborted", round_.coordinator.finalize)


@requires_cryptography
def test_survivors_reveal_only_for_a_request_that_keeps_them() -> None:
    round_ = Round()
    round_.submit()
    client = round_.clients[PARTICIPANTS[0]]
    _reject(
        "invalid_state",
        lambda: client.mask(round_.inputs[PARTICIPANTS[0]], round_.roster),
    )

    excluded = UnmaskRequest(
        parameters_digest=round_.parameters.digest,
        roster_digest=round_.roster.digest,
        survivors=PARTICIPANTS[1:],
        dropped=PARTICIPANTS[:1],
    )
    _reject("not_a_survivor", lambda: client.reveal(excluded))
    partial = UnmaskRequest(
        parameters_digest=round_.parameters.digest,
        roster_digest=round_.roster.digest,
        survivors=PARTICIPANTS[:3],
        dropped=(),
    )
    _reject("request_mismatch", lambda: client.reveal(partial))
    other_roster = UnmaskRequest(
        parameters_digest=round_.parameters.digest,
        roster_digest="sha256:" + "e" * 64,
        survivors=PARTICIPANTS,
        dropped=(),
    )
    _reject("roster_mismatch", lambda: client.reveal(other_roster))

    request = round_.coordinator.unmask_request()
    assert round_.coordinator.unmask_request() == request
    reveal = client.reveal(request)
    assert "self_mask_seed" not in repr(reveal)
    _reject("material_erased", lambda: client.reveal(request))
    assert client._self_mask is None and client._masking_seed is None

    fresh = _client(round_.parameters, "rp-" + "9" * 32)
    _reject("invalid_state", lambda: fresh.reveal(request))
    fresh.erase()
    assert fresh.erased
    _reject("material_erased", lambda: fresh.mask([0] * 8, round_.roster))


@requires_cryptography
def test_coordinator_binds_messages_to_authenticated_senders_and_roster() -> None:
    parameters = _parameters()
    coordinator = SecureAggregationCoordinator(parameters)
    first = _client(parameters, PARTICIPANTS[0])
    _reject(
        "sender_mismatch",
        lambda: coordinator.add_advertisement(
            first.advertisement, sender=PARTICIPANTS[1]
        ),
    )
    coordinator.add_advertisement(first.advertisement, sender=PARTICIPANTS[0])
    _reject(
        "duplicate_participant",
        lambda: coordinator.add_advertisement(
            first.advertisement, sender=PARTICIPANTS[0]
        ),
    )
    copied_key = MaskingKeyAdvertisement(
        parameters_digest=parameters.digest,
        participant_id=PARTICIPANTS[1],
        masking_key=first.advertisement.masking_key,
    )
    _reject(
        "duplicate_key",
        lambda: coordinator.add_advertisement(copied_key, sender=PARTICIPANTS[1]),
    )
    other = _client(_parameters(vector_length=9), PARTICIPANTS[1])
    _reject(
        "parameters_mismatch",
        lambda: coordinator.add_advertisement(
            other.advertisement, sender=PARTICIPANTS[1]
        ),
    )
    for name in PARTICIPANTS[1:]:
        coordinator.add_advertisement(
            _client(parameters, name).advertisement, sender=name
        )
    late = _client(parameters, "rp-" + "8" * 32)
    _reject(
        "too_many_participants",
        lambda: coordinator.add_advertisement(
            late.advertisement, sender="rp-" + "8" * 32
        ),
    )

    round_ = Round()
    alien = Round(participants=PARTICIPANTS[:3] + ("rp-" + "7" * 32,))
    alien.submit()
    stranger = alien.updates["rp-" + "7" * 32]
    _reject(
        "roster_mismatch",
        lambda: round_.coordinator.add_masked_update(
            stranger, sender=stranger.participant_id
        ),
    )
    update = round_.clients[PARTICIPANTS[0]].mask(
        round_.inputs[PARTICIPANTS[0]], round_.roster
    )
    _reject(
        "sender_mismatch",
        lambda: round_.coordinator.add_masked_update(update, sender=PARTICIPANTS[1]),
    )
    round_.coordinator.add_masked_update(update, sender=PARTICIPANTS[0])
    _reject(
        "duplicate_message",
        lambda: round_.coordinator.add_masked_update(update, sender=PARTICIPANTS[0]),
    )
    _reject(
        "roster_closed",
        lambda: round_.coordinator.add_advertisement(
            late.advertisement, sender="rp-" + "8" * 32
        ),
    )
    _reject(
        "roster_mismatch",
        lambda: _client(round_.parameters, "rp-" + "6" * 32).mask(
            [0] * 8, round_.roster
        ),
    )
    swapped = MaskingRoster(
        parameters_digest=round_.roster.parameters_digest,
        participants=round_.roster.participants,
        masking_keys=round_.roster.masking_keys[1:] + round_.roster.masking_keys[:1],
    )
    _reject(
        "roster_mismatch",
        lambda: round_.clients[PARTICIPANTS[1]].mask([0] * 8, swapped),
    )


@requires_cryptography
def test_reveals_must_match_commitments_and_the_request() -> None:
    round_ = Round()
    round_.submit()
    request = round_.coordinator.unmask_request()
    name = PARTICIPANTS[0]
    forged = SelfMaskReveal(
        request_digest=request.digest,
        participant_id=name,
        self_mask_seed=_seed("forged").hex(),
    )
    _reject(
        "reveal_mismatch", lambda: round_.coordinator.add_reveal(forged, sender=name)
    )
    stale = SelfMaskReveal(
        request_digest="sha256:" + "d" * 64,
        participant_id=name,
        self_mask_seed=_seed("forged").hex(),
    )
    _reject(
        "request_mismatch", lambda: round_.coordinator.add_reveal(stale, sender=name)
    )
    reveal = round_.clients[name].reveal(request)
    _reject(
        "sender_mismatch",
        lambda: round_.coordinator.add_reveal(reveal, sender=PARTICIPANTS[1]),
    )
    round_.coordinator.add_reveal(reveal, sender=name)
    _reject(
        "duplicate_message", lambda: round_.coordinator.add_reveal(reveal, sender=name)
    )
    _reject("reveal_mismatch", round_.coordinator.finalize)
    assert round_.coordinator.state == "unmasking"


@requires_cryptography
def test_finalisation_erases_received_material() -> None:
    round_ = Round()
    round_.submit()
    round_.reveal_all()
    round_.coordinator.finalize()
    assert round_.coordinator.state == "finalized"
    assert round_.coordinator.masked_updates == ()
    assert round_.coordinator._seeds == {}
    _reject("round_finalized", round_.coordinator.finalize)
    _reject("round_finalized", round_.coordinator.unmask_request)
    for client in round_.clients.values():
        assert client._masking_seed is None and client._self_mask is None
        assert "revealed" in repr(client)
        with pytest.raises(TypeError):
            pickle.dumps(client)
        with pytest.raises(TypeError):
            copy.deepcopy(client)


@requires_cryptography
def test_recovered_masking_seeds_cancel_a_dropped_members_masks() -> None:
    round_ = Round()
    dropped = PARTICIPANTS[2]
    survivors = tuple(name for name in PARTICIPANTS if name != dropped)
    round_.submit(*survivors)
    self_seeds = {name: _seed(f"{name}/self") for name in survivors}
    aggregate = unmask_aggregate(
        round_.parameters,
        round_.roster,
        round_.coordinator.masked_updates,
        self_mask_seeds=self_seeds,
        dropped_masking_seeds={dropped: _seed(f"{dropped}/masking")},
    )
    assert list(aggregate.values) == _sum(round_.parameters, round_.inputs, survivors)
    assert aggregate.recovered == (dropped,)
    assert aggregate.survivors == survivors

    _reject(
        "dropout_recovery_required",
        lambda: unmask_aggregate(
            round_.parameters,
            round_.roster,
            round_.coordinator.masked_updates,
            self_mask_seeds=self_seeds,
        ),
    )
    _reject(
        "recovery_mismatch",
        lambda: unmask_aggregate(
            round_.parameters,
            round_.roster,
            round_.coordinator.masked_updates,
            self_mask_seeds=self_seeds,
            dropped_masking_seeds={dropped: _seed("wrong")},
        ),
    )
    _reject(
        "reveal_mismatch",
        lambda: unmask_aggregate(
            round_.parameters,
            round_.roster,
            round_.coordinator.masked_updates,
            self_mask_seeds={**self_seeds, survivors[0]: _seed("wrong")},
            dropped_masking_seeds={dropped: _seed(f"{dropped}/masking")},
        ),
    )


@requires_cryptography
def test_wire_formats_are_canonical_and_strict() -> None:
    round_ = Round()
    round_.submit(PARTICIPANTS[0])
    update = round_.updates[PARTICIPANTS[0]]
    wire = update.to_bytes()
    parameters = round_.parameters
    assert MaskedUpdate.from_bytes(wire, parameters=parameters) == update

    spaced = wire.replace(b'{"modulus_bits"', b'{ "modulus_bits"')
    _reject(
        "invalid_message",
        lambda: MaskedUpdate.from_bytes(spaced, parameters=parameters),
    )
    decoded = json.loads(wire)
    for case in FORBIDDEN_FIELD_CASES:
        injected = json.dumps({**decoded, case.field: case.value}).encode("ascii")
        _reject(
            "invalid_message",
            lambda injected=injected: MaskedUpdate.from_bytes(
                injected, parameters=parameters
            ),
        )
    short = json.dumps({**decoded, "values": decoded["values"][:-8]}).encode()
    _reject(
        "invalid_message",
        lambda: MaskedUpdate.from_bytes(
            json.dumps(
                json.loads(short), sort_keys=True, separators=(",", ":")
            ).encode(),
            parameters=parameters,
        ),
    )
    _reject(
        "parameters_mismatch",
        lambda: MaskedUpdate.from_bytes(wire, parameters=_parameters(vector_length=9)),
    )
    _reject(
        "invalid_json",
        lambda: MaskedUpdate.from_bytes(
            wire.replace(b'"modulus_bits":32', b'"modulus_bits":32.0'),
            parameters=parameters,
        ),
    )
    assert MaskingRoster.from_json(round_.roster.to_json()) == round_.roster
    request = UnmaskRequest(
        parameters_digest=parameters.digest,
        roster_digest=round_.roster.digest,
        survivors=PARTICIPANTS,
        dropped=(),
    )
    assert UnmaskRequest.from_json(request.to_json()) == request
    advertisement = round_.clients[PARTICIPANTS[1]].advertisement
    assert MaskingKeyAdvertisement.from_json(advertisement.to_json()) == advertisement
    _reject(
        "invalid_message",
        lambda: UnmaskRequest(
            parameters_digest=parameters.digest,
            roster_digest=round_.roster.digest,
            survivors=PARTICIPANTS[1:],
            dropped=PARTICIPANTS[:2],
        ),
    )
    _reject(
        "invalid_message",
        lambda: MaskingRoster(
            parameters_digest=parameters.digest,
            participants=tuple(reversed(PARTICIPANTS)),
            masking_keys=round_.roster.masking_keys,
        ),
    )


@requires_cryptography
def test_updates_must_be_vectors_of_ring_residues() -> None:
    parameters = _parameters(modulus_bits=16, vector_length=3)
    roster_round = Round(parameters)
    client = roster_round.clients[PARTICIPANTS[0]]
    secret_value = 54_321
    for bad in (
        [1, 2],
        [1, 2, 3, 4],
        [1, 2, 2**16],
        [1, -1, 3],
        [1, True, 3],
        [1, 2.0, 3],
        "abc",
        {1: 1},
    ):
        _reject(
            "invalid_update",
            lambda bad=bad: client.mask(bad, roster_round.roster),
            values=(str(secret_value),),
        )

    class ArrayLike:
        def tolist(self) -> list[int]:
            return [secret_value, 0, 1]

    update = client.mask(ArrayLike(), roster_round.roster)
    assert len(update.values) == 3


@requires_cryptography
def test_secure_aggregation_opens_no_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    round_ = Round()
    round_.submit()
    round_.reveal_all()
    assert round_.coordinator.finalize().contributor_count == len(PARTICIPANTS)


def test_errors_are_rooted_value_errors_that_pickle_with_their_code() -> None:
    error = SecureAggregationError("quorum_not_reached", "fewer updates")
    assert isinstance(error, ValueError) and isinstance(error, OpenMedError)
    restored = pickle.loads(pickle.dumps(error))
    assert restored.code == "quorum_not_reached" and str(restored) == str(error)


def test_module_imports_without_cryptography_and_fails_closed() -> None:
    script = """
import importlib.abc
import sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'cryptography':
            raise ImportError('blocked for the test')

sys.meta_path.insert(0, Block())
import openmed.training.federated.secure_shares as shares
assert 'cryptography' not in sys.modules
parameters = shares.SecureAggregationParameters(
    round_id='sha256:' + 'a' * 64,
    modulus_bits=32,
    vector_length=4,
    threshold=2,
    max_participants=3,
)
try:
    shares.SecureAggregationClient(parameters, 'rp-' + '1' * 32)
except shares.SecureAggregationError as error:
    print(error.code)
    print(error)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONWARNINGS": "ignore"},
    )
    code, message = result.stdout.strip().splitlines()
    assert code == "cryptography_unavailable"
    assert "openmed[federated]" in message


def test_module_exports_resolve() -> None:
    assert len(secure_shares.__all__) == len(set(secure_shares.__all__))
    for name in secure_shares.__all__:
        assert hasattr(secure_shares, name), name
