"""Offline tests for federated aggregate commitments and receipts.

Most tests build synthetic rosters, digests and aggregates directly, so they
need only ``hashlib``. One test runs a real secure-aggregation round.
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
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.federated import aggregate_commitment
from openmed.training.federated.aggregate_commitment import (
    AGGREGATE_COMMITMENT_ERROR_CODES,
    AggregateCommitment,
    AggregateCommitmentError,
    AggregateCommitmentTree,
    AggregateExclusionReceipt,
    AggregateInclusionReceipt,
    MerkleLeafProof,
    accepted_update_digests,
    blinded_participant_key,
    verify_aggregate_commitment,
    verify_exclusion_receipt,
    verify_inclusion_receipt,
)
from openmed.training.federated.secure_shares import (
    MaskingRoster,
    SecureAggregate,
    SecureAggregationClient,
    SecureAggregationCoordinator,
    SecureAggregationParameters,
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
ROUND = "sha256:" + hashlib.sha256(b"synthetic-commitment-round").hexdigest()
PARTICIPANTS = tuple(f"rp-{index:032x}" for index in range(1, 10))
PARAMETERS = SecureAggregationParameters(
    round_id=ROUND,
    modulus_bits=32,
    vector_length=4,
    threshold=3,
    max_participants=len(PARTICIPANTS),
)
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


def _hex(label: str) -> str:
    return hashlib.sha256(f"synthetic-commitment/{label}".encode()).hexdigest()


ROSTER = MaskingRoster(
    parameters_digest=PARAMETERS.digest,
    participants=PARTICIPANTS,
    masking_keys=tuple(_hex(f"key/{name}") for name in PARTICIPANTS),
)
DIGESTS = {name: "sha256:" + _hex(f"update/{name}") for name in PARTICIPANTS}


def _key(name: str) -> str:
    """Reference blinded key: SHA-256 over the domain, roster digest and name."""

    material = f"{ROSTER.digest}\0{name}".encode("ascii")
    return hashlib.sha256(
        b"openmed.training.federated.commitment_key.v1\0" + material
    ).hexdigest()


BY_KEY = sorted(PARTICIPANTS, key=_key)


def _aggregate(survivors: tuple[str, ...]) -> SecureAggregate:
    survivors = tuple(sorted(survivors))
    return SecureAggregate(
        parameters_digest=PARAMETERS.digest,
        roster_digest=ROSTER.digest,
        survivors=survivors,
        recovered=tuple(sorted(set(PARTICIPANTS) - set(survivors))),
        modulus_bits=32,
        values=(1, 2, 3, 4),
    )


def _tree(excluded: tuple[str, ...] = ()) -> AggregateCommitmentTree:
    survivors = tuple(name for name in PARTICIPANTS if name not in excluded)
    return AggregateCommitmentTree.build(
        parameters=PARAMETERS,
        roster=ROSTER,
        accepted={name: DIGESTS[name] for name in survivors},
        aggregate=_aggregate(survivors),
    )


def _reject(
    code: str, action: Callable[[], object], *, values: tuple[str, ...] = ()
) -> AggregateCommitmentError:
    with pytest.raises(AggregateCommitmentError) as caught:
        action()
    error = caught.value
    assert error.code == code
    assert error.code in AGGREGATE_COMMITMENT_ERROR_CODES
    message = str(error)
    for value in (*values, *PARTICIPANTS, *DIGESTS.values(), *_MARKERS):
        assert value not in message
    return error


def test_merkle_paths_verify_for_every_size_and_index() -> None:
    leaves_all = [hashlib.sha256(bytes([index])).digest() for index in range(20)]
    for size in range(1, 21):
        leaves = leaves_all[:size]
        root = aggregate_commitment._root(leaves)
        for index in range(size):
            path = aggregate_commitment._path(index, leaves)
            assert aggregate_commitment._verify_path(
                index, size, leaves[index], path, root
            )
            assert not aggregate_commitment._verify_path(
                index, index, leaves[index], path, root
            )
            assert not aggregate_commitment._verify_path(
                index, size, leaves[index], [*path, bytes(32)], root
            )
            if size > 1:
                other = (index + 1) % size
                assert not aggregate_commitment._verify_path(
                    other, size, leaves[index], path, root
                )
                tampered = [bytes(32)] + path[1:]
                assert not aggregate_commitment._verify_path(
                    index, size, leaves[index], tampered, root
                )
    node = aggregate_commitment._node_hash
    first, second, third = leaves_all[:3]
    assert aggregate_commitment._root([first]) == first
    assert aggregate_commitment._root([first, second]) == node(first, second)
    assert aggregate_commitment._root([first, second, third]) == node(
        node(first, second), third
    )


def test_blinded_keys_match_the_reference_derivation() -> None:
    for name in PARTICIPANTS:
        assert blinded_participant_key(name, roster_digest=ROSTER.digest) == _key(name)
    other = replace(ROSTER, masking_keys=ROSTER.masking_keys[::-1])
    assert blinded_participant_key(PARTICIPANTS[0], roster_digest=other.digest) != _key(
        PARTICIPANTS[0]
    )
    _reject(
        "unknown_participant",
        lambda: blinded_participant_key("Site One", roster_digest=ROSTER.digest),
    )


def test_commitment_binds_parameters_roster_aggregate_and_leaves() -> None:
    excluded = (PARTICIPANTS[3], PARTICIPANTS[6])
    tree = _tree(excluded)
    commitment = tree.commitment
    assert commitment.parameters_digest == PARAMETERS.digest
    assert commitment.roster_digest == ROSTER.digest
    assert commitment.accepted_count == len(PARTICIPANTS) - 2
    assert commitment.excluded_count == 2
    assert (
        commitment.aggregate_digest
        == _aggregate(
            tuple(name for name in PARTICIPANTS if name not in excluded)
        ).digest
    )
    assert AggregateCommitment.from_json(commitment.to_json()) == commitment
    assert _tree(excluded).commitment.digest == commitment.digest
    assert _tree().commitment.merkle_root != commitment.merkle_root

    for change in (
        {"aggregate_digest": "sha256:" + "0" * 64},
        {"roster_size": commitment.roster_size + 1},
        {"merkle_root": "sha256:" + "1" * 64},
    ):
        assert replace(commitment, **change).digest != commitment.digest
    for change in (
        {"accepted_count": commitment.roster_size + 1},
        {"accepted_count": 0},
        {"merkle_root": "root"},
    ):
        _reject(
            "invalid_commitment",
            lambda change=change: replace(commitment, **change),
        )


def test_inclusion_receipts_verify_only_the_participants_own_leaf() -> None:
    excluded = (PARTICIPANTS[0],)
    tree = _tree(excluded)
    commitment = tree.commitment
    for name in PARTICIPANTS[1:]:
        receipt = AggregateInclusionReceipt.from_json(
            tree.inclusion_receipt(name).to_json()
        )
        verify_inclusion_receipt(
            receipt,
            commitment=commitment,
            participant_id=name,
            update_digest=DIGESTS[name],
        )
    name = PARTICIPANTS[1]
    receipt = tree.inclusion_receipt(name)
    _reject(
        "leaf_mismatch",
        lambda: verify_inclusion_receipt(
            receipt,
            commitment=commitment,
            participant_id=name,
            update_digest=DIGESTS[PARTICIPANTS[2]],
        ),
    )
    _reject(
        "leaf_mismatch",
        lambda: verify_inclusion_receipt(
            receipt,
            commitment=commitment,
            participant_id=PARTICIPANTS[2],
            update_digest=DIGESTS[name],
        ),
    )
    broken = replace(
        receipt,
        leaf=replace(receipt.leaf, path=("0" * 64,) + receipt.leaf.path[1:]),
    )
    _reject(
        "invalid_proof",
        lambda: verify_inclusion_receipt(
            broken,
            commitment=commitment,
            participant_id=name,
            update_digest=DIGESTS[name],
        ),
    )
    moved = replace(receipt, leaf=replace(receipt.leaf, index=receipt.leaf.index ^ 1))
    _reject(
        "invalid_proof",
        lambda: verify_inclusion_receipt(
            moved,
            commitment=commitment,
            participant_id=name,
            update_digest=DIGESTS[name],
        ),
    )
    _reject(
        "commitment_mismatch",
        lambda: verify_inclusion_receipt(
            receipt,
            commitment=_tree().commitment,
            participant_id=name,
            update_digest=DIGESTS[name],
        ),
    )
    _reject("participant_not_included", lambda: tree.inclusion_receipt(excluded[0]))


@pytest.mark.parametrize("position", ["first", "middle", "last"])
def test_exclusion_receipts_prove_a_missing_leaf(position: str) -> None:
    excluded = {
        "first": BY_KEY[0],
        "middle": BY_KEY[len(BY_KEY) // 2],
        "last": BY_KEY[-1],
    }[position]
    tree = _tree((excluded,))
    commitment = tree.commitment
    receipt = AggregateExclusionReceipt.from_json(
        tree.exclusion_receipt(excluded).to_json()
    )
    assert (receipt.left is None) == (position == "first")
    assert (receipt.right is None) == (position == "last")
    verify_exclusion_receipt(receipt, commitment=commitment, participant_id=excluded)

    other = next(name for name in PARTICIPANTS if name != excluded)
    _reject(
        "leaf_mismatch",
        lambda: verify_exclusion_receipt(
            receipt, commitment=commitment, participant_id=other
        ),
    )
    _reject("participant_included", lambda: tree.exclusion_receipt(other))


def test_forged_exclusion_receipts_fail() -> None:
    target = BY_KEY[4]
    tree = _tree((target,))
    commitment = tree.commitment
    honest = tree.exclusion_receipt(target)
    assert honest.left is not None and honest.right is not None

    far = tree.inclusion_receipt(BY_KEY[7]).leaf
    gap = replace(honest, right=far)
    _reject(
        "invalid_proof",
        lambda: verify_exclusion_receipt(
            gap, commitment=commitment, participant_id=target
        ),
    )
    wrong_side = replace(honest, left=honest.right, right=honest.left)
    _reject(
        "invalid_proof",
        lambda: verify_exclusion_receipt(
            wrong_side, commitment=commitment, participant_id=target
        ),
    )
    one_sided = replace(honest, right=None)
    _reject(
        "invalid_proof",
        lambda: verify_exclusion_receipt(
            one_sided, commitment=commitment, participant_id=target
        ),
    )
    tampered = replace(
        honest, left=replace(honest.left, update_digest="sha256:" + "2" * 64)
    )
    _reject(
        "invalid_proof",
        lambda: verify_exclusion_receipt(
            tampered, commitment=commitment, participant_id=target
        ),
    )
    # A member with an accepted leaf cannot be shown as excluded.
    included = BY_KEY[2]
    left = tree.inclusion_receipt(BY_KEY[1]).leaf
    right = tree.inclusion_receipt(BY_KEY[2]).leaf
    claim = AggregateExclusionReceipt(
        commitment_digest=commitment.digest,
        key=_key(included),
        left=left,
        right=right,
    )
    _reject(
        "invalid_proof",
        lambda: verify_exclusion_receipt(
            claim, commitment=commitment, participant_id=included
        ),
    )


def test_auditors_recompute_the_whole_commitment() -> None:
    excluded = (PARTICIPANTS[5],)
    survivors = tuple(name for name in PARTICIPANTS if name not in excluded)
    accepted = {name: DIGESTS[name] for name in survivors}
    commitment = _tree(excluded).commitment
    verify_aggregate_commitment(
        commitment,
        parameters=PARAMETERS,
        roster=ROSTER,
        accepted=accepted,
        aggregate=_aggregate(survivors),
    )
    swapped = {**accepted, survivors[0]: "sha256:" + "3" * 64}
    _reject(
        "commitment_mismatch",
        lambda: verify_aggregate_commitment(
            commitment,
            parameters=PARAMETERS,
            roster=ROSTER,
            accepted=swapped,
            aggregate=_aggregate(survivors),
        ),
    )
    _reject(
        "aggregate_mismatch",
        lambda: AggregateCommitmentTree.build(
            parameters=PARAMETERS,
            roster=ROSTER,
            accepted=accepted,
            aggregate=_aggregate(PARTICIPANTS),
        ),
    )
    _reject(
        "unknown_participant",
        lambda: AggregateCommitmentTree.build(
            parameters=PARAMETERS,
            roster=ROSTER,
            accepted={**accepted, "rp-" + "f" * 32: DIGESTS[survivors[0]]},
            aggregate=_aggregate(survivors),
        ),
    )
    other_roster = replace(ROSTER, masking_keys=ROSTER.masking_keys[::-1])
    _reject(
        "roster_mismatch",
        lambda: AggregateCommitmentTree.build(
            parameters=PARAMETERS,
            roster=other_roster,
            accepted=accepted,
            aggregate=_aggregate(survivors),
        ),
    )
    other_parameters = replace(PARAMETERS, vector_length=5)
    _reject(
        "parameters_mismatch",
        lambda: AggregateCommitmentTree.build(
            parameters=other_parameters,
            roster=ROSTER,
            accepted=accepted,
            aggregate=_aggregate(survivors),
        ),
    )


def test_receipts_and_commitments_are_value_free() -> None:
    excluded = (BY_KEY[3],)
    tree = _tree(excluded)
    documents = [
        tree.commitment.to_json(),
        tree.inclusion_receipt(BY_KEY[0]).to_json(),
        tree.exclusion_receipt(excluded[0]).to_json(),
    ]
    for document in documents:
        for name in PARTICIPANTS:
            assert name not in document
            assert name[3:] not in document
        for marker in _MARKERS:
            assert marker not in document

    inclusion = tree.inclusion_receipt(BY_KEY[0]).to_dict()
    exclusion = tree.exclusion_receipt(excluded[0]).to_dict()
    commitment = tree.commitment.to_dict()
    for case in FORBIDDEN_FIELD_CASES:
        for kind, payload, code in (
            (AggregateInclusionReceipt, inclusion, "invalid_receipt"),
            (AggregateExclusionReceipt, exclusion, "invalid_receipt"),
            (AggregateCommitment, commitment, "invalid_commitment"),
        ):
            _reject(
                code,
                lambda kind=kind, payload=payload, case=case: kind.from_json(
                    json.dumps({**payload, case.field: case.value})
                ),
            )
        leaf = {**inclusion["leaf"], case.field: case.value}
        _reject(
            "invalid_receipt",
            lambda leaf=leaf: MerkleLeafProof.from_dict(leaf),
        )
    _reject(
        "invalid_json",
        lambda: AggregateCommitment.from_json(
            json.dumps({**commitment, "roster_size": 9.0})
        ),
    )
    _reject(
        "duplicate_participant",
        lambda: accepted_update_digests([_dummy_update(), _dummy_update()]),
    )


def _dummy_update():
    from openmed.training.federated.secure_shares import MaskedUpdate

    return MaskedUpdate(
        parameters_digest=PARAMETERS.digest,
        roster_digest=ROSTER.digest,
        participant_id=PARTICIPANTS[0],
        self_mask_commitment="sha256:" + "4" * 64,
        modulus_bits=32,
        values=(0, 1, 2, 3),
    )


@requires_cryptography
def test_a_real_secure_aggregate_round_commits_and_issues_receipts() -> None:
    parameters = SecureAggregationParameters(
        round_id=ROUND,
        modulus_bits=32,
        vector_length=4,
        threshold=3,
        max_participants=5,
    )
    names = PARTICIPANTS[:4]
    clients = {
        name: SecureAggregationClient(
            parameters,
            name,
            masking_seed=hashlib.sha256(f"{name}/m".encode()).digest(),
            self_mask_seed=hashlib.sha256(f"{name}/s".encode()).digest(),
        )
        for name in names
    }
    coordinator = SecureAggregationCoordinator(parameters)
    for name, client in clients.items():
        coordinator.add_advertisement(client.advertisement, sender=name)
    roster = coordinator.close_roster()
    rng = random.Random(5)
    sent = {}
    for name, client in clients.items():
        update = client.mask([rng.randrange(2**32) for _ in range(4)], roster)
        sent[name] = update.digest
        coordinator.add_masked_update(update, sender=name)
    request = coordinator.unmask_request()
    for name, client in clients.items():
        coordinator.add_reveal(client.reveal(request), sender=name)
    accepted = accepted_update_digests(coordinator.masked_updates)
    aggregate = coordinator.finalize()
    assert accepted == sent

    tree = AggregateCommitmentTree.build(
        parameters=parameters, roster=roster, accepted=accepted, aggregate=aggregate
    )
    for name in names:
        verify_inclusion_receipt(
            tree.inclusion_receipt(name),
            commitment=tree.commitment,
            participant_id=name,
            update_digest=sent[name],
        )
    verify_aggregate_commitment(
        tree.commitment,
        parameters=parameters,
        roster=roster,
        accepted=accepted,
        aggregate=aggregate,
    )


def test_errors_are_rooted_and_pickle_with_their_code() -> None:
    error = AggregateCommitmentError("invalid_proof", "audit path")
    assert isinstance(error, ValueError) and isinstance(error, OpenMedError)
    restored = pickle.loads(pickle.dumps(error))
    assert restored.code == "invalid_proof" and str(restored) == str(error)


def test_commitments_need_no_cryptography_package() -> None:
    script = """
import importlib.abc
import sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'cryptography':
            raise ImportError('blocked for the test')

sys.meta_path.insert(0, Block())
from openmed.training.federated import aggregate_commitment as ac
from openmed.training.federated import secure_shares as ss

names = tuple('rp-' + str(index) * 32 for index in range(1, 5))
parameters = ss.SecureAggregationParameters(
    round_id='sha256:' + 'a' * 64,
    modulus_bits=32,
    vector_length=2,
    threshold=2,
    max_participants=4,
)
roster = ss.MaskingRoster(
    parameters_digest=parameters.digest,
    participants=names,
    masking_keys=tuple(str(index) * 64 for index in range(1, 5)),
)
accepted = {name: 'sha256:' + str(index) * 64 for index, name in enumerate(names[1:], 5)}
aggregate = ss.SecureAggregate(
    parameters_digest=parameters.digest,
    roster_digest=roster.digest,
    survivors=names[1:],
    recovered=names[:1],
    modulus_bits=32,
    values=(1, 2),
)
tree = ac.AggregateCommitmentTree.build(
    parameters=parameters, roster=roster, accepted=accepted, aggregate=aggregate
)
ac.verify_inclusion_receipt(
    tree.inclusion_receipt(names[1]),
    commitment=tree.commitment,
    participant_id=names[1],
    update_digest=accepted[names[1]],
)
ac.verify_exclusion_receipt(
    tree.exclusion_receipt(names[0]),
    commitment=tree.commitment,
    participant_id=names[0],
)
assert 'cryptography' not in sys.modules
print('ok')
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONWARNINGS": "ignore"},
    )
    assert result.stdout.strip() == "ok"


def test_module_exports_resolve() -> None:
    assert len(aggregate_commitment.__all__) == len(set(aggregate_commitment.__all__))
    for name in aggregate_commitment.__all__:
        assert hasattr(aggregate_commitment, name), name
