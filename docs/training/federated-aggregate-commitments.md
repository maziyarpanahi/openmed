# Federated aggregate commitments

!!! note "Experimental"
    `openmed.training.federated.aggregate_commitment` is part of experimental
    private learning. It may change in a minor release until general
    availability, targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

After a [secure aggregate](federated-secure-aggregation.md) is revealed,
participants need evidence that it was computed from the updates the
coordinator accepted, without seeing anyone's update. The coordinator
publishes an `AggregateCommitment`, and gives each roster member a receipt:
proof that its update is in the accepted set, or that it is not.

## The commitment

Each accepted masked update becomes one leaf holding:

- a **blinded key**: SHA-256 over a domain label, the roster digest and the
  participant's round pseudonym (`blinded_participant_key()`), so the leaf
  names no participant;
- the update's canonical **digest** (`MaskedUpdate.digest`), which reveals no
  value.

The leaves are sorted by key and hashed into a Merkle tree in the style of
RFC 9162, with distinct domain-separated prefixes for leaves and inner nodes.
`AggregateCommitment` binds the tree root to the round's secure-aggregation
parameters digest, the roster digest, the aggregate digest
(`SecureAggregate.digest`), the roster size and the number of accepted
updates, and has its own `digest`.

```python
from openmed.training.federated.aggregate_commitment import (
    AggregateCommitmentTree,
    accepted_update_digests,
)

accepted = accepted_update_digests(coordinator.masked_updates)  # before finalize
aggregate = coordinator.finalize()
tree = AggregateCommitmentTree.build(
    parameters=parameters, roster=roster, accepted=accepted, aggregate=aggregate
)
commitment = tree.commitment  # publish this
```

Capture the digests before `finalize()`, because the coordinator erases the
masked updates when it finalizes. `build()` refuses digests from non-members
(`unknown_participant`), a set that differs from the aggregate's survivors
(`aggregate_mismatch`), and records from another roster or parameter set
(`roster_mismatch`, `parameters_mismatch`).

## Receipts

| Receipt | Issued for | Contains |
| --- | --- | --- |
| `AggregateInclusionReceipt` | A participant with an accepted update | Its leaf (index, blinded key, update digest) and audit path |
| `AggregateExclusionReceipt` | A roster member without one, for example after a dropout | Its blinded key and the adjacent leaf or leaves around it, each with an audit path |

A participant verifies its receipt against the published commitment with its
own pseudonym, and for inclusion with the digest of the update it sent:

```python
from openmed.training.federated.aggregate_commitment import (
    verify_exclusion_receipt,
    verify_inclusion_receipt,
)

verify_inclusion_receipt(
    tree.inclusion_receipt(pseudonym),
    commitment=commitment,
    participant_id=pseudonym,
    update_digest=update.digest,
)
verify_exclusion_receipt(
    tree.exclusion_receipt(dropped_pseudonym),
    commitment=commitment,
    participant_id=dropped_pseudonym,
)
```

An exclusion receipt holds because the leaves are sorted: the left neighbour
has the next smaller key, the right neighbour the next larger, and the two are
adjacent in the tree (or the single neighbour is the first or last leaf).
Verification fails with `commitment_mismatch` for a receipt about another
commitment, `leaf_mismatch` for another participant or update, and
`invalid_proof` when a path does not reproduce the root or the neighbours are
not adjacent and ordered.

Receipts and commitments carry blinded keys, digests, positions, counts and
hashes only. They contain no tensor values, no pseudonyms and no site
identity. Neighbour leaves in an exclusion receipt show another member's
blinded key and update digest, which reveal neither its identity nor its
update.

## Auditing

A receipt is only as good as the commitment it refers to. An auditor that
holds the parameters, the roster, every accepted update digest and the
aggregate recomputes the commitment with `verify_aggregate_commitment()`.
That proves the published commitment binds exactly that set, with sorted
leaves, which is what exclusion receipts rely on. The commitment does not
prove the aggregate values are the correct sum; that rests on the secure
aggregation protocol itself.

## Records and errors

`AggregateCommitment`, `AggregateInclusionReceipt` and
`AggregateExclusionReceipt` are versioned records with strict `from_json()`
parsers that reject missing or extra fields, duplicate keys and fractional
numbers. The module uses `hashlib` only and needs no optional package. Every
rejection raises `AggregateCommitmentError`, a `ValueError` rooted under
`OpenMedError`, with a stable `code` from `AGGREGATE_COMMITMENT_ERROR_CODES`
and a message that never contains digests, keys or pseudonyms.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_aggregate_commitment.py -q
```
