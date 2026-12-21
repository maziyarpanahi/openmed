# Federated secure aggregation

!!! note "Experimental"
    `openmed.training.federated.secure_shares` is part of experimental
    private learning. It may change in a minor release until general
    availability, targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

!!! warning "Not yet part of the reviewed protocol"
    The v1 [protocol profile](federated-protocol-profile.md) does not declare
    secure aggregation, and the
    [threat model](../security/federated-learning-threat-model.md) still
    assumes the coordinator sees every update. This module has not been
    independently reviewed. Treat it as a building block, not as a privacy
    guarantee.

Secure aggregation lets a coordinator learn the sum of the clients' adapter
updates without seeing any single client's update. OpenMed implements the
pairwise-masking construction of Bonawitz et al. (2017) for bounded integer
tensors, in the honest-but-curious coordinator model:

1. Each client advertises an ephemeral X25519 masking key.
2. The coordinator closes the roster once at least `threshold` keys arrived.
3. Each client masks its update with a self-mask and, for every other roster
   member, a pairwise mask that the other member adds with the opposite sign.
4. The coordinator fixes the survivor set: the members whose masked update it
   received.
5. Each survivor reveals its self-mask seed. The pairwise masks cancel in the
   sum, the self-masks are subtracted, and only the aggregate remains.

Install the experimental extra first. It adds only `cryptography`:

```sh
pip install "openmed[federated]"
```

## The ring

`SecureAggregationParameters` declares everything participants must agree on,
and its `digest` binds every message of the round:

| Field | Rule |
| --- | --- |
| `round_id` | `sha256:` reference of the round, normally the round manifest digest. |
| `modulus_bits` | Ring size `k`, a multiple of 8 from 16 to 128. Arithmetic is modulo `2**k`. |
| `vector_length` | Ring elements per update. |
| `threshold` | Smallest survivor set that may be revealed, at least 2. |
| `max_participants` | Largest roster, at least `threshold`. |
| `suite` | `x25519-hkdf-sha256-chacha20`, the only suite. |

Derive the parameters from a verified
[round manifest](federated-round-manifests.md): the round reference is the
manifest digest, the vector length is the manifest's total adapter element
count, the threshold is the cohort's minimum participants (or a stricter
value), and the roster cap is the cohort's maximum participants.

```python
from openmed.training.federated.secure_shares import SecureAggregationParameters

parameters = SecureAggregationParameters.from_round_manifest(
    manifest, modulus_bits=64
)
```

Inputs are ring residues in `[0, 2**k)`, already encoded by a fixed-point
codec such as the [federated fixed-point codec](federated-fixed-point-codec.md).
This module does not convert floating-point values. The codec maps a
signed value `v` to `v mod 2**k` (two's complement style), and it must pick a
scale and `k` so that `max_participants` times the largest absolute encoded
value stays below `2**(k - 1)`; otherwise the sum wraps around and decodes to
the wrong value. The aggregate comes back as residues for the codec to
decode.

## Masks

| Mask | Seed | Generator |
| --- | --- | --- |
| Pairwise, between members `u` and `v` | X25519 agreement of their masking keys, through HKDF-SHA256 with the parameters and roster digests as salt and the ordered pair of pseudonyms as info | ChaCha20 keystream, `k / 8` little-endian bytes per element |
| Self | 32 random bytes per client and round, through HKDF-SHA256 | ChaCha20 keystream |

The member that sorts first adds the pairwise mask and the other subtracts
it. Every mask is uniform over the ring, because the ring size is a power of
two. The masked update also carries a hash commitment to the self-mask seed,
which the coordinator checks the reveal against.

## Running a round

```python
from openmed.training.federated.secure_shares import (
    SecureAggregationClient,
    SecureAggregationCoordinator,
)

coordinator = SecureAggregationCoordinator(parameters)

# Each client, with its authenticated round pseudonym:
client = SecureAggregationClient(parameters, pseudonym)
coordinator.add_advertisement(client.advertisement, sender=pseudonym)

roster = coordinator.close_roster()          # sent to every client
update = client.mask(encoded_values, roster)  # sent to the coordinator
coordinator.add_masked_update(update, sender=pseudonym)

request = coordinator.unmask_request()        # sent to every survivor
coordinator.add_reveal(client.reveal(request), sender=pseudonym)

aggregate = coordinator.finalize()
aggregate.values  # sum of the survivors' encoded values, modulo 2**k
```

Every coordinator method takes the `sender` pseudonym reported by the
transport that authenticated the message, and rejects a message that claims
another participant (`sender_mismatch`). With the experimental site identity
and signed transport (#3210), pass `FederatedAcceptedMessage.sender` and use
the round credential's pseudonym as the participant identifier. Messages are canonical: `MaskedUpdate.to_bytes()`
packs values as `k / 8` little-endian bytes each, base64-encoded inside
compact, key-sorted JSON, and `MaskedUpdate.from_bytes()` rejects any other
encoding, another ring, another length or an extra field.

## What is revealed, and when

- The coordinator sees one uniformly masked vector per client and never an
  unmasked update.
- It reveals the aggregate only when at least `threshold` members submitted
  (`quorum_not_reached` otherwise) and every survivor's self-mask seed matches
  its commitment (`reveal_mismatch`).
- A client reveals its self-mask seed at most once, and only for a request
  that lists it as a survivor, partitions the roster and meets the threshold
  (`not_a_survivor`, `request_mismatch`, `quorum_not_reached`).
- If a roster member drops out after the roster is closed, its pairwise masks
  do not cancel. Without the separate
  [dropout-recovery](federated-dropout-recovery.md) step the client refuses
  to reveal and the coordinator refuses to finalize
  (`dropout_recovery_required`); abort the round with `abort()`, which erases
  everything and reveals nothing. `unmask_aggregate()` accepts reconstructed
  masking seeds for dropped members, which that step supplies.

Because only the sum is visible, a robust-aggregation strategy that needs
individual updates, such as coordinate-wise trimming, cannot run on top of
this protocol. The [mechanism compatibility check](federated-mechanism-compatibility.md)
rejects such combinations before a round starts.

## Erasure

A client erases its masking seed after masking and its self-mask seed after
revealing it, and `erase()` drops both at any time. The coordinator drops
every received masked update and seed after `finalize()` or `abort()`.
OpenMed zeroes the buffers it owns and drops its references, but Python
cannot guarantee that no other copy remains in memory, so erasure is best
effort. Clients cannot be pickled or copied, and no `repr` shows values,
seeds or keys.

To publish evidence of which updates the aggregate covers, capture their
digests before `finalize()` and build an
[aggregate commitment](federated-aggregate-commitments.md).

## Errors

Every rejection raises `SecureAggregationError`, a `ValueError` rooted under
`OpenMedError`, with a stable `code` from `SECURE_AGGREGATION_ERROR_CODES`.
Messages never contain values, seeds, keys, digests or pseudonyms.

## Limits

- Honest-but-curious coordinator only. A coordinator that sends different
  rosters or survivor sets to different clients is not detected, because the
  consistency round of the actively secure variant is not implemented.
- Without dropout recovery, a single dropout after the roster closes aborts
  the round.
- Costs grow with roster size times vector length: each client generates one
  keystream per peer.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_secure_shares.py -q
```
