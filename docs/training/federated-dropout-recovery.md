# Federated dropout recovery

!!! note "Experimental"
    `openmed.training.federated.dropout_recovery` is part of experimental
    private learning. It may change in a minor release until general
    availability, targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

!!! warning "Not yet part of the reviewed protocol"
    Like [secure aggregation](federated-secure-aggregation.md) itself, dropout
    recovery is outside the v1 protocol profile and has not been
    independently reviewed.

Plain [secure aggregation](federated-secure-aggregation.md) aborts when a
client drops out after the roster closes, because that client's pairwise
masks never cancel. Dropout recovery adds the secret-sharing round of
Bonawitz et al. (2017): every client hands out Shamir shares of its two
seeds in advance, so the survivors can later help remove exactly the masks
that are missing, and nothing else.

## Rounds

| Step | Client | Coordinator |
| --- | --- | --- |
| 1. Keys | Advertise the masking key and an ephemeral X25519 share key | `add_advertisement()`, `add_share_advertisement()` |
| 2. Sharing roster | | `close_sharing_roster()` returns a `RecoveryRoster` |
| 3. Shares | `share_secrets(roster)` splits the masking seed and the self-mask seed and seals one share pair per other member | `add_encrypted_share()`, then `shares_for(member)` |
| 4. Masking roster | `receive_shares()` decrypts and keeps the shares | `close_masking_roster()` keeps the members that sent shares to every other member |
| 5. Masked updates | `mask(values, roster)` | `add_masked_update()` |
| 6. Unmasking | `reveal_shares(request)` | `unmask_request()`, `add_share_reveal()` |
| 7. Aggregate | | `finalize()` |

```python
from openmed.training.federated.dropout_recovery import (
    DropoutRecoveryCoordinator,
    RecoverableSecureAggregationClient,
)

coordinator = DropoutRecoveryCoordinator(parameters)
client = RecoverableSecureAggregationClient(parameters, pseudonym)
coordinator.add_advertisement(client.advertisement, sender=pseudonym)
coordinator.add_share_advertisement(client.share_advertisement, sender=pseudonym)

sharing = coordinator.close_sharing_roster()
for share in client.share_secrets(sharing):
    coordinator.add_encrypted_share(share, sender=pseudonym)

roster = coordinator.close_masking_roster()
client.receive_shares(coordinator.shares_for(pseudonym))
coordinator.add_masked_update(client.mask(encoded_values, roster), sender=pseudonym)

request = coordinator.unmask_request()  # survivors and dropped members
coordinator.add_share_reveal(client.reveal_shares(request), sender=pseudonym)
aggregate = coordinator.finalize()      # sum of the survivors' inputs
```

As in plain secure aggregation, `sender` is the pseudonym the caller's
authenticated transport reported for the message.

## Shares

Each seed is a 32-byte value split with Shamir's scheme over the prime field
of order `2**521 - 1` (`SHAMIR_PRIME`), with the round's `threshold`. A
member's x coordinate is its one-based position in the sharing roster.
`split_secret()` and `reconstruct_secret()` are exposed for review and
testing: any `threshold` shares reconstruct a seed, fewer reveal nothing
about it, and every share beyond the first `threshold` must lie on the same
polynomial.

A share pair travels from its owner to its recipient through the coordinator,
sealed with ChaCha20-Poly1305. The key comes from X25519 agreement of the two
share keys and HKDF-SHA256, salted with the parameters and roster digests and
bound to the direction of the transfer. The header (parameters, roster,
sender, recipient) is authenticated as associated data, so the coordinator
can relay a share but cannot read, redirect or alter it
(`share_decryption_failed`, `invalid_share`).

## What survivors reveal

The unmask request splits the masking roster into survivors (whose masked
update arrived) and dropped members. Each survivor answers with:

- for every survivor, its share of that survivor's **self-mask** seed;
- for every dropped member, its share of that member's **masking** seed.

From `threshold` answers, the coordinator reconstructs exactly those seeds:
the self-mask seeds remove the survivors' self-masks, and the masking seeds
recompute and cancel the dropped members' pairwise masks. A survivor that
goes silent after submitting is still counted, because its self-mask seed
comes from the others' shares.

The coordinator must never hold both seeds of one member: with the masking
seed of a member and its self-mask seed, it could unmask that member's update
if it arrived late. Three rules prevent that:

- A client answers **at most one** unmask request. Repeating the same request
  returns the same answer; a request that would reveal the other seed of any
  member fails with `double_reveal`, and any other new request with
  `conflicting_request`. One answer never lists a member under both seeds.
- The threshold must be **more than half** of the sharing roster
  (`threshold_too_low` otherwise). Collecting `threshold` shares of both seeds
  of one member would then need more answers than there are members.
- Masked updates that arrive after the unmask request are rejected
  (`invalid_state`).

## Failure handling

Nothing is revealed unless every invariant holds:

| Condition | Result |
| --- | --- |
| Fewer than `threshold` members advertised both keys, or completed sharing | `quorum_not_reached` when closing a roster |
| Fewer than `threshold` masked updates | `quorum_not_reached` from `unmask_request()`; call `abort()` |
| Fewer than `threshold` share answers | `insufficient_shares` from `finalize()`; the round stays open |
| Inconsistent shares, or a seed that does not match the advertised key or the self-mask commitment | `recovery_mismatch`; the round is aborted and everything received is erased |
| A client lacks shares from a masking-roster member | `sharing_incomplete` when masking |

After `finalize()` or `abort()` the coordinator drops every masked update,
relayed share and share answer. A client wipes its share key after masking
and its self-mask seed and held shares after answering; `erase()` drops
everything. Erasure is best effort, as in plain secure aggregation.

Every rejection raises `DropoutRecoveryError` (a `SecureAggregationError`)
or `SecureAggregationError` with a stable `code` from
`DROPOUT_RECOVERY_ERROR_CODES`. Messages never contain shares, seeds, keys,
digests or pseudonyms.

## Roster-checked answers

A client cannot see whether the coordinator showed every member the same
survivor set. `RosterGuardedRecoveryClient` in
`openmed.training.federated.roster_recovery` puts the client-side
[roster guard](federated-round-lifecycle.md) (`FederatedRosterGuard`) in front
of a `RecoverableSecureAggregationClient`, with the parameters' `round_id` as
the round digest, pseudonyms as roster keys and the parameters' threshold:

1. `mask(values, roster)` admits the masking roster as the enrollment roster,
   enforcing the operator-attested floor, before the client masks.
2. `cosign(request, signer)` co-signs the unmask request's survivor set once.
3. `reveal_shares(request, cosignatures)` requires threshold valid
   co-signatures from distinct survivors on that set and aborts on any validly
   signed conflicting set, all before the client is asked for its answer, so a
   refused request reveals nothing.

Signers, verifiers and attestations are injected; the coordinator has to
collect co-signatures between `unmask_request()` and the answers.

## Limits

- Honest-but-curious coordinator; the consistency round of the actively
  secure variant is not implemented. `RosterGuardedRecoveryClient` adds a
  co-signed survivor set instead; with `f` colluding enrolled participants its
  argument needs `2 * threshold - n > f`.
- Shamir sharing is implemented in OpenMed, because `cryptography` has no
  secret-sharing primitive. It has not been independently reviewed.
- Each client sends one share pair per member, and the coordinator
  reconstructs one seed per member with Lagrange interpolation.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_dropout_recovery.py -q
```
