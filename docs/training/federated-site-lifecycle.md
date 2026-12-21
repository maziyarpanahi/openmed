# Federated site lifecycle

!!! note "Experimental"
    `openmed.training.federated.identity` and
    `openmed.training.federated.transport` are part of experimental private
    learning. They may change in a minor release until general availability,
    targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

Federated rounds accept messages only from enrolled participants. This page
covers how a site or coordinator gets local keys, is enrolled by an
operator-controlled authority, takes part in a round under a pseudonym,
rotates its keys, and is revoked or offboarded. Every step is a signed record,
and every message is checked against those records before its payload reaches
update acceptance.

Install the experimental extra first. It adds only `cryptography`:

```sh
pip install "openmed[federated]"
```

Without it, the modules still import, and any key operation raises
`FederatedIdentityError` with code `cryptography_unavailable`.

## Roles

| Role | Holds | Sees |
| --- | --- | --- |
| Identity authority (operator) | Its own signing key and the ledger | Enrollment records, never data or updates |
| Coordinator | Its own enrolled key and a verified ledger copy | Round pseudonyms and opaque enrollment identifiers |
| Site | Its own enrolled key and a verified ledger copy | The coordinator's round pseudonym |

The authority is the identity and audit role. It is not the coordinator, and
the coordinator cannot enroll anyone. No record names an institution: the
ledger knows each participant by an opaque `enr-` identifier, and the mapping
from that identifier to a real site stays in the operator's own records,
outside OpenMed.

## Local keys

Each participant generates a `FederatedKeyPair` on its own machine: an
Ed25519 key for signing and an X25519 key for key agreement.

```python
from openmed.training.federated.identity import FederatedKeyPair

keys = FederatedKeyPair.generate()
keys.public_keys.key_id  # "sha256:..." reference of both public keys
```

The private keys stay inside the object. It cannot be pickled or copied, and
its `repr` shows only whether it is active. `export_seeds()` and
`from_seeds()` exist only to move the two 32-byte seeds into and out of your
own key custody system; never log or store them anywhere else.
`destroy()` drops the private keys. Python cannot guarantee that no copy
remains in memory, so treat destruction as best effort and rely on the
ledger for security.

`agree(peer, info=...)` derives a shared key with another participant by
X25519 and HKDF-SHA256. `info` binds the key to one use, such as a round and a
channel label.

## Enrollment

A site asks to enroll with a request signed by its new key (proof of
possession) and bound to the digests of its
[capability envelope](federated-client-capabilities.md) and the
[protocol profile](federated-protocol-profile.md) it runs under. The site
checks locally that its capabilities support the profile before it asks.

```python
from openmed.training.federated.identity import (
    FederatedIdentityAuthority,
    request_enrollment,
)
from openmed.training.federated.protocol import DEFAULT_FEDERATED_PROTOCOL_PROFILE

# On the site, with its capability envelope `capabilities`:
request = request_enrollment(
    keys, profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE, capabilities=capabilities
)

# On the authority, after the operator has vetted the site out of band:
authority = FederatedIdentityAuthority(FederatedKeyPair.generate())
record = authority.enroll(
    request,
    profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    capabilities=capabilities,
    valid_for=90 * 24 * 60 * 60,
)
record.enrollment_id  # "enr-..."
```

The authority checks the request signature and that the request is bound to
exactly the envelope and profile it was given, then appends a signed
`FederatedIdentityRecord` to its `FederatedIdentityLedger`. A coordinator
enrolls the same way with `role=FederatedParticipantRole.COORDINATOR` and no
capability envelope.

## The ledger

The ledger is append-only and hash-chained. Each record names its sequence
number, the digest of the record before it (the first record references a
genesis digest bound to the authority key), the event, the enrollment, the
participant's signed request where there is one, a coded reason for a
revocation, integer UTC timestamps and the authority signature. It holds
public keys and digests only.

Every coordinator and site keeps its own copy, pinned to the authority's
public keys, and appends the records the authority distributes.
`FederatedIdentityLedger.append()` and `from_json()` verify each record in
full, so a copy can travel over any channel, including a file carried across
an air gap. A record is rejected when it:

- is not signed by the pinned authority (`invalid_signature`);
- does not extend the chain, or goes back in time (`out_of_order_record`);
- reuses a request (`replayed_request`) or any key ever enrolled before,
  including retired ones (`key_reuse`);
- changes an enrollment that is revoked or offboarded
  (`participant_terminated`), unknown (`unknown_participant`) or expired
  (`expired_enrollment`);
- carries a participant signature that does not verify (`invalid_signature`).

| Event | Signed by | Effect |
| --- | --- | --- |
| `enroll` | Authority, and the new key | New active enrollment bound to an envelope and a profile |
| `renegotiate` | Authority, and the current key | Rebinds the enrollment to a new envelope or profile |
| `rotate` | Authority, the current key and the new key | Retires the current key and activates the new one |
| `revoke` | Authority | Terminal; carries `key_compromise`, `policy_violation` or `operator_request` |
| `offboard` | Authority | Terminal; the participant leaves the federation |

Protocol negotiation happens here: a participant runs only under the profile
its enrollment is bound to, and moves to another profile through a
`renegotiate` record.

## Rounds and pseudonyms

For each round, a participant creates fresh ephemeral round keys and a
`FederatedRoundCredential` signed by its enrolled key. The credential binds
the round reference (a `sha256:` digest such as the round manifest's), the
protocol version and profile digest, the bound capability digest, and a
validity window of at most 31 days.

```python
from openmed.training.federated.identity import issue_round_credential

round_keys, credential = issue_round_credential(
    keys,
    enrollment_id=record.enrollment_id,
    round_id=round_reference,
    profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    capabilities=capabilities,
    issued_at=now,
    valid_for=24 * 60 * 60,
)
credential.pseudonym  # "rp-...", new every round
```

`credential.pseudonym` is the only participant reference to keep with model
updates and their metadata. It is derived from the round, the enrolled key
that signed the credential and the ephemeral round keys, so it cannot be
linked to another round without the credential, and a participant that copies
another's public round keys into its own credential gets a different
pseudonym instead of taking over the other's messages.
The coordinator learns which opaque enrollment a pseudonym belongs to when it
admits the credential; that link stays in the coordinator's verifier and the
authority's ledger, not in update metadata.

Destroy the round keys after the round with `round_keys.destroy()`.

## Messages

Every message is a `FederatedEnvelope` sealed with `seal_envelope()` and the
sender's round keys. The Ed25519 signature covers the protocol version and
profile digest, the round, the sender and recipient pseudonyms, the message
type, a per-sender sequence number, a random nonce, the validity window (at
most 24 hours) and the payload digest. `to_bytes()` is the canonical wire
form, and `from_bytes()` rejects any other encoding.

Each receiver runs a `FederatedEnvelopeVerifier` for the round, configured
with its ledger copy, the round reference, the round's pinned profile and its
own pseudonym. It first admits the other participants' credentials with
`admit()`: one pseudonym per enrollment per round, and re-admitting the same
credential is a no-op. Then `accept()` checks each message in this order and
returns a `FederatedAcceptedMessage` only if all checks pass:

| Check | Rejection code |
| --- | --- |
| Canonical encoding, fields and size | `invalid_envelope`, `envelope_too_large`, `unsupported_schema` |
| Known protocol version | `unsupported_protocol_version` |
| Version and profile digest equal the round's | `downgrade_attempt` |
| Round reference | `wrong_round` |
| Recipient is this receiver, or a broadcast | `wrong_recipient` |
| Sender was admitted | `unknown_participant` |
| Only a coordinator broadcasts | `unauthorized_broadcast` |
| Signature by the sender's round key | `invalid_signature` |
| Payload matches its digest | `payload_digest_mismatch` |
| Sender's enrollment is still active with that key | `revoked_participant`, `offboarded_participant`, `retired_key`, `expired_enrollment` |
| Sender's credential has not expired | `expired_credential` |
| Validity window, with the configured clock skew | `message_not_yet_valid`, `expired_message` |
| Nonce and sequence not seen before in the round | `replayed_message` |

Messages may arrive out of order; only an already seen nonce or sequence
number is a replay. Sites run a verifier for the coordinator too, so
authentication is mutual and independent of the channel. Clocks are injected
as callables that return UTC seconds, so the same checks run in tests and in
operation, and the tolerated skew is at most 15 minutes, matching the
`loosely_synchronized_clocks` trust assumption.

Revocation, rotation and offboarding take effect at a receiver as soon as the
record reaches its ledger copy: the next message from the affected
participant is rejected, even mid-round. Distribute those records promptly;
a receiver cannot reject what its ledger has not seen.

## Rotation and offboarding

To rotate, a site generates new keys and signs a rotation request with both
the current and the new key; the authority records it, and the site destroys
the old keys:

```python
from openmed.training.federated.identity import request_rotation

replacement = FederatedKeyPair.generate()
authority.rotate(
    request_rotation(keys, replacement, enrollment_id=record.enrollment_id),
    valid_for=90 * 24 * 60 * 60,
)
keys.destroy()
```

From then on, anything signed under the old key, including round credentials
and their messages, is rejected with `retired_key`. Offboarding and
revocation retire the current key the same way and end the enrollment. In
both cases the ledger keeps every earlier record and retired public key, so
the audit trail still verifies, while no key, request or credential can be
used again.

## Transports

OpenMed ships no network transport. It opens no socket and has no TLS stack.
`FederatedTransport` is the interface a caller injects: `send(bytes)` and
`receive() -> bytes | None`.

- `LoopbackTransport.pair()` connects two in-process endpoints, for tests and
  single-process simulations.
- `AirGapTransport(outbox=..., inbox=...)` writes each envelope atomically as
  a file with owner-only permissions and reads files in order; moving the
  files between sites is the operator's job.
- For a network, implement the two methods over a channel you operate, such
  as your own mutual-TLS connection. The verifier's checks do not depend on
  it.

Envelopes, credentials and ledger records are byte-identical whichever
transport carries them, so a networked round and an air-gapped round produce
the same signed protocol records.

## Errors

Every rejection raises `FederatedIdentityError` (identity) or its subclass
`FederatedTransportError` (envelopes and transports) with a stable `code`
from `FEDERATED_IDENTITY_ERROR_CODES` or `FEDERATED_TRANSPORT_ERROR_CODES`.
Messages never contain keys, signatures, nonces, identifiers, pseudonyms,
paths or payloads. Strict parsing rejects unknown or missing fields,
duplicate keys and fractional numbers.

## Limits

- Rotating the authority's own key is not covered; a new authority key means
  a new ledger.
- Revocation is only as fresh as each receiver's ledger copy.
- Timing and participation patterns are visible to the coordinator.
- This is experimental code that has not been independently reviewed; see the
  [threat model](../security/federated-learning-threat-model.md).

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/integration/training/test_federated_site_identity.py -q
```
