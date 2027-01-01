# Federated protocol profile

!!! note "Experimental"
    `openmed.training.federated.protocol` is part of experimental private
    learning. It may change in a minor release until general availability,
    targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

A protocol profile is a small, versioned declaration of the rules a federation
runs under: the protocol version, the allowed mechanisms, the round phases,
the trust assumptions, and the threats it is assessed against. Round manifests
and other private-learning records do not copy the profile. They reference it
by its `digest`, so a participant can confirm it is running the exact profile
a coordinator published.

The profile only declares mechanisms. Each one is enforced by the module that
implements it. The threats and assumptions are defined in the
[federated-learning threat model](../security/federated-learning-threat-model.md),
which is a draft that has not yet been independently reviewed.

## Using a profile

```python
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
    verify_protocol_profile,
)

profile = DEFAULT_FEDERATED_PROTOCOL_PROFILE
reference = profile.digest  # stored in a round manifest
payload = profile.to_json()  # what a coordinator publishes

# A site checks a received profile against the trusted reference.
received = verify_protocol_profile(payload, expected_digest=reference)
assert received.allows(FederatedMechanism.GAUSSIAN_DP_NOISE)
```

`FederatedProtocolProfile.from_dict()`, `from_json()` and
`verify_protocol_profile()` emit one `OpenMedExperimentalWarning` per process.
Importing the module and constructing a profile do not warn.

## Fields

| Field | v1 rule |
| --- | --- |
| `schema_version` | Exactly `openmed.training.federated.protocol_profile.v1`. |
| `protocol_version` | One of `SUPPORTED_FEDERATED_PROTOCOL_VERSIONS`, currently only `v1`. |
| `mechanisms` | A subset of `FederatedMechanism` that includes every member of `REQUIRED_FEDERATED_MECHANISMS`. `gaussian_dp_noise` also requires `l2_update_clipping`. |
| `round_phases` | Exactly `enrollment`, `update_submission`, `aggregation`, `evaluation`, in that order, matching `FederatedSchedulePhase`. |
| `trust_assumptions` | Every `FederatedTrustAssumption`. Dropping one would claim more than the protocol provides. |
| `threats` | Every `FederatedThreat` from the threat register. |

The required mechanisms are `sha256_digest`, `ed25519_signature`,
`parameter_allowlist` and `minimum_group_threshold`. The optional mechanisms
are `l2_update_clipping` and `gaussian_dp_noise`, so a coordinator can publish
a narrower profile without differential-privacy noise. A narrower profile has
a different digest and never verifies against the default reference.

Members of set-valued fields are stored in sorted order, so the order a caller
lists them in does not change the digest. Round phases keep chronological
order.

## Canonical form and digest

`to_json()` returns byte-stable, indented JSON with sorted keys and a trailing
newline. The digest hashes the compact canonical JSON (sorted keys, `,` and
`:` separators) with SHA-256 behind the domain prefix
`openmed.training.federated.protocol_profile.v1` and a NUL byte, and is
written as `sha256:<hex>`. The default v1 profile has this digest:

```text
sha256:f0a21775663883b7b5364c6dd35691fc32ef0a18cb2585d43066b50b4d8a682c
```

A golden test pins this value. Any change to the members, the canonical form
or the domain prefix changes it, and that requires a new schema or protocol
version.

## Parsing rules

`from_dict()` accepts a built-in dictionary with exactly the six fields.
`from_json()` additionally limits input to 64 KiB, rejects duplicate keys, and
rejects every JSON number, because the profile has no numeric fields.
Unknown fields, unknown member values, duplicates, missing required members
and incomplete phase, assumption or threat lists raise
`FederatedProtocolError`. Its messages name the field and never contain
submitted keys, values or parser excerpts. `verify_protocol_profile()` also
rejects a malformed reference, and a digest mismatch, without printing either
digest.

## Approved cryptography

Custom cryptographic primitives are prohibited.
`FEDERATED_CRYPTOGRAPHIC_PRIMITIVES` lists the only approved implementations:
`hashlib` from the Python standard library (PSF-2.0) for `sha256_digest`, and
`cryptography>=50,<51` (Apache-2.0 OR BSD-3-Clause) for `ed25519_signature`,
installed by the optional `openmed[federated]` extra.
`APPROVED_FEDERATED_CRYPTO_MODULES` (`cryptography`, `hashlib`, `hmac`,
`secrets`) are the only modules private-learning code may use for
cryptography. A test scans `openmed.training.federated` and
`openmed.compliance.governance` for other known cryptography libraries.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_protocol_profile.py -q
```
