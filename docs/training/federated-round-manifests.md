# Federated round manifests

!!! note "Experimental"
    `openmed.training.federated.round_manifest` is part of experimental
    private learning. It may change in a minor release until general
    availability, targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

A round manifest is the canonical record of one federated training round.
Sites and auditors use it to reproduce and review exactly what a round ran.
`FederatedRoundManifest` is frozen and versioned, serializes to canonical JSON,
and is identified by a domain-separated `sha256:` digest. A client verifies
the manifest against a trusted digest before it runs anything, and fails
closed on unknown fields or digest drift.

```python
from openmed.training.federated.protocol import DEFAULT_FEDERATED_PROTOCOL_PROFILE
from openmed.training.federated.round_manifest import (
    check_round_executable,
    verify_round_manifest,
)

# payload and trusted_digest arrive separately, for example through signed transfer.
manifest = verify_round_manifest(
    payload,
    expected_digest=trusted_digest,
    profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
)
check_round_executable(manifest, lifecycle=lifecycle, now=current_utc_time)
```

## What a manifest records

| Field | Contents |
| --- | --- |
| `federation_ref` | `sha256:` reference of the federation's governing record, such as its charter. |
| `round_index`, `previous_manifest_digest` | Round binding. Round 0 has no previous manifest, and every later round names the previous manifest's digest, so manifests form a chain. |
| `protocol_profile_digest` | The [protocol profile](federated-protocol-profile.md) the round runs under. |
| `capability_requirements_digest` | The capability requirements a client must meet to enroll: the `digest` of the round's [`FederatedRoundRequirement`](federated-compatibility.md), referenced here by digest only. `verify_round_requirement()` checks a received requirement against it. |
| `update_policy` | The released `FederatedUpdatePolicy`: base-model digest, the `dense` adapter format, the parameter allowlist with shapes and dtypes, the clipped-update requirement, and the element budget. Updates are validated against it with the released [update metadata](federated-update-metadata.md) contract. |
| `optimizer` | `sgd`, `adam` or `adamw`, with learning rate, weight decay, local epochs and batch size. |
| `privacy` | Minimum group size, optional L2 clipping norm, and optional Gaussian noise multiplier with its per-round epsilon and delta targets. |
| `cohort` | Quorum, maximum cohort size, and the smallest [example-count band](federated-client-capabilities.md) a client needs. No site is named. |
| `schedule` | The released [round schedule](federated-scheduling.md) windows. |
| `expected_metrics` | Identifiers of the aggregate [metrics](federated-metrics.md) the round releases. |

The manifest has no random seed. A published seed for local noise would let
anyone subtract the noise and undo differential privacy. The
[differential-privacy mechanism](federated-dp-mechanism.md) applies the
declared clipping and noise to the round's aggregate. It also has no field
for a site identifier, path, endpoint, example or tensor value.

## Validation

Construction and parsing enforce these cross-field rules:

- A clipping norm is set exactly when the update policy requires clipped
  updates.
- Noise requires clipping, and a privacy budget requires noise.
- The quorum is at least the minimum group size, and the maximum cohort is
  at least the quorum.
- Round 0 has no previous manifest, and later rounds must name one.

`from_dict()` and `from_json()` reject missing or extra fields at every nesting
level, including the update-policy parameters and the schedule.
`from_json()` also limits input to 1 MiB and rejects duplicate keys and
non-finite numbers.

`verify_round_manifest()` recomputes the digest from the canonical form and
compares it in constant time with the trusted reference. When a verified
`profile` is passed, the profile's digest must match the manifest, and the
profile must allow every mechanism the privacy settings use (`profile_mismatch`
and `profile_disallows_mechanism`). Integer-valued numbers normalize to floats
before hashing, so `1` and `1.0` give the same digest.

`check_round_executable()` reuses the released round lifecycle and schedule.
Local training may run only while the lifecycle is `collecting` and a
caller-supplied UTC time falls inside the update-submission window. Otherwise
it raises `not_executable_state` or `outside_submission_window`. The function
takes the time as an argument and never reads a clock itself.

Every rejection raises `FederatedRoundManifestError` with a stable `code` from
`FEDERATED_ROUND_MANIFEST_ERROR_CODES`. Messages name the problem but never
contain submitted values or digests.

To aggregate a round's updates without exposing any single one, derive
secure-aggregation parameters from the verified manifest; see
[Federated secure aggregation](federated-secure-aggregation.md).

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_round_manifest.py -q
```
