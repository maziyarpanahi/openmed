# Private-learning compatibility matrix

!!! note "Experimental"
    `openmed.training.federated.compatibility` is part of experimental private
    learning. It may change in a minor release until general availability,
    targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

Air-gapped clients and coordinators cannot ask each other what a record
means. The compatibility matrix writes it down: which protocol versions,
record schemas, training runtimes, update precisions, cryptographic
primitives and privacy accountants an installation supports, and which
migrations exist between schema versions. `FederatedCompatibilityMatrix` is
frozen, serializes to canonical JSON and is identified by a `sha256:` digest,
so two installations can compare matrices before they exchange anything.

```python
from openmed.training.federated.compatibility import (
    DEFAULT_FEDERATED_COMPATIBILITY_MATRIX,
    FederatedCompatibilityMatrix,
    check_artifact_import,
    check_enrollment_compatibility,
    negotiate_compatibility,
)

# Before any exchange: compare this build's matrix with the peer's.
peer = FederatedCompatibilityMatrix.from_json(peer_matrix_json)
negotiate_compatibility(DEFAULT_FEDERATED_COMPATIBILITY_MATRIX, peer).require()

# Before enrollment: client, profile and round must be a supported combination.
check_enrollment_compatibility(
    capabilities,
    profile=profile,
    manifest=manifest,
    accountant_schema_version="openmed.training.federated.rdp_accountant.v1",
).require()

# Before importing a record received from another installation.
check_artifact_import(record).require()
```

Every check returns a value-free report. `require()` raises
`FederatedCompatibilityError`, a `ValueError` rooted under `OpenMedError`,
with the first reason code as `code` and all of them as `codes`.

## What the default matrix supports

OpenMed 4.2 is the first release with experimental private learning, so
every record family is at its first version and the matrix declares no
migration edges yet.

| Family | Version | Role | Stability |
| --- | --- | --- | --- |
| `federated_round_lifecycle` | `openmed.training.federated_round.v1` | lifecycle | stable |
| `federated_round_schedule` | `openmed.training.federated_schedule.v1` | schedule | stable |
| `federated_round_status` | `openmed.training.federated_status.v1` | evidence | stable |
| `federated_aggregate_metric` | `openmed.training.federated_metric.v1` | evidence | stable |
| `federated_update_metadata` | `openmed.training.federated_update_metadata.v1` | update schema | stable |
| `federated_protocol_profile` | `openmed.training.federated.protocol_profile.v1` | protocol | experimental |
| `federated_client_capabilities` | `openmed.training.federated.client_capabilities.v1` | client capability | experimental |
| `federated_round_manifest` | `openmed.training.federated.round_manifest.v1` | round manifest | experimental |

The stable families are the released
[private-training schema catalog](private-training-schemas.md) and keep their
catalog names. The experimental ones are the
[protocol profile](federated-protocol-profile.md),
[client capabilities](federated-client-capabilities.md) and
[round manifests](federated-round-manifests.md).

| Axis | Supported |
| --- | --- |
| Protocol | `v1` |
| Adapter format | `dense` |
| Runtime and update precision | `torch`: `bfloat16`, `float16`, `float32`, `float64`; `mlx`: `bfloat16`, `float16`, `float32`; `onnx` and `coreml`: `float16`, `float32` |
| Cryptography | `sha256_digest` through `hashlib`; `ed25519_signature` through `cryptography>=50,<51` |
| Privacy accountant | `openmed.training.federated.rdp_accountant.v1` for `gaussian_dp_noise` |

Update precision is the matrix's quantization axis. The v1 update schema
accepts only floating-point update tensors, so integer or sub-byte quantized
updates are unsupported. The base model, quantized or not, is pinned by the
manifest's model digest. The runtime rows are the contract a local trainer
(#2823) must meet; they are declarations, not a probe of what a framework can
do. The Renyi accountant itself is supplied by #2826; the matrix names its
ledger schema so a noised round cannot enroll without it.

## Checks

`check_artifact_import()` runs before a received record is parsed. It
identifies the record's family from its version label, or uses the family the
caller names, and requires a declared version and that version's exact
top-level field set. An extra identifying field such as a site identifier, a
missing field, an unknown label or a newer version that this build does not
declare fails with `field_set_mismatch`, `unknown_family` or
`unknown_version`. An older declared version reports `migration_required`.
Content rules stay with each family's own validator, which runs afterwards.

`check_enrollment_compatibility()` runs before a client enrolls in a round.
It reports every reason that applies:

| Code | Meaning |
| --- | --- |
| `unsupported_schema_version` | A record version is not the matrix's current version for its family. |
| `unsupported_protocol_version` | The matrix or the client does not support the profile's protocol version. |
| `profile_mismatch` | The manifest names a different protocol profile. |
| `profile_disallows_mechanism` | The round uses a mechanism the profile does not allow. |
| `privacy_limits_not_allowed` | The client requires a mechanism the profile does not allow. |
| `privacy_limits_not_met` | The round's group size, clipping, noise or per-round budget is weaker than the client requires. |
| `cryptographic_profile_mismatch` | A mechanism the profile allows is not pinned to this build's primitive. |
| `unsupported_adapter_format` | Neither the client nor the matrix supports the manifest's adapter format. |
| `unsupported_runtime_combination` | No client backend supports the manifest's adapter format and every parameter dtype. |
| `privacy_accountant_required` | The round adds DP noise and no accountant was named. |
| `unsupported_privacy_accountant` | The named accountant is not in the matrix. |

It does not compare a client's resource class or example-count band with a
round's requirements; that is the capability-compatibility preflight
(#2982).

`negotiate_compatibility()` compares two matrices. Peers agree when they share
a protocol version, every local family has a version both read identically,
their cryptographic primitives are identical and, when both name privacy
accountants, they share one. A version label both declare with different
fields or structure is `family_structure_mismatch`: the same label would mean
two different things on each side.

## Migrations and major-version decisions

Migration edges are registered in the stored-record
[migration registry](../api/record-migrations.md); the matrix adds no second
mechanism. Each `FederatedMigrationDeclaration` is an upgrade from an older to
a newer declared version, records whether it is lossless, names its fixture
pair under `tests/fixtures/migrations/`, and may be declared reversible. A
reversible edge must be lossless and has a downgrade migrator that turns the
fixture's `after` record back into exactly its `before` record. Downgrades run
in a separate registry, because the record registry refuses cycles.
`migrate_federated_record()` upgrades or downgrades one record along declared
edges only, in memory on a copy, and returns the registry's value-free report.
A lossy step can never be downgraded.

The matrix refuses to construct when:

- a declared version cannot reach the current version (`unreachable_version`);
- an edge does not upgrade, or names an undeclared version (`invalid_matrix`);
- a schema version change or a protocol version after `v1` has no
  `FederatedMajorVersionDecision` (`missing_major_version_decision`).

Every private-learning schema is closed: strict readers reject unknown fields
and enum values. Any structural change is therefore breaking for older
readers and needs a new version, a declared migration and a major-version
decision that references the reviewed decision record by digest.

## Schema drift

Each version in the matrix pins its top-level fields and a structure digest:
for stable families, the digest of the catalog's JSON Schema; for
experimental families, the digest of their closed field sets and enum values.
`detect_schema_drift()` recomputes both from the live validators and returns
every family whose structure changed without a new version. The unit tests
fail on any drift, so a schema cannot change under an existing label. The fix
is a new version with its migration and decision, never a silent re-pin.

See [Private-learning schemas from v3.3](../migration/v3.3-private-learning-schemas.md)
for what this means for records written by earlier releases.

## Related work

- The private-training schema registry (#5312) registers the same catalog
  families, under the same names, in the default record registry. This module
  builds isolated registries, so the two merge in either order; once both are
  in, `register_federated_migrations()` reuses a family the default registry
  already holds at the same version.
- The capability-compatibility preflight (#2982) owns per-field client and
  round requirement comparison.
- The Renyi privacy accountant (#2826) writes the accountant ledger named
  above.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_compatibility_matrix.py -q
```
