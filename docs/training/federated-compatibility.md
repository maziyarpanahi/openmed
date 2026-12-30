# Federated capability compatibility

!!! note "Experimental"
    `openmed.training.federated_compatibility` is part of experimental private
    learning. It may change in a minor release until general availability,
    targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

A round publishes a `FederatedRoundRequirement`, and a site describes itself
with its [capability envelope](federated-client-capabilities.md)
(`FederatedClientCapabilities`). `check_federated_compatibility()` compares the
two before enrollment and returns a deterministic, metadata-only report: one
outcome per compared field, a stable reason code for each, and a verdict of
`compatible`, `review_required` or `incompatible`.

```python
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
)
from openmed.training.federated.protocol import FederatedMechanism
from openmed.training.federated_compatibility import (
    FederatedKernelRequirement,
    FederatedRoundRequirement,
    check_federated_compatibility,
)

requirement = FederatedRoundRequirement(
    protocol_version="v1",
    mechanisms=tuple(FederatedMechanism),
    training_backends=(FederatedTrainingBackend.TORCH,),
    adapter_format=FederatedAdapterFormat.DENSE,
    resource_class=FederatedResourceClass.MEDIUM,
    deterministic_kernels=FederatedKernelRequirement.PREFERRED,
)
capabilities = FederatedClientCapabilities(
    protocol_versions=("v1",),
    mechanisms=tuple(FederatedMechanism),
    training_backends=(FederatedTrainingBackend.TORCH, FederatedTrainingBackend.MLX),
    adapter_formats=(FederatedAdapterFormat.DENSE,),
    resource_class=FederatedResourceClass.LARGE,
    deterministic_kernels=True,
    example_count_band=FederatedExampleCountBand.FROM_1000_TO_9999,
    privacy_limits=FederatedPrivacyLimits(
        minimum_group_size=10,
        requires_clipping=True,
        requires_dp_noise=True,
        max_epsilon=8.0,
        max_delta=1e-5,
    ),
)

report = check_federated_compatibility(requirement, capabilities)
print(report.verdict, report.additional_fields)
# compatible ('training_backends', 'resource_class')
```

The preflight has no client envelope of its own: it reads the v4.2 envelope
and its enums from `openmed.training.federated.capabilities`, and mechanisms
from the [protocol profile](federated-protocol-profile.md).

## The round requirement

| Field | Meaning |
| --- | --- |
| `protocol_version` | Protocol version the round runs, such as `v1`; the round's profile version. |
| `mechanisms` | Protocol mechanisms every client must support. As in the profile, they include `sha256_digest`, `ed25519_signature`, `parameter_allowlist` and `minimum_group_threshold`, and `gaussian_dp_noise` needs `l2_update_clipping`. |
| `training_backends` | Backends the round accepts; a client needs at least one. |
| `adapter_format` | Adapter update format every update uses. |
| `resource_class` | Smallest coarse compute class the round accepts. |
| `deterministic_kernels` | `required`, `preferred` or `not_required`. |
| `schema_version` | `openmed.training.federated_compatibility.v1`. |

Set-valued fields are sorted on construction and duplicates are refused.
`to_json()` is byte-stable, and `digest` is the domain-separated `sha256:`
reference of the canonical record. A [round manifest](federated-round-manifests.md)
binds that digest as `capability_requirements_digest`.

## Binding to a round manifest

A client that receives the requirement from an untrusted channel verifies it
against the manifest it already trusts:

```python
from openmed.training.federated.round_manifest import verify_round_manifest
from openmed.training.federated_compatibility import verify_round_requirement

manifest = verify_round_manifest(manifest_json, expected_digest=trusted_digest)
requirement = verify_round_requirement(
    requirement_json, expected_digest=manifest.capability_requirements_digest
)
report = check_federated_compatibility(requirement, capabilities, manifest=manifest)
```

`verify_round_requirement()` raises `digest_mismatch` for any other record.
Given a `manifest`, `check_federated_compatibility()` raises
`requirement_not_bound` unless the manifest binds the requirement, records the
manifest digest in the report, and also compares the client's example-count
band with the cohort's `minimum_example_count_band`. Without a manifest the
report has no `example_count_band` finding and `round_manifest_digest` is
`null`.

## Comparison

Findings follow the field order `protocol_version`, `mechanisms`,
`privacy_limits`, `training_backends`, `adapter_format`, `resource_class`,
`deterministic_kernels`, `example_count_band`. Every field has exactly one
outcome finding.

| Field | Compatible | Not met |
| --- | --- | --- |
| `protocol_version` | `protocol_version_supported`: the client lists the round's version. | `protocol_version_unsupported` |
| `mechanisms` | `mechanisms_supported`: the client supports every required mechanism. | `mechanism_unsupported` |
| `privacy_limits` | `privacy_limits_covered`: the round uses the clipping and noise the client's limits require. | `privacy_limits_not_covered` |
| `training_backends` | `training_backend_supported`: the client runs an accepted backend. | `training_backend_unsupported` |
| `adapter_format` | `adapter_format_supported`: the client submits the round's format. | `adapter_format_unsupported` |
| `resource_class` | `resource_class_sufficient`: the client's class is at or above the round's. | `resource_class_insufficient` |
| `deterministic_kernels` | `deterministic_kernels_satisfied`: the client runs them, or the round does not require them. | `deterministic_kernels_missing` when required; `deterministic_kernels_preferred` when preferred |
| `example_count_band` | `example_count_band_sufficient`: the band is at or above the cohort minimum. | `example_count_band_insufficient` |

Every unmet mandatory field is `incompatible`. The only `review_required`
outcome is `deterministic_kernels_preferred`: the round prefers deterministic
kernels and the client cannot run them, so a reviewer decides. The verdict is
`incompatible` if any finding is, else `review_required` if any finding is,
else `compatible`; `report.ok` is true only for `compatible`.

A client that offers more than the round needs stays `compatible`. Another
protocol version, more mechanisms or backends, a higher resource class, or
deterministic kernels for a round that does not require them add an
informational `additional_capability` finding right after the field's outcome,
and the field is listed in `additional_fields`. An unmet field never carries
one, and the example-count band never does.

`privacy_limits` only checks that the round's mechanisms include the clipping
and noise the client requires. Group-size and budget limits are compared with
the manifest's privacy settings by
[`check_enrollment_compatibility()`](federated-compatibility-matrix.md) and by
the local trainer.

## The report

`FederatedRequirementReport.to_dict()` holds `schema_version`,
`requirement_digest`, `round_manifest_digest`, `verdict`, `findings` (each a
`field` and a `reason`), `incompatible_fields`, `review_fields` and
`additional_fields`. The verdict and the three field lists are derived from the
findings, so a report cannot contradict itself, and a hand-built report with a
missing, repeated or out-of-order field fails with `invalid_report`.

The report never echoes a client-declared value and has no field for a client
identifier, site name, hardware detail, path, endpoint, patient count, local
metric or training example. It names only compared fields, reason codes and the
two record digests, so it can be shared with a coordinator.

## Rejections

Every rejection raises `FederatedRequirementError`, a `ValueError` rooted under
`OpenMedError`, with a stable `code` from `FEDERATED_REQUIREMENT_ERROR_CODES`
and a message that never contains submitted values. Wrong argument types raise
`TypeError`.

`FederatedRoundRequirement.from_dict()` takes exactly the requirement fields:
a missing, extra or identifying field fails with `invalid_fields`, and an
unknown mechanism, backend, format, resource class or kernel policy fails with
its field's code, so an unknown mandatory requirement never passes.
`from_json()` limits input to 16 KiB and four levels of nesting, and rejects
duplicate keys and every number (a requirement has no numeric field), all with
`invalid_json`.

## Not in scope

Enrollment, scheduling, aggregation and any judgment about the truthfulness of
a declared capability are out of scope. A `compatible` verdict says nothing
about whether a client will train deterministically or whether a round should
run.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/test_federated_compatibility.py -q
```
