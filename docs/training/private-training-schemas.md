# Private-training JSON schemas

External coordinators and air-gapped clients can validate the structure of
private-training metadata against versioned Draft 2020-12 JSON Schemas.
OpenMed exports one self-contained catalog. Its stable part, released in
v3.1, covers round lifecycle, round scheduling, round status, dense update
metadata and aggregate metric envelopes. The private-learning schemas added in
v4.2 are experimental: the clock-skew aware v2 round schedule, contribution
floor contracts, band-only contribution declarations, round manifests and the
wire records sites and coordinators exchange (see
[Experimental schemas](#experimental-schemas)).

The catalog is import-light and deterministic. Each schema:

- has a unique, version-bound `urn:openmed:training:` identifier;
- uses only fragment-local references and requires no external resolution;
- pins `additionalProperties: false` and exact schema-version constants;
- binds enum values, field sets and individual bounds to the Python sources;
- renders byte-identically, so it can be embedded in offline artifacts.

The schemas describe public JSON projections. They never read model contents,
tensors, gradients, client identifiers, or local metrics. Metric schemas reject
released values in suppressed participant bands, enforce uncertainty presence,
exclude confidence endpoints, and constrain count and rate fields. Status
schemas enforce state-specific reason codes and suppressed participant counts.
Contribution floor schemas require the explicit override field for any floor
below the default of the declared privacy mechanism, and contribution
declarations accept bands only, never exact local counts.

## Catalog

```python
from openmed.training.private_training_schemas import (
    build_private_training_schemas,
    build_schema,
    render_private_training_schemas,
    render_schema,
)

catalog = build_private_training_schemas()
# keys: federated_round_lifecycle, federated_round_schedule,
#       federated_round_status, federated_update_metadata,
#       federated_aggregate_metric
everything = build_private_training_schemas(include_experimental=True)
# adds: federated_round_schedule_v2, federated_contribution_floor_policy,
#       federated_contribution_declaration, federated_round_manifest
#       and the wire-record schemas listed under "Experimental schemas"
lifecycle = build_schema("federated_round_lifecycle")
stable = render_private_training_schemas()
```

Each builder returns a fresh mapping. Mutating an export cannot affect later
builds. Unknown names raise `PrivateTrainingSchemaError` listing the valid
catalog names, stable and experimental, without echoing input.

## Registry entries

Every cataloged schema is registered once in the public schema contract
registry (`openmed.core.schemas.contract_registry`) with owner
`private-learning`, its declared and semver versions and its stability:

| Name | `$id` | Declared version | Version | Stability |
| --- | --- | --- | --- | --- |
| `federated_round_lifecycle` | `urn:openmed:training:federated_round_lifecycle:openmed.training.federated_round.v1` | `openmed.training.federated_round.v1` | `1.0.0` | `stable` |
| `federated_round_schedule` | `urn:openmed:training:federated_round_schedule:openmed.training.federated_schedule.v1` | `openmed.training.federated_schedule.v1` | `1.0.0` | `stable` |
| `federated_round_status` | `urn:openmed:training:federated_round_status:openmed.training.federated_status.v1` | `openmed.training.federated_status.v1` | `1.0.0` | `stable` |
| `federated_update_metadata` | `urn:openmed:training:federated_update_metadata:openmed.training.federated_update_metadata.v1` | `openmed.training.federated_update_metadata.v1` | `1.0.0` | `stable` |
| `federated_aggregate_metric` | `urn:openmed:training:federated_aggregate_metric:openmed.training.federated_metric.v1` | `openmed.training.federated_metric.v1` | `1.0.0` | `stable` |
| `federated_round_schedule_v2` | `urn:openmed:training:federated_round_schedule:openmed.training.federated_schedule.v2` | `openmed.training.federated_schedule.v2` | `2.0.0` | `experimental` |
| `federated_contribution_floor_policy` | `urn:openmed:training:federated_contribution_floor_policy:openmed.training.federated_contribution_floor_policy.v1` | `openmed.training.federated_contribution_floor_policy.v1` | `1.0.0` | `experimental` |
| `federated_contribution_declaration` | `urn:openmed:training:federated_contribution_declaration:openmed.training.federated_contribution.v1` | `openmed.training.federated_contribution.v1` | `1.0.0` | `experimental` |
| `federated_round_manifest` | `urn:openmed:training:federated_round_manifest:openmed.training.federated.round_manifest.v1` | `openmed.training.federated.round_manifest.v1` | `1.0.0` | `experimental` |
| `federated_client_capabilities` | `urn:openmed:training:federated_client_capabilities:openmed.training.federated.client_capabilities.v1` | `openmed.training.federated.client_capabilities.v1` | `1.0.0` | `experimental` |
| `federated_protocol_profile` | `urn:openmed:training:federated_protocol_profile:openmed.training.federated.protocol_profile.v1` | `openmed.training.federated.protocol_profile.v1` | `1.0.0` | `experimental` |
| `federated_secure_aggregation_parameters` | `urn:openmed:training:federated_secure_aggregation_parameters:openmed.training.federated.secure_aggregation_parameters.v1` | `openmed.training.federated.secure_aggregation_parameters.v1` | `1.0.0` | `experimental` |
| `federated_masking_key_advertisement` | `urn:openmed:training:federated_masking_key_advertisement:openmed.training.federated.masking_key_advertisement.v1` | `openmed.training.federated.masking_key_advertisement.v1` | `1.0.0` | `experimental` |
| `federated_masking_roster` | `urn:openmed:training:federated_masking_roster:openmed.training.federated.masking_roster.v1` | `openmed.training.federated.masking_roster.v1` | `1.0.0` | `experimental` |
| `federated_masked_update` | `urn:openmed:training:federated_masked_update:openmed.training.federated.masked_update.v1` | `openmed.training.federated.masked_update.v1` | `1.0.0` | `experimental` |
| `federated_unmask_request` | `urn:openmed:training:federated_unmask_request:openmed.training.federated.unmask_request.v1` | `openmed.training.federated.unmask_request.v1` | `1.0.0` | `experimental` |
| `federated_self_mask_reveal` | `urn:openmed:training:federated_self_mask_reveal:openmed.training.federated.self_mask_reveal.v1` | `openmed.training.federated.self_mask_reveal.v1` | `1.0.0` | `experimental` |
| `federated_share_key_advertisement` | `urn:openmed:training:federated_share_key_advertisement:openmed.training.federated.share_key_advertisement.v1` | `openmed.training.federated.share_key_advertisement.v1` | `1.0.0` | `experimental` |
| `federated_recovery_roster` | `urn:openmed:training:federated_recovery_roster:openmed.training.federated.recovery_roster.v1` | `openmed.training.federated.recovery_roster.v1` | `1.0.0` | `experimental` |
| `federated_encrypted_share` | `urn:openmed:training:federated_encrypted_share:openmed.training.federated.encrypted_share.v1` | `openmed.training.federated.encrypted_share.v1` | `1.0.0` | `experimental` |
| `federated_recovery_share_reveal` | `urn:openmed:training:federated_recovery_share_reveal:openmed.training.federated.recovery_share_reveal.v1` | `openmed.training.federated.recovery_share_reveal.v1` | `1.0.0` | `experimental` |
| `federated_aggregate_commitment` | `urn:openmed:training:federated_aggregate_commitment:openmed.training.federated.aggregate_commitment.v1` | `openmed.training.federated.aggregate_commitment.v1` | `1.0.0` | `experimental` |
| `federated_aggregate_inclusion_receipt` | `urn:openmed:training:federated_aggregate_inclusion_receipt:openmed.training.federated.aggregate_inclusion_receipt.v1` | `openmed.training.federated.aggregate_inclusion_receipt.v1` | `1.0.0` | `experimental` |
| `federated_aggregate_exclusion_receipt` | `urn:openmed:training:federated_aggregate_exclusion_receipt:openmed.training.federated.aggregate_exclusion_receipt.v1` | `openmed.training.federated.aggregate_exclusion_receipt.v1` | `1.0.0` | `experimental` |
| `federated_fixed_point_codec` | `urn:openmed:training:federated_fixed_point_codec:openmed.training.federated.fixed_point_codec.v1` | `openmed.training.federated.fixed_point_codec.v1` | `1.0.0` | `experimental` |
| `federated_identity_request` | `urn:openmed:training:federated_identity_request:openmed.training.federated.identity_request.v1` | `openmed.training.federated.identity_request.v1` | `1.0.0` | `experimental` |
| `federated_identity_record` | `urn:openmed:training:federated_identity_record:openmed.training.federated.identity_record.v1` | `openmed.training.federated.identity_record.v1` | `1.0.0` | `experimental` |
| `federated_identity_ledger` | `urn:openmed:training:federated_identity_ledger:openmed.training.federated.identity_ledger.v1` | `openmed.training.federated.identity_ledger.v1` | `1.0.0` | `experimental` |
| `federated_round_credential` | `urn:openmed:training:federated_round_credential:openmed.training.federated.round_credential.v1` | `openmed.training.federated.round_credential.v1` | `1.0.0` | `experimental` |
| `federated_envelope` | `urn:openmed:training:federated_envelope:openmed.training.federated.envelope.v1` | `openmed.training.federated.envelope.v1` | `1.0.0` | `experimental` |
| `federated_label_coverage_declaration` | `urn:openmed:training:federated_label_coverage_declaration:openmed.training.federated_label_coverage.v1` | `openmed.training.federated_label_coverage.v1` | `1.0.0` | `experimental` |
| `federated_holdout_evidence` | `urn:openmed:training:federated_holdout_evidence:openmed.training.federated_holdout_split.evidence.v1` | `openmed.training.federated_holdout_split.evidence.v1` | `1.0.0` | `experimental` |

```python
from openmed.core.schemas.contract_registry import default_schema_contract_registry

registry = default_schema_contract_registry()
contract = registry.resolve(
    "urn:openmed:training:federated_round_status:openmed.training.federated_status.v1"
)
assert contract.owner == "private-learning"
assert registry.check() == ()  # every contract matches the schema it builds
```

The registrations live in `PRIVATE_TRAINING_SCHEMA_REGISTRATIONS`, next to the
builders, and cover both the stable and the experimental builders. They spell
out each released `$id` and version instead of deriving
them, so a builder without a registration, a registration without a builder,
or a builder whose `$id` or version changes without its registration fails
`register_schema_contracts()` or `registry.check()`. Registration does not
change the schemas: `render_private_training_schemas()` stays byte-identical.

The `urn:openmed:training:` ids are released and are not renamed in a minor
release. When the schema-id form changes, the new id becomes the contract's
`schema_id` and the released one is kept in `legacy_ids`, so both resolve to
the same contract. Private-learning schemas added in v4.2 register with
stability `experimental`.

The same registrations add each schema as a stored-record family in the
record migration registry (`openmed.core.record_migrations.default_registry()`),
under its catalog name at its declared version. A record is identified by the
family prefix of its `schema_version` label, so a later `v2` record is
recognised as the same family and needs a registered migrator. The v2 schedule
is therefore not a family of its own: its records identify as
`federated_round_schedule` at `openmed.training.federated_schedule.v2`. No
migration edges exist yet.

## Experimental schemas

The private-learning schemas added in v4.2 live in
`EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS`, outside the stable catalog:
`federated_round_schedule_v2`, `federated_contribution_floor_policy`,
`federated_contribution_declaration`, `federated_round_manifest` and the
[wire-record schemas](#wire-record-schemas). They may change in a minor
release until private learning reaches general availability. `build_schema()`
builds each of them by name.

### Round-manifest schema

`federated_round_manifest` describes the
[federated round manifests](federated-round-manifests.md) a site checks
before it runs anything:

```python
from openmed.training.private_training_schemas import (
    build_private_training_schemas,
    build_schema,
    render_private_training_schemas,
)

manifest_schema = build_schema("federated_round_manifest")
everything = build_private_training_schemas(include_experimental=True)
stable = render_private_training_schemas()  # unchanged, no experimental entry
```

The default `build_private_training_schemas()` and
`render_private_training_schemas()` output is byte-identical to the stable
catalog. Experimental work never changes an embedded stable artifact. The
manifest schema has a `$comment` marking it experimental, and it may change
in a minor release until private learning reaches general availability.

The schema binds the manifest's field sets at every level, the schema
version, the digest pattern, the optimizer and example-count-band enums, and
the numeric bounds to the Python sources. It embeds the stable schedule and
update-parameter subschemas without their `$id`, so everything resolves
offline. Building it imports the experimental manifest module, while
importing the catalog module and building the stable catalog do not.

These checks stay in the Python validator
(`FederatedRoundManifest.from_dict()` and `verify_round_manifest()`):

- round binding: round 0 has no previous digest, and later rounds must name
  one;
- a clipping norm is set exactly when the update policy requires clipping;
- noise requires clipping, and a budget requires noise;
- the quorum is at least the minimum group size, and the maximum cohort is
  at least the quorum;
- the parameter element budget;
- digest drift against a trusted reference, and protocol-profile binding.

### Wire-record schemas

Every v4.2 record that crosses a site/coordinator boundary and has a strict
parser in its module is cataloged, so an external implementation can check a
payload offline before it reaches the parser:

| Name | Record | Module |
| --- | --- | --- |
| `federated_client_capabilities` | `FederatedClientCapabilities` | `openmed.training.federated.capabilities` |
| `federated_protocol_profile` | `FederatedProtocolProfile` | `openmed.training.federated.protocol` |
| `federated_secure_aggregation_parameters` | `SecureAggregationParameters` | `openmed.training.federated.secure_shares` |
| `federated_masking_key_advertisement` | `MaskingKeyAdvertisement` | `openmed.training.federated.secure_shares` |
| `federated_masking_roster` | `MaskingRoster` | `openmed.training.federated.secure_shares` |
| `federated_masked_update` | `MaskedUpdate` (canonical JSON, base64 residues) | `openmed.training.federated.secure_shares` |
| `federated_unmask_request` | `UnmaskRequest` | `openmed.training.federated.secure_shares` |
| `federated_self_mask_reveal` | `SelfMaskReveal` | `openmed.training.federated.secure_shares` |
| `federated_share_key_advertisement` | `ShareKeyAdvertisement` | `openmed.training.federated.dropout_recovery` |
| `federated_recovery_roster` | `RecoveryRoster` | `openmed.training.federated.dropout_recovery` |
| `federated_encrypted_share` | `EncryptedShare` | `openmed.training.federated.dropout_recovery` |
| `federated_recovery_share_reveal` | `RecoveryShareReveal` | `openmed.training.federated.dropout_recovery` |
| `federated_aggregate_commitment` | `AggregateCommitment` | `openmed.training.federated.aggregate_commitment` |
| `federated_aggregate_inclusion_receipt` | `AggregateInclusionReceipt` | `openmed.training.federated.aggregate_commitment` |
| `federated_aggregate_exclusion_receipt` | `AggregateExclusionReceipt` | `openmed.training.federated.aggregate_commitment` |
| `federated_fixed_point_codec` | `FixedPointCodec` | `openmed.training.federated.fixed_point` |
| `federated_identity_request` | `FederatedIdentityRequest` | `openmed.training.federated.identity` |
| `federated_identity_record` | `FederatedIdentityRecord` | `openmed.training.federated.identity` |
| `federated_identity_ledger` | `FederatedIdentityLedger.to_dict()` | `openmed.training.federated.identity` |
| `federated_round_credential` | `FederatedRoundCredential` | `openmed.training.federated.identity` |
| `federated_envelope` | `FederatedEnvelope` (canonical JSON, base64 payload) | `openmed.training.federated.transport` |
| `federated_label_coverage_declaration` | `FederatedLabelCoverageDeclaration` | `openmed.training.federated_label_coverage` |
| `federated_holdout_evidence` | `SiteHoldoutEvidence` | `openmed.training.federated_holdout_split` |

```python
from openmed.training.private_training_schemas import build_schema

capabilities = build_schema("federated_client_capabilities")
assert capabilities["$id"].startswith("urn:openmed:training:")
```

Each builder binds the record's field sets, enum values, identifier and key
patterns and numeric bounds to the defining module and raises
`PrivateTrainingSchemaError` when a field set drifts. It imports that module
only when it runs. The schemas are structural pre-checks: the module parser
still owns sorted order, cross-field rules (a threshold below the participant
limit, event-specific identity fields, a non-empty exclusion neighbour),
signatures, payload digests, ring and Merkle arithmetic and the canonical byte
encoding of masked updates and envelopes.

Versions that stay uncataloged are listed with a reason in the schema-coverage
test (`tests/unit/training/test_private_training_schema_coverage.py`):
internal-only records such as journals, ledgers, checkpoints and site-local
receipts, report-only records, and experimental v4.2 records whose catalog
schema is due before GA because they have no strict parser yet or still
change in this release. A stale entry fails that test, so the list shrinks as
schemas land.

The [private artifact guard](private-artifact-guard.md) accepts only the
records among these that describe artifacts. Protocol messages, which carry
round pseudonyms, keys, signatures, seeds, ciphertexts or masked values, stay
out of its default catalog.

## Offline structural validation

Reject non-finite JSON literals and overflowing floats at the parsing boundary.
Enable format checking for calendar-valid schedule timestamps, and use a
registry that rejects external fetches:

```python
import json
import math

from jsonschema import Draft202012Validator
from referencing import Registry
from openmed.training.private_training_schemas import build_schema


def reject_nonfinite(value):
    raise ValueError("non-finite JSON number")


def parse_finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("non-finite JSON number")
    return parsed


def reject_remote_resolution(uri):
    raise ValueError("external schema resolution is disabled")


raw_json = '{"schema_version":"openmed.training.federated_round.v1","state":"collecting"}'
payload = json.loads(
    raw_json, parse_constant=reject_nonfinite, parse_float=parse_finite_float
)
validator = Draft202012Validator(
    build_schema("federated_round_lifecycle"),
    registry=Registry(retrieve=reject_remote_resolution),
    format_checker=Draft202012Validator.FORMAT_CHECKER,
)
validator.validate(payload)
```

## Semantic validation

Schema validation is the first gate. Draft 2020-12 cannot express arbitrary
comparisons or arithmetic between fields. Python constructors and validators
remain required for schedule ordering, phase durations and the minimum phase
length implied by the clock skew bound, count thresholds
and completion bands, sorted digest references, clipping and interval ordering,
shape products, total element counts, unique parameter names, update-policy
compatibility, the contribution batch floor not exceeding the example floor,
and contract and update digest bindings. JSON Schema also treats integral
numbers such as `1.0` as integers, while some Python contracts require actual
`int` values.

For aggregate metrics, pass the structurally validated mapping to
`FederatedMetricEnvelope.from_dict(payload)`. For updates, use
`FederatedUpdateMetadata.from_dict(payload, policy=policy)` with the caller's
local `FederatedUpdatePolicy`. For contributions, parse with
`FederatedContributionDeclaration.from_dict(payload)` and decide with
`check_federated_contribution()` against the coordinator's own
`FederatedContributionFloorPolicy`. For lifecycle, scheduling and round
status, construct them through the existing Python APIs from validated
aggregate inputs. All these checks run locally; no schema registry or network
is needed.
