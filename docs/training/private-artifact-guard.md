# Private-training artifact guard

Private-training records are validated one at a time, but the files that leave
a site or a coordinator are usually assembled: round reports, evidence
bundles, checkpoint sidecars, JSONL logs and plain-text summaries. Assembly is
where a client identifier, an exact patient count, a local metric, an example,
a tensor or a credential can slip in next to otherwise valid fields.

`openmed.training.private_artifact_guard` audits those artifacts before they
are shared or promoted. It is the forbidden-client-data check that the v4.2
release gate runs over private-learning evidence.

The module is experimental (`private_learning`, GA target 7.0). Its codes,
catalog kinds and report fields may change in a minor release until the
feature reaches GA.

## What it checks

Each JSON record is walked against an allowlisted catalog of closed Draft
2020-12 schemas. The default catalog reuses every stable schema from
[private-training schemas](private-training-schemas.md), the experimental
v4.2 schemas that describe artifacts, and two guard-owned envelopes:

| Kind | Schema version | Purpose |
|---|---|---|
| `federated_round_lifecycle` | `openmed.training.federated_round.v1` | Round state |
| `federated_round_schedule` | `openmed.training.federated_schedule.v1` | Round phase boundaries |
| `federated_round_status` | `openmed.training.federated_status.v1` | Quorum and completion bands |
| `federated_update_metadata` | `openmed.training.federated_update_metadata.v1` | Declared dense update metadata |
| `federated_aggregate_metric` | `openmed.training.federated_metric.v1` | Aggregate metric envelope |
| `federated_update_compatibility` | `openmed.training.federated_update_compatibility.v1` | Two update-schema fingerprints and whether they match |
| `private_training_evidence_bundle` | `openmed.training.private_evidence_bundle.v1` | Up to 256 members, each a kind, a digest and optionally the embedded artifact |
| `federated_round_schedule_v2` | `openmed.training.federated_schedule.v2` | Round phase boundaries with a clock-skew bound (experimental) |
| `federated_contribution_declaration` | `openmed.training.federated_contribution.v1` | Band-only contribution declaration (experimental) |
| `federated_round_manifest` | `openmed.training.federated.round_manifest.v1` | Round manifest (experimental) |
| `federated_client_capabilities` | `openmed.training.federated.client_capabilities.v1` | Content-free client capability envelope (experimental) |
| `federated_protocol_profile` | `openmed.training.federated.protocol_profile.v1` | Protocol profile (experimental) |
| `federated_secure_aggregation_parameters` | `openmed.training.federated.secure_aggregation_parameters.v1` | Secure-aggregation round parameters (experimental) |
| `federated_aggregate_commitment` | `openmed.training.federated.aggregate_commitment.v1` | Commitment to an aggregate and its accepted updates (experimental) |
| `federated_fixed_point_codec` | `openmed.training.federated.fixed_point_codec.v1` | Fixed-point codec declaration (experimental) |
| `federated_holdout_evidence` | `openmed.training.federated_holdout_split.evidence.v1` | Holdout commitment digest and patient-count bands (experimental) |

The other experimental catalog schemas are not artifacts and stay out of the
default catalog. Protocol messages carry round pseudonyms, keys, signatures,
seeds, ciphertexts or masked values by design, and
`federated_contribution_floor_policy`, the label coverage declaration and the
aggregate receipts declare fields that the forbidden vocabulary names
(`min_local_examples`, `labels`, `path`). A record of one of those kinds is
reported as `unknown_artifact_kind` and scanned for forbidden fields, and an
evidence bundle cannot embed it. A new experimental schema is not accepted as
an artifact until the guard lists it.

The record's `schema_version` selects its kind unless you pass `kind=`. A
family can hold several versions, such as the v1 and v2 round schedules, and
each version selects its own kind. A known schema family with a version that
is not cataloged is reported as `schema_version_drift` and still checked
against the family's latest schema, so a drifted artifact cannot hide
forbidden fields.

Findings use these codes:

- **Forbidden data** (`forbidden_data`): `forbidden_site_id`,
  `forbidden_client_id`, `forbidden_patient_count`, `forbidden_local_metric`,
  `forbidden_example`, `forbidden_example_id`, `forbidden_per_record_value`,
  `forbidden_tensor`, `forbidden_gradient`, `forbidden_tokens`,
  `forbidden_raw_text`, `forbidden_message`, `forbidden_path`,
  `forbidden_endpoint` and `forbidden_credential`. The first ten codes in
  `tests/fixtures/private_learning_forbidden.py` use the same names, and the
  guard is tested against every case in that shared catalog.
- **Structure** (`structure`): `unknown_field`, `unknown_nested_payload`,
  `unexpected_value_type`, `value_not_allowed`, `value_out_of_bounds`,
  `missing_required_field`, `oversized_collection`, `oversized_value`,
  `schema_version_drift` and `schema_violation`.
- **Artifact** (`artifact`): `artifact_unreadable`, `artifact_oversized`,
  `artifact_not_utf8`, `binary_artifact_unsupported`,
  `unsupported_artifact_format`, `malformed_json`, `duplicate_key`,
  `non_finite_number`, `non_json_value`, `artifact_too_deep`,
  `empty_artifact`, `too_many_records` and `unknown_artifact_kind`.

Detection works in two independent ways:

- **By field name.** A key that the schema does not allow is classified by a
  fixed vocabulary after folding case and splitting `camelCase` or kebab-case,
  so `client_id`, `clientId` and `hospital_site_id` are all caught. A key the
  vocabulary does not know is `unknown_field` (scalar) or
  `unknown_nested_payload` (object or array). The vocabulary never overrides
  the schema: `participant_count` is allowed where the status schema declares
  it, while `patient_count` is always forbidden.
- **By value.** Inside an unknown field, or in an allowed field whose value
  breaks its pattern, enum or type, strings are classified as credentials
  (through the shared `openmed.core.secrets` detector), URLs, hosts, IP or
  e-mail addresses, filesystem paths, or free text. Nested numeric arrays are
  reported as tensors wherever they appear in unknown content.

Plain-text artifacts (`.txt`, `.md`, `.log`, or `artifact_format="text"`) have
no schema. They are scanned for credentials, URLs and addresses, paths, and
identifier-shaped assignments such as `client_id=`; each finding carries a
character offset instead of a pointer.

## Usage

```python
from pathlib import Path

from openmed.training.private_artifact_guard import (
    PrivateArtifactGuardError,
    audit_private_artifact,
    require_clean_private_artifact,
)

report = audit_private_artifact(Path("round-report.json"))
if not report.passed:
    for finding in report.findings:
        print(finding.code, finding.pointer)

try:
    require_clean_private_artifact(Path("evidence.jsonl"))
except PrivateArtifactGuardError as error:
    print(error)  # finding codes only
```

`audit_private_artifact` accepts a parsed mapping, raw bytes or a path. Plain
strings are rejected because they are ambiguous. `audit_private_artifacts`
audits several inputs and keeps their order without recording paths or file
names. An empty input does not pass.

Evidence bundles can be assembled with `build_private_evidence_bundle`, which
embeds each `(kind, artifact)` pair with its canonical digest from
`private_artifact_digest`. `build_federated_update_compatibility` builds the
compatibility record from two validated `FederatedUpdateMetadata` objects using
`fingerprint_update_schema`.

## Value-free reports

A report holds the guard schema version, the artifact's `sha256:` digest (of
the bytes read, or of canonical JSON for a mapping), the format, the catalog
kinds used, the record count, sorted findings, a truncation flag and the
catalog digest. A finding holds a code, its category, a JSON pointer, a JSONL
line index and a text offset.

No scanned value reaches a report, a log or an exception. Pointer segments are
printed only when they are catalog field names or forbidden-vocabulary names.
Any other key becomes `*<ordinal>`, its zero-based position in its object, so a
key that is itself an identifier is never echoed. For a mapping input the
ordinal refers to the canonical, key-sorted form. Findings carry no per-value
fingerprints, because a hash of a short identifier can be reversed by guessing.

## Failing closed

The guard does no unbounded work and never passes what it cannot read.
`PrivateArtifactGuardLimits` sets the bounds:

| Limit | Default | Exceeded |
|---|---|---|
| `max_bytes` | 8 MiB | `artifact_oversized`, nothing parsed |
| `max_depth` | 32 | `artifact_too_deep`, record not walked |
| `max_items` | 4096 | `oversized_collection` |
| `max_string_length` | 4096 | `oversized_value` |
| `max_records` | 10,000 | `too_many_records` |
| `max_findings` | 256 | `truncated` is set and the report fails |

Missing files, directories, sockets and other non-regular files are
`artifact_unreadable`. Binary content, such as a `.safetensors` checkpoint, is
`binary_artifact_unsupported`; scanning model weights is out of scope. Content
that is not JSON and was not declared as text is
`unsupported_artifact_format`. JSON with duplicate keys, `NaN`, `Infinity` or
overflowing numbers fails at the parsing boundary, because a duplicate key can
hide a value from the scan.

## Extending the catalog

A component that owns another artifact type, such as checkpoint sidecars or a
round manifest, registers its schema instead of weakening the guard:

```python
from openmed.training.private_artifact_guard import (
    PrivateArtifactCatalog,
    audit_private_artifact,
)

catalog = PrivateArtifactCatalog.default().with_schema(
    "checkpoint_sidecar", sidecar_schema
)
report = audit_private_artifact(sidecar, catalog=catalog)
```

A registered schema must be a Draft 2020-12 object schema with an exact,
versioned `schema_version` constant in `required`, `additionalProperties: false`
on every object it describes, no `patternProperties` or
`unevaluatedProperties`, and only fragment-local `$ref` values. `then`,
`else`, `allOf`, `anyOf` and `oneOf` branches may list properties without
closing only when the object that holds them is closed, because they then
narrow an instance that cannot gain a field; elsewhere each branch must be
closed itself. Kinds and schema versions must be unique. A second version of a
cataloged family is accepted only when both schemas have an `$id` made of the
same contract id followed by their own version. The catalog digest changes
with every registered schema, so a report records exactly which rules it was
produced under.

## Limits

The guard reports; it does not remove leaked data, scan binary model files,
verify signatures or digests, account for privacy loss, or certify a
deployment. A clean report means no cataloged rule fired, not that an artifact
is safe to publish under a data-use agreement. Values inside allowed,
pattern-constrained fields are trusted to their schema: a client identifier
cannot be recognized by value alone when it happens to match a field's
pattern. Plain-text artifacts are checked only for the patterns listed above:
prose that names a site or states a count or a metric in words, without an
identifier-shaped assignment, passes. Prefer structured JSON or JSONL
artifacts, which are checked against a closed schema.
