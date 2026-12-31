# Multimodal Abstention Reasons

Image, document, waveform, and audio pipelines should explain why processing
stopped without copying source content into logs or audit artifacts. Use
`AbstentionRecord` for that boundary. Its serialized form contains only a
schema version, a pipeline stage, and a stable reason code.

```python
from openmed.multimodal.abstention import (
    AbstentionReason,
    AbstentionRecord,
    AbstentionStage,
)

record = AbstentionRecord(
    stage=AbstentionStage.INFERENCE,
    reason=AbstentionReason.PHI_UNCERTAINTY,
)
print(record.to_json())
```

```json
{"schema_version":1,"stage":"inference","reason":"phi_uncertainty"}
```

There is intentionally no message or context field. Do not add OCR text,
transcripts, pixel data, DICOM values, paths, URLs, prompts, or provider error
text beside this record. Keep operational detail in a separate private system
whose retention and access policy is appropriate for PHI.

## Stages and allowed reasons

| Stage | Allowed reason codes |
| --- | --- |
| `preflight` | `unsupported_media`, `resource_limit`, `provider_unavailable` |
| `decode` | `malformed_media`, `resource_limit`, `low_quality` |
| `inference` | `resource_limit`, `low_quality`, `phi_uncertainty`, `speaker_uncertainty`, `temporal_instability`, `provider_unavailable` |
| `post_process` | `resource_limit`, `low_quality`, `phi_uncertainty`, `speaker_uncertainty`, `temporal_instability` |

Use the earliest stage that can make the decision. For example, reject an
unsupported container during preflight and malformed bytes during decode.
Low-quality output belongs to decode, inference, or post-processing depending
on where the measurable quality gate runs.

## Strict parsing

`AbstentionRecord.from_json()` requires exactly these fields:

- `schema_version`: `1` for legacy codes, `2` for the consent, capture,
  language and policy codes, `3` for the generative codes below
- `stage`: one documented stage
- `reason`: one reason allowed for that stage

Unknown fields, unknown values, malformed JSON, unsupported schema versions,
and invalid stage-reason pairs fail closed. Validation errors name the failed
part of the contract but never echo the submitted value.


## Consent, capture, language and policy vocabulary (v2)

The following codes are shared with `ProviderAbstentionCode`. They add no fields,
free-text explanation, consent identity, language tag or captured content.

| Code | Valid stages | Meaning |
| --- | --- | --- |
| `consent_unavailable` | `preflight` | Required consent is missing or cannot be established before processing starts. |
| `consent_withdrawn` | `preflight`, `decode`, `inference`, `post_process` | Previously established consent has been withdrawn; stop at whichever gate observes withdrawal. |
| `capture_interrupted` | `decode`, `inference`, `post_process` | Capture stopped before completion; detected during ingestion, streaming inference or finalization. |
| `language_unsupported` | `preflight`, `inference`, `post_process` | A declared or identified language has no supported local processing path. |
| `language_uncertain` | `inference`, `post_process` | Measured language evidence is missing, conflicting or below the caller's confidence gate. |
| `policy_refused` | `preflight`, `inference`, `post_process` | A policy gate refuses the requested processing or release. |

The earlier stage table describes legacy codes; this table adds the v2 pairs.
Decode validates media, rather than choosing language routes or evaluating
processing/release policy. Consent unavailability gates entry; withdrawal can
stop any stage. Capture interruption requires capture to have started.

Omitting `schema_version` when constructing a record selects the version from
the reason. Legacy codes still produce exactly the same v1 bytes. New codes
produce v2 bytes. An explicit version must match the reason: v1 with a new code,
v2 with a legacy code, booleans, null and unknown versions are rejected by the
wire parser. `ABSTENTION_SCHEMA_VERSION` remains 1 for existing callers. Read
the record’s `schema_version` for its actual wire version.

```python
record = AbstentionRecord(
    stage=AbstentionStage.PREFLIGHT,
    reason=AbstentionReason.CONSENT_UNAVAILABLE,
)
assert record.to_json() == (
    '{"schema_version":2,"stage":"preflight","reason":"consent_unavailable"}'
)
```

This vocabulary does not establish consent, route languages, invoke providers,
or authorize a clinical decision. Session, CLI, REST and Swift adapters adopt
these codes in their own issues. Consequential adapter outputs still require
explicit reviewer confirmation and a non-diagnostic notice.

## Generative output vocabulary (v3)

Small language, reasoning and vision models report why they withheld output
with six version 3 codes. Each code is valid only at `inference` and
`post_process`; `preflight` and `decode` refuse them, because nothing has been
generated yet.

| Code | Meaning |
| --- | --- |
| `insufficient_evidence` | No generated claim is bound to source evidence, so nothing can be released. |
| `unsupported_claim` | A generated claim cites nothing, or cites outside the source. |
| `schema_incomplete` | Generation stopped inside a constrained structure, for example at the token limit. |
| `schema_violation` | Generated output failed strict schema validation. |
| `context_exceeded` | The input does not fit the model's context window; the source is not truncated. |
| `provider_unqualified` | No matching qualification evidence covers the selected provider. |

```python
from openmed.multimodal.abstention import (
    GENERATIVE_ABSTENTION_REASONS,
    AbstentionReason,
    AbstentionRecord,
    AbstentionStage,
)

record = AbstentionRecord(
    stage=AbstentionStage.POST_PROCESS,
    reason=AbstentionReason.UNSUPPORTED_CLAIM,
)
assert record.reason in GENERATIVE_ABSTENTION_REASONS
assert record.to_json() == (
    '{"schema_version":3,"stage":"post_process","reason":"unsupported_claim"}'
)
```

As with the earlier versions, the codes add no fields: no claim text, citation,
prompt, schema path or model output travels with the record. Callers keep that
detail, if they keep it at all, under their own retention policy.
`ABSTENTION_LATEST_SCHEMA_VERSION` is `3`; `ABSTENTION_SCHEMA_VERSION` stays `1`.

This vocabulary only names the outcomes. Grounded generation, constrained
decoding, the Foundation Models runtime and provider qualification adopt the
codes in their own issues. `ProviderAbstentionCode` and the provider-result
envelope do not accept them yet; they need their own version-aware adoption.

## Readers pinned to an older version

`AbstentionRecord.from_json()` and `from_dict()` accept `max_schema_version`,
the newest wire version the caller understands (default `3`). A reader pinned to
version 2 refuses a version 3 record, and a version 3 code relabelled as
version 2, with the fixed error `schema_version is newer than reader supports`.
It never maps an unknown or newer code onto an older one.

```python
import pytest

wire = '{"schema_version":3,"stage":"inference","reason":"schema_violation"}'
with pytest.raises(ValueError, match="newer than reader supports"):
    AbstentionRecord.from_json(wire, max_schema_version=2)
```

The same rule refuses version 2 codes in a version 1 reader and any
`schema_version` above the reader's limit. Values other than `1`, `2` or `3`
for `max_schema_version` raise `max_schema_version is unsupported`.

## OpenMedKit

OpenMedKit mirrors the record as `MultimodalAbstentionRecord`, with
`MultimodalAbstentionStage`, `MultimodalAbstentionReason` and value-free
`MultimodalAbstentionRecordError` codes. Python and Swift replay the same
synthetic vectors in `tests/fixtures/multimodal/abstention_v3.json`: every
stage and reason pair, records read by version 1, 2 and 3 readers, and refusals
with shared codes such as `reason_not_valid_for_stage` and
`schema_version_newer_than_reader`.

```swift
let record = try MultimodalAbstentionRecord(stage: .inference, reason: .contextExceeded)
let wire = record.toJSON()  // {"schema_version":3,"stage":"inference","reason":"context_exceeded"}
_ = try MultimodalAbstentionRecord.fromJSON(wire)  // accepted
_ = try MultimodalAbstentionRecord.fromJSON(wire, maxSchemaVersion: 2)  // throws .schemaVersionNewerThanReader
```

Regenerate the vectors after changing a stage table with
`python -m tests.unit.multimodal.test_abstention --write`.

## JSON Schema drift expectations

The [multimodal JSON Schema exporter](json-schemas.md) validates every wire
version. It must preserve the closed v1 enum and stage pairs, keep a separate
branch per version restricted to that version's codes and their pairs above, and
keep `additionalProperties: false`. The provider-result branch must bind
`openmed.multimodal.provider_result.v2` to outcome `abstention` and a new code;
all other existing records remain `openmed.multimodal.provider_result.v1`.
Version-specific identifiers and pinned schema/catalog digests must be updated
when those definitions land. Drift tests must compare every stage/code/version
combination with the Python loaders, reject unknown/free-text fields, and retain
the synthetic v1 golden bytes in `tests/fixtures/multimodal/abstention_v1.json`.
Do not widen a published v1 enum or mechanically substitute the latest version
constant for every record's version. Containers carrying these reasons need
their own version-aware adoption before emitting new codes.
