# Policy receipts and evidence references

OpenMed has many bespoke receipts (MCP consent receipts, audio destruction
receipts, dataset export receipts, audit reports). Two shared records let them
be checked by one verifier and cited from other evidence:

- `PolicyReceipt` (platform contract item P1) records that one
  policy-governed operation happened and what it decided.
- `EvidenceRef` (platform contract item E1) points at one piece of evidence by
  digest without carrying it.

Both live in `openmed.core.schemas` and ship as JSON Schemas next to the span
record: `load_schema("policy_receipt")` and `load_schema("evidence_ref")`
(`openmed/core/schemas/json/`). They are value-free: they hold controlled
codes, counts, count bands, digests, lowercase labels, flags, schema
identifiers and evidence references only, never source text, replacements,
identifiers, file paths, URLs, credentials or per-record metrics. Validation
errors carry a reason code and, for known members, the member name; they never
echo an input value.

## EvidenceRef

```json
{
  "schema_version": 1,
  "kind": "digest",
  "evidence_type": "round_manifest",
  "digest": "sha256:<64 hex>",
  "media_type": "application/json",
  "evidence_schema": "openmed.training.federated_round.v1",
  "locator": "art_<opaque id>"
}
```

| Member | Meaning |
| --- | --- |
| `kind` | `digest` for a whole artifact, `text_span` for a `[start, end)` range of Unicode scalar offsets inside one. |
| `evidence_type` | Controlled token naming the evidence. |
| `digest` | `sha256:` digest of the referenced content, or a keyed `hmac-sha256:` digest such as a span's `text_hash`. |
| `media_type` | Optional IANA media type. |
| `evidence_schema` | Optional schema identifier of the referenced document. |
| `locator` | Optional opaque artifact id (Journey opaque-id grammar). Never a path or URL. |
| `location` | `{"start", "end"}` for `text_span`; not allowed for `digest`. |

Optional members are omitted when unset. `text_span` uses the coordinate
shape of the Journey `EvidenceLocator` `text_span` location, so later kinds
can reuse the other Journey coordinate shapes (`page_box`, `table_cell` and so
on) additively.

```python
from openmed.core.schemas import EvidenceRef

manifest = EvidenceRef.for_json("round_manifest", {"round": 3})
span = EvidenceRef.for_text_span(text_hash, 4, 13)
```

`for_json` digests the RFC 8785 canonical JSON of the document and drops the
document; `for_bytes` does the same for bytes.

## PolicyReceipt

Every member is always present, so the wire shape is stable. An unsigned
receipt carries `"signature": null`.

| Member | Meaning |
| --- | --- |
| `receipt_type` | Dotted controlled name of what the receipt attests, for example `private_learning.round_outcome`. |
| `decision` | Controlled outcome token, for example `accepted`, `rejected`, `ready` or `blocked`. |
| `source_schema` | Schema identifier of the record the receipt was projected from, or `null`. |
| `policy` | `{"policy_id", "version", "digest"}` or `null`. |
| `reason_codes` | Sorted, unique controlled codes. |
| `counts` | Non-negative integers keyed by controlled names. |
| `count_bands` | Coarse bands such as `ge_10`, for counts too small to publish exactly. |
| `digests` | `sha256:`/`hmac-sha256:` digests keyed by controlled names. |
| `labels` | Lowercase controlled tokens keyed by controlled names (for example a stability label or a source commit). |
| `flags` | Booleans keyed by controlled names. |
| `evidence` | `EvidenceRef` objects in canonical order. |
| `issued_at` | Caller-supplied UTC time (`YYYY-MM-DDTHH:MM:SSZ`) or `null`. The envelope never reads a clock. |
| `signature` | `{"algorithm": "HMAC-SHA256", "key_id", "value"}` or `null`. |

No member is a float, so the canonical form is RFC 8785 JSON (the encoding
portable bundles use). For these ASCII-only, float-free documents the bytes
equal the sorted compact JSON that `AuditReport` signs, and
`receipt_digest` equals `stable_hash` of the unsigned receipt.

### Signing and verification

```python
from openmed.core.schemas import PolicyReceipt, verify_policy_receipt

receipt = PolicyReceipt(
    receipt_type="private_learning.round_outcome",
    decision="accepted",
    counts={"accepted_updates": 5},
)
signed = receipt.sign(key, key_id="site-key-2026-11")
result = verify_policy_receipt(signed.to_json(), key)
assert result.valid and result.reason_code == "verified"
```

The signature is HMAC-SHA256 over the canonical bytes of the receipt without
its `signature` member, with a caller-supplied key. OpenMed ships no key and
refuses an empty one (`signing_key_missing`). `receipt_digest` identifies the
content independently of the signature. Verification is offline and returns a
reason code instead of raising for a bad receipt:

| Reason code | Meaning |
| --- | --- |
| `verified` | The signature matches. |
| `receipt_invalid` | The receipt does not parse against the schema. |
| `receipt_unsigned` | `signature` is `null`. |
| `receipt_not_recorded` | The value is the `not_recorded` marker of a migrated record (see below). |
| `signature_algorithm_unsupported` | The algorithm is not `HMAC-SHA256`. |
| `signature_key_mismatch` | The receipt names a different `key_id` than the one expected. |
| `signature_mismatch` | Any member changed after signing, or the key is wrong. |

For a complete run, see the
[policy receipt round-trip example](https://github.com/maziyarpanahi/openmed/blob/master/examples/policy_receipt_roundtrip.py).
It signs a synthetic receipt with a throwaway key, verifies it, and shows the
reason codes for a changed count, a different `key_id` and an unsigned copy.

Key rotation and revocation are the caller's policy: resolve the key from the
receipt's `key_id` with your own key store before calling
`verify_policy_receipt`.

From the CLI, verify a signed receipt file offline using `--key-file`:

```bash
openmed receipt verify receipt.json --key-file site-hmac.key --key-id site-key-2026-11 --json
```

The command strips one trailing newline from `--key-file`, never prints the key
or signature value, and exits `0` when valid, `1` when verification fails, or
`2` if the receipt or key file is missing/empty.

### Records written before receipts

A receipt cannot be issued after the fact for an operation that happened
before its producer issued receipts. Record migrators put a marker in the
receipt slot instead:

```json
{"status": "not_recorded", "receipt_type": "decision"}
```

`not_recorded_receipt(receipt_type)` builds it and `is_not_recorded_receipt`
recognizes it. It holds no digests, counts or signature, and
`verify_policy_receipt` reports it as `receipt_not_recorded`, never as valid.
Treat it as absence of policy evidence, like an unsigned receipt. A mapping
with any other member is not a marker and fails as `receipt_invalid`.

## De-identification results

Every `DeidentificationResult` returned by `deidentify()`, a `Pipeline` or a
batch run carries a `PolicyReceipt` in `receipt` (`to_dict()["receipt"]`). It
records the policy id, version and digest, the method, language, model and
detectors, and span counts by canonical label, and it is signed when the
caller passes `receipt_key`. See
[De-identification API](deidentification.md#policy-receipt).

## REST responses

Every `POST /v1/decisions` response carries a `receipt` member; see
[fixed-option decision receipts](fixed-option-decisions.md#policy-receipts)
and the [5.0 migration guide](../migration/4.3-to-5.0.md#decision-receipts).

Every forwarded `POST /privacy-gateway/complete` response carries a
`privacy_gateway.completion` receipt in place of the 4.x `audit` hash; see the
[REST service reference](../rest-service.md#post-privacy-gatewaycomplete) and
the [5.0 migration guide](../migration/4.3-to-5.0.md#privacy-gateway-receipts).

The local privacy proxy attaches a `privacy_proxy.chat_completion` receipt to
every successful chat completion: a top-level `openmed_receipt` on JSON
responses and a final chunk with empty `choices` before `data: [DONE]` on
streams. See [Local privacy proxy](../service/privacy-proxy.md#policy-receipts)
and the [5.0 migration guide](../migration/4.3-to-5.0.md#privacy-proxy-receipts).

Every `POST /pii/deidentify` success body has a `receipt` member: the library
result receipt re-keyed with the service receipt key and the response time,
so it matches the Python receipt for the same input apart from `issued_at`,
the keyed digests and the signature. `Prefer: return=receipt` and
`include_receipt=true` are accepted and change nothing.

`POST /pii/deidentify/stream` ends with one `receipt` line after the `final`
line, or after an in-band error line:

```json
{"type": "receipt", "receipt": {"receipt_type": "deidentification",
  "decision": "completed", "source_schema": "openmed.deidentification_stream.v1",
  "counts": {"chunks": 2, "documents": 1, "entities": 1, "entities.PERSON": 1},
  "digests": {"input_text": "hmac-sha256:...", "output_text": "hmac-sha256:..."},
  "...": "..."}}
```

Its counts cover the completed document only. After a `timeout`, `bad_request`
or `internal_error` line the receipt has `decision: "failed"`, the error code
as its only reason code, `documents: 0`, no span counts and no output digest.
The `output_text` digest covers the concatenated `redacted_text` of the chunk
lines. The transport bounds (event cap, write idle) and a client disconnect
end the stream without a receipt.

The service signs receipts with HMAC-SHA256 when it has a receipt signing key
(`OPENMED_SERVICE_RECEIPT_SIGNING_KEYRING_FILE`, or
`OPENMED_SERVICE_RECEIPT_SIGNING_SECRET` / `..._SECRET_FILE` with an optional
`OPENMED_SERVICE_RECEIPT_SIGNING_KEY_ID`). Without one the receipt is unsigned
and has no content digests. A configured key that cannot be read fails the
request with `internal_error` before the model runs.

See the [migration guide](../migration/4.3-to-5.0.md#rest-deidentification-receipts)
for the de-identification change.

## MCP tool results

The MCP tools `openmed_deidentify` and `openmed_extract_pii` (version `2.0.0`)
return a required `receipt` member, declared in their registry output schemas
and in `openmed/interop/tools.json`:

- `openmed_deidentify` returns the de-identification result receipt described
  above.
- `openmed_extract_pii` returns a `pii_extraction` receipt
  (`source_schema` `openmed.pii_extraction_result.v1`) built with
  `openmed.core.deidentification_receipt.build_pii_extraction_receipt`: the
  model label, language, `detector.ml` flag and span counts by canonical label
  (each raw label normalized with `normalize_label`). Extraction redacts
  nothing, so the receipt has no policy, method or actions.

The MCP server holds no receipt key, so both receipts are unsigned
(`"signature": null`, no content digests).

## gRPC responses

The gRPC `Deidentify` and `StreamDeidentify` RPCs return the receipt as an
`openmed.service.v1.PolicyReceipt` message that mirrors this envelope member
for member: `DeidentifyResponse.receipt` on every response, and
`DeidentifyStreamResponse.receipt` on the final stream message only. An unset
optional or message field is the JSON `null`. The receipt is built exactly as
the REST receipt for the same input and signed with the same receipt key
settings, so it matches the REST receipt apart from `issued_at` and the
signature. A failed gRPC stream ends with a status and carries no receipt.
`openmed.service.grpc_server.policy_receipt_to_dict` converts the message
back to the JSON object that `verify_policy_receipt` checks. See
[gRPC policy receipts](../serving/grpc.md#policy-receipts).

## Projections

Bespoke receipts keep their own shape and project onto the envelope. A class
either implements `to_policy_receipt()` (the `SupportsPolicyReceipt`
protocol) or registers a projection function:

```python
from openmed.core.schemas import (
    PolicyReceipt,
    project_policy_receipt,
    register_policy_receipt_projection,
)

def _project(record: DatasetExportReceipt) -> PolicyReceipt:
    return PolicyReceipt(
        receipt_type="dataset_export",
        decision="completed",
        digests={"output": record.output_digest},
        counts={"files": len(record.created_files)},
    )

register_policy_receipt_projection(DatasetExportReceipt, _project)
envelope = project_policy_receipt(export_receipt)
```

Registrations are keyed by the exact class, so a subclass never inherits a
parent's projection silently. `PolicyReceiptProjectionRegistry` gives an
isolated registry for tests and conformance checks.

## Scope of schema version 1

This is the minimal contract. Planned extensions build on it rather than
adding parallel envelopes:

- Private-learning receipts project onto the envelope and release-gate and
  round evidence cite artifacts through digest-kind `EvidenceRef` values
  (#5309, #5310, #5311).
- De-identification results carry a `PolicyReceipt` (#5107); the REST
  de-identification routes, the MCP tools, the gRPC RPCs and the privacy
  gateway return one (#5108, #5111, #5165, #5110).
- Fixed-option decision results carry a `decision` receipt (#5109),
  forwarded privacy-gateway requests a `privacy_gateway.completion` receipt
  (#5110), and privacy-proxy chat completions a
  `privacy_proxy.chat_completion` receipt (#5094).
- `OpenMedSpan.evidence` becomes a list of `EvidenceRef` locators, with
  further located kinds (#5261, #5092, #5100).
