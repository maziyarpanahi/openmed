# Tamper-evident audit log

OpenMed can link de-identification audit reports and value-free audit events
into one ordered, append-only chain. Each report entry commits to the preceding
entry hash, its sequence number, the report reproducibility hash, the input and
de-identified output hashes, and a minimal span summary. Each event entry
commits to the preceding entry hash, its sequence number, an event type and an
allowlisted payload. The retained entry count and head hash also make a
truncated tail detectable when the chain document is verified.

The chain is designed for local compliance evidence. Creation and verification
do not make network calls.

## Create and append

Generate an `AuditReport` with `deidentify(..., audit=True)`, then append it to
a chain file:

```python
from openmed import deidentify
from openmed.core.audit_chain import append_to_chain_file

report = deidentify(
    clinical_text,
    method="mask",
    policy="hipaa_safe_harbor",
    audit=True,
)
entry = append_to_chain_file("audit-chain.json", report)
print(entry.sequence, entry.entry_hash)
```

`append_to_chain_file` loads and verifies an existing chain before adding an
entry. It refuses to append a report whose reproducibility hash no longer
matches the report contents, then atomically replaces the chain document.

For in-memory workflows, use `AuditChain.append()` and `AuditChain.write()`:

```python
from openmed.core.audit_chain import AuditChain

chain = AuditChain()
chain.append(first_report)
chain.append(second_report)
assert chain.verify().valid
chain.write("audit-chain.json")
```

## Verify from the CLI

The existing audit verifier recognizes both individual reports and chain
documents:

```console
openmed audit verify audit-chain.json
```

Use `verify-chain` to verify a chain and confirm that a particular signed report
is one of its entries:

```console
openmed audit verify-chain audit-chain.json \
  --report audit-report.json \
  --key "$OPENMED_AUDIT_KEY"
```

For signed reports, omit `--key` to read `OPENMED_AUDIT_KEY`. Verification fails
when the report signature or reproducibility hash is invalid, the report is not
committed to the chain, or the chain shows insertion, deletion, reordering, or
mutation. Failure output identifies the detected condition with a stable `code`
and the `sequence` number at which verification failed when one can be
identified. In Python, the same values are `ChainVerificationResult.code` and
`ChainVerificationResult.sequence`.

`verify-chain` also verifies a 4.x compliance chain payload (the
`{"genesis_hash": ..., "records": [...]}` document written by the removed
`HashChainAuditLog`) or a version 1 Part 11 export read-only, and reports its
format as `openmed.compliance.audit` or `openmed.part11-audit-trail`.

## Audit events

Compliance and service callers record events in the same chain as
de-identification reports, so one `verify_chain()` call or one
`openmed audit verify-chain` run checks both:

```python
from openmed.compliance import CoreAuditSink, assemble_dsar_package
from openmed.core.audit_chain import AuditChain

chain = AuditChain.load("audit-chain.json")
sink = CoreAuditSink(chain)
assemble_dsar_package(identifiers, vault, audit_sink=sink)
chain.append_event(
    "openmed.service.required_audit.outcome",
    {
        "receipt_id": "rcpt_00000000000000000000000000000000",
        "operation": "synthetic.operation",
        "outcome": "completed",
        "evidence": "complete",
        "reason": "committed",
    },
)
assert chain.verify().valid
chain.write("audit-chain.json")
```

`append_event_to_chain_file(path, event_type, payload)` does the same for a
chain file.

[Part 11 audit trails](../compliance/21-cfr-part-11-audit-trail.md) append
`part11.audit` events to the same chain when you pass it to
`Part11AuditEmitter`, and [DSAR exports](../compliance/gdpr-dsar-export.md)
append `dsar.export` and `dsar.erasure_preview` events through
`CoreAuditSink`. `PrivacyGatewayAuditTrail(chain)` appends one
`privacy_gateway.*` event per [privacy-gateway](../rest-service.md) request,
and `ReidentificationAuditTrail(chain)` appends one `reidentification.*`
event per authorized re-identification attempt.

The model router appends three event types:

| Event type | Appended by |
| --- | --- |
| `model_route.decision` | Every routing decision, allowed or denied, made by the [privacy proxy](../service/privacy-proxy.md#route-decisions-on-the-audit-chain) with `create_app(audit_sink=...)`, the REST privacy gateway on its audit trail, and routed decision backends built with `audit_sink=`. |
| `openmed.service.model_router.shadow_comparison` | `ShadowRunner` for each sampled champion/challenger comparison, as flat `champion_*`, `challenger_*` and `agreement_*` fields. |
| `openmed.service.model_router.route_table_transition` | `RouteTableStore` (and `openmed router promote` / `rollback`) for each change of the active route table. |

They hold provider and route ids, egress classes, reason codes, digests,
counts and flags; never the model alias, an endpoint, a credential path or
request text.

Every payload field is checked against the allowlist registered for its event
type before anything is hashed. Values must be one of these kinds:

| Kind | Accepted values |
| --- | --- |
| `digest`, `digest_list` | `sha256:<hex>` or `hmac-sha256:<hex>` digests |
| `count` | non-negative integers |
| `flag` | booleans |
| `score` | numbers from 0 to 1 |
| `timestamp` | ISO-8601 UTC timestamps ending in `Z` or `+00:00` |
| `code`, `code_list` | lowercase codes without whitespace |
| `label`, `label_list` | opaque identifiers or category labels without whitespace |
| `count_map` | objects mapping labels to counts |

An unlisted field, a missing required field, free text, a nested object or an
unregistered event type raises `AuditEventError` and appends nothing. The
error names the field at most, never the value. Register an application event
type with `openmed.core.audit_events.register_audit_event`. When a chain is
loaded, event types registered in that process are checked against their
allowlist and other event types are checked for value-free kinds only, so a
chain written by another application still verifies.

## What is stored

The chain format is deliberately narrower than an `AuditReport`. A report
entry contains only:

- the sequence number and previous-entry hash;
- the report, input, and de-identified output hashes;
- span start/end offsets, canonical labels, and text hashes; and
- the entry hash.

It does not serialize source or de-identified text, surrogates, context,
detector evidence, mappings, free-form metadata, or residual-risk notes.
An event entry contains its sequence number, previous-entry hash, `kind`
(`event`), event type, allowlisted payload and entry hash. Unknown fields are
rejected when a chain is loaded so uncommitted data cannot be hidden alongside
the verified payload.

## Chain versions

| Version | Holds |
| --- | --- |
| 1 | Report entries, unpruned. |
| 2 | Report entries after pruning, with `base_sequence` and `base_hash`. |
| 3 | Report and event entries, with `base_sequence` and `base_hash` once pruned. |

Report entries hash the same way in every version. Appending the first event
to a version 1 or 2 chain therefore changes only the envelope version; every
existing entry and its hash stay as they were.

## Re-anchoring pre-5.0 chains

5.0 does not append to a 4.x compliance payload or a version 1 Part 11 export,
and rewriting either would destroy its tamper evidence. Re-anchor it instead:

```console
openmed migrate audit-chain legacy-chain.json --output audit-chain.json
openmed audit verify-chain audit-chain.json --legacy legacy-chain.json
```

`openmed migrate audit-chain` verifies the legacy document first and refuses a
broken one, naming the failing sequence number. It then writes a new version 3
chain whose first entry is an `audit_chain.anchor` event recording the legacy
format and version, its entry count, genesis and head hashes, the Part 11
trail hash when there is one, and the `sha256:` digest of the legacy file's
exact bytes. The legacy file is opened read-only and never modified, and an
existing output file is never overwritten. Append new reports and events to
the new chain. `verify-chain --legacy` re-verifies the legacy file and checks
every anchor field against it, so editing, replacing or reformatting the
legacy file afterwards fails with code `head_mismatch` at the anchor's
sequence.

Report-only core chains (versions 1 and 2) still load and accept new entries
in 5.0, so they need no migration; the same command re-anchors one when you
want to freeze a pre-5.0 file and start a new chain. In Python, use
`openmed.core.audit_chain_legacy.reanchor_legacy_chain(data)` and
`verify_legacy_anchor(chain, data)` with the legacy file's bytes.

## Pruned chains

`AuditChain.prune_through(sequence)` removes the oldest entries once a
retention policy allows it. The pruned document uses chain version 2, or
version 3 when the chain holds events, and keeps `base_sequence` and
`base_hash`, the hash of the last removed entry, so the remaining entries
still link and verify. Unpruned report-only chains keep the version 1 layout. Use [audit continuity](audit-continuity.md) to record a signed,
value-free tombstone for each pruned segment, so verification can prove that
the missing prefix was removed by policy and not deleted silently.

## Security boundary

A valid chain proves that its contents still match its retained count, head,
and links. It does not identify who created the chain and is not a replacement
for access controls, backups, or the HMAC signature on an individual audit
report. Keep the chain document read-only for normal consumers, retain its head
hash with release or compliance records, and verify both the signed report and
its chain membership when authenticity matters.

Distributed consensus and external timestamp authorities are outside this
feature's scope.
