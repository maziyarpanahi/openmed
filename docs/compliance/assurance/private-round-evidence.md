# Signed private-round evidence

A release claim about a private training round needs more than logs.
`openmed.compliance.assurance.private_round_evidence` binds the evidence of one
round into a single record signed with a caller-supplied key and verifiable
offline. It is technical evidence, not a compliance certification or a
clinical decision guarantee.

## Components

Every record holds exactly one item per component, in this order:

| Component | Outcomes |
| --- | --- |
| `round_manifest` | `recorded` |
| `client_quorum` | `met`, `not_met` |
| `privacy_account` | `within_budget`, `exceeded` |
| `aggregate_commitment` | `recorded` |
| `test_results` | `passed`, `failed` |
| `final_checkpoint` | `recorded` |

Producers are not imported. Each item carries the `sha256:` digest and schema
identifier of the producer's artifact and a controlled outcome, never the
artifact itself. The record has no client or site identity, no per-client
metric, no epsilon value, no path and no free text. The round is `accepted`
when the quorum was met, the privacy account stayed within budget and the
tests passed; otherwise it is `rejected` with `quorum_not_met`,
`privacy_budget_exceeded` or `tests_failed`.

```python
from openmed.compliance.assurance.private_round_evidence import (
    RoundEvidenceItem,
    build_private_round_evidence,
    sign_private_round_evidence,
    verify_private_round_evidence,
)

evidence = build_private_round_evidence(items, round_index=3, issued_at=now_utc)
signed = sign_private_round_evidence(evidence, key_provider)
result = verify_private_round_evidence(
    signed.to_dict(), key_provider, expected_manifest_digest=manifest_digest
)
```

`issued_at` is supplied by the caller; the module never reads a clock.

## Receipt shape

The wire shape is the canonical v4.0 contract: one
[`PolicyReceipt`](../../api/policy-receipts.md) whose evidence entries are
digest-kind `EvidenceRef` values, one per component. No private-round schema
is registered; the record validates against the core `policy_receipt` and
`evidence_ref` schemas, and shared receipt verifiers and other evidence
packets can cite it by its `receipt_digest`. `PrivateRoundEvidence` is a thin
read-only view over the receipt (`evidence.receipt`); `to_dict()` returns the
receipt and `from_dict()` parses one.

```json
{
  "schema_version": 1,
  "receipt_type": "private_learning.round_evidence",
  "source_schema": "openmed.compliance.private_round_evidence.v2",
  "decision": "accepted",
  "reason_codes": [],
  "policy": null,
  "counts": {"round_index": 3},
  "count_bands": {},
  "digests": {"round_manifest": "sha256:<manifest digest>"},
  "labels": {
    "aggregate_commitment": "recorded",
    "client_quorum": "met",
    "final_checkpoint": "recorded",
    "privacy_account": "within_budget",
    "round_manifest": "recorded",
    "test_results": "passed"
  },
  "flags": {},
  "evidence": [
    {
      "schema_version": 1,
      "kind": "digest",
      "evidence_type": "aggregate_commitment",
      "digest": "sha256:<commitment digest>",
      "evidence_schema": "<producer schema id>"
    }
  ],
  "issued_at": "2026-11-29T12:00:00Z",
  "signature": {"algorithm": "HMAC-SHA256", "key_id": "round-key-2", "value": "<hex>"}
}
```

`evidence` holds all six references in canonical order (only one is shown).
The component is the reference's `evidence_type`, the producer's schema its
`evidence_schema`, and the outcome a label. A receipt that is not a complete,
consistent round receipt (a missing component, an outcome that contradicts
the decision, a manifest digest that differs from the manifest reference, any
extra count) is `evidence_invalid`.

## Keys, rotation and revocation

Signing is the receipt's HMAC-SHA256 over its canonical bytes without the
`signature` member (`PolicyReceipt.sign`, the scheme `AuditReport.sign` uses).
The key comes from a caller-supplied `openmed.core.key_provider.KeyProvider`
under the purpose `private-round-evidence`; OpenMed ships no key. The
signature records the key id.

Verification resolves that key id through the provider and follows its key
lifecycle:

- after `rotate()`, the previous key is `decrypt_only` and still verifies
  evidence signed before the rotation, while new evidence is signed with the
  new active key;
- a `retired` key fails with `key_retired` and a `revoked` key with
  `key_revoked`, including for evidence signed before the revocation;
- an unknown key id fails with `key_unavailable`.

## Verification reason codes

| Reason code | Meaning |
| --- | --- |
| `verified` | Every check passed. |
| `evidence_invalid` | The receipt does not parse strictly or is not a complete, consistent round receipt. |
| `evidence_unsigned` | `signature` is `null`. |
| `signature_algorithm_unsupported` | The algorithm is not `HMAC-SHA256`. |
| `key_unavailable`, `key_retired`, `key_revoked` | The signing key cannot be used. |
| `signature_mismatch` | A member changed after signing, or the key material differs. |
| `manifest_mismatch` | The record is bound to a different round manifest than expected. |

Errors and results carry reason codes, key ids and field names only, never
an input value.
