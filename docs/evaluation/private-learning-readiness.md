# Private-learning release readiness (v4.2)

v4.2 ships private learning (`openmed[federated]`) as an experimental
capability. Three of its definition-of-done gates depend on parties outside
this repository: sealed evaluation at independent clinical sites (#2876), the
reviewed threat model and protocol profile (#3209) and the pre-registered DP
utility study (#3212). A single "release ready" decision over every item could
never pass for an experimental release, so
`openmed.eval.suites.private_learning_readiness` reports two decisions.

| Field | Meaning |
| --- | --- |
| `tag_decision` | `READY` when every item that is not GA-only passed and the manifest has no release-level failure. |
| `ga_decision` | `READY` only when the tag is ready and every GA-only item passed. |
| `stability_label` | `experimental` while any GA-only item is open or failed, `ga_candidate` otherwise. |
| `release_authority` | Always `not_granted`. A ready packet never authorizes tagging or publishing. |

Items pass or fail separately with stable reason codes and are never collapsed
into a score.

## The v4.2 catalog

`V4_2_CATALOG` drops the items that shipped in v3.2 (language cohort,
synthetic release controls). Each item has a priority, a privacy-invariant
flag and, where it applies, the issue that owns its evidence producer.

| Kind | Items |
| --- | --- |
| GA-only, `ga_target` `v7.0` | `protocol_profile` (#3209), `dp_utility_study` (#3212), `sealed_site_evaluation` (#2876) |
| Tag-blocking exit gates | `multi_node_chaos` (#3211), `forbidden_data_audit` (#3013), `aggregation_encoding_properties` (#3689), `noise_sampling_properties` (#3875), `metadata_parser_properties` (#3880) |
| Other tag-blocking items | `p0_scope_closed`, `site_lifecycle` (#3210), `promotion_gate` (#2880), `compatibility_matrix` (#3215), `release_notes`, `migration_guidance`, `api_protocol_diff`, `security_privacy_evidence`, `release_candidate_manifest` |

GA-only items appear in every packet with their evidence status. A manifest
may declare one with `required_evidence_digest: null`, which reports it as
`open` (`ga_evidence_open`) without blocking the tag. Omitting a GA-only item
fails with `ga_item_omitted`; moving one fails with `moved_ga_item_refused`.
Both block the tag as well as GA.

An exit gate can never be GA-only and can never be moved
(`moved_exit_gate_refused`), whatever its priority. Failing one blocks the tag
whatever the GA status.

## Manifest and evidence

The manifest (`openmed.eval.private_learning_readiness_manifest.v2`) lists each
item with the contract fields of the catalog (`priority`, `privacy_invariant`,
`exit_gate`, `ga_only`, `ga_target`) and the evidence it requires as a
digest-kind [`EvidenceRef`](../api/policy-receipts.md) in `required_evidence`,
plus a `moved_work` section:

```json
{
  "item_id": "multi_node_chaos",
  "priority": "P0",
  "privacy_invariant": false,
  "exit_gate": true,
  "ga_only": false,
  "ga_target": null,
  "required_evidence": {
    "schema_version": 1,
    "kind": "digest",
    "evidence_type": "multi_node_chaos",
    "digest": "sha256:<64 hex>",
    "evidence_schema": "openmed.eval.synthetic_evidence.v1"
  }
}
```

`evidence_ref_for_item(item_id, digest, schema)` builds that reference. It must
be a `digest` kind with a `sha256:` digest and an `evidence_schema`. Moved work needs a rationale
code and digest and a later target milestone, and can never remove a P0,
privacy-invariant, GA-only or exit-gate item.

Evidence producers are not imported. Each result is an evidence entry
(`openmed.eval.private_learning_readiness_evidence.v2`) whose `evidence` member
is the same `EvidenceRef`, signed with a
caller-supplied HMAC key of at least 32 bytes by
`sign_private_learning_readiness_evidence`. An entry fails with
`evidence_missing`, `evidence_unsigned`, `evidence_signature_invalid`,
`evidence_digest_mismatch`, `evidence_schema_mismatch`,
`evidence_commit_mismatch`, `evidence_stale`, `evidence_from_future`,
`evidence_duplicate` or `evidence_failed`. A reference whose digest, evidence
type, media type or locator differs from the manifest fails with
`evidence_digest_mismatch`; one whose `evidence_schema` differs fails with
`evidence_schema_mismatch`.

```python
from openmed.eval.suites.private_learning_readiness import (
    evaluate_private_learning_readiness,
    verify_private_learning_readiness_packet,
)

packet = evaluate_private_learning_readiness(
    manifest,
    evidence,
    source_commit=exact_sha,
    evaluated_at="2026-11-29T12:00:00Z",
    evidence_key=evidence_key,
    packet_key=packet_key,
)
assert verify_private_learning_readiness_packet(packet, packet_key)
```

## The decision receipt

The packet decision is one canonical
[`PolicyReceipt`](../api/policy-receipts.md) in the packet's `receipt` member,
signed with the packet key (`packet_key_id` names the key). The rest of the
packet is a view over that receipt:

| Receipt member | Value |
| --- | --- |
| `receipt_type` | `private_learning.release_readiness` |
| `decision` | `ready` or `blocked` (the tag decision) |
| `policy` | `private_learning.release_readiness`, the release id, the catalog digest |
| `labels` | `source_commit`, `release_id`, `tag_decision`, `ga_decision`, `stability_label`, `release_authority` (`not_granted`) |
| `flags` | `release_authority_granted: false` |
| `counts` | passed, failed and open items; accepted and refused moves |
| `digests` | catalog, manifest, evidence set, items, moved work and release reason codes |
| `evidence` | the `required_evidence` reference of every declared item |
| `issued_at` | the injected evaluation time |

`verify_private_learning_readiness_packet` verifies the receipt signature and
rebuilds the receipt from the view, so editing either side fails. It returns
`packet_verified`, `packet_invalid`, `packet_unsigned`,
`packet_digest_mismatch` (the view no longer matches the receipt) or
`packet_signature_invalid`. `packet_receipt(packet)` returns the receipt for a
shared receipt verifier. The gate registers no evidence-reference or receipt
schema of its own: the references and the receipt validate against the
`evidence_ref` and `policy_receipt` core schemas.

## Packets produced before EvidenceRef

Version 1 manifests, evidence entries and packets referenced each item by a
bare `required_evidence_digest` / `required_schema_version` pair (entries by
`evidence_digest` / `evidence_schema_version`) and signed the packet with a
packet-level HMAC. The v2 evaluator and verifier refuse them
(`manifest_invalid`, `packet_invalid`); they are not reinterpreted.

- Convert a v1 manifest with `upgrade_manifest_v1(manifest)`: each pair
  becomes a digest-kind `required_evidence` reference with the item id as
  `evidence_type`, and an open GA-only item stays `null`.
- Ask producers to re-sign their evidence entries in the v2 shape; the
  evidence digests themselves do not change.
- Re-evaluate to get a v2 packet. Keep a v1 packet only as an archived
  record; it is not evidence for a v4.2 tag.

## Relation to the v3.3 evaluator

The general private-learning evaluator for #3852 is in review in a separate
module. This gate is self-contained and evaluates declared evidence inputs; a
catalog with no GA-only items yields identical `tag_decision` and
`ga_decision`, so the split only changes releases that declare GA-only items.
