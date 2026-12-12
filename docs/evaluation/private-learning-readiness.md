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

The manifest (`openmed.eval.private_learning_readiness_manifest.v1`) lists each
item with the contract fields of the catalog (`priority`, `privacy_invariant`,
`exit_gate`, `ga_only`, `ga_target`) and the digest and schema version of the
evidence it requires, plus a `moved_work` section. Moved work needs a rationale
code and digest and a later target milestone, and can never remove a P0,
privacy-invariant, GA-only or exit-gate item.

Evidence producers are not imported. Each result is an evidence entry
(`openmed.eval.private_learning_readiness_evidence.v1`) signed with a
caller-supplied HMAC key of at least 32 bytes by
`sign_private_learning_readiness_evidence`. An entry fails with
`evidence_missing`, `evidence_unsigned`, `evidence_signature_invalid`,
`evidence_digest_mismatch`, `evidence_schema_mismatch`,
`evidence_commit_mismatch`, `evidence_stale`, `evidence_from_future`,
`evidence_duplicate` or `evidence_failed`.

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

The packet is bound to the exact commit, carries only item ids, codes,
milestones and digests, and is signed with the packet key. Verification is
offline and returns `packet_verified`, `packet_invalid`, `packet_unsigned`,
`packet_digest_mismatch` or `packet_signature_invalid`.

## Relation to the v3.3 evaluator

The general private-learning evaluator for #3852 is in review in a separate
module. This gate is self-contained and evaluates declared evidence inputs; a
catalog with no GA-only items yields identical `tag_decision` and
`ga_decision`, so the split only changes releases that declare GA-only items.
