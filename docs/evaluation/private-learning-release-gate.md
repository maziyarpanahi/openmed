# Private-learning release gate

`openmed.eval.suites.private_learning_release` turns the private-learning
definition of done of one release into one signed, offline-verifiable
evidence packet. It follows the conventions of the
[v3.1 agent release gates](v3.1-agent-gates.md): closed reason codes,
SHA-256 digests and HMAC-SHA256 signatures from caller-controlled keys. The
module is part of the experimental private-learning surface; see
[private-learning stability](../training/private-learning-stability.md).

The evaluator is metadata-only. It never imports the evidence producers
(protocol profile, site lifecycle, chaos suite, DP utility study, property
tests, compatibility matrix and the release-assurance artifacts). Each
producer is referenced only by the digest and schema identifier of its
evidence, so the gate does not wait on unmerged work. It performs no file,
process or network I/O.

A `READY` packet is not release authority. Every packet carries
`release_authority: "not_granted"`. Tagging, publishing and creating a GitHub
release still require separate explicit authorization after an exact-SHA
release-candidate audit.

## Tag readiness and GA

v4.2 ships private learning (`openmed[federated]`) as an experimental
capability. Three of its definition-of-done gates depend on parties outside
this repository: sealed evaluation at independent clinical sites (#2876), the
reviewed threat model and protocol profile (#3209) and the pre-registered DP
utility study (#3212). A single "release ready" decision over every item could
never pass for an experimental release, so every packet reports two
decisions.

| Field | Meaning |
| --- | --- |
| `tag_decision` | `READY` when every item that is not GA-only passed and the manifest has no release-level failure, otherwise `BLOCKED`. |
| `ga_decision` | `READY` only when the tag is ready and every GA-only item passed. |
| `stability_label` | `experimental` while any GA-only item is open or failed, `ga_candidate` otherwise. |
| `release_authority` | Always `not_granted`. |

Items pass or fail separately with stable reason codes and are never
collapsed into a score, a pass rate or a weighted total.

## Catalogs

Each release has a closed catalog, and `PRIVATE_LEARNING_RELEASE_CATALOGS`
maps release ids to catalogs. A catalog change gets a new catalog version;
the gate does not change silently. Each item has a priority, a
privacy-invariant flag and, where it applies, the issue that owns its
evidence producer.

### v4.2

`V4_2_CATALOG` drops the items that shipped in v3.2 (language cohort,
synthetic release controls).

| Kind | Items |
| --- | --- |
| GA-only, `ga_target` `7.0` | `protocol_profile` (#3209), `dp_utility_study` (#3212), `sealed_site_evaluation` (#2876) |
| Tag-blocking exit gates | `multi_node_chaos` (#3211), `forbidden_data_audit` (#3013), `aggregation_encoding_properties` (fixed-point encoding, #3689), `accountant_composition_properties` (Renyi accountant composition, #5313), `noise_sampling_properties` (#3875), `metadata_parser_properties` (#3880) |
| Other tag-blocking items | `p0_scope_closed`, `site_lifecycle` (#3210), `promotion_gate` (#2880), `compatibility_matrix` (#3215), `release_notes`, `migration_guidance`, `api_protocol_diff`, `security_privacy_evidence`, `release_candidate_manifest` |

GA-only items appear in every packet with their evidence status. A manifest
may declare one with `required_evidence: null`, which reports it as `open`
(`ga_evidence_open`) without blocking the tag. Omitting a GA-only item fails
with `ga_item_omitted`; moving one fails with `moved_ga_item_refused`. Both
block the tag as well as GA. `ga_target` uses the same `MAJOR.MINOR` spelling
as the private-learning stability marker.

An exit gate can never be GA-only and can never be moved
(`moved_exit_gate_refused`), whatever its priority. Failing one blocks the tag
whatever the GA status.

### v3.3

`V3_3_CATALOG` is the original definition of done (#3852). It has no GA-only
items and no exit gates, so its `tag_decision` and `ga_decision` are always
equal.

| Item | Priority | Privacy invariant |
| --- | --- | --- |
| `mvp_scope_closed` | P0 | no |
| `protocol_profile` | P0 | yes |
| `site_lifecycle` | P0 | yes |
| `multi_node_chaos` | P0 | no |
| `dp_utility_study` | P0 | yes |
| `language_cohort` | P0 | no |
| `synthetic_release_controls` | P0 | yes |
| `compatibility_matrix` | P1 | no |
| `promotion_privacy_gate` | P0 | yes |
| `promotion_leakage_gate` | P0 | yes |
| `promotion_utility_gate` | P0 | no |
| `promotion_language_gate` | P0 | no |
| `promotion_drift_gate` | P0 | no |
| `promotion_lineage_gate` | P0 | no |
| `promotion_evidence_gate` | P0 | no |
| `release_notes` | P0 | no |
| `migration_guidance` | P0 | no |
| `api_protocol_diff` | P0 | no |
| `security_privacy_evidence` | P0 | yes |
| `release_candidate_manifest` | P0 | no |

The promotion gates are separate items on purpose: no private-learning model
is promoted unless the privacy, leakage, utility, language, drift, lineage and
evidence gates each pass separately.

## Manifest

The manifest uses schema `openmed.eval.private_learning_release_manifest.v2`.
Every object has exactly the documented fields. Unknown fields, free text and
malformed values raise `PrivateLearningReleaseError("manifest_invalid")`, or
`release_unsupported` for a release without a catalog. The messages are fixed
codes and never echo input.

```json
{
  "schema_version": "openmed.eval.private_learning_release_manifest.v2",
  "release": {"release_id": "v4.2", "git_commit": "<40 or 64 lowercase hex>"},
  "policy": {"max_evidence_age_seconds": 86400},
  "items": [
    {
      "item_id": "multi_node_chaos",
      "priority": "P0",
      "privacy_invariant": false,
      "exit_gate": true,
      "ga_only": false,
      "ga_target": null,
      "non_compensable": true,
      "required_evidence": {
        "schema_version": 1,
        "kind": "digest",
        "evidence_type": "multi_node_chaos",
        "digest": "sha256:<64 lowercase hex>",
        "evidence_schema": "openmed.eval.synthetic_evidence.v1"
      }
    }
  ],
  "moved_work": [
    {
      "work_ref": "compatibility_matrix",
      "priority": "P1",
      "privacy_invariant": false,
      "target_milestone": "v4.3",
      "rationale_code": "deferred_by_scope_policy",
      "rationale_digest": "sha256:<digest of the recorded rationale>"
    }
  ]
}
```

The values above are placeholders, not release evidence. List `items` in
catalog order, with every catalog item that has not been moved. Each item
repeats the catalog contract (`priority`, `privacy_invariant`, `exit_gate`,
`ga_only`, `ga_target`), declares `non_compensable: true` and names the
evidence it requires as a digest-kind
[`EvidenceRef`](../api/policy-receipts.md) in `required_evidence`.
`evidence_ref_for_item(item_id, digest, schema)` builds that reference. It must
be a `digest` kind with a `sha256:` digest and an `evidence_schema`.

`moved_work` records work that leaves this release. `work_ref` is a catalog
item id or a public work reference such as `gh-3877`. `rationale_digest` binds
the rationale recorded in the release plan. `rationale_code` is one of
`blocked_by_external_dependency`, `deferred_by_scope_policy`,
`split_into_later_milestone` or `superseded_by_later_work`. A move needs a
rationale and a later target milestone, and can never remove a P0,
privacy-invariant, GA-only or exit-gate item.

## Evidence entries

Each producer supplies one entry per item
(`openmed.eval.private_learning_release_evidence.v2`) whose `evidence` member
is the same `EvidenceRef`, signed with a caller-supplied HMAC key of at least
32 bytes by `sign_private_learning_evidence(entry, evidence_key)`:

```json
{
  "schema_version": "openmed.eval.private_learning_release_evidence.v2",
  "item_id": "multi_node_chaos",
  "evidence": {
    "schema_version": 1,
    "kind": "digest",
    "evidence_type": "multi_node_chaos",
    "digest": "sha256:<64 lowercase hex>",
    "evidence_schema": "openmed.eval.synthetic_evidence.v1"
  },
  "source_commit": "<40 or 64 lowercase hex>",
  "generated_at": "2026-11-29T10:00:00Z",
  "status": "passed",
  "signature": "hmac-sha256:<HMAC-SHA256 over the other fields>"
}
```

Entries may arrive in any order. An entry with an unknown field, such as a
site ID, path, endpoint, example, tensor or free-form message, is refused as
`evidence_invalid`. The packet never echoes the refused value.

## Evaluation

```python
from openmed.eval.suites.private_learning_release import (
    evaluate_private_learning_release,
    packet_from_json,
    packet_to_json,
    verify_private_learning_release_packet,
)

packet = evaluate_private_learning_release(
    manifest,
    evidence,
    source_commit=exact_sha,
    evaluated_at="2026-11-29T12:00:00Z",
    evidence_key=evidence_key,
    packet_key=packet_key,
)
stored = packet_to_json(packet)

restored = packet_from_json(stored)
assert verify_private_learning_release_packet(restored, packet_key)
```

`source_commit` is the full commit of the evaluated checkout, for example
from `git rev-parse HEAD`. `evaluated_at` is the injected UTC evaluation time;
the gate never reads the wall clock. Keys are caller-controlled bytes of at
least 32 bytes, and the evidence key and the packet key may differ. Invalid
keys or inputs raise `evidence_key_invalid`, `packet_key_invalid` or
`evaluation_input_invalid`.

Every item is evaluated independently. One failure never masks another. An
item passes only when it has exactly one entry and all of these hold:

- the entry is signed with the evidence key (an entry that fails
  authentication is reported as `evidence_signature_invalid` and not
  interpreted further);
- its reference matches the manifest's `required_evidence`;
- it was produced for the manifest commit;
- it is no older than `max_evidence_age_seconds` and not from the future; and
- its status is `passed`.

### Item reason codes

| Code | Meaning |
| --- | --- |
| `evidence_missing` | No entry for the item |
| `evidence_duplicate` | More than one entry; all are excluded |
| `evidence_invalid` | Entry violates the closed evidence schema |
| `evidence_unsigned` | Entry carries no signature |
| `evidence_signature_invalid` | Signature does not verify (tampered or wrong key) |
| `evidence_digest_mismatch` | Digest, evidence type, media type or locator differs from the manifest, or an open GA-only item received evidence |
| `evidence_schema_mismatch` | `evidence_schema` differs from the manifest |
| `evidence_commit_mismatch` | Entry was produced for another commit |
| `evidence_stale` | Entry is older than the manifest policy allows |
| `evidence_from_future` | Entry is newer than the evaluation time |
| `evidence_failed` | Producer reported a failed result |
| `ga_evidence_open` | GA-only item declared with no required evidence (status `open`) |
| `ga_item_omitted` | GA-only item is missing from the manifest |
| `item_undeclared` | Catalog item is missing from the manifest and not validly moved |
| `item_declared_twice` | Item appears more than once in the manifest; the first declaration is evaluated |
| `item_contract_mismatch` | Manifest contract fields differ from the catalog |
| `item_compensable` | Manifest does not declare the item non-compensable |
| `item_move_refused` | A refused move tried to remove this item |

### Release reason codes

| Code | Meaning |
| --- | --- |
| `release_commit_mismatch` | Manifest commit differs from the evaluated checkout |
| `manifest_item_order_invalid` | Manifest items are not in catalog order |
| `manifest_item_duplicate` | A manifest item is repeated |
| `manifest_item_unknown` | A manifest item is not in the catalog |
| `ga_item_omitted` | A GA-only item is missing from the manifest |
| `evidence_invalid` | An entry cannot be attributed to an item |
| `evidence_unexpected_item` | An entry names an item that is unknown, undeclared or moved |
| `moved_work_refused` | At least one moved-work row was refused |

### Moved-work reason codes

The catalog priority and flags win over the manifest's declaration, so
relabelling a P0 item as P1 is also refused. A refused move keeps the item
required, and the item fails as `item_undeclared` (or `ga_item_omitted`) plus
`item_move_refused`.

| Code | Meaning |
| --- | --- |
| `moved_rationale_missing` | Rationale code or digest is absent |
| `moved_rationale_invalid` | Rationale code is not in the closed set (not echoed) |
| `moved_target_not_later` | Target milestone is not after the release |
| `moved_p0_refused` | Moved work is P0 |
| `moved_privacy_invariant_refused` | Moved work protects a privacy invariant |
| `moved_ga_item_refused` | Moved work is a GA-only item |
| `moved_exit_gate_refused` | Moved work is an exit gate |
| `moved_contract_mismatch` | Declared priority or privacy flag differs from the catalog |
| `moved_item_still_declared` | Moved catalog item is still listed in `items` |
| `moved_duplicate` | The same work is moved more than once |

## Packet and decision receipt

The packet (`openmed.eval.private_learning_release_packet.v2`) lists one row
per catalog item that was not validly moved, in catalog order, with its
contract, status (`passed`, `failed` or `open`), reason codes, required
evidence and the digest of the evaluated entry; the moved-work rows with
acceptance and reason codes; the release reason codes; the catalog, manifest
and evidence-set digests; the manifest commit (`release.git_commit`), the
evaluated `source_commit` and the evaluation time.

The packet decision is one canonical
[`PolicyReceipt`](../api/policy-receipts.md) in the packet's `receipt` member,
signed with the packet key (`packet_key_id` names the key). The rest of the
packet is a view over that receipt:

| Receipt member | Value |
| --- | --- |
| `receipt_type` | `private_learning.release_readiness` |
| `decision` | `ready` or `blocked` (the tag decision) |
| `policy` | `private_learning.release_readiness`, the release id, the catalog digest |
| `labels` | `source_commit`, `manifest_commit`, `release_id`, `tag_decision`, `ga_decision`, `stability_label`, `release_authority` (`not_granted`) |
| `flags` | `release_authority_granted: false` |
| `counts` | passed, failed and open items; accepted and refused moves |
| `digests` | catalog, manifest, evidence set, items, moved work and release reason codes |
| `evidence` | the `required_evidence` reference of every declared item |
| `issued_at` | the injected evaluation time |

`verify_private_learning_release_packet` verifies the receipt signature with a
constant-time comparison and rebuilds the receipt from the view, so editing
either side fails. It returns `packet_verified`, `packet_invalid`,
`packet_unsigned`, `packet_digest_mismatch` (the view no longer matches the
receipt) or `packet_signature_invalid`. Verification needs only the packet
and the key: no Git, network or model provider. HMAC needs the shared secret,
so it is not a public-key attestation. `packet_receipt(packet)` returns the
receipt for a shared receipt verifier.

`packet_to_json` writes byte-stable canonical JSON (RFC 8785).
`packet_from_json` parses stored packets and refuses duplicate keys, floats
and NaN with `packet_invalid`; it does not authenticate, so verify the result.
The gate registers no evidence-reference or receipt schema of its own: the
references and the receipt validate against the `evidence_ref` and
`policy_receipt` core schemas.

## Packets produced before EvidenceRef

Version 1 manifests, evidence entries and packets
(`openmed.eval.private_learning_release_*.v1`) referenced each item by a bare
`required_evidence_digest` / `required_schema_version` pair (entries by
`evidence_digest` / `evidence_schema_version`) and signed the packet with a
packet-level HMAC. The v2 evaluator and verifier refuse them
(`manifest_invalid`, `packet_invalid`); they are not reinterpreted.

- Convert a v1 manifest with `upgrade_manifest_v1(manifest)`: each pair
  becomes a digest-kind `required_evidence` reference with the item id as
  `evidence_type`. v1 had no exit gates or GA-only items, so the upgraded
  items declare `exit_gate: false`, `ga_only: false` and `ga_target: null`,
  which a v4.2 catalog reports as `item_contract_mismatch`.
- Ask producers to re-sign their evidence entries in the v2 shape; the
  evidence digests themselves do not change.
- Re-evaluate to get a v2 packet. Keep a v1 packet only as an archived
  record; it is not evidence for a v4.2 tag.

## Privacy limits

Packets contain only closed codes, digests, commit SHAs, schema identifiers,
milestone and version names and UTC timestamps. They contain no raw PHI, site
identities, key material, private paths, rationale text or producer payloads.
Schema identifiers must match `openmed.<segments>.v<N>`. Use public schema
names for them, never site or patient labels. The bundled tests run a sentinel
scan over packets built from inputs seeded with synthetic identifying values.
Digests bind content, not its origin or clinical validity. Producers and their
evidence stores remain the caller's responsibility.
