# Private model promotion gate

An improved federated objective is not a reason to ship a model. Privacy,
leakage, critical recall, fairness and artifact evidence are non-compensable.
`openmed.eval.private_model_promotion` combines them into one explicit,
digest-identified decision record. It is experimental private-learning
tooling: deterministic, offline, and value-free in its output. It is not a
compliance certification and makes no clinical decision.

The gate never publishes anything. A `promote` decision is a record that
publication paths check; it grants no publication authority by itself.

## Inputs

| Input | Source |
| --- | --- |
| Sealed site results | [Sealed evaluation](sealed-federated-evaluation.md), verified with the evaluator keys |
| Drift report | [Private cross-site drift](cross-site-drift.md), verified by its report digest |
| `PrivacyAccountEvidence` | The federation's privacy accountant and the DP releases it charged; `privacy_account_from_dp_releases()` builds one from the accountant report and `FederatedDpEvidence` records |
| `MemorizationEvidence` | A memorization audit; `memorization_evidence_from_report()` adapts a local synthetic memorization report |
| `DeviceEvidence` | One record per required on-device or quantized profile |
| `PromotionEvidence` | Checkpoint lineage, license, signed round evidence, environment lock, consent and policy receipt; `checkpoint_lineage_evidence(graph, candidate_digest=...)` adapts a [checkpoint lineage graph](../private-learning/checkpoint-lineage.md) |
| `PromotionApproval` | An explicit, verified human approval of one gate digest |

Every evidence protocol exposes `evidence_digest`, `subject_digest` (the model
it is about) and `verify()`. Evidence for another model, evidence that does
not verify and adapters that raise are treated as unverified.

## Policy

`PrivateModelPromotionPolicy` sets:

- per-site metric floors (`PromotionMetricFloor`), each in the privacy,
  utility or language lane and checked on the conservative interval bound of
  every verified sealed result;
- the epsilon and delta budgets;
- the minimum number of verified sealed sites;
- the required device profiles and the largest acceptable on-device recall
  drop;
- the required assurance kinds, which default to `checkpoint_lineage`,
  `consent`, `environment_lock`, `license`, `policy_receipt` and
  `round_evidence`.

At least one floor must sit in the privacy lane, such as direct-identifier
recall or critical leakage.

## Lanes

The decision publishes five lanes separately. There is no aggregate score.

| Lane | Checks |
| --- | --- |
| `privacy` | Privacy budget, memorization, privacy-lane metric floors, drift on privacy metrics |
| `utility` | Utility-lane floors, drift on utility metrics and on metrics without a floor |
| `language` | Language-slice floors and drift on language metrics |
| `device` | Required device profiles and on-device recall drop; `not_required` when no profile is required |
| `assurance` | Sealed-result verification and site count, drift-report integrity and coverage of every verified sealed result, every required assurance kind |

Each lane is `pass`, `fail`, `hold` or `not_required`:

- **fail**: verified evidence shows a violation, for example a budget
  overrun, a blocking memorization signal, a site below a floor, a drift
  rollback or an excessive on-device recall drop;
- **hold**: evidence is missing, unverified, about another model, suppressed
  below the minimum cell, lacks an interval, or drift asks for hold or review.

`checkpoint_lineage_evidence()` requires the graph's `released_adapter` node
to carry the candidate digest and uses the candidate's `ancestry_digest` as
the evidence digest. Record the same value as the `round_lineage_digest` of
the published checkpoint's
[private-learning provenance](../training/private-learning-publication.md),
so the decision and the published card name one lineage.

The privacy account must also report `eligible is True`. An account built
with `privacy_account_from_dp_releases()` is eligible only when it covers at
least one DP release and every release's `eligible` flag is `True`; DP
evidence drawn from seeded test randomness never is. Anything else holds the
privacy lane with `privacy_account_ineligible`, so a round whose noise cannot
back a privacy claim is never promoted.

## Outcome

1. Any failed lane gives `reject`.
2. Otherwise any held lane gives `hold`.
3. Otherwise the candidate needs an approval whose `subject_digest` is the
   candidate and whose `gate_digest` equals the decision's gate digest.
   Without one the outcome is `hold` with `approval_required`. A failed
   approval check gives `approval_invalid` or `approval_mismatch`.
4. Only then is the outcome `promote`.

The gate digest covers the candidate, the policy, the lane results and every
input digest. The intended flow is therefore two-step: run the gate, have a
reviewer approve the resulting gate digest, then run the gate again with that
approval. An approval can never override a failed or held lane.

## Decision record

`PrivateModelPromotionDecision` is the stable record downstream checks
consume:

| Field | Meaning |
| --- | --- |
| `decision_id` | `sha256:` digest of every field except `signature` |
| `candidate_digest` | Canonical candidate digest of the checkpoint (see below) |
| `outcome` | `promote`, `hold` or `reject` |
| `reason_codes` | Sorted lane-prefixed codes such as `privacy.privacy_budget_exceeded`, plus approval codes |
| `policy_digest` | Digest of the promotion policy |
| `gate_digest` | Digest an approval must bind to |
| `lanes` | `privacy`, `utility`, `language`, `device`, `assurance` with status and codes |
| `sealed_result_digests` | Sorted sealed result digests |
| `drift_report_digest` | Drift report digest or `null` |
| `evidence_digests` | Sorted digests of the other evidence inputs |
| `approval_digest` | Digest of the bound approval or `null` |
| `signature` | Optional decision-authority signature over the decision id |
| `schema_version` | `openmed.eval.private_model_promotion.decision.v1` |

```python
from openmed.eval.private_model_promotion import (
    PromotionOutcome,
    verify_private_model_promotion_decision,
)

verification = verify_private_model_promotion_decision(
    record, candidate_digest=checkpoint_digest, verifier=authority_verifier
)
allowed = verification.valid and record["outcome"] == PromotionOutcome.PROMOTE.value
```

### The candidate digest

`candidate_digest` is the canonical candidate digest from
`openmed.training.federated.candidate_digest`, the one definition that every
consumer of the decision recomputes:

- `candidate_digest(path)` hashes a checkpoint file or directory: per file,
  its relative `/`-separated path, a NUL byte, its bytes and a NUL byte, in
  path-component order. The top-level `README.md`, `model-datasheet.json` and
  `training_provenance.json` are left out, because they are written after the
  decision or record it. Symbolic links and special files are refused.
- `candidate_digest_of_files(files)` gives the same digest for in-memory
  files, and `adapter_candidate_digest(adapter_bytes)` for a checkpoint that
  holds only `adapter_model.safetensors`.

The [Hub publication gate](../training/private-learning-publication.md)
compares it with `private_learning_candidate_digest(artifact_dir)` and
[adapter materialization](../training/federated-adapter-materialization.md)
with the staged adapter, so a decision for an adapter checkpoint authorizes
both, and evidence (sealed results, drift, privacy account, lineage) must
name the same digest. The module uses only the standard library, so a sealed
site can compute it without the training stack.

Verification recomputes `decision_id`, and can also check the candidate and
require a valid signature. Its reason codes are `valid`, `invalid_decision`,
`decision_id_mismatch`, `candidate_mismatch`, `signature_missing` and
`signature_invalid`. `PrivateModelPromotionDecision.from_dict` accepts the
closed field set only, so a record carrying fields such as `site_id` or
`patient_count` is rejected.

## Limits

- The gate trusts the protocol adapters to verify their evidence. A
  `verify()` that always returns `True` defeats the check.
- `decision_id` is an unkeyed digest. Without `verifier`, verification
  detects an edited record but not a fabricated one, so a publication path
  must pass the decision authority's `verifier` and require a signature. The
  [Hub publication gate](../training/private-learning-publication.md) does
  this itself and refuses an unsigned decision.
- Per-site floors use released, conservative intervals; a site whose slice is
  suppressed holds the candidate rather than passing it.
