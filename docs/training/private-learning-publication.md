# Publishing private-learning checkpoints

!!! warning "Experimental"
    Checkpoints derived from federated or differentially private training are
    part of the experimental private-learning feature. OpenMed refuses to
    publish one to the Hugging Face Hub unless a verified private-model
    promotion decision allows exactly that checkpoint.

## Marking a checkpoint

A checkpoint is a private-learning checkpoint when its training provenance
has a `private_learning` block:

```python
from openmed.core.repro_hash import (
    build_private_learning_provenance,
    build_training_provenance,
    write_training_provenance,
)

provenance = build_training_provenance(
    rng_seeds={"python": 123},
    data_manifest_hash="sha256:" + "2" * 64,
    recipe_config_hash="sha256:" + "3" * 64,
    env_lock_digest="sha256:" + "4" * 64,
    base_model="OpenMed/example-base",
    base_model_revision="main",
    git_sha="0" * 40,
    private_learning=build_private_learning_provenance(
        round_lineage_digest="sha256:" + "1" * 64,
        promotion_decision_digest=None,  # set once a decision exists
    ),
)
write_training_provenance("checkpoint/", provenance)
```

| Field | Meaning |
| --- | --- |
| `round_lineage_digest` | Digest of the federated round lineage the checkpoint came from: the released adapter's `ancestry_digest` from its [checkpoint lineage](../private-learning/checkpoint-lineage.md) graph. |
| `stability` | Always `experimental` for now. |
| `promotion_decision_digest` | `decision_id` of the promotion decision for this checkpoint, or `null` until there is one. |

The block is stored next to the reproducibility hash, not inside it, so adding
it does not change `reproducibility_hash`. `openmed.core.manifest_schema`
validates it in `training_provenance` (where `promotion_decision_digest` may
be `null`) and in the top-level `private_learning` field of a published
manifest row (where it must name the decision).

## The publication gate

`publish_artifact()` looks for the block in `training_provenance_path`, when
given, and in `training_provenance.json` in the artifact directory. When it
finds one, it refuses the checkpoint before reading the Hub token or calling
the Hub, unless all of the following hold:

1. the caller passes `promotion_decision`, the private-model promotion
   decision (#2880, `PrivateModelPromotionDecision`) for this checkpoint;
2. `decision_id` equals the block's `promotion_decision_digest`;
3. `candidate_digest` equals `private_learning_candidate_digest(artifact_dir)`,
   the artifact digest without `README.md`, the datasheet and
   `training_provenance.json`, so recording the decision digest in the
   provenance does not change the candidate. It is the canonical candidate
   digest of `openmed.training.federated.candidate_digest`, the same one
   [adapter materialization](federated-adapter-materialization.md) checks on a
   site, so one decision covers both. Symbolic links and special files in the
   checkpoint are refused;
4. `outcome` is `promote`;
5. `verify_private_model_promotion_decision(decision, candidate_digest=...,
   verifier=promotion_authority)` from #2880 returns `valid`: the decision
   recomputes to its `decision_id`, names this checkpoint, and carries a
   valid signature of the decision authority; and
6. the block's `round_lineage_digest` is one of the decision's
   `evidence_digests`, so the lineage the card publishes is the lineage
   evidence the decision consumed (`checkpoint_lineage_evidence()` in
   #2880 uses the same ancestry digest).

`decision_id` is a digest of the decision's own content, so anyone can
compute a matching one. The gate therefore binds #2880's verifier itself and
requires `promotion_authority`, the authority's signature verifier (a
`SealedSignatureVerifier` such as `HmacSealedKey`). A missing authority, an
unsigned decision, a decision signed by another key, a record that is not a
#2880 decision, and a decision whose content no longer matches its signed
`decision_id` are all refused. There is no option to accept unsigned
decisions.

```python
from openmed.core.hf_publish import publish_artifact

publish_artifact(
    artifact_dir="checkpoint/",
    source_model_id="OpenMed/example-base",
    format_name="mlx-fp",
    promotion_decision=decision,
    promotion_authority=decision_authority_key,
)
```

A refusal raises `HfPublishError` with the fixed message
`private-learning checkpoint publication refused: <code>`. The message never
contains digests, paths or decision content.

| Code | Cause |
| --- | --- |
| `private_learning_provenance_invalid` | The block is malformed, unreadable, or differs between the two provenance files. |
| `private_learning_decision_required` | No decision was supplied. |
| `private_learning_decision_unbound` | The block has no `promotion_decision_digest`. |
| `private_learning_decision_invalid` | The decision lacks the record attributes or has malformed digests. |
| `private_learning_decision_mismatch` | `decision_id` is not the digest in the block. |
| `private_learning_candidate_mismatch` | The decision is about another checkpoint. |
| `private_learning_candidate_invalid` | The checkpoint is missing or unreadable, holds a symbolic link or special file, or has no file left to hash. |
| `private_learning_not_promoted` | The outcome is not `promote`. |
| `private_learning_decision_unverified` | No `promotion_authority` was supplied, or the decision is unsigned, signed by another key, not a #2880 decision, or does not verify. |
| `private_learning_lineage_unbound` | The decision's evidence does not include the block's `round_lineage_digest`. |
| `private_learning_disclosure_missing` | The generated model card lacks the private-learning disclosure. |

The `python -m openmed.core.hf_publish` command has no decision arguments, so
it refuses every private-learning checkpoint.

## Manifest row and model card

An accepted checkpoint's manifest row carries the block as `private_learning`.
Its generated model card has a "Private Learning" section stating
"This checkpoint came from experimental private learning.", with the
stability label and both digests. `publish_model_card()` re-renders the same
section from the row.

Checkpoints without the block publish exactly as before: same manifest rows,
same cards, same artifact digest. The gate decides nothing about promotion,
renders no federation disclosure beyond that statement, and grants no
publication authority of its own.
