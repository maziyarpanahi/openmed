# Private-training data-use policies

!!! warning "Experimental"
    `openmed.compliance.governance.training_use_policy` is part of the
    experimental private-learning API (GA target 7.0). It may change in a minor
    release; see the experimental level in the
    [API deprecation policy](../api-deprecation-policy.md#experimental-apis).

A site that joins private training can run every step locally and still break
its data-use terms, for example by training a task the agreement does not
cover, keeping an adapter longer than allowed, or releasing a derivative the
terms never mention. `openmed.compliance.governance.training_use_policy`
compiles a site's declarative terms into a preflight policy that answers, before
local execution starts, whether a training, evaluation, retention, aggregation
or release step is permitted.

This is an engineering control. It does not interpret the underlying agreement,
certify compliance or make a clinical decision.

## Declare the terms

`TrainingUseTerms` holds only codes, integers and digests:

| Field | Meaning |
| --- | --- |
| `policy_id`, `version` | Opaque policy code and version. Do not encode a site or dataset name. |
| `data_use_tags` | Consent and data-use tags (`DataUseTag`) that apply to the site data. |
| `permitted_stages` | `training`, `evaluation`, `retention`, `aggregation`, `release`. |
| `permitted_tasks`, `permitted_model_families` | Lower-case codes the terms allow. |
| `permitted_artifacts` | Derivatives a round may keep or release, such as `adapter` or `evaluation-metrics`. |
| `max_retention_days` | Retention ceiling; `0` forbids keeping anything. |
| `effective_round`, `expires_round` | Round-sequence window the terms apply to. No wall clock is read. |
| `source_terms_digest` | Optional `sha256:` digest of the agreement text the site keeps. The text itself is never accepted. |

Terms can also be loaded from a JSON or YAML mapping with
`TrainingUseTerms.from_mapping`. The mapping must name
`schema_version: openmed.compliance.governance.training_use_terms.v1`, and an
unknown field, unknown code or malformed value is refused.

## Compile and check

```python
from openmed.compliance.governance.training_use_policy import (
    CharterDigest,
    TrainingUseRequest,
    TrainingUseTerms,
    compile_training_use_policy,
)

terms = TrainingUseTerms(
    policy_id="site-terms.v3",
    version=3,
    data_use_tags=("no-export",),
    permitted_stages=("training", "evaluation", "aggregation", "release"),
    permitted_tasks=("deid", "ner"),
    permitted_model_families=("clinical-encoder",),
    permitted_artifacts=("adapter", "evaluation-metrics"),
    max_retention_days=30,
)
charter = CharterDigest(digest="sha256:" + "0" * 64, permitted_tasks=("deid",))
policy = compile_training_use_policy(terms, charter=charter)

decision = policy.preflight(
    TrainingUseRequest(
        stage="release",
        task="deid",
        model_family="clinical-encoder",
        round_index=4,
        artifact="adapter",
        charter_digest=charter.digest,
    )
)
decision.allowed       # False: the no-export tag denies release
decision.reason_codes  # ("data_use_denied",)
```

`policy.enforce(request)` returns the allowed decision or raises
`TrainingUsePolicyViolation`, whose message lists reason codes only.

Compilation is deterministic and canonical: list order does not matter, and the
same terms, charter and data-use policy always produce the same
`CompiledTrainingUsePolicy` and `digest`. A stored policy is loaded with
`CompiledTrainingUsePolicy.from_dict`, which recomputes the digest and refuses a
policy whose content no longer matches it. That digest is not keyed, so anyone
who edits a stored policy can recompute it. When the stored policy comes from
storage someone else can write, pass `expected_digest=` with the policy digest
from a trusted record, such as the round's signed evidence; a policy that does
not match it is refused with `policy_digest_mismatch`.

## How tags become stage rules

Tag enforcement reuses the denied-action map from
[consent and data-use tags](../consent-data-use-tags.md). Each stage implies
data-use actions (`DEFAULT_STAGE_ACTIONS`):

| Stage | Implied actions |
| --- | --- |
| `training` | `process`, `research`, `secondary-use` |
| `evaluation` | `process`, `research` |
| `retention` | `retention` |
| `aggregation` | `process`, `secondary-use` |
| `release` | `secondary-use`, `export` |

With the default map, `no-retention` blocks retention, `no-export` and
`embargoed` block release, `no-secondary-use` blocks training, aggregation and
release, and `consent-withdrawn` blocks every stage. Pass `data_use_policy=` or
`stage_actions=` to compile against a local map; a replacement stage map must
cover every stage, and both maps are bound into the policy digest.

## Charters

A federation charter can narrow the permitted tasks. The compiler accepts any
object with a `digest` (`sha256:`) and `permitted_tasks`, including a
[federation charter](federation-charters.md), or a `CharterDigest` record. A
charter-bound policy denies requests that omit the charter digest or name
another charter, and an unbound policy denies requests that claim a charter.

A `CharterHistory` has no single digest, so compile against the charter that is
active for the round and put the same charter's digest on the round's requests:

```python
charter = history.active(round_index)
policy = compile_training_use_policy(terms, charter=charter)
request = TrainingUseRequest(..., round_index=round_index, charter_digest=charter.digest)
```

After an amendment takes effect, a policy compiled under the earlier charter
denies the round's requests with `charter_mismatch` until the site recompiles
under the amendment.

## Decision trace

Every preflight runs all checks in a fixed order and records one step per check:

`policy_window`, `charter_binding`, `stage_permitted`, `data_use_tags`,
`task_permitted`, `model_family_permitted`, `artifact_permitted`,
`retention_ceiling`.

Each step carries an outcome (`pass`, `deny`, `not_applicable`) and a closed
reason code; a data-use denial also lists the `tag:action` pairs. The decision
carries the policy identifier, the policy digest, the request digest and its own
digest. It never copies task names, model names, source records or agreement
text, and errors carry codes and field names only.
