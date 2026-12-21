# Consent withdrawal across private rounds

!!! warning "Experimental"
    `openmed.compliance.governance.consent_withdrawal` is part of the
    experimental private-learning API (GA target 7.0). It may change in a minor
    release; see the experimental level in the
    [API deprecation policy](../api-deprecation-policy.md#experimental-apis).

A site, or one data subject at a site, can withdraw consent for private
training. OpenMed records the withdrawal as an opaque tombstone that blocks
every later round, and walks checkpoint lineage by digest to show which rounds,
aggregates and released adapters an earlier contribution reached.

Withdrawal does not unlearn. Once a contribution has entered an aggregate, it
cannot in general be removed mathematically, so OpenMed classifies the
remediation and states that limitation; it never claims the contribution is
gone. This is an engineering control, not a compliance certification.

## Record a withdrawal

```python
from openmed.compliance.governance.consent_withdrawal import (
    ConsentWithdrawalRegister,
)

register = ConsentWithdrawalRegister()
tombstone = register.record(
    site_ref="sha256:...",            # opaque site reference
    consent_scope="private-training:deid",
    effective_round=12,               # first round the withdrawal blocks
    consent_revision=None,            # None withdraws every revision
)
```

Pass `subject_ref="sha256:..."` for a single data subject. The register reuses
the consent-cache fingerprints (`fingerprint_consent_scope`,
`fingerprint_consent_revision`): the raw scope and revision are fingerprinted
and never stored. Passing `cache=` revokes the same scope in a
`ConsentCache`, so cached derived outputs are invalidated in the same step.

Evidence is optional. A signed `ConsentReceipt` from
`openmed.mcp.consent_receipts` with a `deny` decision, or a precomputed
`sha256:` digest, can be attached; only a domain-separated digest is kept.

Tombstones are append-only and hash-chained. Recording the same withdrawal
again returns the existing tombstone, an earlier effective round appends a new
one, and `ConsentWithdrawalRegister.from_dict` refuses a register whose
tombstones were edited or reordered. The stored `head_digest` travels with the
register, so a copy with its newest tombstones dropped and its head rewritten
still loads; pass `expected_head_digest=` with the head from a trusted record,
such as the round's signed evidence, to refuse a truncated register too.

A withdrawal of one named revision does not cover a later, renewed consent
revision, but a check that does not name the revision its data was collected
under is blocked by it: an unknown revision fails closed.

## Block future rounds

```python
decision = register.check_participation(
    site_ref="sha256:...",
    round_index=12,
    consent_scope="private-training:deid",
)
decision.allowed               # False after a site withdrawal
decision.reason                # ParticipationReason.SITE_WITHDRAWN
decision.excluded_subject_count
```

A site withdrawal blocks the site and every subject at it. A subject withdrawal
blocks that subject only: the site-level check stays allowed and reports how
many subjects the site must exclude, and `excluded_subject_refs` returns their
opaque references for the site's own data loader.

A blocked decision maps to the `consent-withdrawn` data-use tag.
`with_withdrawal_tags(terms, decision)` adds it to a site's
[private-training terms](private-training-policies.md), so the compiled
training-use policy denies every stage.

## Assess affected lineage

```python
from openmed.compliance.governance.consent_withdrawal import (
    RoundContribution,
    assess_withdrawal_impact,
)

report = assess_withdrawal_impact(
    tombstone,
    contributions=[RoundContribution("sha256:<round>", "sha256:<site>", 7)],
    lineage=lineage_nodes,
    uncontrolled_digests=[],
)
report.remediation  # RemediationClass.RETRAIN, for example
```

`lineage` is any iterable of nodes with `digest`, `kind` and `parent_digests`,
such as a validated
[checkpoint lineage graph](../../private-learning/checkpoint-lineage.md)
(`CheckpointLineageGraph`, which iterates over its nodes). Kinds are
`base_model`, `round_manifest`, `aggregate` and `released_adapter`.

| Class | When |
| --- | --- |
| `no_action` | No recorded contribution precedes the withdrawal; blocking future rounds is enough. |
| `adapter_removal` | The affected aggregates and adapters were never reused by a later round, so withdrawing them and reverting to their unaffected parents (`restart_digests`) removes the contribution. |
| `retrain` | A later round was trained on an affected artifact, so the chain must be retrained from `restart_digests`. |
| `unsupported` | The lineage is incomplete or invalid, or an affected artifact was distributed outside the federation's control (`uncontrolled_digests`). |

Every report lists evidence codes (for example
`affected_artifact_reused_downstream` or `contribution_after_withdrawal`, which
flags a round recorded after the block took effect) and limitation codes. The
limitations always include `aggregate_not_unlearned`,
`relies_on_recorded_contributions` and `classification_only`; removal or
retraining adds `removal_affects_all_contributors`, because removing an
aggregate drops every site's contribution to it. When a subject withdraws and
the site only recorded site-level contributions, the report assumes the subject
took part and says so with `subject_membership_assumed`.

Tombstones, decisions and reports carry only opaque `sha256:` references, round
numbers, counts and closed codes. They never contain consent scopes, subject or
site names, evidence content or record values, and errors carry codes and field
names only. The register and the assessment make no network call.
