# Federated contribution verification

!!! note "Experimental"
    `openmed.training.federated.contribution_verifier` is part of experimental
    private learning. It may change in a minor release until general
    availability, targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

A federation has to keep empty, corrupted or counterproductive updates out of
aggregation. It cannot ask a site for its data or for per-example evidence to
decide. The contribution verifier scores every update from three sources
only:

- the site's declared [update metadata](federated-update-metadata.md) and
  optional clipping evidence;
- the tensors the site sent, after they pass the round's
  [update allowlist](federated-update-allowlists.md);
- aggregate-level signals: norms against the round's clipping bound,
  alignment with the aggregate of the other sites, leave-one-out influence,
  and leave-one-out performance deltas on coordinator-owned synthetic
  challenge slices.

No example, label or per-example statistic is requested or read. Each
contribution gets a coarse `accept`, `review` or `quarantine` decision. The
report carries round-scoped site pseudonyms, closed score bands, closed reason
codes, counts and digests, and never contains tensor values, norms, cosines or
challenge scores.

```python
from openmed.training.federated.contribution_verifier import (
    FederatedContributionPolicy,
    FederatedContributionVerifier,
    FederatedSiteContribution,
)

# manifest was verified with verify_round_manifest() against its trusted digest.
verifier = FederatedContributionVerifier(
    manifest,
    policy=FederatedContributionPolicy(challenge_set_digest=sealed_digest),
    challenge=challenge_evaluator,  # optional, coordinator-owned
)
report = verifier.score(
    [
        FederatedSiteContribution(
            site_ref=enrollment_key_digest,  # opaque sha256: reference
            metadata=declared_metadata,  # FederatedUpdateMetadata
            update=received_tensors,  # {name: tensor}, screened first
        )
        for enrollment_key_digest, declared_metadata, received_tensors in received
    ]
)
for score in report.scores:
    if score.decision.value != "accept":
        hold_back(score.site_pseudonym)  # value-free record
```

## Inputs

`FederatedSiteContribution` holds one site's contribution. It is not the
[round coordinator's](federated-round-coordinator.md) `FederatedContribution`,
the transport record that carries update metadata only:

| Field | Meaning |
| --- | --- |
| `site_ref` | Caller-owned opaque `sha256:` reference, for example the digest of the site's enrollment key. Reports never contain it. |
| `metadata` | The site's declared `FederatedUpdateMetadata`. |
| `update` | The received `{name: tensor}` mapping for plaintext scoring, or `None` under secure aggregation. |
| `clipping` | Optional clipping evidence (see [Plug-in protocols](#plug-in-protocols)). |

Reports name each site by `contribution_site_pseudonym(manifest_digest,
site_ref)`: `fsite_` followed by 32 hex characters, bound to one round
manifest so reports from different rounds cannot be joined on it. It is a
hash, not a secret, so derive `site_ref` from high-entropy material such as an
enrollment key, never from a guessable site name. The coordinator can
recompute it, and `report.score_for(site_ref)` does that lookup.

## Plaintext scoring

`score(contributions)` runs in two stages. The first stage checks each
contribution on its own:

| Check | Reason | Decision |
| --- | --- | --- |
| Declared model digest, format, parameters and clipping flag match the manifest's update policy | `metadata_mismatch` | quarantine |
| Update passes the allowlist screening | `screening_quarantined` | quarantine |
| Screened tensors expose finite values of the right length | `unreadable_update` | quarantine |
| Update norm is not zero | `empty_update` | quarantine |
| Norm is within the manifest's clipping bound | `norm_exceeds_clipping_bound` | quarantine |
| No other site sent the same declared digest or identical values | `duplicate_update` | quarantine |
| Clipping evidence is present when the policy requires it | `clipping_evidence_missing` | review |
| Clipping evidence names the expected clipping policy and covers every parameter | `clipping_evidence_invalid` | quarantine |

The clipping bound allows for rounding in the wire dtype: a site clips in high
precision and then casts. The relative slack is 1e-9 for `float64`, 1e-6 for
`float32`, 1e-3 for `float16` and 8e-3 for `bfloat16`, using the widest of the
allowlisted dtypes.

The second stage scores the cohort, meaning every contribution the first
stage did not quarantine. Cohort statistics need at least
`minimum_scoring_cohort` members (default 3) and never fewer than the round's
`minimum_group_size`. A smaller cohort is not scored: its members get
`insufficient_cohort` (review) and the aggregate gets
`aggregate_insufficient_cohort`.

| Signal | Bands | Reasons |
| --- | --- | --- |
| Norm divided by the clipping bound, or by the cohort median norm in a round without clipping | `zero` (< 1e-6), `small` (< 0.1), `typical` (<= 1.5), `large` (<= 4), `extreme` | `zero`: `empty_update`; against the median only, `large`: `norm_outlier` (review) and `extreme`: `norm_extreme` (quarantine) |
| Cosine between the update and the aggregate of the other sites | `aligned` (>= 0.5), `weakly_aligned` (>= 0.1), `orthogonal` (> -0.1), `misaligned` (> -0.5), `opposed` | `misaligned`: `misaligned_with_aggregate` (review); `opposed`: `opposes_aggregate` (quarantine) |
| How far removing the site moves the aggregate, relative to the aggregate's norm | `low` (< 0.25), `moderate` (< 1), `dominant` | `dominant`: `dominant_influence` (review) |
| Challenge-slice change from the aggregate without the site to the full aggregate | `improves`, `neutral`, `degrades`, `severely_degrades` | `degrades`: `degrades_challenge_slices` (review); `severely_degrades`: `severely_degrades_challenge_slices` (quarantine) |

Norm outliers are scored before the cohort forms, so an `extreme` update in a
round without clipping cannot distort the other sites' alignment. Each
contribution's decision is the strictest decision among its reasons, using the
fixed `FEDERATED_CONTRIBUTION_REASON_DECISIONS` table.

The aggregate is scored too. It gets `aggregate_empty` (review) when it has no
direction, `aggregate_exceeds_clipping_bound` (quarantine) when a
custom aggregation rule returns more than the clipping bound, and
`aggregate_degrades_challenge_slices` (review) or
`aggregate_severely_degrades_challenge_slices` (quarantine) when the full
aggregate scores worse than the zero update.

## Challenge slices

A challenge evaluator scores a candidate update on synthetic slices that the
coordinator owns and seals. Each call returns one score in `[0, 1]` per
slice, higher is better, for the global model with the candidate applied.
The verifier derives a challenge band from the mean change across slices: a
mean drop of at least `challenge_tolerance` (default 0.01), or a single slice
dropping by `challenge_severe_drop` (default 0.05), is `degrades`; a mean
drop of at least `challenge_severe_drop` is `severely_degrades`.

The verifier guards the challenge set against reconstruction:

- The policy must name the sealed challenge set by `challenge_set_digest`,
  and the evaluator must report the same digest. An unsealed or swapped
  challenge set is refused before any scoring.
- Candidates are only what the aggregation rule computes over the cohort or
  over the cohort minus one site (at least `minimum_group_size - 1` sites), or
  the zero update. One site's update is never passed to the evaluator.
- Challenge scores never leave the verifier. Reports carry bands only, and
  the record a site receives, `report.site_notice(site_ref)`, carries only its
  decision. A site therefore learns at most one coarse outcome per round and
  cannot probe the slices adaptively.
- `max_challenge_evaluations` (default 258) caps evaluator calls per round.
  Per-site bands need two calls plus one per scored site; above the cap only
  the aggregate is evaluated, and the report lists
  `challenge_budget_exhausted`.
- An evaluator must return between 3 and 256 slice scores, the same number on
  every call. Any failure raises `challenge_evaluation_failed` without
  chaining the evaluator's own exception.

Rotate challenge slices between rounds where the federation allows it, and
keep their digests in the round evidence.

## Secure aggregation

Under secure aggregation the coordinator never sees a single update, so
`score_secure_aggregate(contributions, aggregate=...)` takes contributions
without updates and the cohort mean update (the unmasked sum divided by the
contributor count). Passing a site update raises
`tensors_under_secure_aggregation`.

- Each site is scored from its declared metadata, duplicate declared
  digests and clipping evidence only.
- The aggregate is screened against the allowlist (`aggregate_screening_failed`),
  checked against the clipping bound (the mean of clipped updates cannot
  exceed it; see [declared noise](#declared-differential-privacy-noise) for
  noised aggregates) and, with an evaluator, compared with the zero update on
  the challenge slices.
- Leave-one-out never runs: the full sum minus the sum of everyone else is the
  site's update. The report lists `per_site_statistics_unavailable` and
  `leave_one_out_unavailable`.
- A quarantined site quarantines the aggregate with
  `aggregate_includes_quarantined`, because the aggregate already contains its
  masked update. Exclude the site and aggregate again.

### Declared differential-privacy noise

The mean of clipped updates cannot exceed the clipping bound `C`, but the
noise of a [differentially private round](federated-dp-mechanism.md) can:
its norm grows like `sigma * sqrt(d) / n` for `d` update coordinates and `n`
contributions, so a correct DP aggregate would get
`aggregate_exceeds_clipping_bound`. When the aggregate carries the round's
noise, pass its per-coordinate standard deviation on the unmasked sum:

```python
report = verifier.score_secure_aggregate(
    contributions,
    aggregate=noised_mean,
    noise_stddev=sigma,  # standard deviation of the noise in the unmasked sum
)
```

The aggregate is then quarantined only above
`C + (sigma / n) * sqrt(d + 2 * sqrt(d * t) + 2 * t)`, with
`t = NOISE_MARGIN_TAIL_EXPONENT = 50`, and the report lists
`clipping_bound_noise_margin`. For noise with independent,
`sigma`-subgaussian coordinates, the noise norm exceeds that margin with
probability at most `exp(-50)` (Hsu, Kakade and Zhang 2012,
arXiv:1110.2842, Theorem 1 with `A` the identity). Gaussian noise qualifies,
and so does a sum of discrete Gaussian shares, because each share is
subgaussian with its own scale parameter (Canonne, Kamath and Steinke 2020,
arXiv:2004.00010v5, Lemma 16).

| Placement | `noise_stddev` |
| --- | --- |
| `central` | the mechanism's `noise_stddev` |
| `distributed` | the mechanism's `noise_stddev` times `sqrt(survivors / minimum_noise_contributors)`, because every survivor adds a share |

A manifest without a noise multiplier refuses `noise_stddev` with
`undeclared_noise`; a value that is not a finite positive number raises
`invalid_noise`. Pass it only when the scored aggregate really carries that
noise: the margin is the only input that widens the bound, and any excess
inside it goes unflagged. Plaintext scoring takes no noise argument; score
clipped updates before the coordinator adds central noise.

## Plug-in protocols

The verifier consumes neighbouring pieces through small protocols, so none of
them has to be merged first:

- `FederatedClippingEvidence`: `policy_digest`, `layer_count` and
  `clipped_layer_count`. The clipping report from #2825 has this shape. Set
  `clipping_policy_digest` in the policy to require a specific clipping
  policy.
- `FederatedAggregationFunction`: a `rule_id` and `aggregate(updates)` over
  flat updates in the manifest's parameter order. The robust rules from
  #2832 plug in through `RobustAggregationFunction` from
  [robust aggregation](../private-learning/robust-aggregation.md#contribution-scoring).
  `FederatedMeanAggregation` is the default; with it, leave-one-out aggregates
  come from one exact sum. The `rule_id` is recorded in the report; use the
  round's [aggregation rule token](federated-mechanism-compatibility.md), such
  as `mean`, so the report and the mechanism check name the same rule.
- `FederatedChallengeEvaluator`: a `challenge_set_digest` and
  `evaluate(candidate)`, where the candidate maps each allowlisted parameter
  to a `FederatedDenseTensor`.
- `FederatedValueTensor`: the screened-tensor protocol plus row-major
  `values`. `FederatedDenseTensor` implements it.

A failing aggregation rule raises `aggregation_failed`, again without chaining
the rule's own exception.

## Report

`FederatedContributionReport.to_json()` is byte-stable and does not depend on
input order. `digest` is its domain-separated `sha256:` reference.

| Field | Meaning |
| --- | --- |
| `schema_version` | `openmed.training.federated.contribution_report.v1` |
| `manifest_digest`, `policy_digest` | Digests of the round manifest and scoring policy |
| `visibility` | `screened_plaintext` or `secure_aggregate` |
| `aggregation_rule` | Rule identifier, or `null` under secure aggregation |
| `challenge_set_digest` | Sealed challenge set, or `null` |
| `norm_reference` | `clipping_bound`, `cohort_median` or `null` |
| `minimum_scoring_cohort`, `contribution_count`, `scored_count`, `decision_counts` | Counts |
| `aggregate` | Decision, reasons, norm band and challenge band of the aggregate |
| `limitations` | Signals that could not be computed, such as `cohort_below_scoring_minimum`, `challenge_slices_not_configured`, `direction_undefined` or `norm_reference_unavailable`, and `clipping_bound_noise_margin` when the aggregate's bound allowed for declared noise |
| `contributions` | One entry per site, sorted by `site_pseudonym`: decision, reasons and the four bands |

Errors raise `FederatedContributionError`, a `ValueError` rooted under
`OpenMedError`, with a stable `code` from
`FEDERATED_CONTRIBUTION_ERROR_CODES` and a message that never contains
submitted values.

## Boundaries

- The verifier holds updates back; it does not make clinical decisions and is
  not a compliance certification.
- It does not verify signatures. Build it only from a manifest checked with
  `verify_round_manifest()`, and authenticate updates in the transport.
- A review decision needs an operator. Nothing in the verifier releases or
  drops an update automatically.
