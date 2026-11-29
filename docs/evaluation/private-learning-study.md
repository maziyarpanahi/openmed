# Pre-registered differential-privacy utility study

Private learning ships as an experimental capability until a pre-registered
study shows how differential-privacy budgets affect direct-identifier recall,
critical leakage, clinical utility, memorization, cross-site drift and
per-language recall. This page describes the registered protocol and the
tooling that enforces it. It contains no study results.

The study is a general-availability criterion tracked to OpenMed 7.0. It is
not a release blocker for the experimental v4.2 private-learning surface.

## The registered protocol

The protocol is committed at
[`private-learning-protocol.json`](private-learning-protocol.json). It has two
blocks:

- `protocol`: the frozen study design.
- `registration`: the protocol digest, the registration date and the digest
  of the version it supersedes (none for version 1.0.0).

The design pre-registers:

| Element | Registered content |
| --- | --- |
| Hypotheses | Non-inferiority of direct-identifier recall, name-script recall, clinical utility and per-language recall against the non-private reference, plus descriptive critical-leakage, memorization and drift reporting. |
| Privacy bands | Candidate bands at epsilon 1, 3 and 8 with delta 1e-6, and one non-private reference band. |
| Accounting | Renyi accountant over every training step, one patient record as the unit of privacy, add/remove-one neighbouring datasets, Poisson sampling, per-run composition and the delta policy. |
| Tasks | Direct-identifier token classification with low-rank adapters. |
| Datasets | The bundled deterministic synthetic corpus, and a site holdout admitted only through a sealed holdout commitment. No dataset is downloaded or named as downloadable. |
| Seeds | Five fixed seeds. Results must pool exactly the profile's seeds. |
| Endpoints | One rate metric for each of the six endpoint families, each with its registered interval method (`clopper_pearson` or `document_bootstrap`). |
| Slices | All documents, seven language slices and two name-script fairness slices, with a minimum slice size of 50. |
| Analysis plan | 95% confidence (97.5% one-sided bounds). Exact Clopper-Pearson bounds for the rare-event rates, a document-level bootstrap with 2,000 resamples and seed 20261129 for the other endpoints, paired candidate-minus-reference comparisons for non-inferiority, and Holm's step-down adjustment across the candidate bands. Missing results are never imputed. |
| Profiles | `synthetic-local` (bundled synthetic data) and `site-sealed` (sealed site evaluation), both with no network. |
| Gates | Eight non-compensable gates: seven safety gates and one utility gate. |
| Stopping rules | Stop a band on confident critical leakage or recall futility, and stop the study on any confident canary exposure. |
| Limitations | Seven registered limitations that results cite by identifier. |

## Registration and changes

```python
from openmed.eval.suites.private_learning import load_registered_protocol

registered = load_registered_protocol("docs/evaluation/private-learning-protocol.json")
print(registered.protocol_digest)
```

`load_registered_protocol` recomputes the digest over the canonical JSON of the
`protocol` block. Any edit after registration fails with
`protocol_modified_after_registration`. The loaded protocol is deep-frozen,
so it cannot be modified in memory either.

To change the design, register a new version:

```python
from openmed.eval.suites.private_learning import supersede_protocol

successor = supersede_protocol(registered, amended_protocol, registered_on="2026-12-01")
```

The successor must keep the protocol identifier, raise the version and record
the previous digest in `supersedes`. The previous registration is not
changed, and results analysed under one digest are refused by any other.

The validator rejects designs that:

- name a restricted or credentialed corpus;
- add any location field to a dataset;
- use a generator outside the `openmed` package;
- give a profile network access;
- change the local data policy;
- leave an endpoint family without a gate;
- mark a gate with the wrong safety or utility kind;
- reference unregistered slices or seeds;
- register an interval method other than `clopper_pearson` or
  `document_bootstrap`, or a multiplicity rule other than `holm`;
- link a paired gate to a hypothesis with another metric or margin, or leave a
  non-inferiority hypothesis without its gate;
- register too few resamples for a hypothesis's alpha.

Errors carry a code and a field location only.

## Running and reporting

`plan_study_runs(registered, "synthetic-local")` returns the full ordered run
matrix (task, dataset, band, seed), each run with a digest identifier.

Each `StudyResult` records:

- the protocol digest and profile;
- the band, metric and slice;
- the estimate and interval at the registered confidence;
- the endpoint's registered interval method, and for `clopper_pearson` the
  event count;
- the slice size;
- the pooled seeds;
- configuration, model, data and harness digests;
- the registered limitations that apply.

Each `PairedComparisonResult` records one candidate band against the
reference for one paired gate and slice: the difference, its one-sided bound,
the one-sided p-value, the margin and alpha, the registered resamples and
seed, the slice size, the pooled seeds, the candidate and reference model
digests and the other provenance digests. `compare_paired_documents()` builds
it from per-document counts, which are used in memory only.

Results below the minimum slice size, with cherry-picked seeds, at another
confidence level, with another interval method, seed or number of resamples,
or citing unregistered limitations are refused. So is a `clopper_pearson`
result whose estimate or bounds differ from the ones recomputed from its
counts, and a paired comparison whose p-value is off the registered grid or
disagrees with its bound.

## Statistical methods

These formulas are part of the registration. The assessment computes or
checks each of them, so a result producer cannot substitute another method.

**Exact bounds for rare events.** Critical leakage (a document with at least
one leaked critical identifier) and canary exposure (a document whose single
inserted canary is reproduced verbatim) are binomial rates over independent
units. With `x` events in `n` units and `alpha = (1 - 0.95) / 2 = 0.025`, the
upper bound `p_U` solves `P(X <= x | n, p_U) = alpha` and the lower bound
`p_L` solves `P(X >= x | n, p_L) = alpha`, the limits of Clopper and Pearson
(1934). `clopper_pearson_bounds()` solves both equations by bisection on the
exact binomial tail. The assessment recomputes them from `events` and
`slice_size`. With no events the upper bound is `1 - 0.025^(1/n)`: about 0.071
for 50 documents, so 0 events in 50 documents fail the 0.001 leakage gate.
Passing that gate with no events needs about 3,700 units. An exact upper bound
is never zero, so the memorization gate uses the same 0.001 threshold, and the
study still stops on any observed canary exposure.

**Bootstrap bounds for the other endpoints.** Recall, F1 and degradation are
ratios of document-level sums. `document_bootstrap_interval()` resamples the
slice's documents with replacement 2,000 times with
`random.Random(20261129)`. With `k = floor(0.025 * 2001) = 50`, the bounds are
the 50th smallest and 50th largest replicate, the percentile interval of
Efron and Tibshirani (1993, ch. 13).

**Paired non-inferiority.** A candidate and the reference are scored on the
same documents. `paired_document_bootstrap()` draws one set of documents per
replicate and recomputes the difference `D = candidate - reference` on it,
with exact rational arithmetic. For a higher-is-better metric the null
hypothesis is `D <= -margin`, so the registered margin applies to the
difference's lower bound, the 50th smallest replicate. The one-sided p-value
is `(1 + r) / 2001`, where `r` counts replicates with `D <= -margin`. The bound
clears the margin exactly when `p <= 0.025`. Comparing the candidate's own
interval with the reference's point estimate would ignore the reference's
sampling error, so that comparison is not used.

**Multiplicity.** The registered adjustment is Holm's (1979) step-down
procedure, chosen over a fixed alpha split because the paired comparisons
already give a p-value for every hypothesis. For each paired gate and slice,
the three candidate bands form one family at the alpha of the gate's
hypothesis (0.025). Order the p-values `p_(1) <= p_(2) <= p_(3)`. Reject while
`p_(j) <= 0.025 / (3 - j + 1)`, and retain that hypothesis and every later one
at the first failure. This controls the family-wise error rate at 0.025. A
missing comparison enters the family with p-value 1. A band passes the gate
only when its null hypothesis is rejected in every slice. Requiring every
slice can only make the gate stricter, so it needs no further adjustment.

References:

- Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial
  limits illustrated in the case of the binomial. *Biometrika* 26(4),
  404-413.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure.
  *Scandinavian Journal of Statistics* 6(2), 65-70.
- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*.
  Chapman & Hall.

## Calling a budget usable

`assess_private_learning_study(registered, results)` evaluates every gate for
every candidate band:

- an absolute lower-bound gate passes only when the band's lower bound meets
  the threshold, and an absolute upper-bound gate only when its upper bound
  does; for the rare-event rates these are the exact bounds;
- a paired non-inferiority gate passes only when Holm rejects the band's null
  hypothesis in every slice of the gate.

A band is `usable` only when every gate passes and no stopping rule fired. A
failed gate makes it `not_usable`, a missing result makes it `incomplete`,
and a stopping rule makes it `stopped`. The assessment reports the six
endpoint families, and the paired comparisons for each, in separate sections
and has no aggregate score, so no endpoint can compensate for another.

## Limits

- The protocol selects no universal privacy budget. A usable band holds only
  for the registered tasks, data and gates.
- Synthetic data does not reproduce real clinical documentation. Site results
  come only from data admitted through sealed evaluation, and that data never
  leaves the site.
- Bootstrap bounds are approximate and can be too narrow when a slice has
  very few misses or errors. Exact bounds treat the counted units, pooled
  across seeds, as independent with one common rate. Both assumptions are
  registered limitations that results cite.
- This is study tooling, not a compliance certification or a clinical
  decision.
