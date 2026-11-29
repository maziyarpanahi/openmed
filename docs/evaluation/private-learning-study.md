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
| Hypotheses | Non-inferiority of direct-identifier recall, critical leakage, clinical utility and per-language recall against the non-private reference, plus descriptive memorization and drift reporting. |
| Privacy bands | Candidate bands at epsilon 1, 3 and 8 with delta 1e-6, and one non-private reference band. |
| Accounting | Renyi accountant over every training step, one patient record as the unit of privacy, add/remove-one neighbouring datasets, Poisson sampling, per-run composition and the delta policy. |
| Tasks | Direct-identifier token classification with low-rank adapters. |
| Datasets | The bundled deterministic synthetic corpus, and a site holdout admitted only through a sealed holdout commitment. No dataset is downloaded or named as downloadable. |
| Seeds | Five fixed seeds. Results must pool exactly the profile's seeds. |
| Endpoints | One rate metric for each of the six endpoint families. |
| Slices | All documents, seven language slices and two name-script fairness slices, with a minimum slice size of 50. |
| Analysis plan | Stratified document-level bootstrap at 95% confidence with 2,000 resamples and Holm correction. Missing results are never imputed. |
| Profiles | `synthetic-local` (bundled synthetic data) and `site-sealed` (sealed site evaluation), both with no network. |
| Gates | Eight non-compensable gates: seven safety gates and one utility gate. |
| Stopping rules | Stop a band on confident critical leakage or recall futility, and stop the study on any confident canary exposure. |
| Limitations | Five registered limitations that results cite by identifier. |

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
- reference unregistered slices or seeds.

Errors carry a code and a field location only.

## Running and reporting

`plan_study_runs(registered, "synthetic-local")` returns the full ordered run
matrix (task, dataset, band, seed), each run with a digest identifier.

Each `StudyResult` records:

- the protocol digest and profile;
- the band, metric and slice;
- the estimate and interval at the registered confidence;
- the slice size;
- the pooled seeds;
- configuration, model, data and harness digests;
- the registered limitations that apply.

Results below the minimum slice size, with cherry-picked seeds, at another
confidence level or citing unregistered limitations are refused.

## Calling a budget usable

`assess_private_learning_study(registered, results)` evaluates every gate for
every candidate band on the conservative interval bound:

- a lower-bound gate passes only when the interval's lower bound meets the
  threshold, or the reference estimate minus the margin;
- an upper-bound gate passes only when the interval's upper bound meets the
  threshold, or the reference estimate plus the margin.

A band is `usable` only when every gate passes and no stopping rule fired. A
failed gate makes it `not_usable`, a missing result makes it `incomplete`,
and a stopping rule makes it `stopped`. The assessment reports the six
endpoint families in separate sections and has no aggregate score, so no
endpoint can compensate for another.

## Limits

- The protocol selects no universal privacy budget. A usable band holds only
  for the registered tasks, data and gates.
- Synthetic data does not reproduce real clinical documentation. Site results
  come only from data admitted through sealed evaluation, and that data never
  leaves the site.
- This is study tooling, not a compliance certification or a clinical
  decision.
