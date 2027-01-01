# Benchmark rules and conflicts of interest

These are the rules for the planned public benchmark submission program.
They apply to OpenMed-maintained models as well as independent submissions.
They do not imply that external submissions are already accepted or that the
current synthetic leaderboard enforces every submission check. See the
[public leaderboard](../eval/leaderboard.md) for the current publication
boundary and the versioned evidence it publishes.

## Equal scoring

- Pin the benchmark pack version, test split, scorer, harness revision and
  evaluation protocol before scoring. Run the identical frozen harness and
  scorer for every submission, including OpenMed's own models. Do not
  hand-pick easier samples, omit failed cases or choose a favorable split
  after seeing results.
- Declare a maintainer submission as `maintainer_submission: true` and
  label it visibly on the leaderboard. A maintainer result must meet the
  same admission, evidence and scoring rules as all other results.
- If scoring or the evaluation protocol changes, publish a new pack version
  and re-score every eligible row against that version. Retain the previous
  version and its evidence; do not mix scores from different versions as
  if they were directly comparable. If evidence for a row is unavailable,
  say so rather than inventing a score.

## Ranking

Rank residual identifier leakage in ascending order, then recall in
descending order, consistent with the [leaderboard contract](../eval/leaderboard.md).
A missed identifier can cause a privacy breach; excessive redaction imposes a
utility cost. Lower leakage therefore has priority over higher recall or
F1. Report the other metrics transparently without allowing them to
override that ranking rule.

## Guard against adaptive overfitting

- Commit the test split before submissions are evaluated; never disclose
  sealed test content or switch the split to favor a particular model.
  Apply the same [sealed holdout commitments](holdout-commitments.md) to
  maintainer and independent submissions.
- Use the pack's published rerun and feedback budget for each immutable
  submission and benchmark epoch. Do not grant unlimited attempts or exact
  feedback. Follow the [feedback-budget ledger](feedback-budgets.md) for
  coarse feedback after detailed feedback is exhausted, and documented,
  one-time review of infrastructure-failure replacements. Do not reset
  budgets by renaming a submission.
- Review declared training-data evidence for overlap with the test split;
  perform versioned [overlap and canary checks](overlap-forensics.md) as
  applicable. Identify missing contamination evidence as unchecked, not as
  a clean result. Overlap signals require review; a scan without signals
  does not establish absence of contamination.
- Apply these rules before publishing evidence. Keep holdout content,
  source documents, licensed corpora and individual identifiers out of
  public artifacts; publish only permitted aggregates, controlled reason
  codes, provenance and digests.

## Corrections and appeals

If a row or admission decision appears inconsistent with the published rules,
use the project's [normal issue-reporting process](https://github.com/maziyarpanahi/openmed/blob/master/CONTRIBUTING.md).
Provide the benchmark pack version, public report or submission digest,
the relevant rule, the expected versus observed aggregate result, and a
reproducible synthetic example where possible. Never share sealed items,
patient data, private reviewer records or credentials in a public issue.
Report a security vulnerability privately using the
[security policy](https://github.com/maziyarpanahi/openmed/blob/master/SECURITY.md).

Review an appeal against the pinned protocol and available evidence, not the
submitter's affiliation. Record the reason for a correction or rejection
using the same publication and evidence rules. A scorer correction requires
the new pack version and consistent re-scoring described above. An appeal
does not grant additional test-set access or bypass the rerun budget.

These written rules define the intended publication boundary. The registry,
submission validation, scoring and ledger integration are separate work; a
published synthetic report is not an independent clinical validation or
compliance certification.
