# Release Streams, SemVer, and Channels

OpenMed uses two release streams with different blast radii.

## Stream A: Model Artifacts

Model artifacts are data. A bad checkpoint affects one model entry and can be
rolled back by repointing the manifest to the last green artifact.

- Versioning: repository suffix or artifact revision plus a reproducibility hash.
- Cadence: maintainer-triggered after local conversion, evaluation, and review.
- Gate owner: release engineering plus the evaluation gate.
- Rollback: manifest pointer flip, regenerated cards, and a tracking issue.

## Stream B: Library and SDK

The `openmed` wheel and source distribution are code. A bad library release can
break every downstream install, so it follows SemVer and moves more slowly.

- Versioning: `MAJOR.MINOR.PATCH`.
- Cadence: patch daily-to-weekly, minor monthly, major by milestone.
- Gate owner: release engineering with maintainer sign-off for minor and major changes.
- Rollback: forward-fix with the next patch; yanking remains a manual registry action.

## Channels

| Channel | Selector | Contents | Cadence | Audience |
|---|---|---|---|---|
| Nightly / edge | `pip install openmed --pre` | Latest green code and gated model pins | every green merge or daily | early adopters and internal evaluation |
| Stable | `pip install openmed` | Full golden-suite pass and canary-ready pins | patch daily-to-weekly, minor monthly | default users |
| LTS | `pip install "openmed==4.3.*"` | Security and recall-backstop fixes only | as needed for 12 months | regulated deployments |

The planned LTS lines are 4.3 and 6.2, each supported for 12 months with
security and recall-backstop fixes only. See the
[4.3 LTS backport policy](lts-backport-policy.md) for eligibility and the
maintenance branch, and the
[security policy](https://github.com/maziyarpanahi/openmed/blob/master/SECURITY.md)
for security reporting and supported-version guidance.

Nightly builds use PEP 440 development releases such as `1.9.0.devN`.
Release candidates such as `1.9.0rc1` are reserved for pre-stable cuts.

## SemVer Rules

- PATCH: registry or manifest refresh, new gated model surfaced, bug fix, or
  documentation sync without API change.
- MINOR: additive public API, new optional argument, new optional extra, or new
  capability package.
- MAJOR: breaking API change, label-schema break, or migration that requires a
  downstream code change.

These rules cover stable APIs. Experimental APIs follow the
[Experimental APIs](#experimental-apis) rules below until they graduate.

The sole approved security exception is the v3.1.0
[privacy-remediation boundary](../compliance/api-deprecation-policy.md#v31-security-remediation-exception).
Its two existing privacy fixes remain intentionally breaking and require the
[3.0-to-3.1 migration](../migration/3.0-to-3.1.md). The exception does not
authorize unrelated breaks or carry forward into v3.2.

## Deprecation Policy

Public APIs receive at least one full minor-version warning window before
removal. A deprecation introduced in `1.9` remains usable throughout the `1.9`
line; its scheduled removal must still respect SemVer, so this notice window is
not permission to make a breaking removal in a later `1.x` release.

New deprecations use `openmed.utils.deprecated`, emit `DeprecationWarning`, name
the replacement when one exists, and appear in `CHANGELOG.md` under
`Deprecated`. The decorator records the introduction and planned-removal
versions so the static API-surface differ can classify the symbol as an
intentional deprecation:

```python
from openmed.utils import deprecated


@deprecated(since="1.9", remove_in="2.0", replacement="openmed.new_api")
def legacy_api() -> None:
    """Compatibility entry point retained during the warning window."""
```

Every breaking or deprecated change must also have a before/after entry in the
relevant migration guide. Version-scoped tag builds compare the candidate
against the release baseline and fail when the guide omits either kind of
required change.

## Experimental APIs

An experimental API is outside the stable SemVer promise until its feature
reaches general availability (GA). It is marked by a module-level
`__openmed_stability__` declaration or by the `@experimental` decorator:

```python
from openmed.utils import experimental


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def experimental_entry_point() -> None:
    """Entry point that may change in a minor release until GA."""
```

- MINOR: may rename, change, or remove an experimental API without a
  deprecation cycle. Each breaking change has a `CHANGELOG.md` entry that
  starts with `Experimental (<feature>):`.
- PATCH: does not break an experimental API, except to fix a security or
  privacy defect.
- Graduation to stable is additive and can ship in a minor release. From then
  on the API follows the stable rules and the deprecation policy above.

The first use of an experimental feature emits one `OpenMedExperimentalWarning`
(a `UserWarning`) per process; importing never warns. The private-learning
packages `openmed.training.federated` and `openmed.compliance.governance` are
experimental with a GA target of 7.0. The private-learning metadata contracts
already released in `openmed/training/federated_*.py` stay stable.

The [Experimental APIs policy](../compliance/api-deprecation-policy.md#experimental-apis)
defines the level: what may change in a minor, the CHANGELOG rule, how to
filter the warning, and how a feature graduates.

## Release Gates

The release gates, not aggregate F1 alone, decide whether a model artifact is
releasable. A candidate must satisfy critical-leakage, recall, quantization
delta, device-tier, span-integrity, and regression checks before it can move to
stable. Library releases must also pass the repository policy, dependency
license policy, and test suite.

Model promotion and Library/SDK publication remain separate release streams.
Training, fine-tuning, and publishing new checkpoints are optional model-research
work. They have no library-release milestone and are not prerequisites for
feature APIs or SDK releases. Existing and caller-supplied local artifacts can
satisfy runtime contracts; missing or unqualified artifacts must still produce
typed refusal. Deferral never turns a failed model benchmark into passing
evidence or bypasses its promotion gates.
`.github/workflows/release-gates.yml` runs only by explicit model-candidate
dispatch or the metadata-only rollback dispatch; it has no schedule and never
publishes model artifacts. An SDK `v*` tag does not promote a model. A
Library/SDK release that changes a `canary`, `latest`, or `last_green` model
pointer must first complete the model gate with real staged golden and SHIELD
evidence. When those pointers are unchanged, the SDK tag uses the retained
last-green model evidence and the tag-driven package, platform, and repository
gates.

## SDK readiness evidence

For a library or SDK release, run **SDK Release Candidate** on the
candidate commit. Leave the three inputs blank to read the package version,
find the highest lower stable tag in its history and select the guide for that
version boundary. A patch uses the guide that opened its series. The
`sdk-release-readiness` artifact records the resolved inputs, the API diff,
golden test results and the decision. An ordinary PR with no version change
produces a scope record only.

For example, the 5.0.0 SDK candidate uses the 4.3.0 baseline when that is
the most recent earlier stable version in its history. To check the same
inputs locally after generating the API and golden reports, run

```bash
python scripts/release/check_scheduled_removals.py --version 5.0.0 \
  --json scheduled-removals.json
python -m openmed.eval.release_readiness --sdk-baseline v4.3.0 \
  --scheduled-removals-report scheduled-removals.json \
  --migration-guide docs/migration/4.3-to-5.0.md \
  --api-compat-report api-surface-diff.json \
  --e2e-report e2e-golden-report.json --version 5.0.0 \
  --output release-readiness-report.json --json
```

This mode verifies the baseline is an ancestor stable tag, preserves every
model row, artifact pin, license, benchmark and retained baseline entry, and
compares every model pointer target across registry schema representations.
Only additive language-routing metadata and script verdicts over unchanged
tokenizer measurements can change without model promotion. A new summary
policy may add strict thresholds; it cannot rewrite existing model evidence.
These catalog edits are not clinical model qualification. Changed artifacts,
pointers or retained metrics, and missing evidence, still fail closed.

Minor and patch SDK releases must have no breaking APIs except for the exact
v3.1.0 security removals documented above. A major release may
include intentional breaking APIs only when every reported symbol is covered
by its migration guide; the readiness report retains their count and guide hash.

For candidates after 4.3.0 on the 4.3 LTS line, add `--lts` and use the
immediately preceding 4.3 tag as `--sdk-baseline`. For example, 4.3.2 uses
`v4.3.1` for both the SDK baseline and the API diff. The LTS gate rejects API
additions and breaks, and it rejects an `Added` section in the candidate's
changelog entry. The SDK Release Candidate workflow selects this mode for
4.3 patch candidates, including those on `release/v4.3`.

Model candidates use `--gate-report` with signed evaluation evidence; the two
CLI modes cannot be combined. Both streams require API, documentation,
disclaimer, and golden-suite checks, and emit signed readiness reports.

## Manual Model Orchestration

OpenMed does not build, convert, evaluate, or publish models on a GitHub Actions
schedule. Maintainers may use `gates/nightly_release_queue.json` as a reviewed
local control file on explicitly provisioned hardware. A queue row fixes the
source and target repositories, family, tier, format, parameter count,
synthetic fixture path, and evaluation suite. Queue identifiers and repository
identifiers are validated before any conversion starts.

For each explicitly selected candidate, a maintainer can run
`scripts/release/orchestrate.py run` locally to execute conversion, the shared
evaluation harness, the signed `ReleaseGate`, artifact-backed model-card
generation, publication, registry promotion, and a fresh-environment smoke test
in that order. A non-`RELEASABLE` report halts that candidate before model-card
generation or publication. The remaining candidates continue, while the run
becomes `PARTIAL` and its PHI-free evidence records identifiers, hashes, the
failing stage, the run id, and the git SHA.

The smoke test downloads the just-published repository into a new virtual
environment and calls both `extract_pii` and `deidentify` on a synthetic probe.
It emits only a span count and offsets hash. Failure immediately flips the
family's `latest` registry pointer back to committed `last_green` evidence.

Every locally executed candidate outcome is appended to
`gates/release_runs.jsonl`. The row binds the gate-report path and hash,
artifact digest, decision, final pointer target, smoke state, start/completion
timestamps, run status, and git SHA under a provenance hash. Gate reports live
under `gates/release_reports/<run-id>/`.

Release compute budgets use the same explicit local workflow. Review rolling
spend before selecting a batch, ask the orchestrator to write deterministic
stage timings, then append the linked cost and carbon record:

```bash
python scripts/release/budget_report.py status \
  --ledger gates/budget_ledger.jsonl \
  --output gates/release_reports/budget-status.json
python scripts/release/orchestrate.py run \
  --weekday <weekday> \
  --run-id <run-id> \
  --budget-timings gates/release_reports/<run-id>/budget-stage-timings.json
python scripts/release/budget_report.py record \
  --timings gates/release_reports/<run-id>/budget-stage-timings.json \
  --ledger gates/budget_ledger.jsonl \
  --orchestrator-ledger gates/release_runs.jsonl \
  --output gates/release_reports/<run-id>/budget-report.json
```

An `OVER` verdict recommends reducing a future batch, for example by passing
`--max-candidates 1` to an explicitly initiated run. It is advisory and never
overrides or skips privacy, recall, provenance, publication, or smoke-test
gates. Stage timings and budget rows contain only validated identifiers,
aggregate measurements, reviewed factors, hashes, and threshold decisions.

A maintainer reviews and commits the ledger, reports, manifest, and registry
state through a normal PR. Reconstruct and validate a run without a live API
call with:

```bash
python scripts/release/orchestrate.py audit \
  --run-id <workflow-run-id>-<attempt>
```

Publication is an explicit local operation and follows the [manual Hugging Face
publication policy](../security/hf-token-policy.md).

### Shadow comparisons during model rollout

Build the `shadow_comparison` artifact for G1a, G2 and G7 from
`compare_shadow_spans(active, candidate)`. Each call compares one document, so
sum the per-document counts over the shadow evaluation set and keep the three
top-level fields. The policy totals must still equal the canonical-label sums. Pass it to `advance`,
`RolloutCoordinator.apply_gate` or `decide_rollback` together with
`ShadowThresholds(max_missed_direct_identifiers=limit)`. The deploying team
chooses the limit and can also cap total active-only spans with
`max_active_only`. An absent limit leaves the existing rollout policy in force.

With a shadow policy enabled, missing evidence holds promotion. A measured
breach holds a shadow candidate, and the rollback decision for a live canary
or stable candidate selects its last green version. Audit records bind the
validated comparison digest. Keep the aggregate and the chosen limits with
the release inputs to replay the decision.


### Planning a 4.3 LTS backport

In a full local clone with the source commits, maintenance branch and 4.3
tags, run `python scripts/release/backport.py --target release/v4.3 --pr 123`
or pass commit IDs in pick order. The helper reads the merged PR's
`backport-4.3` label, simulates the picks in a temporary clone, checks commit
attribution and the Fixed/Security changelog entries, and compares the
candidate's Python API with the latest reachable stable 4.3 tag. To apply a
successful plan locally, check out the clean target branch and add `--apply`.
Each commit carries its source SHA in the cherry-pick trailer.


For an X.0.0 SDK candidate, run `python scripts/release/deprecation_gate.py
--version X.0.0 --candidate HEAD` in a full checkout with release tags.
The gate compares the Python API with the latest stable X-1 tag and searches
all stable X-1 releases for a deprecation whose removal date has arrived.
It prints each breaking symbol missing that evidence and fails the candidate.
A `@deprecated(remove_in=...)` decorator announces a removed symbol. A removed
parameter, class attribute alias or module is announced when the release warned
through `deprecated_parameter`, `deprecated_attribute` or `deprecated_module`
with a due `remove_in` and the same release's removals ledger
(`docs/migration/X.0-removals.json`) listed that surface as `deprecated`. A
ledger entry without the released runtime warning does not count.

A `deprecated_parameter` marker on a class, or on its `__init__`, also
announces the removal of the attribute that stores that constructor field,
such as a dataclass field. The same ledger rule applies.

`python scripts/release/check_scheduled_removals.py --version X.Y.Z` checks the
other direction: from 5.0.0 on it fails while an API that the removals ledger
scheduled still ships, while a ledger entry is not yet `removed`, or while a
deprecation marker names a removal release at or below the candidate version.
The SDK release-candidate and release-gates workflows run it, and release
readiness requires its clean report from 5.0.0 on. Below 5.0.0 it writes a
not-enforced report and passes.
