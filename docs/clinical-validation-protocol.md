# Clinical Validation Protocol

!!! warning "Not a medical device"
    This validation harness measures de-identification quality against
    **user-supplied labeled data**. It supports internal clinical-validation
    studies but **does not certify** a model for clinical use and is **not a
    medical device**. Results do not replace institutional review, regulatory
    clearance, or clinical judgment.

This document defines the OpenMed clinical-validation protocol
(`openmed-deid-clinical-validation-v1`) and how to run a reproducible study with
the scaffold in `openmed.clinical.validation`. The runner reuses the existing
`openmed.eval` scoring stack; it does not re-implement scoring.

## Scope and principles

- **Local-first.** The study runner performs no mandatory network calls and runs
  fully offline.
- **User-supplied validation data.** The dataset path is supplied through the
  study configuration. The repository ships **only a fully synthetic sample**
  (`tests/fixtures/clinical/validation_sample.jsonl`) for tests and
  documentation. No DUA-gated corpora (for example MIMIC, i2b2, n2c2) are
  bundled; such datasets are eval-only and must never be committed.
- **Leakage-first.** PHI leakage is a gating primary metric. A study that meets
  a detection-quality target but exceeds the leakage bound does **not** pass.
- **No raw PHI in reports.** Validation reports record offsets, hashes, counts,
  and rates only. The dataset is fingerprinted through a content-addressed
  manifest that never persists raw text.
- **Signed and reproducible.** Re-running on identical inputs yields identical
  provenance and repro hashes. Every report is HMAC-signed.

## Study design

A validation study evaluates one model against one labeled dataset.

1. **Inputs.** A `StudyConfig` names the user-supplied `dataset_path`, the
   `model_name` (or a custom runner), a stable `dataset_id`, and a
   `data_revision` (for example a git SHA or dataset version tag).
2. **Labeled data.** Each dataset record is a benchmark fixture with document
   `text`, `gold_spans` (character offsets and labels), a `language`, and
   optional `metadata` (used for subgroup axes, e.g. `group`). An optional
   leading `{"kind": "meta", ...}` row is skipped.
3. **Prediction.** The model runner produces predicted spans per document. The
   default runner uses the shared PII runtime; a custom deterministic runner can
   be supplied for offline or CI use.
4. **Scoring.** Predicted and gold spans are scored with `openmed.eval`:
   detection quality via `compute_exact_span_f1` and leakage via
   `compute_leakage_rate`; subgroup fairness via `fairness_report`.
5. **Acceptance.** Observed metrics are compared against documented thresholds
   deterministically, producing a per-metric pass/fail and an overall
   `accepted` flag (true only when every **primary** criterion passes).
6. **Report.** A signed, reproducible report is emitted as JSON and Markdown
   with provenance hashes.

## Metrics

### Primary metrics (gating)

| Metric | Source | Meaning |
|---|---|---|
| Leakage rate | `compute_leakage_rate` | Grapheme-cluster-weighted fraction of gold PHI not covered by a same-label prediction. Lower is better. |
| Recall | `compute_exact_span_f1` | Exact-span, label-aware detection recall over gold PHI spans. |

### Secondary metrics

| Metric | Source | Meaning |
|---|---|---|
| Precision | `compute_exact_span_f1` | Exact-span, label-aware precision. |
| F1 | `compute_exact_span_f1` | Harmonic mean of precision and recall. |
| Subgroup leakage disparity | `fairness_report` | Maximum minus minimum per-group leakage rate across any subgroup axis. |

Aggregate F1 alone is never sufficient: leakage and subgroup disparity are
reported and gated independently so a high-F1 model that leaks specific
identifier classes or underperforms on a subgroup is caught.

## Acceptance thresholds

Defaults are conservative scaffold values and may be overridden per study
through `threshold_overrides`. Direction indicates whether the observed value
must be at least (`lower_bound`) or at most (`upper_bound`) the threshold.

| Metric | Direction | Default | Primary |
|---|---|---:|---|
| `leakage_rate` | upper bound | 0.01 | yes |
| `recall` | lower bound | 0.95 | yes |
| `precision` | lower bound | 0.90 | no |
| `f1` | lower bound | 0.92 | no |
| `subgroup_leakage_disparity` | upper bound | 0.01 | no |

A study is `accepted` only when every **primary** criterion passes. Secondary
criteria are reported for review but do not by themselves block acceptance;
studies may promote them to primary through overrides.

## Subgroup breakdowns

The report breaks results down along the configured subgroup axes (default:
`group` and `language`). For each axis it reports per-group leakage rate,
recall, and gold span count, plus the axis-level leakage disparity and the
worst-performing group. Subgroup fairness reuses
`openmed.eval.fairness.fairness_report`, so subgroup scoring is identical to the
rest of the eval stack.

The synthetic sample exercises three demographic-surrogate groups (`adult`,
`pediatric`, `geriatric`) across two languages (`en`, `es`). Real studies
should choose subgroup axes that reflect the populations and identifier
distributions they must validate against.

## Provenance and reproducibility

Every report records:

- `openmed_version` — the package version used for the run.
- `dataset_id` and `data_revision` — caller-supplied identifiers for the
  labeled data.
- `dataset_manifest_hash` — a content-addressed hash of the labeled dataset
  produced by `build_training_data_manifest`. It fingerprints the documents and
  gold spans **without persisting raw text**.
- `eval_code_hash` — a hash of the eval harness and metric code, so a change in
  the harness, metrics, fairness scoring, protocol, or study runner changes the
  provenance.
- `acceptance_thresholds` — the exact thresholds the study was judged against.
- `repro_hash` — a `sha256` over the full, deterministic, PHI-free report
  payload.
- `signature` — an HMAC-SHA256 signature over the payload and repro hash.

Re-running the same model/runner over the same dataset with the same
configuration produces byte-identical JSON, an identical `repro_hash`, and an
identical signature. `ValidationReport.verify(key)` re-checks both the repro
hash and the signature and rejects any tampering.

## Running a study

```python
from openmed.clinical.validation import StudyConfig, run_validation_study

config = StudyConfig(
    dataset_path="/path/to/your/labeled_data.jsonl",  # user-supplied; never bundled
    model_name="OpenMed/your-deid-model",
    dataset_id="institution-deid-validation",
    data_revision="git:abc1234",
)

report = run_validation_study(config)
report.write_json("validation-report.json")
report.write_markdown("validation-report.md")

assert report.verify("your-signing-key")  # or the local default key
print("accepted:", report.accepted)
```

For offline or CI runs, pass a deterministic `runner` with the harness
`ModelRunner` signature `(fixture, model_name, device) -> iterable of spans`.

### From the command line

`openmed eval study` wraps `run_validation_study` without changing the study
logic. It reads a JSON study config, runs the study and writes the signed JSON
report:

```bash
openmed eval study --config study.json --output validation-report.json \
  [--signing-key-file signing.key] [--json]
```

The config holds the `StudyConfig` fields. `dataset_path`, `model_name`,
`dataset_id` and `data_revision` are required; `device`, `study_id`,
`subgroup_axes`, `threshold_overrides` and `signing_key_id` are optional. A
relative `dataset_path` resolves against the directory of the config file.

```json
{
  "dataset_path": "labeled_data.jsonl",
  "model_name": "OpenMed/your-deid-model",
  "dataset_id": "institution-deid-validation",
  "data_revision": "git:abc1234",
  "study_id": "deid-validation-2026q4",
  "threshold_overrides": {"precision": {"threshold": 0.95, "primary": true}}
}
```

The command checks the config before it runs anything. Each
`threshold_overrides` entry names a protocol metric and gives either a number
or an object with `threshold`, `direction`, `primary` and `description`.
Unknown metrics or fields, non-finite or non-numeric thresholds and non-boolean
`primary` values are rejected.

`--signing-key-file` reads the HMAC key from a file of 1 to 4096 bytes and
ignores trailing newlines; verify the report later with the same key through
`ValidationReport.verify`. Without it the report is signed with the built-in
local key, which detects accidental changes but does not prove who produced
the report.

The study runs under OpenMed's outbound socket guard with Hugging Face offline
flags set, so the model must already be in the local cache or be a local path.
Python integrations can inject a deterministic runner through
`openmed.cli.eval_study.run_from_args(args, runner=...)`.

| Exit | Meaning | Error codes |
|---|---|---|
| 0 | Study accepted; signed report written | – |
| 1 | Study not accepted; signed report still written | – |
| 1 | Study could not complete or the report could not be written | `study_failed`, `offline_unavailable`, `output_unwritable` |
| 2 | Invalid config, dataset or signing key | `study_config_missing`, `invalid_study_config`, `study_dataset_missing`, `invalid_study_dataset`, `signing_key_unreadable`, `invalid_signing_key` |

With `--json` the standard envelope is used. A completed study returns
`"ok": true` with `"outcome": "completed"` when accepted or
`"outcome": "check_failed"` when not. `data` carries the study and protocol
identifiers, the acceptance results, `accepted`, `fixture_count`, `repro_hash`,
the signature algorithm and key id, whether a caller key was used, and the
disclaimer. Standard output and errors never contain document text, spans,
exception details or file paths.

### Report shape

The JSON report contains: `study_id`, `model_name`, `device`, `protocol_id`,
`schema_version`, `fixture_count`, `metrics.overall`
(`recall`/`precision`/`f1`/`leakage_rate`, the `grapheme_cluster` unit, and
supporting counts), `subgroups`
(per-axis `per_group` breakdowns with `leakage_disparity` and `worst_group`),
`acceptance` (per-metric outcomes), `accepted`, `provenance`, `disclaimer`,
`repro_hash`, and `signature`. The Markdown report renders the same content as a
single reviewable page and always carries the medical-device disclaimer.

## Data handling requirements

- Keep labeled validation data outside the repository; reference it only by
  path in your study configuration.
- Do not commit any DUA-gated, license-gated, or otherwise restricted corpus.
  Only fully synthetic samples may be committed.
- Reports are PHI-free by construction; still store and share them under the
  same controls as any de-identification audit artifact.

### Attach a signed local study to a capability evidence pack

Sign the study with a site-controlled key. In the evidence input directory,
index the serialized report by its file SHA-256 in `reports.json` using lane
`site_validation` and type `validation_report`. Pass
`--site-validation-key-file /private/keys/site-study` to `openmed evidence build`.
The builder verifies the study's reproducibility hash and HMAC before retaining
its acceptance outcome, aggregate rates, fixture count and hashed provenance.
A failed study carries a failure reason. An indexed study that is missing, has
no site key or fails verification blocks the pack as `NOT_READY`. A verified
study that did not meet its acceptance criteria stays a `failure` lane for
reviewers. The optional lane describes the named
local study and confers no clinical validation on other sites or populations.

Restricted capability packs require a `human_factors_report` for the
`human_factors` lane. Record use errors for the declared capability's review
session, and supply its `capability`, `use_error_snapshot`,
`use_error_snapshot_digest` (from `schema_fingerprint(snapshot)`) and
`reviewer_disagreement` from `reviewer_disagreement_report(...).to_dict()`.
Only the total use-error count, reviewer disagreement rate and aggregate
source digests enter the pack. Missing sources and withheld or empty
agreement denominators keep the lane unknown.

For a `structured_release` evidence pack, index the existing bounded
`MembershipSelfTestResult.to_dict()` as type `membership_self_test` and lane
`membership_inference`. Supply the threshold when running the local self-test.
Missing measurements or an unset threshold leave the pack incomplete. A
measured rate above the declared threshold fails the lane. The standalone
structured lab retains its optional membership policy.

Use `clinical_report` as the index type for native clinical suite output.
The assertion profile requires multilingual context and temporal consistency.
Temporal relations require awareness F1 of at least 0.75 and zero closure
violations. Medication relations use strict relation F1. SDOH uses overall
precision and recall. Each profile also applies its intended-use obligations.

Credentialed measurements are optional for readiness. A successful matching
i2b2, Track 2 G9 or SHAC report binds the `credentialed_corpus_measured` claim
to its digest. For Track 2 G9, explicitly declare `data_origin="credentialed"`
in the run metadata when using authorized corpus inputs. A synthetic run tagged
with the same suite cannot support the claim. Missing SHAC inputs retain the
runner's availability reason.
