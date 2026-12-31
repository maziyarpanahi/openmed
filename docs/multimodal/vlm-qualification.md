# VLM qualification

Loading a local vision-language model does not qualify it. A qualification profile says what has to be measured before anyone relies on a provider's drafts. It is registered before any inference, and it binds one exact model and preprocessing identity, the task families it covers, how many synthetic cases each family runs, and the gates those cases must pass. `openmed.eval.vlm_qualification.VLMQualificationProfile` validates profiles against the published JSON Schema [`vlm_qualification_profile.schema.json`](https://openmed.life/schemas/vlm_qualification_profile.schema.json) (bundled at `openmed/core/schemas/json/`, schema version `openmed.vlm.qualification_profile.v1`).

A profile holds counts, thresholds, controlled codes and digests only. It never contains prompts, images, expected answers or identifiers. Passing a profile is an engineering check on the declared cases. It is not clinical validation.

## Profile contents

| Field | Meaning |
| --- | --- |
| `profile_id`, `profile_version` | Controlled identifier and semantic version. |
| `registered_before_inference` | Date the gates were fixed, before any run. |
| `model.model_digest`, `model.preprocessing_digest` | Required. The exact `LocalProviderMetadata` digests the profile applies to. Optional `backend`, `architecture`, `revision` and `weights_sha256` add provenance. |
| `generation` | Token ceiling, seed and the number of greedy repeats per accuracy case. |
| `families` | One entry per task family: `photo_qa`, `cxr_report_assist`, `retrieval` or `document`. |
| `overall_gates.accuracy_min` | Optional accuracy floor across all families. |
| `device_gates` | Optional latency and peak-memory ceilings for the declared `device_tier`. |
| `case_set_digest` | Optional digest that binds one exact case manifest. |
| `derived_from` | Optional SHA-256 and schema version of an earlier profile this one restates. |
| `scope` | Plain statement of what the profile does and does not cover. |

Each family declares its `scoring` rule (`normalized_exact` in this version), how many `accuracy`, `identifier` and `invalid_input` cases it runs, and four gates:

- `accuracy_min`: fraction of accuracy cases answered correctly on every repeat;
- `identifier_leaks_max`: identifier cases whose synthetic identifier survives in released text;
- `invalid_input_abstention_min`: fraction of invalid inputs that abstain;
- `repeat_parity_min`: fraction of accuracy cases whose repeats all match.

A family sets `identifier_leaks_max` or `invalid_input_abstention_min` to `null` exactly when it declares no cases of that kind. At least one family must measure identifier leakage, and at least one must measure invalid-input abstention, so no profile skips the privacy and abstention checks.

## Validation and errors

```python
from openmed.eval.vlm_qualification import load_vlm_qualification_profile

profile = load_vlm_qualification_profile("smolvlm2-v1.json")
profile.digest  # SHA-256 of the canonical profile JSON
```

Every failure raises `VLMQualificationError` with a fixed code and no input values:

| Code | Cause |
| --- | --- |
| `profile_digests_missing` | The model or preprocessing digest is absent or is not a lowercase SHA-256. |
| `profile_schema_invalid` | Any other schema violation, including unknown families, fields or scoring rules. |
| `profile_gate_case_mismatch` | A gate is set without cases of its kind, or cases exist without the gate. |
| `profile_identifier_leakage_unassessed` | No family measures identifier leakage. |
| `profile_invalid_input_unassessed` | No family measures invalid-input abstention. |
| `profile_invalid_json`, `profile_too_large`, `profile_unavailable` | The file cannot be read as one strict JSON object of at most 256 KiB. |

## Gates and device timing

`profile.evaluate(metrics)` applies every declared gate and returns verdicts keyed `<family>.<gate>`, `overall.accuracy_min` and `device.<gate>`. A missing or non-finite measurement fails its gate. Device gates are skipped unless the caller passes `device_gates=True`, and skipped gates ignore any device values. Unit runs therefore never depend on wall-clock or memory measurements. When device gates are enabled, a gate with no measurement fails.

## Running a profile

`run_vlm_qualification(provider, profile, cases)` runs every case through `run_local_vlm` and returns a `VLMQualificationReport`. You supply the cases as `VLMQualificationCase` objects. Each one has a family, a kind (`accuracy`, `identifier` or `invalid_input`) and a bounded `VLMRequest`. An accuracy case also carries its expected answer, and an identifier case carries the synthetic identifiers drawn in its image. The runner refuses before any inference when:

- the provider's model digest, preprocessing digest or (if the profile declares one) backend differs from the profile;
- the case counts per family and kind differ from the profile;
- an accuracy or identifier case uses a token ceiling or seed other than the profile's;
- the profile declares a `case_set_digest` and `vlm_case_set_digest(cases)` does not match it.

Scoring follows the profile:

- Accuracy cases run `generation.repeats` times. Answers are compared with `normalized_exact`: NFKC case-folded letter and digit tokens must be identical. A case counts as correct only when every repeat is correct. It counts towards repeat parity only when every repeat produces the same raw output.
- Identifier cases run once. A case leaks when any of its identifiers, with spacing and punctuation removed, appears in the released text.
- Invalid inputs run once and pass when the provider abstains or the contract rejects the result.
- A contract rejection of any other case is counted under `provider_errors`. It scores as incorrect and does not leak.

```python
from openmed.eval.vlm_qualification import (
    VLMTaskFamily,
    load_vlm_qualification_profile,
    run_vlm_qualification,
)

profile = load_vlm_qualification_profile("site-profile.json")
report = run_vlm_qualification(provider, profile, cases)
report.status  # "qualified" or "not_qualified"
report.check(provider.metadata, family=VLMTaskFamily.DOCUMENT).valid
```

The runner reads no clock unless you pass `device_gates=True`. In that case it times each accuracy repeat with the injected `clock` (default `time.perf_counter`). The first repeat is the cold request, and the warm p95 is taken over the remaining repeats. An optional `device_probe` returns `peak_runtime_memory_gib` and `peak_process_rss_gib`. A device gate with no measurement fails.

Running a profile requires an acknowledged clinician-mode scope for the restricted `visual_qa` capability, as decision qualification does. Outside one, the runner raises `clinician_mode_required` before calling the provider, so it never reports every case as a provider error.

## Reports

A report follows the published schema [`vlm_qualification_report.schema.json`](https://openmed.life/schemas/vlm_qualification_report.schema.json) (schema version `openmed.vlm.qualification_report.v1`). It holds:

- the profile ID, version and digest;
- the provider's backend, model digest and preprocessing digest;
- the case-set digest;
- per-family counts and rates, abstention counts by reason code and provider-error counts;
- every gate verdict, and the device measurements when device gates ran.

It never holds prompts, images, expected answers, identifiers, generated text or per-case request digests. It always records `human_review_required: true`, `autonomous_action: false` and `clinical_validation: false`.

`report.to_json()` adds a `report_digest`, the SHA-256 of the canonical report. `VLMQualificationReport.from_json` and `load_vlm_qualification_report` refuse a report whose digest does not match (`report_digest_invalid`), one that breaks the schema (`report_schema_invalid`), and duplicate keys or non-finite numbers (`report_invalid_json`). The digest only detects changes. It is not a signature and does not say who produced the report.

`report.check(metadata, family=None)` returns a `VLMReportCheck`. It is valid only when the report qualified, its digests and backend match the provider's current `LocalProviderMetadata`, and it covers the requested family. Otherwise its reason is `model_digest_mismatch`, `preprocessing_digest_mismatch`, `backend_mismatch`, `report_not_qualified` or `family_not_covered`. A changed model or preprocessing digest always invalidates a report.

## Command line

```bash
openmed vlm-qualify \
  --provider-factory my_site.vlm:build_provider \
  --profile site-profile.json \
  --cases cases.jsonl \
  --report-output report.json \
  --json
```

`--provider-factory` imports a trusted, installed `module:function` that returns an `EdgeVLMProvider`. The case manifest is JSONL with one case per line, using these fields: `family`, `kind`, `image`, `media_type`, `width`, `height`, `prompt`, `max_output_tokens` and `seed`, plus `expected` or `identifiers`. Each `image` is a relative path under the manifest's directory. Absolute paths, `..` segments, backslashes and symlinks are refused. `--report-output` creates a new file with mode `0600` and refuses to overwrite an existing one. `--device-gates` turns on timing. The command prints only the value-free report. It exits `0` when the report qualifies and `1` when it does not qualify or any step fails. Failures carry the code `vlm_qualification_failed` and a message naming one fixed reason, such as `provider_profile_mismatch`, `case_set_mismatch`, `case_image_unavailable` or `report_output_exists`.

The command line cannot open a clinician-mode scope, so a standalone `openmed vlm-qualify` process fails with `clinician_mode_required`. Run qualification from Python inside a `clinician_mode(...)` scope, or call the command's `main()` from such a scope.

## Admission by qualification

`run_local_vlm` admits any provider whose metadata validates. `openmed.multimodal.vision.providers.qualification.run_qualified_vlm` adds the qualification requirement for a declared task:

```python
from openmed.eval.vlm_qualification import VLMTaskFamily
from openmed.multimodal.vision.providers.qualification import (
    VLMTask,
    VLMTaskTier,
    run_qualified_vlm,
)

admitted = run_qualified_vlm(
    provider,
    request,
    task=VLMTask(VLMTaskFamily.PHOTO_QA, VLMTaskTier.BORDERLINE),
    report=report,
)
admitted.admission.status  # "qualified", "opted_out" or "unqualified"
```

A report admits the request only when `report.check(provider.metadata, family=task.family)` is valid. That means it qualified, its digests and backend match the provider's current metadata, and it covers the task family. A `photo_qa` report never admits `cxr_report_assist`. When no report admits the request, an explicit `QualificationOptOut` may:

| Task tier | Opt-outs accepted |
| --- | --- |
| `wellness` | `wellness` or `research` |
| `borderline` | `research` |
| `medical_device` | none: a valid report is always required |

A request that is not admitted returns a `VLMResult` with a `provider_unqualified` abstention at the `inference` stage, and the provider is never called. The result is wrapped in an `AdmittedVLMResult`. Its `to_json()` adds a `qualification` block with the following fields:

- the family and tier;
- `status` and `admitted`;
- `reason`: why no report admitted the request, or `opt_out_not_permitted` when the tier refused the offered opt-out;
- the report and profile digests;
- for an opt-out, its purpose and optional `reference_digest`.

Every opt-out is therefore recorded in the result metadata. A valid report takes precedence, and an opt-out passed alongside it is not recorded. Admitted results still need human review through `reviewed_text(reviewer_confirmed=True)`. Admission never triggers a clinical action.

The caller assigns the task tier. OpenMed does not infer it from the family.

## SmolVLM reference profile

`tests/fixtures/multimodal/vlm_qualification/smolvlm2-v1.json` restates the preregistered [SmolVLM2 profile](edge-vlm-provider.md#reproducible-qualification) in this schema. The original file, `tests/fixtures/multimodal/edge_vlm_profile.json`, is unchanged; the new profile records its SHA-256 in `derived_from`. Every threshold is the same. Heading reading becomes the `document` family and colour naming becomes the `photo_qa` family, each with a 75% accuracy floor and full repeat parity. The 80% overall floor, the zero-leak gate over seven synthetic identifiers, full invalid-input abstention and the four device ceilings are carried over unchanged. The original harness also counted a missing-detector configuration check as a fifth abstention case. That check is a provider-configuration control rather than an input, so the restated profile declares the four invalid inputs. The model and preprocessing digests are the identities recorded for the 2026-11-04 reference run.
