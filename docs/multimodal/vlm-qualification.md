# VLM qualification profiles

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

## SmolVLM reference profile

`tests/fixtures/multimodal/vlm_qualification/smolvlm2-v1.json` restates the preregistered [SmolVLM2 profile](edge-vlm-provider.md#reproducible-qualification) in this schema. The original file, `tests/fixtures/multimodal/edge_vlm_profile.json`, is unchanged; the new profile records its SHA-256 in `derived_from`. Every threshold is the same. Heading reading becomes the `document` family and colour naming becomes the `photo_qa` family, each with a 75% accuracy floor and full repeat parity. The 80% overall floor, the zero-leak gate over seven synthetic identifiers, full invalid-input abstention and the four device ceilings are carried over unchanged. The original harness also counted a missing-detector configuration check as a fifth abstention case. That check is a provider-configuration control rather than an input, so the restated profile declares the four invalid inputs. The model and preprocessing digests are the identities recorded for the 2026-11-04 reference run.
