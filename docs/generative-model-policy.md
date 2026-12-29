# Generative Model Policy

OpenMed is small-extractor-first and generative-second. Deterministic detectors,
trained span models, checksum validators, and release gates do the privacy-
critical work. A generative model may assist only around those controls.

## Encouraged Uses

- Synthetic data augmentation for locale examples, social-history sections, and
  OCR/DICOM text overlays.
- Teacher or weak labeling when labels are accepted through inter-model
  agreement or human adjudication.
- Active-learning triage from gate failures, low-agreement spans, and hard
  negatives.
- Error analysis that clusters missed spans and explains recurring leakage
  patterns.
- Post-de-identification summarization after the de-identification and leakage
  checks have already passed.
- Policy drafting support for profile text, gate reports, and review checklists.

## Prohibited Uses

- Sending raw PHI to a remote generative service for redaction, extraction, or
  review.
- Using a generative model as the sole de-identification detector.
- Accepting schema-less extraction output without canonical labels, offsets, and
  provenance.
- Training only on synthetic examples without a real held-out evaluation gate.
- Running a summarizer before de-identification.
- Letting a model approve a release. Gates decide whether a candidate is
  `RELEASABLE`.

## Release Authority

The release gate is the authority for shipping. Owners are roles, not named
people:

- Model Lead: recipe, candidate checkpoints, distillation, and hard negatives.
- Privacy Eval Lead: leakage fixtures, benchmark reports, and signed gate
  evidence.
- Release Engineer: CI wiring, manifest state, channel promotion, and rollback.
- Device/Export Lead: tier benchmarks, quantization deltas, and packaged formats.

No model artifact or library increment moves to stable unless the applicable
gate report passes and the responsible role has reviewed the evidence.

## Where each rule is enforced

| Prohibited use | Enforcement module or gate | Documentation | Pinning tests |
| --- | --- | --- | --- |
| Sending raw PHI to a remote generative service for redaction, extraction, or review | `openmed/multimodal/vision/providers/base.py` (`RuntimeBackend` has no hosted backend) and `openmed/multimodal/generated_text_guard.py` | [edge-vlm-provider-contract.md](multimodal/vision/edge-vlm-provider-contract.md), [generated-text-guard.md](multimodal/generated-text-guard.md) | `tests/unit/multimodal/vision/providers/test_base.py`, `tests/unit/multimodal/test_generated_text_guard.py` |
| Using a generative model as the sole de-identification detector | process rule, not enforced in code | — | — |
| Accepting schema-less extraction output without canonical labels, offsets, and provenance | `openmed/mlx/maple.py` (`parse_maple_task_response`) | [maple-on-device.md](maple-on-device.md) | `tests/unit/mlx/test_maple.py` |
| Training only on synthetic examples without a real held-out evaluation gate | process rule, not enforced in code | — | — |
| Running a summarizer before de-identification | `openmed/multimodal/abstention.py` (abstentions carry only codes) and `openmed/multimodal/generated_text_guard.py` | [abstention-reasons.md](multimodal/abstention-reasons.md), [generated-text-guard.md](multimodal/generated-text-guard.md) | `tests/unit/multimodal/test_abstention.py`, `tests/unit/multimodal/test_generated_text_guard.py` |
| Letting a model approve a release (`RELEASABLE`) | `openmed/eval/release_gates.py` (`RELEASABLE` gate decision) | [privacy-release-gate.md](compliance/privacy-release-gate.md) | `tests/unit/eval/test_release_gates.py` |

## On-device generative surfaces

- [Maple on-device structured extraction](maple-on-device.md) (`openmed/mlx/maple.py`)
- [GGUF model export](export-gguf.md)
- [Generated text guard](multimodal/generated-text-guard.md) (`openmed/multimodal/generated_text_guard.py`)
- [Abstention reason codes](multimodal/abstention-reasons.md) (`openmed/multimodal/abstention.py`)
- [Edge VLM provider contract](multimodal/vision/edge-vlm-provider-contract.md) (`openmed/multimodal/vision/providers/base.py`)
