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

## Local generation contract

`openmed.core.generative` provides a shared Python seam for locally
provisioned, trusted adapters; it does not load models or perform network
calls. Construct a frozen `GenerationRequest` with either a nonempty prompt
or an immutable tuple of `GenerationMessage` values. Specify the output token
and UTF-8 byte ceilings, seed, optional stop sequence tuple, and deterministic
flag. Adapters must enforce the ceilings during generation and honor the
requested deterministic mode; reproducibility across devices is not promised.
The contract bounds input and output text to 1 MiB of UTF-8, individual stop
strings to 1 KiB, messages to 256, stop sequences to 64, token counts to
131,072 and seeds to unsigned 32-bit integers; callers may set smaller
output ceilings.

The adapter exposes a `GenerativeRuntimeMetadata` declaration containing a
closed local backend kind and the SHA-256 digests of model and tokenizer
assets. Local-only is mandatory and network use is forbidden. Admission
revalidates the declaration and the returned `GenerationResult`, checks that
the result matches the admitted runtime, and refuses excess tokens or bytes.

Finish reasons are `stop`, `length`, `cancelled`, `deadline_exceeded`,
`budget_exceeded` and `abstained`. An abstained result has no text or output
tokens. Other results contain nonempty protected text and a positive output
token count. An adapter with no usable text must abstain.

For example, with an already-provisioned trusted local adapter:

```python
from openmed.core.generative import GenerationRequest, run_local_generation

request = GenerationRequest(
    prompt="Summarize this synthetic example.",
    max_output_tokens=128,
    max_output_bytes=1024,
    seed=0,
    deterministic=True,
)
result = run_local_generation(local_runtime, request)
report = result.to_json()
```

Only the result's `to_json()` output is intended for reporting. It contains
the closed finish reason, provenance digests, token counts and the output
digest (null for abstentions). Prompts, message and stop strings, generated
text and token IDs are excluded, and protected fields are excluded from
representations. Do not serialize the dataclasses themselves. Admission,
provider execution and invalid output raise a content-free
`GenerativeContractError`; provider exception details are not chained.

The contract is an admission boundary for trusted adapter code, not a network
sandbox, clinical qualification, review or authorization to take clinical
action. No provider integration, streaming, cancellation scheduling or model
loading is included in this seam.
