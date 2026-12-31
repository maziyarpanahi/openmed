# Generative quantized-variant span-recall deltas

Generative models such as Maple ship in several quantizations: 8-bit, 4-bit
and 2-bit MLX builds and ONNX builds for Android and WebGPU. Quantization can
drop identifiers. `openmed.eval.generative_quant_delta` compares the validated
PII spans of a quantized variant with those of its reference on the same
synthetic documents and blocks the variant when it loses too much G1 or G2
recall.

The gate works on predictions the caller already has. It does not produce,
download or run quantized variants, and it needs no network access.

## Inputs

Each input maps a document id to that document's validated spans. A document
value may be a `MapleTaskResult` (its `entities` are used), or a sequence of
`MapleSpan` objects, `{"start", "end", "label"}` mappings or
`(start, end, label)` tuples. A plain list of documents is keyed by position.

Only offsets and labels are read. A `text` key on a span is ignored, and no
source document is needed. Invalid offsets or a missing label raise
`ValueError` with the input name and positional indexes only.

## Truth set and matching

Without `gold_spans`, the reference variant's spans are the truth set: the
delta for a label is the share of reference spans the quantized variant
missed. With `gold_spans`, both variants are scored against gold and the delta
is the reference recall minus the quantized recall, floored at zero.

With the default `match="cover"`, a truth span counts as found when quantized
spans of the same canonical label cover every character of it, so a wider
span or two adjacent spans pass and a span that leaves part of the identifier
uncovered does not. `match="exact"` needs identical offsets.

## Labels

Model labels are mapped to the canonical taxonomy with
`openmed.core.labels.normalize_label`, after any caller-supplied `label_map`
override (keys are matched case-insensitively; values must be canonical
labels). By default only the G1 and G2 labels in
`openmed.eval.quant_delta.G1_G2_LABELS` are gated; pass `labels` to choose
others.

Labels are never dropped silently:

- `unmapped_labels` lists labels that resolve to no canonical label, with span
  counts per source. With `fail_on_unmapped=True` (the default) any unmapped
  label fails the gate, so each model label needs an explicit decision. Maple
  emits `ACCOUNT`, `LICENSE`, `BIOMETRIC` and `OTHER_PII`, which
  `normalize_label` does not map; give them a `label_map` entry or pass
  `fail_on_unmapped=False` to report them without failing.
- `ungated_labels` lists canonical labels outside the gated set, such as
  `IP_ADDRESS` or `ORGANIZATION`, with span counts per source.

A label that is not a label token is reported as a `sha256:` digest prefix, so
the evidence never repeats free text.

## Formats and limits

`classify_generative_format` resolves the declared format. The narrowest
quantized bit width named in it wins:

| Format examples | Precision | Limit |
| --- | --- | --- |
| `mlx-8bit`, `onnx-int8`, `mlx-6bit` | `int8` | `INT8_RECALL_DELTA_LIMIT` (0.005) |
| `mlx-4bit`, `webgpu-q4f16`, `gguf-q4_k_m`, `mlx-3bit` | `int4` | `INT4_RECALL_DELTA_LIMIT` (0.010) |
| `mlx-2bit`, `int2` | `int2` | `INT2_RECALL_DELTA_LIMIT` (0.010, never looser than int4) |
| `fp16`, `bf16`, `mlx-fp32` | `full` | not gated |
| `webgpu`, `mlx` | `unknown` | fails closed |

A label fails when its delta meets or exceeds the limit, matching
`evaluate_quant_recall_delta`. Floating-point formats are not gated and pass.

## Example

```python
from openmed.eval.generative_quant_delta import (
    evaluate_generative_span_recall_delta,
)

reference = {
    f"doc-{index}": [{"start": 8, "end": 16, "label": "NAME"}]
    for index in range(10)
}
quantized = dict(reference, **{"doc-3": []})

result = evaluate_generative_span_recall_delta(
    format_name="mlx-4bit",
    reference_spans=reference,
    quantized_spans=quantized,
    label_map={"ACCOUNT": "ACCOUNT_NUMBER"},
)
assert result.passed is False
assert result.reasons == ("recall_delta_exceeds_limit",)
assert result.offending_labels["PERSON"]["delta"] == 0.1
```

`result.to_dict()` returns value-free evidence: per-label deltas and counts,
offending labels, unmapped and ungated labels, document counts and the limit.
`result.as_quant_recall_delta()` returns the same verdict as a
`QuantRecallDeltaResult` for code that already reads that shape.

## Reason codes

| Code | Meaning |
| --- | --- |
| `recall_delta_exceeds_limit` | A gated label lost at least the format limit. |
| `missing_evidence` | No gated truth span exists in the shared documents. |
| `document_set_mismatch` | The inputs do not cover the same documents. |
| `unmapped_labels` | An input carries a label with no canonical mapping and `fail_on_unmapped` is true. |
| `unknown_format` | The format names no recognised precision. |

## See also

- [Private Candidate Quantized-deployment Recall Deltas](private-candidate-quant-gate.md)
- [MLX Quantized Export Certification](../export-mlx-quant.md)
