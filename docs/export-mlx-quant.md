# MLX Quantized Export Certification

OpenMed MLX exports can emit INT4 artifacts, but an INT4 artifact is only
marked certified when it holds recall against its full-precision parent on the
same synthetic or approved eval fixtures. For which architectures reach the
MLX INT4/INT8/fp paths in the first place, see the
[Export Format Support Matrix](export-matrix.md).

## INT4 Export

```bash
python -m openmed.mlx.convert \
  --model dslim/bert-base-NER \
  --output dist/example-mlx-4bit \
  --quantize 4 \
  --quantize-group-size 64 \
  --eval-suite openmed/eval/golden/fixtures/checksum_ids.json
```

When `--eval-suite` is supplied with `--quantize 4`, conversion writes the INT4
artifact and then runs:

- the Hugging Face full-precision parent
- the emitted MLX artifact

Both runs use the same benchmark fixtures and character-weighted label recall.
The resulting `recall_delta.json` is written next to the artifact unless
`--recall-delta-report` supplies a different path.

## Report Contract

`recall_delta.json` contains:

- `format`: `mlx-4bit`
- `quantization.bits` and `quantization.group_size`
- `fp_parent_per_label_recall`
- `candidate_per_label_recall`
- `per_label`, with FP recall, INT4 recall, and delta per label
- `quant_recall_delta`, the single max recall-loss figure consumed by G4
- `limit`, currently `0.010` for INT4
- `certified`, true only when the measured delta is below the INT4 limit

The artifact `config.json` and `openmed-mlx.json` mirror the certification
fields under `quant_recall_delta`, `certified`, `recall_delta_path`, and
`quantization`. An over-budget INT4 export still writes the artifact and report,
but it records `certified: false` so the release gate can block the format.

## Decision Backend Delta Gate

Quantized decision backends are gated separately from recall.
`openmed.eval.quant_delta.evaluate_decision_quant_delta(format_name=...,
reference=..., quantized=...)` compares the full-precision and quantized
`DecisionResult` objects produced for the same requests and returns a
`GateCheck` named `decision_quant_delta` that release gates can consume.
Denied results fail with `clinician_mode_required`, so generate decisions inside
an acknowledged clinician scope; unknown, conflicting, unsupported or failed
results also fail with `decision_unavailable`.

- `reference` and `quantized` map the same opaque request references to one
  `DecisionResult` each. Question-set results are compared per question.
- The gate fails on any state flip, any choice change, any abstention change
  (abstained versus not abstained), a score present on only one side, or a
  largest absolute calibrated-score delta (`confidence` and `scalar_score`)
  above the format limit: `0.02` for INT8 and `0.05` for INT4
  (`INT8_DECISION_SCORE_DELTA_LIMIT`, `INT4_DECISION_SCORE_DELTA_LIMIT`).
  The failing reason lists the codes `state_flip`, `choice_change`,
  `abstention_change`, `score_missing` and `score_delta_exceeds_limit`.
- Request sets that differ, or are empty, are refused with the reason
  `request_set_mismatch`; the gate does not compare a subset.
- Formats other than INT8 and INT4 pass as `not applicable`.
- `details` contain only counts and score deltas. Request text, option values
  and request references never appear in the check.
