# Generative release gates

`openmed.eval.generative_gate` gates generative capabilities (extraction,
summaries, photo QA, chest X-ray drafts and other generators) on the
[grounded-generation envelopes](../clinical/grounded-generation.md) they
return. Every gate reads caller-supplied local evaluation evidence and returns
`GateCheck` objects whose details carry counts, rates, controlled codes and
thresholds only. Missing evidence fails a gate; it never produces a pass.

These gates are release evidence for a capability. They do not certify
clinical accuracy, and generated output still needs human review.

## Citation fidelity

```python
from openmed.eval.generative_gate import citation_edges, evaluate_citation_fidelity

# One adjudication per released citation, keyed by citation_edges().
adjudications = [
    {"claim_id": edge.claim_id, "evidence_id": edge.evidence_id, "label": label}
    for edge, label in reviewed  # labels from your local clinician review
]
integrity, support = evaluate_citation_fidelity(
    "generate_text",
    envelopes,  # objects, to_dict() payloads or to_json() strings
    adjudications,
    sources=source_texts,  # optional; held in memory only
)
```

### `citation_span_integrity`

Each envelope must parse strictly and carry the gated capability. Every cited
span must lie inside its own source. When `sources` is given, every text
envelope's source must be present, and every cited span must hash to the span
digest it carries. One failing envelope fails the check, whatever the support
rate. Failures are counted per envelope under fixed reasons:

| Reason | Meaning |
|--------|---------|
| `reference_out_of_bounds` | An offset or image box lies outside the source. |
| `reference_foreign_source` | A reference points at another source. |
| `reference_kind_mismatch` | A text source cites an image region, or the reverse. |
| `reference_mismatch` | A span digest does not match the supplied source text. |
| `source_missing` | `sources` was given but lacks this envelope's source. |
| `capability_mismatch` | The envelope belongs to another capability. |
| `envelope_invalid` | The envelope does not parse. |

Identical envelopes are counted once (`duplicate_envelope_count`).

### `citation_support`

Adjudications use the clinician labels from
[claim-level citation support](citation-support-metrics.md): `supports`,
`contradicts`, `irrelevant` and `unclear`. Conflicting labels for one citation
count as `unclear`. `citation_edges(envelope)` gives each released citation a
key built from the envelope digest and positions, so adjudication files carry
no claim or source text.

The check fails, in this order, when:

1. there are no adjudications (`missing_adjudication`), or they cannot be read
   (`adjudication_invalid`);
2. the envelopes release no claims (`no_released_claims`);
3. an adjudication names a citation that is not in the envelopes
   (`adjudication_mismatch`);
4. a released citation has no adjudication (`adjudication_incomplete`);
5. any citation is adjudicated `contradicts` (`contradicting_citation`);
6. the share of claims with a supporting citation is below the tier minimum
   (`claim_support_below_threshold`);
7. the share of adjudicated citations labelled `supports` is below the tier
   minimum (`citation_precision_below_threshold`).

Thresholds follow the regulatory tier. The tier is the strictest of the
envelopes' tier and the tier the intended-use registry declares for the
capability:

| Tier | Claim support | Citation precision | Coverage | Contradicting |
|------|---------------|--------------------|----------|---------------|
| `non_clinical` | 0.90 | 0.85 | 1.0 | 0 |
| `informational` | 0.95 | 0.90 | 1.0 | 0 |
| `assistive_review` | 0.95 | 0.90 | 1.0 | 0 |
| `restricted` | 0.98 | 0.95 | 1.0 | 0 |

`thresholds=` may tighten `claim_support_min`, `citation_precision_min` or
`adjudication_coverage_min`. A looser or unknown value fails the check with
`thresholds_invalid`. To evaluate a reviewed sample, pass only the sampled
envelopes.

The summary gate (`evaluate_summary_gate`) is unchanged and still applies to
summaries.

## Omissions

A schema-valid extraction can still drop a required medication or allergy.
`evaluate_generative_omissions(capability, cases, classes)` extends the
[summary omission budget](../clinical/summary-omission-budgets.md) to every
generative capability:

```python
from openmed.eval.generative_gate import (
    OmissionCase,
    OmissionClassPolicy,
    OmissionTruth,
    evaluate_generative_omissions,
)

truth = (
    OmissionTruth("medication", 29, 48),  # a source fact, by offsets
    OmissionTruth("allergy_status"),  # a required schema field
)
check = evaluate_generative_omissions(
    "generate_text",
    [OmissionCase(envelope, truth)],
    [
        OmissionClassPolicy("medication", severity_weight=5, mandatory=True),
        OmissionClassPolicy("allergy_status", severity_weight=3, mandatory=True),
        OmissionClassPolicy("problem", omission_limit=1),
    ],
)
```

Truth items come from your annotation, never from the model. A truth item is
represented when a released claim with the same `claim_class` exists and, if
the item has offsets, that claim cites text overlapping them. An abstaining
envelope represents nothing, so each of its truth items is omitted.

The coverage records go through `evaluate_summary_omission_budget` unchanged:
each class is held to its own severity-weighted budget, and surplus coverage
in one class never makes up for another. Any omission in a mandatory class
fails with `mandatory_class_omitted`; an optional class over its limit fails
with `class_omission_budget_exceeded`. The check also fails closed with
`missing_evidence` (no truth items), `class_unconfigured` (a truth class with
no policy), `policy_invalid`, `capability_mismatch`, `envelope_invalid` or
`input_invalid`.

Details carry per-class counts keyed by `omission_class_id(name)`, an opaque
SHA-256 identifier, so reports never contain class names, claims or source
text.

## Quantized variants

A quantized generator can keep every identifier and still cite the wrong
spans. `evaluate_quantized_citation_delta` compares a quantized variant with
its full-precision reference on the same inputs:

```python
from openmed.eval.generative_gate import evaluate_quantized_citation_delta

check = evaluate_quantized_citation_delta(
    "generate_text",
    reference_envelopes,
    quantized_envelopes,  # item i answers the same input as reference item i
    reference_adjudications,
    quantized_adjudications,
    format_name="mlx-4bit",
)
```

The two sequences are aligned by position, and each pair must carry the same
source digest. Different lengths, a reordered set or an envelope without a
readable source digest are refused with `input_mismatch`. Both variants are
scored with `evaluate_citation_fidelity` against their own adjudications. The
`quantized_citation_delta` check then fails when:

- an input whose reference envelope is intact has a failing quantized envelope
  (`new_span_integrity_failure`); a failure the reference already had is not
  new;
- the claim support rate drops by the format's limit or more
  (`support_rate_drop_exceeded`).

The limit comes from `openmed.eval.quant_delta.limit_for_format`: 0.005 for
8-bit formats and 0.010 for 4-bit formats, the same limits the quantized
recall gate uses. `limit=` may tighten it. It is required for a format without
a built-in limit, which is otherwise refused with `format_not_quantized`. A
variant whose adjudication yields no support rate is refused with
`reference_unscored` or `quantized_unscored`. Details carry counts, rates and
the format limit only.

The delta check does not replace the absolute checks: the quantized variant
must also pass `evaluate_citation_fidelity` on its own.

## One call per capability

`evaluate_generative_gate(capability, cases, adjudications, classes)` runs
both families on the same cases and returns `(citation_span_integrity,
citation_support, omission_budget)`. A capability is ready for release only
when every check passes.
