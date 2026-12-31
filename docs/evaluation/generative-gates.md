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
