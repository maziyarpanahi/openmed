# Grounded-generation envelope

`openmed.clinical.grounded_generation` gives every generative capability one
envelope. A `GroundedGeneration` releases generated claims only when each one
cites evidence inside a single source artifact, counts withheld claims by a
fixed reason, carries a shared abstention record when nothing is released, and
declares its regulatory tier with the published notice for that tier.
`review_required` is always `True`: the envelope is a draft for human review
and never triggers a clinical decision.

The envelope uses plain claim and evidence types, so it works with any local
generator without a generative runtime protocol. It makes no network call and
loads no model.

## Building an envelope

Adapters build envelopes from existing results without changing their APIs:

| Adapter | Input | Claims |
| --- | --- | --- |
| `grounded_from_brief_generation` | `BriefGenerationResult` plus the `BriefGenerationEvidence` the generator received | One claim per brief claim, citing its reviewed span |
| `grounded_from_maple_result` | `MapleTaskResult` and its source text | `summarize`/`reasoning`: one claim per atomic sentence or clause, each citing every evidence span (Maple cites the whole answer); `entities`: one claim per entity, classed by label |
| `grounded_from_vlm_result` | `VLMResult` and its `VLMRequest` | One claim per atomic sentence or clause, citing the image regions linked to its output range |

```python
from openmed.clinical.grounded_generation import grounded_from_maple_result
from openmed.mlx.maple import parse_maple_task_response

source = "[NAME] takes aspirin daily."
result = parse_maple_task_response(
    "reasoning",
    '{"answer":"The note reports daily aspirin use.","uncertainties":[],'
    '"evidence":[{"text":"aspirin daily"}]}',
    source,
)
envelope = grounded_from_maple_result(result, source)
assert envelope.review_required
print(envelope.to_json())  # offsets, digests, counts and codes only
```

Adapters take the regulatory tier declared for their capability code in the
intended-use registry (`brief`, `generate_text` and `visual_qa` by default)
unless the caller passes `regulatory_tier`. A provider abstention is carried
through unchanged. Maple `pii` and `relations` results are refused with
`task_not_supported`.

## Withholding unbound claims

`build_grounded_generation(source, drafts, *, capability, regulatory_tier)`
releases only bound claims. Each `ClaimDraft` holds protected text, the
evidence the generator attached and any evidence text it quoted. Drafts are
checked in order:

1. A draft citing any reference outside the source (another document's digest
   or another image) is withheld as `foreign_source`, even if it also cites
   the source.
2. A draft with a quote that does not resolve to exactly one location is
   withheld as `quote_ambiguous` (if any quote is ambiguous) or
   `quote_not_found`. Quotes need `source_text`.
3. A draft left with no reference is withheld as `uncited`.

Released drafts become `unverified` claims unless a verifier is given (see
below). When nothing is released, the envelope abstains with the shared
`insufficient_evidence` code (`post_process` stage), and `withheld` still
reports why.

`draft_claims_from_answer(answer, citations, *, answer_evidence=())` splits a
free-form answer into atomic claims with `segment_summary_claims`. A claim
cites each `AnswerCitation` whose output range overlaps it, plus any
`answer_evidence` the generator attached to the whole answer.

```python
from openmed.clinical.grounded_generation import (
    AnswerCitation,
    GroundingSource,
    build_grounded_generation,
    draft_claims_from_answer,
    text_span_evidence,
)

source_text = "Synthetic note. Aspirin is taken daily."
answer = "Aspirin is taken daily. The patient enjoys hiking."
evidence = text_span_evidence(source_text, 16, 39)
drafts = draft_claims_from_answer(answer, [AnswerCitation(0, 23, evidence)])
envelope = build_grounded_generation(
    GroundingSource.for_text(source_text),
    drafts,
    capability="generate_text",
    regulatory_tier="assistive_review",
)
assert len(envelope.claims) == 1 and envelope.withheld["uncited"] == 1
```

Segments the segmenter marks for review (compound clauses, non-English text)
are still released when bound; `review_required` stays true on every
envelope.

## Checking support with local NLI

A citation can point at real text that does not support the claim. Pass a
`LocalNLIVerifier` to `build_grounded_generation`,
`grounded_from_maple_result` or `grounded_from_brief_generation` to check
each bound claim against its cited spans:

```python
from openmed.clinical.grounded_generation import LocalNLIVerifier
from openmed.clinical.nli_backends import resolve_nli_backend

verifier = LocalNLIVerifier(
    backend=resolve_nli_backend("local"),  # a registered local checkpoint
    deidentified=True,  # the source passed the de-identification boundary
)
envelope = build_grounded_generation(
    GroundingSource.for_text(source_text),
    drafts,
    capability="generate_text",
    regulatory_tier="assistive_review",
    source_text=source_text,
    verifier=verifier,
)
```

For each claim, the premise is the minimal window covering every cited span,
selected by `select_minimal_premise_window` with the verifier's
`max_premise_characters` ceiling (1,024 by default). The backend scores the
premise against the claim inside a network block, and `ClinicalNLIGate`
decides with calibrated thresholds (the backend's own, or the gate defaults):

| Gate outcome | Claim support | Released? |
|--------------|---------------|-----------|
| entailment | `supported` | yes |
| contradiction | `contradicted` | no, counted under `withheld.contradicted` |
| abstain | `unresolved` | no, counted under `withheld.unresolved` |

A refused premise window (wider than the ceiling, or a source not marked
`deidentified=True`) and a pair past the backend's context limit are also
`unresolved`. Any other backend failure raises `verification_failed`. With a
verifier, `verification` is `local_nli`; if every bound claim fails the check,
the envelope abstains with `unsupported_claim`.

OpenMed ships no default verifier. Without one, claims stay `unverified`,
`verification` is `none`, and `review_required` is true as on every envelope.
A `supported` claim still needs human review: the gate is a selective
consistency check, not a clinical judgement. Image sources cannot be checked
and a verifier on one raises `verification_invalid`. Backends may be objects
with `predict_scores` (calibrated `entailment`/`contradiction`/`neutral`
probabilities, as `EncoderNLIBackend` returns), objects with `predict`, or
callables returning a `label`/`score` mapping. Strings are refused, so remote
names never reach the builder.

## Resolving quoted evidence

Models copy evidence text instead of computing offsets.
`resolve_quoted_evidence(source, quote, *, hint=None)` turns a copied quote
into a `text_span` `EvidenceRef` for the envelope, or returns a fixed code:

- The quote is matched exactly first, then under Unicode NFC normalization
  only. Matching is never fuzzy, case-insensitive or whitespace-tolerant.
- Offsets always index the original, unnormalized source, so a quote that
  differs only in normalization resolves to the source's own offsets.
- Results are snapped outward to extended grapheme clusters, so combining
  marks, emoji ZWJ and modifier sequences, flags and Indic conjuncts are
  never split.
- When the quote occurs more than once, `hint` picks the occurrence whose
  start is nearest; with no hint, or two equally near occurrences, the result
  is `"ambiguous"` with no offsets. A quote that does not occur is
  `"not_found"`.

```python
from openmed.clinical.grounded_generation import (
    QUOTE_WITHHELD_REASONS,
    GroundedEvidence,
    resolve_quoted_evidence,
)

resolved = resolve_quoted_evidence("aspirin then aspirin", "aspirin")
assert resolved == "ambiguous"
print(QUOTE_WITHHELD_REASONS[resolved])  # quote_ambiguous

ref = resolve_quoted_evidence("aspirin then aspirin", "aspirin", hint=12)
evidence = GroundedEvidence(ref)  # offsets 13..20
```

`QUOTE_WITHHELD_REASONS` maps each code to its withheld-claim reason. The
offset search itself is `openmed.core.decoding.quotes.resolve_quote_span`,
which the Maple parser now uses too. Copied offsets that do not match the
source are never used as a tie-break, so an ambiguous repair still fails.
Text-only Maple spans keep taking the earliest unclaimed occurrence in
document order.

## Invariants

Construction fails closed with a value-free `GroundedGenerationError` whose
`reason_code` is one of `GROUNDED_GENERATION_ERROR_CODES`:

- `regulatory_tier` is a required keyword; `None` raises
  `regulatory_tier_missing` and an unknown tier `regulatory_tier_invalid`.
- Every released claim cites at least one reference (`claim_unbound`), every
  reference carries the source locator (`reference_foreign_source`), and text
  offsets or image boxes past the source raise `reference_out_of_bounds`.
- An envelope releases claims or abstains, never both
  (`abstention_with_claims`) and never neither (`abstention_required`).
- Released claims carry `unverified` when `verification` is `none` and
  `supported` when it is `local_nli`.
- `notice` must be a published notice for the declared tier, and
  `review_required` must be `True`.

## JSON shape (schema version 1)

`to_json()` returns RFC 8785 canonical JSON that validates against the
packaged `openmed/core/schemas/json/grounded_generation.schema.json`
(`openmed.core.schemas.load_packaged_schema(...)` with that path; evidence
references point at the sibling `evidence_ref.schema.json`). It never
contains claim text or source text. `from_json()` parses the same
form strictly (unknown, missing or `null` members, duplicate keys and
non-integer numbers are refused); parsed claims carry `text=None`.

```json
{
  "capability": "generate_text",
  "claims": [
    {
      "claim_digest": "sha256:<hex of the UTF-8 claim text>",
      "evidence": [
        {
          "ref": {
            "digest": "sha256:<hex of the covered source text>",
            "evidence_type": "text",
            "kind": "text_span",
            "location": {"end": 26, "start": 13},
            "locator": "src_<hex of the source digest>",
            "schema_version": 1
          }
        }
      ],
      "support": "unverified"
    }
  ],
  "notice": {"notice_id": "openmed.maple", "version_digest": "sha256:<hex>"},
  "regulatory_tier": "assistive_review",
  "review_required": true,
  "schema_version": 1,
  "source": {"digest": "sha256:<hex of the UTF-8 source>", "kind": "text", "length": 27},
  "verification": "none",
  "withheld": {
    "contradicted": 0,
    "foreign_source": 0,
    "quote_ambiguous": 0,
    "quote_not_found": 0,
    "uncited": 0,
    "unresolved": 0
  }
}
```

| Member | Meaning |
| --- | --- |
| `source` | `kind: "text"` with `digest` and Unicode scalar `length`, or `kind: "image"` with `digest`, `width`, `height` and `media_type` |
| `claims[].evidence[].ref` | An `EvidenceRef` (schema `evidence_ref`). Text: `kind: "text_span"`, offsets in `location`, `digest` of the covered text. Image: `kind: "digest"`, `evidence_type: "image"`, `digest` equal to the source digest |
| `claims[].evidence[].box` | `[x0, y0, x1, y1]` half-open pixel rectangle, present exactly for image references |
| `claims[].claim_class` | Optional controlled token naming the field or evidence class the claim fills |
| `withheld` | Counts for every reason in `WITHHELD_REASONS`, zero-filled |
| `abstention` | The shared abstention record, present exactly when `claims` is empty |

Every reference's `locator` is `src_` followed by the hex of the source
digest, so a consumer detects a reference into another document by comparing
locators.

Withheld reasons are `uncited`, `foreign_source`, `quote_ambiguous`,
`quote_not_found`, `contradicted` and `unresolved`. Support states are
`unverified`, `supported`, `contradicted` and `unresolved`; only `unverified`
and `supported` appear on released claims.

## Privacy notes

Claim text and source text stay in memory and are excluded from `repr`,
`to_dict()` and `to_json()`. Evidence span digests are unkeyed SHA-256 of the
covered source text, so someone who already holds a candidate span can
confirm it. Treat envelopes as derived from protected data when they leave
the device.

[Generative release gates](../evaluation/generative-gates.md) measure the
citation fidelity of a capability's envelopes before release.
