# medspaCy ConText adapter

`openmed.interop.medspacy_context` attaches medspaCy ConText assertions to
OpenMed spans with an exact-offset alignment contract. The adapter consumes a
processed medspaCy or spaCy `Doc` and never builds a default pipeline or
downloads a model. You can keep medspaCy outside the OpenMed core and pass the
resulting document in.

## Runtime requirement

The optional `medspacy` extra requires **Python 3.12 or newer**, because
medspaCy on older Python versions pins spaCy below the supported security
floor. Converting an already processed document works on Python 3.11 or newer.
Install the runtime extra only on Python 3.12+:

```bash
pip install "openmed[medspacy]"
```

## Public API

| Name | Purpose |
| --- | --- |
| `to_canonical(doc, *, text=None, openmed_spans=None, existing_spans=None, spans=None, config=None)` | Convert a processed `Doc` to canonical spans. With no supplied spans, each medspaCy entity becomes a `PIIEntity`. With supplied spans, copies are returned and only exact-offset matches receive context. |
| `attach_context(doc, openmed_spans, *, text=None, config=None)` | Explicit alignment form of `to_canonical` for existing spans. Unmatched spans are copied unchanged. |
| `process_to_canonical(text, *, nlp, openmed_spans=None, config=None)` | Run a caller-configured `nlp(text)` pipeline, then convert its `Doc`. Imports medspaCy and spaCy only when called. |
| `MedspacyContextAdapterConfig` | Optional settings: `source` (default `"medspacy"`), `default_confidence` (default `1.0`), and `preserve_context_flags` (default `True`). |

`openmed_spans`, `existing_spans`, and `spans` are aliases for the same
argument. Supply at most one alias; supplying more than one raises an error.
`PIIEntity` inputs stay `PIIEntity`, `OpenMedSpan` inputs stay `OpenMedSpan`,
and mapping inputs are copied as mappings. Input objects are never mutated.

## Exact-offset alignment rule

medspaCy and spaCy character offsets are Python string, half-open offsets:
`[start_char, end_char)`. An OpenMed span is enriched only when its `(start,
end)` pair is identical to a medspaCy span from the same, unmodified
`Doc.text`. Token offsets, normalized text, and overlap guesses are not
interchangeable with this contract.

For example, suppose the document text is `"No fever."` and medspaCy reports an
entity at `(3, 8)` for `"fever"`:

- An OpenMed span at `(3, 8)` matches and receives the context metadata.
- An OpenMed span at `(3, 7)` or `(2, 8)` does not match. It is returned as an
  unchanged copy with no `clinical_context` metadata.

The same span in a normalized or modified copy of the text does not match,
because offsets address the original `Doc.text` only.

## Context metadata shape

A matched span receives these metadata keys:

```python
{
    "adapter": "medspacy",
    "source": "medspacy",
    "clinical_context": {
        "negation": "negated",      # or "affirmed"
        "uncertainty": "uncertain",  # or "certain"
        "temporality": "historical",  # or "recent"
        "experiencer": "family",     # or "patient"
    },
    "clinical_context_sources": {
        "negation": "medspacy",
        "uncertainty": "medspacy",
        "temporality": "medspacy",
        "experiencer": "medspacy",
    },
    "medspacy_offset_alignment": "exact",
    "medspacy_context": {
        "is_negated": True,
        "is_uncertain": False,
        "is_historical": False,
        "is_family": False,
    },
}
```

`medspacy_context` keeps the raw booleans and is present only when
`preserve_context_flags` is `True`. Existing metadata on a supplied span is
copied; the adapter overwrites only the keys above.

## Synthetic example

The example uses a mapping with invented content, so it runs without medspaCy
installed:

```python
from openmed.core.pii import PIIEntity
from openmed.interop.medspacy_context import attach_context, to_canonical

doc = {
    "text": "No fever.",
    "ents": [
        {
            "start": 3,
            "end": 8,
            "label": "CONDITION",
            "text": "fever",
            "is_negated": True,
            "is_uncertain": False,
            "is_historical": False,
            "is_family": False,
        }
    ],
}

converted = to_canonical(doc)
print(converted[0].metadata["clinical_context"])
# {'negation': 'negated', 'uncertainty': 'certain',
#  'temporality': 'recent', 'experiencer': 'patient'}

span = PIIEntity(
    text="fever",
    label="CONDITION",
    confidence=0.9,
    start=3,
    end=7,
)

attached = attach_context(doc, [span])
print(attached[0].metadata)
# None: (3, 7) does not match the medspaCy span (3, 8).
```

For real pipeline use, build `nlp` yourself and pass it to
`process_to_canonical(text, nlp=nlp)`. The adapter does not create or download
a pipeline.

## Related pages

- [Integration Capability Matrix](matrix.md)
- [spaCy Pipeline Component](../spacy-component.md)
