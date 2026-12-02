# scispaCy UMLS Linker Adapter

`openmed.interop.scispacy_linker` converts the output of a scispaCy entity
linker into OpenMed's canonical span shape. It only reads the candidates that
your own scispaCy pipeline has already produced; it does not build the
pipeline, load a knowledge base, or download anything.

Install the optional dependency only if you want OpenMed to run the pipeline
for you with `link_to_canonical`:

```bash
pip install "openmed[scispacy]"
```

`to_canonical` does not need scispaCy installed.

## Convert existing linker output: `to_canonical`

`to_canonical(linked)` accepts a spaCy `Doc`, a single span, an iterable of
spans, or plain mappings with the same fields. For each span it reads the
linker candidates from `span._.kb_ents` (a list of `(CUI, score)` pairs).

```python
from openmed.interop.scispacy_linker import to_canonical

linked = {
    "entities": [
        {
            "text": "diabetes mellitus",
            "start": 12,
            "end": 29,
            "kb_ents": [("C0011849", 0.97), ("C0011860", 0.82)],
        }
    ]
}

spans = to_canonical(linked)
```

This path never imports scispaCy and never touches the network or a
vocabulary resource, so it is safe to use on stored linker output or in tests.

## Run a configured pipeline: `link_to_canonical`

`link_to_canonical(text, *, nlp)` runs a scispaCy pipeline that you have
already configured with the `scispacy_linker` component, then passes the
result to `to_canonical`.

```python
import spacy
import scispacy  # noqa: F401  (registers the linker component)
from scispacy.linking import EntityLinker  # noqa: F401

from openmed.interop.scispacy_linker import link_to_canonical

nlp = spacy.load("en_core_sci_sm")
nlp.add_pipe("scispacy_linker", config={"linker_name": "umls"})

spans = link_to_canonical("Patient has diabetes mellitus.", nlp=nlp)
```

Building `nlp` is your code, not OpenMed's. See the licensing section below.

## Canonical span shape

Both functions return a list with one dictionary per span:

```python
[
    {
        "text": "diabetes mellitus",
        "start": 12,
        "end": 29,
        "codes": [
            {"system": "UMLS", "code": "C0011849", "score": 0.97},
            {"system": "UMLS", "code": "C0011860", "score": 0.82},
        ],
    }
]
```

- `text`, `start` and `end` are copied from the span (`start_char`/`end_char`
  on spaCy spans) when present.
- `codes` keeps the linker's candidate order. `system` is always `"UMLS"`,
  `code` is the CUI as a string, and `score` is a float between 0 and 1.
- A span with an empty candidate list gets `"codes": []`.

## Errors

| Error | When |
|---|---|
| `ScispaCyLinkerResourceError` | `nlp` is `None`, the pipeline has no `scispacy_linker` component, or a span has no `kb_ents` candidates at all. |
| `ImportError` | `link_to_canonical` is called without scispaCy installed. Install with `pip install "openmed[scispacy]"`. |
| `TypeError` | `nlp` is not callable. |
| `ValueError` | A candidate has an empty CUI, no score, or a score outside 0 to 1. |

`ScispaCyLinkerResourceError` is a `RuntimeError`. Its message names the
missing linker and states that OpenMed does not bundle or download UMLS data.

## UMLS licensing boundary

The scispaCy UMLS linker depends on knowledge bases derived from the UMLS
Metathesaurus, which the U.S. National Library of Medicine distributes under
the UMLS Metathesaurus License Agreement.

- OpenMed does not bundle, download, or initialize UMLS-derived knowledge
  bases or linker resources, and provides no default linker construction.
- You obtain these resources and configure the scispaCy pipeline yourself,
  under your own license. Any download that scispaCy performs while you build
  the linker happens in your code, not in OpenMed.
- OpenMed only reads the candidates already attached to the spans you pass in.

For this reason the capability matrix lists `scispacy` with the
`user-supplied-resource` policy.

## Related

- [Integration Capability Matrix](matrix.md)
- [spaCy Pipeline Component](../spacy-component.md)
