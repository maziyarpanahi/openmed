# spaCy Pipeline Component

OpenMed can attach local PII detections to a spaCy `Doc` so existing clinical NLP
pipelines can consume de-identification spans without leaving the spaCy runtime.
The integration is optional: importing `openmed` or `openmed.interop` does not
import spaCy, and the pipeline factory only needs the `spacy` extra when you add
the component.

```bash
pip install "openmed[spacy]"
```

## Add OpenMed PII spans to a pipeline

Import the component module once to register the `openmed_deid` factory, then add
it to any spaCy pipeline. Detected spans are projected from OpenMed character
offsets with `Doc.char_span(alignment_mode="expand")` and stored in
`doc.spans["openmed_pii"]`.

```python
import spacy

import openmed.interop.spacy_component  # noqa: F401

nlp = spacy.blank("en")
nlp.add_pipe("openmed_deid")

doc = nlp("Patient Jane Roe called 555-0100.")

for span in doc.spans["openmed_pii"]:
    print(span.text, span.label_, span.start_char, span.end_char)
```

The component also stores dependency-light raw spans on `Doc._.openmed_pii`.
Each item has `label`, `start`, `end`, and `score` fields for downstream
components that need OpenMed offsets instead of spaCy token spans.

## Configure detection

Pass component config through spaCy's `add_pipe` call. `model_name`,
`confidence_threshold`, `lang`, and `policy` are retained on the OpenMed config;
supported extraction arguments are forwarded to `openmed.extract_pii`.

```python
nlp.add_pipe(
    "openmed_deid",
    config={
        "model_name": "OpenMed/openmed-pii-redaction-phi",
        "confidence_threshold": 0.7,
        "lang": "en",
        "policy": "hipaa_safe_harbor",
        "target": "clinical_pii",
    },
)

doc = nlp(note)
assert "clinical_pii" in doc.spans
```

## Merge detections into `doc.ents`

Set `merge_ents=True` when later spaCy components expect PII detections in
`doc.ents`. OpenMed resolves overlapping entity spans before assignment so spaCy
does not raise on conflicting entity offsets.

```python
nlp.add_pipe("openmed_deid", config={"merge_ents": True})

doc = nlp("Jane Roe called Jane.")
assert all(ent.label_ for ent in doc.ents)
```

### Using PII spans alongside clinical NER

Both components annotate the document and leave its text visible.
For masking, use every detection in `doc._.openmed_pii` against the
exact text the detector used. Verify that the offsets refer to the
string you intend to mask. Withhold the note if the mapping is uncertain
or processing fails.

Keep `merge_ents=False` to separate PII from clinical targets. Token
alignment can change or discard a span, and `doc.ents` cannot represent
overlaps. With `overwrite_ents=True`, a winning clinical mention can
replace an overlapping entity. Provision both models locally.

Finish entity changes before ConText. The NER report describes the
document when `openmed_ner` ran. If a later component replaces entities,
the report can differ from `doc.ents` and an existing ConText graph can
refer to earlier targets. Read `is_hypothetical` directly from the ConText
span when needed. The reverse adapter in `openmed.interop.medspacy_context`
does not preserve that flag.

## Clinical mentions before ConText

Use `openmed_ner` when downstream code reads clinical mentions from
`doc.ents`. Keep the existing `openmed_deid` factory for PII. Install
`openmed[spacy,medspacy,hf]` on Python 3.12 for this example, provision the
selected model and tokenizer first, and start a dedicated process with
`OPENMED_OFFLINE=1`. No download is attempted by the component.

```python
import medspacy
import spacy
import openmed.interop.spacy_component

nlp = spacy.blank("en")
nlp.add_pipe("sentencizer")
nlp.add_pipe("openmed_ner", config={"model_name": "disease_detection_superclinical"})
nlp.add_pipe("medspacy_context")
doc = nlp("___ has pneumonia. No asthma.")
report = doc._.openmed_ner_report
coverage = report["coverage"]
if report["status"] == "ok" and coverage["state"] == "no_known_gap":
    mentions = list(doc.ents)
else:
    # Route incomplete or empty extractions for application-specific handling.
    mentions = None
```

The analyzer suppresses the marked sentence. ConText can still see asthma
if the model returns it above the cutoff. Even with zero survivors this note
is partial. A mention does not establish a diagnosis. Never interpret a
missing mention as evidence that the condition is absent.

Set `local_only=True` on the application's OpenMed configuration as an
alternative to the environment variable. A remote backend is rejected.
The SDK temporarily blocks outbound sockets across the process and sets
`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and `HF_DATASETS_OFFLINE` persistently.
Isolate online work in a different process. Set worker configuration before
launch. Spawned workers read their own configuration, so prefer environment
settings over parent-only calls to `set_config`. Loaders are reused locally
and rebuilt after process or configuration changes. Avoid concurrent edits
to a single document.

### Selection and annotation

Omit `confidence_threshold` or set it to `None` to use the selected registry
recommendation. The current disease starting point is 0.60 and pharmaceutical
models use 0.65. These are category heuristics. The PII default of 0.50
addresses a different task. Reloading a saved pipeline looks up an omitted
cutoff again. An explicit number in [0, 1] pins it. A local directory or
unregistered model requires a number. For a preprovisioned INT8 directory
configure the SDK with `backend="onnx"`, `device="cpu"`, `onnx_variant="int8"`
and `local_only=True`, then use the following in place of the registry step.

```python
import os

nlp.add_pipe("openmed_ner", config={
    "model_name": os.environ["OPENMED_NER_MODEL_DIR"],
    "confidence_threshold": 0.60,
})
```

The adapter requests analyzer results at zero. A positive score equal to
the cutoff qualifies. Zero can mean missing confidence and always abstains.
Native span models can apply their own 0.50 floor. Lowering the adapter cutoff
cannot recover candidates already suppressed, merged or corrected upstream.

Strict token alignment preserves exact character offsets. Explicit
`alignment_mode="contract"` or `"expand"` can change the mention.
Blocked tokens are protected. Existing entities take precedence unless
`overwrite_ents=True`, which removes only entities touched by a winner.
Among competing predictions the longest token span wins, then the earliest
start, higher score and original order. Running after an existing ConText
graph is rejected, even when its target list is empty. Invalid prior IOB
tags fail before inference. Blank input preserves existing annotations.
The shared gateway rejects suspicious input, including a repeated separator
of 101 characters, and enforces `OPENMED_SERVICE_MAX_TEXT_LENGTH` and
`OPENMED_MAX_TEXT_BYTES`. Failures stop the call and preserve prior annotations.

### Reading the report

`doc._.openmed_ner` holds primitive records in analyzer order, with index,
label, score, outcome and a boundary-change flag. Character ends are exclusive.
`source_start` and `source_end` refer to the analyzer input after any outer
whitespace removal. `start` and `end` index the original document.
`projected_start` and `projected_end` are aligned coordinates or null.
None of these fields stores the mention text.

`doc._.openmed_ner_report` contains the total, counts by outcome, changed
winning boundaries, displaced entities and coverage. Check status first.

| Status | Meaning |
| --- | --- |
| `blank` | Only whitespace or no input. No inference. |
| `partial` | A known coverage gap, or structural losses alongside survivors. |
| `unverified` | At least one coverage check was unavailable, without a confirmed gap. |
| `empty` | No returned predictions and no known coverage gap. |
| `rejected` | Structural rejection without survivors. |
| `filtered` | All items excluded by score or conflict policy. |
| `ok` | Accepted mentions with no known gap or structural rejection. |

Analysis and coverage replay each use a fresh sentence processor with
the same rules. For English, the component uses pySBD boundaries and
locates each sentence literally in source order. It preserves the SDK's
Indic and Chinese routing. If a sentence cannot be located, processing
fails before the component writes annotations.

Coverage states are `not_applicable` for blank input, `incomplete` for known
suppression or truncation, `unknown` for unverified checks and `no_known_gap`
when both checks find no problem. They cover only the analyzer's sentence
mask and observed backend input lengths. Count `suppressed_sentences`,
`truncated_chunks` and `unchecked_chunks` separately. Null means unavailable.
These counts can overlap and never measure lost mentions. An ONNX chunk can
use multiple windows. Single-window checks require a known policy and token
limit. For Hugging Face token classification, the length check recognizes
only Transformers 5.22.1. Other versions leave the chunk length policy
unverified. Without a known gap, unchecked chunks yield `unknown` coverage
and `unverified` status. A known gap takes precedence.

A single warning without note text precedes publication when coverage is
incomplete or unknown, a structural rejection occurs, or a winner's boundary
changes. Promoting it to an error prevents publication. Python can display
repeated warnings only once in a batch. Read each document's report and
counts, even for `ok`, since low scores and conflicts can remove mentions.

### Offline evaluation

Use the [testing environments](testing.md#spacy-clinical-ner). Keep model
artifacts and external exports outside the checkout. The following commands
run in a dedicated offline Linux x86-64 process.

```bash
export OPENMED_OFFLINE=1
.venv/bin/python -m examples.evaluate_spacy_ner \
  --model-dir "$OPENMED_NER_MODEL_DIR" --reference-threshold 0.60 \
  --thresholds 0 0.50 0.60 0.65 0.70 0.80 0.90
.venv/bin/python -m examples.evaluate_spacy_ner \
  --model-dir "$OPENMED_NER_MODEL_DIR" --reference-threshold 0.60 \
  --ncbi-test "$OPENMED_NCBI_TEST"
```

Choose exactly one model per run. For a cached registry model with the
appropriate local backend, use `--model-name disease_detection_superclinical`
instead of the directory and reference options. The report hashes the loaded
ONNX graph. If its bytes contain the ONNX external tensor key `location`,
the evaluator needs the optional `onnx` package to read the graph. It includes
all declared external weight files beside the graph in the manifest and
rejects missing files or other layouts. The Hugging Face manifest
covers top-level `.bin`, `.safetensors` and `.json` files. For either manifest,
hash the sorted filenames in UTF-8, each followed by a zero byte and the
file's binary SHA-256 digest. A registry name identifies the model separately.
Evaluation stops if the loaded artifact cannot be verified. Use `--output`
with a new path for atomic publication. The default is aggregate JSON on stdout.
Only synthetic mode accepts `--fixture` and `--thresholds`. The optional
grid replays selection on the same development candidates, including
conflict resolution at each cutoff. For a registered model, development
results also compare the automatic cutoff with an equal explicit override
on those candidates, even if the reference cutoff differs. External reports
record the corpus partition, label mapping and runtime versions.
Held-out and stress rows use the fixed
operating point. The [external test split](#external-test-split) uses a single
fixed cutoff without a threshold sweep or ConText.

Compare raw analyzer mentions against literal gold labels and exact character
offsets within each document. Check which candidates survive projection.
Run real ConText on gold mentions directly and through the adapter, then
compare predicted mentions with their context flags. These controls separate
recognition, conversion and context errors. The five flags cover negation,
uncertainty, history, hypothetical context and family. Missing mentions are
reported separately from flag errors. An incorrect evaluated flag costs one
false positive and one false negative in joint scoring. Unknown gold flags
are excluded. Undefined rates are null.

### Measured synthetic results

The local DiseaseDetect SuperClinical INT8 checkpoint ran offline on Linux
x86-64 with CPU inference, Python 3.12, OpenMed 4.1.0, spaCy 3.8.14,
medspaCy 1.3.1, ONNX Runtime 1.23.2 and tokenizers 0.23.3. SHA-256 digests
identify the graph and synthetic input.

- `model_int8.onnx` — `1136ea19ae5aaa9bfd6bfdf3c0e5c1a594935694b0abbdab2855e352f597df75`
- `spacy_ner.jsonl` — `144dd90025fc6fb7184db3d6fe2d70909cb3b6e44bb445b62e73ffd692ab14d6`

The reference was an explicit 0.60 override for the directory. No native
extraction floor was established for this artifact. Only `DISEASE` was
scored, so per-label and micro counts coincide. Raw and projected mention
counts agreed at every development cutoff. Replaying selection at 0.50
retained one more correct mention than 0.60 on these examples.

| Dev cutoff | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 29 | 0 | 1 | 1.000 | 0.967 | 0.983 |
| 0.50 | 27 | 0 | 3 | 1.000 | 0.900 | 0.947 |
| 0.60 | 26 | 0 | 4 | 1.000 | 0.867 | 0.929 |
| 0.65 | 25 | 0 | 5 | 1.000 | 0.833 | 0.909 |
| 0.70 | 24 | 0 | 6 | 1.000 | 0.800 | 0.889 |
| 0.80 | 23 | 0 | 7 | 1.000 | 0.767 | 0.868 |
| 0.90 | 6 | 0 | 24 | 1.000 | 0.200 | 0.333 |

At the frozen point, strict projection preserved all selected mentions.
No boundary changes, conflicts or alignment losses occurred. The joint
columns require an exact mention and all known context flags. One held-out
mention had no known flags and was excluded from joint scoring.

| Split | Notes | Gold | Below cutoff | Raw and projected TP/FP/FN | Joint TP/FP/FN | Joint F1 |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Development | 30 | 30 | 3 | 26/0/4 | 23/3/7 | 0.821 |
| Held-out templates | 6 | 10 | 1 | 7/0/3 | 5/1/4 | 0.667 |
| Stress | 10 | 22 | 4 | 14/0/8 | 12/2/10 | 0.667 |

ConText gave the same results on gold entities entered directly and routed
through the factory. It missed three of six uncertain development mentions
on both paths. Those three errors also remained on model predictions.
On matched stress mentions it added one incorrect negation and missed one
history flag. On matched held-out mentions it missed one history flag.
There were no missed negation or family flags among eligible matches.
Missing mentions remain separate from these flag counts.

Two stress notes each had one suppressed sentence. All other notes had
no known gap. No truncated or unchecked chunks were observed. These tests
do not establish long-input behavior for other backends.

In the masked two-sentence example the analyzer returned one candidate
below 0.60. With only the masked sentence it returned none. Both reports
were partial and both had zero accepted entities. A controlled classifier
at 0.95 on the mixed example left one negated asthma target for ConText.
The real ONNX long-sentence test exceeded a single window and recovered
both the early and late gold mentions at 0.60.

### External test split

The [NCBI Disease corpus](https://www.ncbi.nlm.nih.gov/research/bionlp/Data/disease/)
contains biomedical abstracts. The external check evaluates only exact
disease mentions. It cannot evaluate ConText, establish training independence
or determine clinical performance.

The official test set uses `DiseaseClass` for 121 mentions and never uses
`Disease`. The shared loader maps `DiseaseClass` to `OTHER`. Excluding those
mentions would drop 12.6% of the gold annotations and change the recall
denominator.

The evaluator first checks that the loader preserved every document and
each annotation's original subtype, offsets, text and multiplicity. Only
after those checks does it use the loader's `Disease` mapping for
`DiseaseClass`. This gives all four source subtypes the same `CONDITION`
label for disease mention scoring. The shared loader and source data stay
unchanged. On the prediction side, only `DISEASE` matches that category.
The preservation check still compares literal model labels and exact bounds.

The same local INT8 graph and runtime versions used above ran offline on
all 100 abstracts at the fixed 0.60 override. The analyzer returned 450
candidates. Of those, 85 fell below the cutoff. Strict projection preserved
the other 365 with no alignment losses, overlaps or boundary changes.

| Stage at 0.60 | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Analyzer after cutoff | 264 | 101 | 696 | 0.7233 | 0.2750 | 0.3985 |
| Projected entities | 264 | 101 | 696 | 0.7233 | 0.2750 | 0.3985 |

The coverage check flagged one suppressed segment in each of 64 abstracts.
The other 36 abstracts had no known gap. No chunks were truncated or
unchecked. All 960 gold mentions stayed in the denominator. At 0.60,
696 gold mentions were unmatched before projection. The adapter preserved
all 365 selected predictions. Even if all 85 below-cutoff candidates
matched additional gold mentions, at least 611 would remain unmatched.
This bound does not explain the misses. The evaluation did not isolate
the effects of model precision, preprocessing or subtype mix. These results
cannot establish a clinical cutoff.

To reproduce the input check outside the checkout, obtain the official
[test archive](https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/NCBItestset_corpus.zip)
under its applicable terms. Read `NCBItestset_corpus.txt` as UTF-8 in source
order. For each document, pair the title and abstract by their original string
ID, joining their unmodified contents with one space. Keep annotation order.
Write one object per document with keys `id`, `text`, `split` (always `test`)
and `entities`. Each entity contains the original `type`, literal `text` and
`offsets` as `[[start, end]]`. Check each character slice, including repeated
mentions. Serialize with Python `json.dumps(row, sort_keys=True, separators=(",", ":"))`
and append LF after every row. The test partition has 100 unique documents
and 960 annotations, including 555 SpecificDisease, 264 Modifier, 121
DiseaseClass and 20 CompositeMention.

| Object | SHA-256 |
| --- | --- |
| Archive | `b978442f39c739deb6619c70e7b07327d9eb1b71aff64996c02a592435583f46` |
| Text member | `61c8050bf6979ef7b943ec1158dfc03b651ea3367d4c37356f9de4841e85c9a3` |
| JSONL | `9cf4ede5ab09c00b4fba6d1e75333f5b77c4542ffb57afea4a57647f97a12f2e` |

### Choosing a cutoff

Choose a cost for misses and false positives before tuning. Sweep thresholds
on representative, independently labelled validation notes for each deployed
model. Review results by entity type and context. For recall-sensitive work,
maximize precision subject to a recall floor. For precision-sensitive work,
maximize recall subject to a precision floor. Report when no cutoff meets
the requirement. Set one override per component, freeze it and test separately
on held-out patients or documents. Repeat after tokenizer, quantization,
model, population or note-type changes. Evaluate calibration independently.
A mention score does not estimate the probability of clinical truth or
correct context. Synthetic results cannot justify a deployment cutoff.
