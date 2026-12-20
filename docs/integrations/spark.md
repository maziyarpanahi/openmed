# Spark Redaction Transform Contract

OpenMed provides a dependency-light contract for redacting selected nullable
string columns in Spark DataFrames. Install the optional Spark runtime when
running the DataFrame operation:

```bash
pip install "openmed[spark]"
```

The contract is available from `openmed.interop.spark` and does not import
PySpark when the module is imported. Configure the columns explicitly and
apply the transform to a DataFrame:

```python
from openmed.interop.spark import SparkRedactionTransform

redact = SparkRedactionTransform(
    columns=["clinical_note", "comment"],
    method="mask",
    policy="hipaa_safe_harbor",
)
redacted = redact.apply(df)
```

Only the configured columns are changed. Other fields are copied unchanged,
and null values remain null. A configured column must contain strings or nulls;
the transform fails before returning a result for any other value.

## Partition and retry behavior

`SparkRedactionTransform` contains only an immutable `SparkRedactionConfig`.
Spark serializes that configuration with the partition function; it never
serializes a loaded model, surrogate vault, or mutable redaction mapping from
the driver. Each partition attempt constructs its own worker-local
deidentifier. Spark retries and speculative attempts therefore receive fresh
worker state rather than sharing state across executors.

Additional de-identification options are snapshotted as bounded value data:
nulls, booleans, finite numbers, strings, bytes, paths, and nested lists,
tuples, or string-keyed dictionaries. Stateful hooks, recognizers, and request
budgets are rejected from the serialized configuration. Each partition gets a
fresh copy of the accepted values, without executable deserialization.

The default worker uses OpenMed's cache-only configuration. It does not make a
mandatory network request, so model artifacts must already be available on
each worker. `mask`, `hash`, and seeded replacement/date-shift configurations
are deterministic for the same input and configuration. A partition replay
recreates the worker from the same serialized settings; callers supplying a
custom worker factory must keep that factory deterministic as well.

For offline contract tests, call `redact_partition` with a synthetic worker
factory. The factory runs once per partition attempt. A factory used with a
real DataFrame must be serializable and must not capture driver-owned mutable
state.

## Failure and privacy boundary

Worker failures are converted to `SparkRedactionError` with stable contract
metadata. Source text and the original exception message are not included,
because Spark commonly forwards worker exception text to driver logs. This
module returns redacted rows only; it does not emit raw-value reports or
persist surrogate state. It is an interoperability helper, not a compliance
certification or clinical decision guarantee.

The existing `openmed.interop.spark_udf` pandas UDF remains available for
static `withColumn` workflows. Use this transform when an explicit
partition-local `mapPartitions` contract is the boundary you need.

## Spark NLP annotation shape

`openmed.interop.spark_nlp_compat` reads and writes the Spark NLP annotation
struct (`annotatorType`, `begin`, `end`, `result`, `metadata`, `embeddings`)
so OpenMed spans can join an existing Spark NLP pipeline and Spark NLP chunks
can come back as OpenMed entities. The compatibility level is
`wire_compatible`: field names, types and offset semantics match, but the
module imports nothing from PySpark or Spark NLP and copies no Spark NLP code.

```python
from openmed.interop.spark_nlp_compat import (
    from_spark_annotations,
    to_spark_annotations,
)

text = "Seen today: Jane Roe, MRN 4471."
spans = [{"start": 12, "end": 20, "label": "NAME", "confidence": 0.97}]

annotations = to_spark_annotations(spans, text)
rows = [annotation.to_dict() for annotation in annotations]
# rows[0] == {"annotatorType": "chunk", "begin": 12, "end": 19,
#             "result": "Jane Roe", "metadata": {"entity": "NAME",
#             "confidence": "0.97", "sentence": "0", "chunk": "0"},
#             "embeddings": []}

entities = from_spark_annotations(rows, text)
assert (entities[0].start, entities[0].end) == (12, 20)
```

`to_spark_annotations` accepts `OpenMedSpan`, `PIIEntity` or mapping spans with
a label in `entity_type`, `label` or `canonical_label`. `from_spark_annotations`
accepts `SparkAnnotation` values, mappings with the Spark field names, or
PySpark `Row` objects, and returns `PIIEntity` values.

Offsets are converted, not copied:

- OpenMed offsets are half-open Unicode code points. Spark NLP offsets are
  UTF-16 code units computed on the JVM, and `end` is inclusive, so a span
  becomes `end == begin + utf16_length - 1`. Text with emoji or other
  characters outside the Basic Multilingual Plane shifts the two apart.
- An offset that falls between the two halves of a surrogate pair is
  rejected instead of rounded.
- Empty spans cannot be written with an inclusive end and are rejected.
- A `chunk` annotation whose `result` differs from the text at its offsets is
  rejected, which catches code point offsets passed through unconverted.

Metadata values are always strings: `entity`, optional `confidence`,
`sentence` (default `"0"`) and `chunk` (the span's position). A Spark
annotation without `confidence` metadata becomes an entity with confidence
`1.0`, so threshold filters keep it. Embeddings are optional and stay on
`SparkAnnotation`.

A `chunk` annotation's `result` is the chunk's surface text, as in Spark NLP,
so annotations hold source text in memory just like the DataFrame they belong
to. `SparkAnnotationError` messages and details name the failed rule and
offsets only, never text.
