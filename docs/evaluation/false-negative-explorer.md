# False-negative explorer

`openmed benchmark false-negatives` lists the gold PHI spans a model missed,
grouped by label. It reads a saved error-analysis report. It does not run a model
or use the network.

!!! danger "Never pass real patient text to `--fixtures`"
    This option prints missed identifiers and nearby text to your terminal, logs
    or JSON. Every fixture must have `"synthetic": true` in its metadata, but the
    command cannot check that the marker is true.

## Create a report

An error-analysis report compares predicted spans with gold spans. It holds full
counts in a confusion matrix, plus a few example errors per label. Examples store
offsets and hashes, not source text. This script uses a made-up note and a
stand-in model that finds nothing:

```python
import json
from pathlib import Path

from openmed.eval import error_report

fixture = {
    "id": "note-a",
    "text": "Please call 555-0100 or 555-0101 today.",
    "gold_spans": [
        {"start": 12, "end": 20, "label": "PHONE", "text": "555-0100"},
        {"start": 24, "end": 32, "label": "PHONE", "text": "555-0101"},
    ],
    "metadata": {"synthetic": True},
}
report = error_report(
    "synthetic-model",
    [fixture],
    suite_name="demo",
    runner=lambda fixture, model_name, device: [],
    example_cap=1,
    context_window=10,
)
report.write_json("report.json")
Path("fixtures.json").write_text(json.dumps({"fixtures": [fixture]}), encoding="utf-8")
```

To evaluate a real model, pass its name to `error_report` and leave out `runner`.

## Table output

Without fixtures, the table shows the suite, model, device, counts, labels,
fixture IDs, offsets and span hashes. It shows no span text or context:

```bash
openmed benchmark false-negatives report.json
```

```text
# False Negatives: demo

Model: synthetic-model  Device: cpu
Missed gold spans: 2  Stored examples: 1  Shown: 1
Stored examples are capped by the report (example cap: 1 per label).
Verified synthetic fixture text unavailable: showing offsets, labels, and hashes only.

## PHONE (2)
Stored examples: 1  Shown: 1
- note-a [12:20]
    hash: sha256:6553afa64d1cd3aa6697b5947ff4e3389d237464e4cdcd1e7f83d2a40a5f348b
```

Names and fixture IDs are printed as written, so keep patient details out of
them. Hashes are unsalted SHA-256. Short values such as phone numbers can be
guessed from them, so treat reports on real data as sensitive.

With synthetic fixtures, text and context replace the hash:

```bash
openmed benchmark false-negatives report.json --fixtures fixtures.json
```

```text
# False Negatives: demo

Model: synthetic-model  Device: cpu
Missed gold spans: 2  Stored examples: 1  Shown: 1
Stored examples are capped by the report (example cap: 1 per label).

## PHONE (2)
Stored examples: 1  Shown: 1
- note-a [12:20] '555-0100'
    context: 'ease call 555-0100 or 555-01'
```

Text appears only if the fixture ID matches and the text at those offsets matches
the stored hash. Otherwise, the command shows no text for that span.

## Options

| Option | What it does |
| --- | --- |
| `report` | Required path to the report JSON. |
| `--fixtures PATH` | Synthetic fixture file used to show text. Repeat it to combine files. |
| `--label LABEL` | Show one label only, in upper or lower case. |
| `--limit LIMIT` | Maximum spans shown across all labels. Miss counts do not change. |
| `--context-chars CONTEXT_CHARS` | Maximum total length of the context, not the length on each side. A small value can cut the span itself: `4` shows `555-0100` as `5-01` in the context. |
| `--json` | Print JSON instead of the table. |
| `-h`, `--help` | Show the built-in help. |

## Counts and capped examples

Miss counts come from the confusion matrix, so they are complete. Examples are
capped per label when the report is created. `example_cap` is 5 by default and 1
in the script above, so `PHONE (2)` lists one span. The table says when examples
are capped, and JSON sets `examples_truncated` to `true`. `--limit` can reduce the
number shown further. To store more, recreate the report with a higher cap.

## JSON output

```bash
openmed benchmark false-negatives report.json --json
```

```json
{
  "command": "benchmark false-negatives",
  "data": {
    "available": 1,
    "device": "cpu",
    "example_cap": 1,
    "examples_truncated": true,
    "groups": [
      {
        "available": 1,
        "count": 2,
        "label": "PHONE",
        "records": [
          {
            "context_end": 30,
            "context_start": 2,
            "end": 20,
            "fixture_id": "note-a",
            "label": "PHONE",
            "start": 12,
            "text_hash": "sha256:6553afa64d1cd3aa6697b5947ff4e3389d237464e4cdcd1e7f83d2a40a5f348b"
          }
        ],
        "shown": 1
      }
    ],
    "has_text": false,
    "label_filter": null,
    "limit": null,
    "model_name": "synthetic-model",
    "shown": 1,
    "suite": "demo",
    "total_missed": 2
  },
  "ok": true
}
```

`total_missed` is the full count, `available` is the number of stored examples and
`shown` is the number printed. JSON always includes `text_hash`. With `--fixtures
fixtures.json`, `has_text` becomes `true` and the record also gains:

```json
{
  "context": "ease call 555-0100 or 555-01",
  "span_text": "555-0100"
}
```
