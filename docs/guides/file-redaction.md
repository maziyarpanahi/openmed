# File redaction

`openmed redact-files` redacts one local text or line-delimited file into a
separate output path. It is intended for ordinary text, logs, and support
exports; it does not infer a clinical-note schema or overwrite the source.

The command is local-only. It never downloads a model or makes a mandatory
network call, so the selected model must already be cached or supplied as a
local model path.

## Text files

Pass both paths explicitly. The command prints a JSON summary containing only
document and span counts, labels, and offsets in the input text. It never prints
detected source values.

```bash
openmed redact-files support-export.txt support-export.redacted.txt \
  --policy hipaa_safe_harbor \
  --lang en \
  --method mask
```

Use `--report` to write the same PHI-free summary to a separate JSON file:

```bash
openmed redact-files \
  --input support-export.txt \
  --output support-export.redacted.txt \
  --report support-export.redaction-report.json
```

The input and output paths must be different. Output is written atomically
after processing succeeds.

## Line-delimited files

Use `--format lines` for newline-delimited text or `--format jsonl` (also
`ndjson`) for JSON Lines. Each non-empty physical line is processed as one text
unit, blank lines and exact `LF`/`CRLF` endings are preserved, and offsets are
relative to that line. The format is inferred as `jsonl` for `.jsonl` and
`.ndjson` inputs when `--format` is omitted.

```bash
openmed redact-files raw-events.ndjson redacted-events.ndjson \
  --format jsonl \
  --method replace \
  --seed 42 \
  --locale en_US
```

Replacement and date-shifting runs use a fixed seed and consistent surrogates
by default. Use the existing `--policy`, `--lang`, `--method`,
`--confidence-threshold`, `--keep-year`, `--model`, `--locale`, and
`--no-safety-sweep` controls to match the library de-identification behavior.

Format aliases accepted by `--format` (and `--input-format`):

- `auto` (default): infers `jsonl` for `.jsonl` and `.ndjson` inputs, otherwise `text`.
- `text` (alias: `txt`): processes the file as a single text document.
- `lines` (aliases: `line`, `line-delimited`): processes each non-empty line independently.
- `jsonl` (alias: `ndjson`): parses each non-empty line as JSON and redacts text fields.

When `--json` is passed, the command emits the standard CLI envelope:

- On success: `{"ok": true, "command": "redact-files", "data": <summary>}`.
- On failure: `{"ok": false, "command": "redact-files", "error": {"code": "...", "message": "..."}}`.

## Report fields

Both stdout (without `--json`, or inside `data` with `--json`) and `--report`
produce the same summary object with counts, labels, and offsets only.

### Summary fields

| Field | Type | Meaning |
|---|---|---|
| `format` | string | Resolved input format (`text`, `lines`, or `jsonl`). |
| `input_format` | string | Resolved input format (`text`, `lines`, or `jsonl`). |
| `documents` | integer | Total non-empty documents or lines processed. |
| `redacted_documents` | integer | Number of documents or lines that had at least one span redacted. |
| `total_spans` | integer | Total number of redacted spans across the file. |
| `per_label_counts` | object | Mapping from entity label to span count, sorted by label. |
| `offsets` | array | Sorted list of PHI-free span location objects (see below). |

### Offset entry fields

| Field | Type | Meaning |
|---|---|---|
| `document` | integer | Zero-based index of the document or line entry. |
| `start` | integer | Zero-based inclusive start character offset in the document. |
| `end` | integer | Zero-based exclusive end character offset in the document. |
| `label` | string | Canonical PII/PHI entity label (for example `NAME` or `DATE`). |
| `replacement_length` | integer | Character length of the replacement text written to output. |
| `line` | integer (optional) | One-based physical line number, included for `lines` and `jsonl` formats. |

Example synthetic report (offsets and labels only, with no source text):

```json
{
  "format": "lines",
  "input_format": "lines",
  "documents": 2,
  "redacted_documents": 1,
  "total_spans": 2,
  "per_label_counts": {
    "DATE": 1,
    "NAME": 1
  },
  "offsets": [
    {
      "document": 0,
      "line": 1,
      "start": 8,
      "end": 18,
      "label": "NAME",
      "replacement_length": 6
    },
    {
      "document": 0,
      "line": 1,
      "start": 29,
      "end": 39,
      "label": "DATE",
      "replacement_length": 12
    }
  ]
}
```

## Errors and exit status

`openmed redact-files` exits `0` on success, `1` on runtime or I/O failures,
and `2` on usage or argument validation errors.

| Code | Exit status | Cause | What to do |
|---|---|---|---|
| `duplicate_input` | `2` | Input path was given both positionally and via `--input`. | Pass the input path once, either positionally or with `--input`. |
| `duplicate_output` | `2` | Output path was given both positionally and via `--output`. | Pass the output path once, either positionally or with `--output`. |
| `missing_paths` | `2` | Either the input path or output path was omitted. | Provide both an input path and an output path. |
| `same_path` | `2` | Two of input, output, or `--report` resolve to the same file. | Use distinct file paths for input, output, and `--report`. |
| `invalid_argument` | `2` | Invalid `--format`, encoding, policy, threshold, or malformed JSONL input. | Check flag values and verify that JSONL inputs contain valid JSON per line. |
| `input_not_found` | `1` | The input file does not exist. | Verify the input file path exists and is readable. |
| `encoding_error` | `1` | Input file could not be decoded with the selected `--encoding`. | Pass the matching `--encoding` or re-encode the file as UTF-8. |
| `file_error` | `1` | Filesystem error while reading the input or writing the redacted output. | Check file permissions, parent directories, and available disk space. |
| `redaction_failed` | `1` | Unexpected failure during model loading or redaction. | Check the local model path or cache and run with `--no-offline` if needed. |
| `report_error` | `1` | Writing the `--report` JSON file failed. | Check permissions and disk space for the `--report` path. |

The command is a redaction utility, not a compliance certification or a
guarantee of zero residual risk. Validate synthetic fixtures and review the
PHI-free summary before sharing any output.
