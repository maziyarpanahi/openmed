# File redaction

`openmed redact-files` redacts one local text or line-delimited file into a
separate output path. It is intended for ordinary text, logs, and support
exports; it does not infer a clinical-note schema or overwrite the source.

The command is local-only. It never downloads a model or makes a mandatory
network call, so the selected model must already be cached or supplied as a
local model path.

## Standard input and output

Use `-` in either path position to read from stdin or write to stdout.
For stdin, specify `--format text`, `--format lines` or `--format jsonl`.
For stdout, the command writes only redacted content after processing the
whole input. Use `--report` with a separate file path to keep the summary.

```bash
openmed redact - - --format text < input.txt > output.txt
openmed redact - - --format lines --report counts.json < events.txt > cleaned.txt
```

An omitted or automatic format on stdin, `--json` with stdout, and
`--report -` are usage errors (exit status 2). File outputs remain atomic.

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

Add `--no-offsets` for a counts-only summary. It applies to both the printed
summary and the `--report` file: `offsets` is empty, `offsets_omitted` is `true`,
and every count and the redacted output file stay the same.

```bash
openmed redact-files support-export.txt support-export.redacted.txt \
  --report support-export.redaction-report.json \
  --no-offsets
```

The input and output paths must be different. Output is written atomically
after processing succeeds.

Files are read and written as UTF-8 unless `--encoding` names another Python
codec, such as `utf-16` or `latin-1`. The name is checked before the input is
opened:

| Error code | Exit status | Meaning |
| --- | --- | --- |
| `unknown_encoding` | 2 | `--encoding` is not a known codec name. |
| `encoding_error` | 1 | The input could not be decoded with the selected encoding. |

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

The command is a redaction utility, not a compliance certification or a
guarantee of zero residual risk. Validate synthetic fixtures and review the
PHI-free summary before sharing any output.
