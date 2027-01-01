# File redaction

`openmed redact-files` (alias `openmed redact`) redacts one local text or
line-delimited file into a separate output path. It is intended for ordinary
text, logs, and support exports; it does not infer a clinical-note schema or
overwrite the source.

By default the command removes PII and secrets such as API keys, access
tokens, authorization header values, and private-key blocks in one pass
through `openmed.redact`. See [Secrets](#secrets) below.

The command is local-only. It never downloads a model or makes a mandatory
network call, so the selected model must already be cached or supplied as a
local model path. `--only secrets` needs no model at all.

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

Files use UTF-8 by default. The command checks the `--encoding` name before
opening the input. Use a text codec such as `utf-16` or `latin-1`.

The input, output, and report paths must all be different. Output is written atomically
after processing succeeds.

## Check mode

`--check` reports whether the file contains anything the selected policy would
redact, without writing an output file. Omit the output path and pass `--check`;
the command prints the same PHI-free counts and offsets and exits `1` when at
least one span would be redacted, or `0` when the file is clean. Supplying an
output path together with `--check` is a usage error.

```bash
openmed redact-files --input support-export.txt --check
```

Use it in pre-commit hooks or CI jobs that must fail before a redacted copy is
produced. The input file is never modified.

## Report fields

The printed summary and the `--report` file hold the same fields. None of them
contains source text or a file path.

| Field | Type | Meaning |
| --- | --- | --- |
| `format` | string | Format used for the run after `auto` and aliases are resolved: `text`, `lines`, or `jsonl`. |
| `input_format` | string | Same value as `format`. |
| `documents` | integer | Text units processed: 1 for `text`, or the number of non-blank lines for `lines` and `jsonl`. |
| `redacted_documents` | integer | Text units whose text changed. |
| `detectors` | array | Detectors enabled for the run, in order (`pii` and/or `secrets`). |
| `secret_counts` | object | Count by secret category, without values. |
| `total_spans` | integer | Number of detected spans, including any omitted from the report. |
| `per_label_counts` | object | Number of spans for each label. |
| `offsets` | array | One entry per span, or an empty list when omitted. |
| `offsets_omitted` | boolean | True when `--no-offsets` is set. |

Each entry in `offsets` has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `document` | integer | Zero-based index of the text unit. Blank lines are not counted. |
| `line` | integer | One-based line number in the input file. Always 1 for `text`, which treats the whole file as one unit. |
| `start` | integer | Zero-based character offset where the span starts in its text unit. |
| `end` | integer | Character offset just after the span ends. |
| `label` | string | Label of the detected identifier. |
| `replacement_length` | integer | Length of the replacement text in characters, or 0 when none is recorded. |

This synthetic example is the report for a three-line `lines` input whose second
line is blank:

```json
{
  "documents": 2,
  "format": "lines",
  "input_format": "lines",
  "detectors": ["pii", "secrets"],
  "secret_counts": {},
  "offsets_omitted": false,
  "offsets": [
    {
      "document": 0,
      "end": 22,
      "label": "NAME",
      "line": 1,
      "replacement_length": 6,
      "start": 7
    },
    {
      "document": 1,
      "end": 17,
      "label": "PHONE",
      "line": 3,
      "replacement_length": 7,
      "start": 9
    }
  ],
  "per_label_counts": {
    "NAME": 1,
    "PHONE": 1
  },
  "redacted_documents": 2,
  "total_spans": 2
}
```

### JSON envelope

With `--json`, the command writes one envelope to standard output for both
success and failure:

| Key | Present | Meaning |
| --- | --- | --- |
| `ok` | Always | `true` on success, `false` on failure. |
| `command` | Always | The command name, `redact-files`, including when an alias was used. |
| `data` | Success | The report fields above. |
| `error` | Failure | An object with the `code` from the table below and a `message`. |

The `--report` file always holds the bare report, without the envelope.

## Line-delimited files

Use `--format lines` for newline-delimited text or `--format jsonl` (also
`ndjson`) for JSON Lines. Each non-empty physical line is processed as one text
unit, blank lines and exact `LF`/`CRLF` endings are preserved, and offsets are
relative to that line. The format is inferred as `jsonl` for `.jsonl` and
`.ndjson` inputs when `--format` is omitted.

`--format` accepts these values, in any letter case:

| Value | Aliases | Input is read as |
| --- | --- | --- |
| `auto` (default) | None | `jsonl` for `.jsonl` and `.ndjson` files, otherwise `text`. |
| `text` | `txt` | One text unit for the whole file. |
| `lines` | `line`, `line-delimited` | One text unit for each non-blank line. |
| `jsonl` | `ndjson` | One text unit for each non-blank line. |

```bash
openmed redact-files raw-events.ndjson redacted-events.ndjson \
  --format jsonl \
  --method replace \
  --seed 42 \
  --locale en_US
```

## Secrets

Secret redaction is on by default. The deterministic local detector described
in [Local Secret Detection](../security/secret-detection.md) runs alongside the
PII model, and both span sets are merged into one: a secret finding wins over
an overlapping credential-labelled PII span, otherwise the longer span wins.
Secret spans are always replaced with a category placeholder such as
`[ACCESS_TOKEN]`, or dropped with `--method remove`; surrogate and hash methods
apply to PII only.

To scrub keys from a log without downloading a model, run the secret detector
alone. It loads no model, so it needs neither a model cache nor network
access:

```bash
openmed redact app.log app.redacted.log --only secrets
```

Select the detectors explicitly:

| Flags | Detectors |
| --- | --- |
| (default) or `--secrets` | PII and secrets |
| `--only secrets` | secrets only, no model |
| `--only pii` or `--no-secrets` | PII only (the 4.x behaviour) |

`--only secrets --no-secrets` and `--only pii --secrets` contradict each other
and exit with usage code 2.

In `lines` and `jsonl` formats the secret detector scans the whole file once,
so a multi-line private-key block is redacted on every line it covers, while
line endings and per-line offsets stay as described above.

The summary and `--report` gain value-free secret fields:

- `secret_counts`: secret spans by category, such as
  `{"access_token": 1, "private_key": 1}`;
- `detectors`: the detectors that ran, `["pii", "secrets"]` by default;
- `source` on each offset: `pii` or `secrets`, the detector that produced it.

## Options

Replacement and date-shifting runs use a fixed seed and consistent surrogates
by default. Use the existing `--policy`, `--lang`, `--method`,
`--confidence-threshold`, `--keep-year`, `--model`, `--locale`, and
`--no-safety-sweep` controls to match the library de-identification behavior.

## Directory trees

Choose a report path outside both trees. Detector selection and `--no-offsets` apply
to every file. Check mode accepts a single input file.

Pass `--recursive` with an input directory and `--output-dir` to redact every
text file under it. Relative paths are mirrored in the output directory.

```bash
openmed redact ./exported-notes --recursive --output-dir ./redacted-notes \
  --include "*.txt" --include "*.jsonl" --exclude "scratch/*" \
  --report tree-report.json
```

- `--include` and `--exclude` are repeatable globs matched against the
  relative POSIX path (or the file name when the glob has no `/`). Exclusion
  wins. Without `--include`, every file is considered.
- Binary files (a NUL byte in the first 8 KiB) are skipped and counted.
- Symlinks whose target leaves the input root are skipped and counted under
  `skipped_symlink_outside_root`. Symlinked directories are never followed.
- The output directory must be outside the input directory, and the input
  directory must not sit inside the output directory.
- A file that fails to read or redact is recorded with a controlled error code
  and the run continues.

File names can contain patient names, so the default report and the printed
summary key entries by a salted digest of the relative path and contain no file
names. The salt is random per run and is not stored, so digests cannot be
reversed with a dictionary of names. Add `--report-paths` to key entries by plain
relative path when you need to map results back to files. The mirrored output
tree itself necessarily reuses the input file names.

## Errors and exit status

The exit status is 0 on success, 2 for a usage error, and 1 when the run itself
fails. With `--json`, the code is in `error.code`. Without it, only the message
is written, to standard error.

| Code | Exit status | Cause | What to do |
| --- | --- | --- | --- |
| `check_output_conflict` | 2 | Check mode does not write redacted output. | Omit the output path. |
| `recursive_required` | 2 | Directory options require a recursive run. | Add `--recursive`. |
| `invalid_directories` | 2 | Directories overlap or a report is in one of the trees. | Use separate trees and a report outside both. |
| `missing_input` | 2 | Check mode has no input. | Provide a path or standard input. |
| `conflicting_detectors` | 2 | The detector flags disagree. | Choose `--only pii` or `--only secrets` without a contradictory flag. |
| `stdin_requires_format` | 2 | Standard input has no explicit format. | Specify `--format text`, `lines` or `jsonl`. |
| `stdout_json_conflict` | 2 | Redacted content and a JSON summary would share stdout. | Use `--report` with a separate file. |
| `report_requires_path` | 2 | The report path is `-`. | Supply a report file path. |
| `unknown_encoding` | 2 | The specified codec name is unknown. | Check `--encoding`. |
| `missing_paths` | 2 | The input path, the output path, or both are missing. | Pass both paths. |
| `duplicate_input` | 2 | The input path was given positionally and with `--input`. | Give it once. |
| `duplicate_output` | 2 | The output path was given positionally and with `--output`. | Give it once. |
| `same_path` | 2 | The report path is the same file as the input or the output. | Use a different report path. |
| `invalid_argument` | 2 | An option value or the input was rejected during processing. | Check the option values and the input. |
| `input_not_found` | 1 | The input file, or the folder for the output file, does not exist. | Check the input path and create the output folder. |
| `encoding_error` | 1 | The text could not be decoded or encoded with `--encoding`. | Pass the encoding that the input file uses. |
| `file_error` | 1 | A file could not be read or written, for example because of permissions. | Check permissions, free space, and that no path is a folder. |
| `redaction_failed` | 1 | Redaction failed for another reason, such as an input and output path that are the same file. | Check that the paths differ, the encoding name is valid, and the model is cached or is a valid local path. |
| `report_error` | 1 | The report could not be written. The redacted output already exists. | Fix the report path and run the command again. |

A value that the option parser rejects, such as an unknown `--format`, also
exits with status 2, but prints a usage message instead of a code, even with
`--json`.

The command is a redaction utility, not a compliance certification or a
guarantee of zero residual risk. Validate synthetic fixtures and review the
PHI-free summary before sharing any output.
