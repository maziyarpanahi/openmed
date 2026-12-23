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

The command is a redaction utility, not a compliance certification or a
guarantee of zero residual risk. Validate synthetic fixtures and review the
PHI-free summary before sharing any output.
