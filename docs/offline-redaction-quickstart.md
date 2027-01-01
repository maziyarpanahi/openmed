# Offline redaction quickstart

This page redacts PII and secrets from local text with the slim `openmed[pii]`
install. That install brings ONNX Runtime, `tokenizers` and NumPy, and leaves
out Torch and Transformers. Secret redaction needs no model and no network at
all. PII redaction needs a model directory that you download once. After that,
every command runs with networking disabled: `openmed redact` blocks outbound
sockets while it runs.

!!! warning "Not a medical device"
    OpenMed is a research and engineering toolkit. It is **not** a medical
    device and does not provide clinical decisions, diagnosis or treatment
    advice. De-identification is probabilistic: review the output and validate
    it against your own compliance requirements before you release data. Every
    example below uses **synthetic, non-PHI** text, and the credential is an
    obviously fake placeholder.

The commands use a POSIX shell on Linux or macOS. On Windows, run the same
`openmed` commands in PowerShell and create the sample files in any editor.

## 1. Install the slim extra

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install "openmed[pii]"
```

Use Python 3.11 to 3.14: ONNX Runtime publishes no wheels for newer
interpreters yet.

## 2. Redact secrets with no model

Create a synthetic log line with a fake bearer token:

```bash
cat > app.log <<'EOF'
GET /v1/notes status=200
Authorization: Bearer AAAAAAAAAAAAAAAAAAAAAAAA
EOF
```

`--only secrets` runs the deterministic local secret detector alone. It loads
no model, so it needs neither a model directory nor network access:

```bash
openmed redact app.log app.redacted.log --only secrets
cat app.redacted.log
```

```text
GET /v1/notes status=200
Authorization: Bearer [AUTHORIZATION_HEADER]
```

The command prints a JSON summary with span counts, labels, offsets and
`secret_counts` by category. It never prints the detected values.

## 3. Download the PII model once

This is the only step that uses the network. It fetches six files of the
English INT8 ONNX model, pinned to a fixed revision, into `pii-model-en`:

```bash
hf download OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1-onnx-android \
  config.json id2label.json model_int8.onnx openmed-onnx.json \
  tokenizer.json tokenizer_config.json \
  --revision 79f7db205869b1be4be23ac4f42aa95bdedc5aee \
  --local-dir pii-model-en
```

The `hf` command comes from `huggingface_hub`, which `tokenizers` installs.
These are the files that the `openmed-pii-model-en` companion wheel packages.
That wheel is not on PyPI yet. Once it is installed, `openmed redact` finds the
model without `--model`.

## 4. Redact PII and secrets from a file

Create a synthetic note that also carries the fake token:

```bash
cat > ticket.txt <<'EOF'
Patient Avery Quill was seen on 2026-03-14.
Email avery.quill@example.org or call 555-010-0199.
Authorization: Bearer AAAAAAAAAAAAAAAAAAAAAAAA
EOF
```

By default, `openmed redact` runs the PII model and the secret detector in one
pass and merges their spans:

```bash
openmed redact ticket.txt ticket.redacted.txt --model ./pii-model-en
cat ticket.redacted.txt
```

```text
Patient [FIRST_NAME] [LAST_NAME] was seen on [DATE].
Email [EMAIL] or call [PHONE].
Authorization: Bearer [AUTHORIZATION_HEADER]
```

Add `--report ticket.report.json` to keep the same value-free summary in a
file. Add `--only pii` to skip the secret detector.

## 5. Redact piped text

On Linux and macOS, pass `/dev/stdin` as the input path to redact text from a
pipe. The redacted text still goes to an output file:

```bash
cat app.log | openmed redact /dev/stdin piped.redacted.log --only secrets
```

## 6. Fail a script when anything is found

The report's `total_spans` counts every redacted span. Exit non-zero when it is
above zero, for example to stop a log from leaving a CI job:

```bash
openmed redact app.log app.redacted.log --only secrets --report app.report.json
python -c "import json, sys; sys.exit(json.load(open('app.report.json'))['total_spans'] > 0)"
```

The second command exits with 1 for `app.log` above and with 0 for a file that
holds nothing to redact.

## Check the output

The model pinned above is not yet qualified as the slim install's default. On
the synthetic evaluation suite at the default 0.7 confidence threshold, it can
leave the letter prefix of a hyphenated identifier or the area-code prefix of a
phone number in clear. See [the bundled model report](release/pii-bundled-model.md) for the
evidence, and review redacted output before you share it.

## Next steps

- [File redaction](guides/file-redaction.md): line-delimited and JSON Lines
  input, replacement methods, policies and every `openmed redact` option.
- [Local secret detection](security/secret-detection.md): the secret
  categories, the placeholders that are ignored, and `openmed.redact` in Python.
- [Persona quickstarts](quickstarts.md): batch, service and research tracks.
