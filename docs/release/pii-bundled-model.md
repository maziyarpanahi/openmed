# Bundled English PII Model Qualification

The slim `openmed[pii]` install should de-identify English text on first run
with no download. That needs a default model small enough to ship, licensed
for redistribution, trained only on unrestricted data and safe on direct
identifiers. This page records the criteria, the two candidates already in
`models.jsonl`, the measured evidence and the decision.

**Decision (2026-12-23): no candidate is qualified to bundle yet.**
`OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1-onnx-android` (INT8) is the only
candidate that fits a companion wheel under PyPI's default per-file limit and
passes the license and provenance checks, so it is the packaging target. It
leaks direct identifiers on the synthetic suite at the default threshold and
loses more than the allowed recall under INT8 quantization, so it must not
become the slim-install default until a re-run of the qualification passes.
`OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1-onnx-android` is rejected on
size: even its INT8 bundle is more than four times PyPI's default limit.

## Criteria

`scripts/release/qualify_bundled_pii_model.py` applies these gates to the
bundled variant (INT8):

| Gate | Requirement |
|---|---|
| Size | INT8 graph plus tokenizer and runtime metadata at most 94,371,840 bytes: PyPI's default 100 MiB (104,857,600 bytes) per-file limit less 10% headroom for wheel metadata and license files |
| Model license | candidate, source model and base model licenses in Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause; the model card's `license` must match the committed record |
| Training data | not DUA-gated or credentialed (`i2b2`, `n2c2`, `MIMIC`, `PhysioNet`, `eICU`); not gated on the Hub; license in the model list plus CC-BY-4.0 and CC0-1.0 |
| Artifact identity | local graph SHA-256 equals the LFS digest at the pinned revision |
| Direct-identifier recall | every direct-identifier label at least 0.95 in the pipeline view |
| Critical leakage | no high-risk gold identifier left partly unmasked in the pipeline view |
| Span integrity | no out-of-bounds, empty, unlabelled or overlapping spans |
| INT8 recall delta | per direct-identifier label, FP32 recall minus INT8 recall at most 0.005 in the model view (`openmed.eval.quant_delta.INT8_RECALL_DELTA_LIMIT`) |

Recall is label-agnostic character coverage over the non-whitespace characters
of each gold span: a redaction hides an identifier whatever label it carries,
and the candidates split `PERSON` into `FIRST_NAME` and `LAST_NAME`. A gold
identifier leaks when any of its characters is outside every predicted span.

The **model** view scores raw `OnnxModel` predictions. The **pipeline** view
scores the spans `openmed.deidentify` masks through the ONNX backend with smart
merging and the safety sweep on, which is what a slim-install user gets. Both
use the threshold passed to the script; 0.7 is the `openmed.deidentify` and
`openmed redact` default.

## Candidates

| | ClinicalE5-Small-33M ONNX | SuperClinical-Small-44M ONNX |
|---|---|---|
| Repository revision | `79f7db205869b1be4be23ac4f42aa95bdedc5aee` | `82f57fcab68125b05f1aa9fdd41319732358311b` |
| Architecture, parameters | BERT, 33M | DeBERTa-v2, 44M backbone |
| FP32 graph (`model.onnx`) | 133,259,347 bytes | 566,069,301 bytes |
| INT8 graph (`model_int8.onnx`) | 69,638,018 bytes | 466,985,237 bytes |
| Tokenizer (`tokenizer.json`, `tokenizer_config.json`) | 712,160 bytes | 8,340,781 bytes |
| Runtime metadata, tokenizer included | 733,257 bytes | 8,362,723 bytes |
| FP32 bundle | 133,992,604 bytes (over the PyPI limit) | 574,432,024 bytes (over) |
| INT8 bundle | **70,371,275 bytes (fits)** | 475,347,960 bytes (over) |
| License (card and record) | Apache-2.0 | Apache-2.0 |
| Source model | `OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1`, Apache-2.0 | `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1`, Apache-2.0 |
| Base model | `intfloat/e5-small-v2`, MIT | `microsoft/deberta-v3-small`, MIT |
| Training data | `nvidia/Nemotron-PII`, CC-BY-4.0, synthetic, not gated | same |
| DUA-gated data | none recorded | none recorded |

Runtime metadata is `config.json`, `id2label.json`, `openmed-onnx.json` and
the two tokenizer files. Both INT8 graphs use dynamic QInt8 MatMul/Gemm
quantization; DeBERTa's 128k-token embedding table stays in float, which is why
its INT8 graph is still 467 MB. Licenses, base models and training data come
from the pinned model and dataset cards and are committed in
`scripts/release/pii_bundled_model_candidates.json` with the source, base model
and dataset revisions. Both source cards name `nvidia/Nemotron-PII` as the only
training data (50K train, 5K validation, 45K test BIO-tagged synthetic
records); neither names i2b2, n2c2 or MIMIC. CC-BY-4.0 and MIT require
attribution, so a companion wheel must carry a NOTICE for the dataset and the
base model.

## Recall evidence

Suite: the English rows of the committed synthetic suites
`openmed/eval/fixtures/export_qualification_phi.jsonl` (9 fixtures, SHA-256
`40e79a058bf55821f19cca79df9ba9bc51b6533da5473ef476f5a6f53724606f`) and
`openmed/eval/fixtures/export_qualification_privacy_filter.jsonl` (4 fixtures,
SHA-256 `e2c63d02a8fbf1d51a6486142b69cc2cc7a5ad389c0b2b987e6379a722ecdbd6`):
13 fixtures, 23
direct-identifier gold spans over 10 labels. That is a smoke-level suite: one
missed identifier moves a label by tens of points, so a pass here is necessary,
not sufficient.

### Threshold 0.7 (the de-identification default)

ClinicalE5-Small-33M ONNX, label-agnostic recall:

| Label | Gold spans | Model FP32 | Model INT8 | INT8 delta | Pipeline FP32 | Pipeline INT8 |
|---|---:|---:|---:|---:|---:|---:|
| ACCOUNT_NUMBER | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| DATE_OF_BIRTH | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| EMAIL | 3 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| ID_NUM | 2 | 0.000 | 0.000 | 0.000 | 0.650 | 0.650 |
| PASSWORD | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| PERSON | 9 | 0.899 | 0.734 | 0.165 | 1.000 | 1.000 |
| PHONE | 3 | 0.667 | 0.485 | 0.182 | 0.697 | 0.939 |
| SSN | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| STREET_ADDRESS | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| URL | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |

SuperClinical-Small-44M ONNX, label-agnostic recall:

| Label | Gold spans | Model FP32 | Model INT8 | INT8 delta | Pipeline FP32 | Pipeline INT8 |
|---|---:|---:|---:|---:|---:|---:|
| ACCOUNT_NUMBER | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| DATE_OF_BIRTH | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| EMAIL | 3 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| ID_NUM | 2 | 0.400 | 0.000 | 0.400 | 0.650 | 0.650 |
| PASSWORD | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| PERSON | 9 | 0.993 | 0.978 | 0.014 | 1.000 | 1.000 |
| PHONE | 3 | 0.939 | 0.273 | 0.667 | 0.939 | 0.545 |
| SSN | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| STREET_ADDRESS | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| URL | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |

Critical leaks (high-risk gold identifiers left partly unmasked) and span
integrity at threshold 0.7:

| Candidate, variant | Model view leaks | Pipeline view leaks | Pipeline micro recall | Span integrity violations |
|---|---|---|---:|---:|
| ClinicalE5 FP32 | 10 (ID_NUM 2, PERSON 5, PHONE 3) | 4 (ID_NUM 1, PHONE 3) | 0.952 | 0 |
| ClinicalE5 INT8 | 10 (ID_NUM 2, PERSON 6, PHONE 2) | 2 (ID_NUM 1, PHONE 1) | 0.974 | 0 |
| SuperClinical FP32 | 3 (ID_NUM 1, PERSON 1, PHONE 1) | 2 (ID_NUM 1, PHONE 1) | 0.974 | 0 |
| SuperClinical INT8 | 8 (ID_NUM 2, PERSON 3, PHONE 3) | 4 (ID_NUM 1, PHONE 3) | 0.937 | 0 |

At 0.7 the candidates split names, numbers and phone numbers into sub-word
entities and drop the low-confidence pieces. Smart merging and the safety sweep
recover every name and the labelled medical record number, but a hyphenated
identifier keeps its letter prefix and check digits, and the area-code or
country-code prefix of phone numbers stays unmasked. INT8 confidence shifts
move pieces across the threshold in both directions.

### Threshold 0.0 (raw argmax, for comparison)

| Candidate, variant | Model view leaks | Pipeline view leaks | Pipeline min label recall | INT8 max delta |
|---|---|---|---:|---:|
| ClinicalE5 FP32 | 3 (PHONE 3) | 3 (PHONE 3) | 0.697 (PHONE) | |
| ClinicalE5 INT8 | 1 (PHONE 1) | 1 (PHONE 1) | 0.939 (PHONE) | 0.000 |
| SuperClinical FP32 | 1 (PHONE 1) | 1 (PHONE 1) | 0.939 (PHONE) | |
| SuperClinical INT8 | 3 (PERSON 1, PHONE 2) | 2 (PHONE 2) | 0.788 (PHONE) | 0.273 (PHONE) |

Without a threshold, ClinicalE5 INT8 recalls every identifier on the suite
except the country-code prefix of one international phone number, and its INT8
graph is no worse than FP32. The safety sweep cannot repair that prefix because
it only adds matches that do not overlap a model span.

## Distribution route

A companion wheel is possible: the ClinicalE5 INT8 bundle is 70,371,275 bytes,
67% of PyPI's default per-file limit, and wheel metadata plus license files add
only kilobytes. No FP32 bundle and no SuperClinical bundle fits under the default limit,
so either would force a first-run download or a PyPI limit increase. The
packaging and runtime resolution work in #5158 and #5159 can target the
ClinicalE5 INT8 artifact at the pinned revision, but the slim install must not
default to it until the recall gates pass.

### Companion wheel

`packaging/pii-model-en/` builds the `openmed-pii-model-en` wheel. Its
`manifest.json` pins the ClinicalE5 INT8 repository, revision, licenses and
the size and sha256 of each of the seven model files. The manifest also
records `"qualification": {"status": "not_qualified"}` with the reason codes
above. Weights are never committed. The build reads them from a local
snapshot, or downloads them from the pinned revision only when you pass
`--fetch`. It refuses any file whose size or digest differs from the manifest,
then writes a reproducible wheel: entries are sorted, timestamps come from
`SOURCE_DATE_EPOCH` (or 1980-01-01), and file modes are fixed.

```bash
python packaging/pii-model-en/build_wheel.py \
  --source-dir candidates/clinicale5 --out-dir dist/
# or, with network access:
python packaging/pii-model-en/build_wheel.py --fetch --out-dir dist/
```

Built from the snapshot above with the first command, the wheel is 56,323,149
bytes and holds 70,376,994 bytes of model files. That is 54% of PyPI's
default per-file limit. Two builds produced the same wheel sha256
(`8772dcba61c2ee614c5fe249bb22aa34850c25f671c14e30d99f3391dbbcc0e3`), and
`twine check` passed. When installed, `openmed_pii_model_en.model_dir()`
returns the `model/` directory inside the package, and
`openmed_pii_model_en.verify()` lists any file that no longer matches the
manifest.

At runtime, when the ONNX backend is asked for the default English model and
the companion is importable, `openmed.core.bundled_pii` loads the model from
`model_dir()`. It first checks every file's size and sha256 against the
packaged manifest, once per process. A missing or altered file raises
`BundledModelIntegrityError` naming only the files, and the automatic backend
fallback never hides that error. Explicit model ids and paths are not
redirected. Without the companion, the default model fails fast with an
install hint instead of starting a download of a PyTorch-only repository.

Publishing is a maintainer step, separate from `.github/workflows/publish.yml`.
The `openmed[pii]` extra does not depend on the companion yet: an unpublished
requirement would break `uv lock` and every pip install. Add it to the extra
only after the wheel is on PyPI and a qualified model replaces the pinned
files.

## What has to change before bundling

- Close the threshold gap, for example with per-label calibrated thresholds
  shipped next to the bundled graph (`calibration_thresholds_path`), so
  identifier and phone-number pieces stay above the cut-off.
- Make structured-identifier recovery cover partial model spans, so a phone
  prefix or the ends of a hyphenated identifier cannot stay outside the merged
  span.
- Extend the synthetic suite beyond 23 direct-identifier spans before relying
  on a pass.
- Re-run the commands below and update this page with the new report.

## Reproduce

Measured on macOS arm64, Python 3.12.12, ONNX Runtime 1.32.0, tokenizers
0.23.3, NumPy 2.5.5, from the OpenMed source tree with only ONNX Runtime,
tokenizers and NumPy installed as model dependencies.

Download each candidate at its pinned revision (the only network step):

```bash
python -c "
from huggingface_hub import snapshot_download
for repo, rev, out in [
    ('OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1-onnx-android',
     '79f7db205869b1be4be23ac4f42aa95bdedc5aee', 'candidates/clinicale5'),
    ('OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1-onnx-android',
     '82f57fcab68125b05f1aa9fdd41319732358311b', 'candidates/superclinical'),
]:
    snapshot_download(repo, revision=rev, local_dir=out,
                      allow_patterns=['model.onnx', 'model_int8.onnx',
                                      '*.json', 'README.md'])
"
```

Then qualify offline; outbound sockets are blocked while it measures:

```bash
python scripts/release/qualify_bundled_pii_model.py \
  --candidate OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1-onnx-android=candidates/clinicale5 \
  --candidate OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1-onnx-android=candidates/superclinical \
  --threshold 0.7 --output pii-bundled-model-0.7.json
```

Repeat with `--threshold 0.0` for the comparison table. The script exits 0
when a candidate is chosen and 1 when none qualifies (the current result).

To size-check a candidate without downloading its graphs, save its pinned API
listing and pass it instead of a directory; recall is then reported as not
measured:

```bash
curl -s "https://huggingface.co/api/models/OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1-onnx-android/revision/82f57fcab68125b05f1aa9fdd41319732358311b?blobs=true" \
  -o superclinical.json
python scripts/release/qualify_bundled_pii_model.py \
  --size-metadata OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1-onnx-android=superclinical.json
```

The JSON report holds sizes, digests, counts, rates and reason codes only. It
never contains fixture text, predicted values or local paths.
