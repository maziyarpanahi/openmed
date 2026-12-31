# Model Manifest

`models.jsonl` is the canonical OpenMed model catalog. Each line is one JSON
object keyed by `repo_id`, and the registry loads it without requiring network
access.

## Core fields

Every row must include:

| Field | Description |
|---|---|
| `repo_id` | Hugging Face model id, for example `OpenMed/...`. |
| `family` | Model family such as `NER`, `PII`, `Vision`, or `ZeroShot`. |
| `task` | Pipeline task, such as `token-classification`. |
| `languages` | List of BCP 47-style language codes. |
| `tier` | Published size tier, or `null` when unavailable. |
| `param_count` | Parameter count as an integer, or `null`. |
| `architecture` | Backbone architecture, or `null`. |
| `base_model` | Source model id when known, or `null`. |
| `formats` | Available artifact formats such as `pytorch`, `mlx-fp`, `mlx-8bit`, `mlx-4bit`, or `onnx`. |
| `canonical_labels` | Canonical OpenMed entity labels supported by the model. |
| `benchmark` | Legacy benchmark object or enriched suite list. |
| `arxiv` | Related arXiv id, or `null`. |
| `license` | Model license identifier, or `null` when not declared. |
| `reproducibility_hash` | Stable `sha256:<64 lower hex>` repository/provenance hash. It binds the catalog row to a repository revision and file list; artifact bytes use the separate cache integrity manifest documented in [Supply Chain Controls](security/supply-chain.md#model-artifact-integrity). |
| `released` | Release date as `YYYY-MM-DD`, or `null`. |

## Enrichment fields

Benchmark and device measurements are optional. PII-family rows additionally
require audited tokenizer script coverage; other families may omit it.

| Field | Shape | Description |
|---|---|---|
| `download_mb` | number | Recorded current-snapshot download size in decimal megabytes. |
| `disk_mb` | number | Recorded on-disk snapshot footprint in decimal megabytes. |
| `download_sizes` | object | Safetensors, MLX, Core ML, and ONNX download sizes in decimal megabytes; unpublished formats use `null`. |
| `latency_ms` | object | Per-device latency map in milliseconds. Keys are device labels and values are non-negative numbers. |
| `peak_ram_mb` | object | Per-device peak RAM map in megabytes. Keys are device labels and values are non-negative numbers. |
| `recommended_tier` | string | One of `phone`, `laptop`, `workstation`, or `server`. |
| `script_coverage` | object | Required on PII-family rows. Contains all 11 audited Han and Indic script targets with `unk_rate`, `byte_fallback_rate`, `tokens_per_grapheme`, and `verdict`. |
| `script_eval` | object | Per-claimed-script dataset, recall, and leakage-floor results. Unreported release-gate values remain `null`. |

For a language claimed by a model, a script verdict is `unsupported` when the
audited UNK-token rate is strictly greater than 1%. Unclaimed scripts retain
their metrics with an `unclaimed` verdict. Registry language lookups exclude
models whose claimed script is explicitly unsupported.

The legacy benchmark shape remains valid:

```json
{"dataset":"openmed-golden-pii","micro_f1":0.9823,"recall":0.991,"leakage":0.0}
```

Enriched rows may replace it with a suite list:

```json
[
  {
    "suite": "shield",
    "dataset": "openmed-golden-pii",
    "micro_f1": 0.9823,
    "recall": 0.991,
    "leakage": 0.0
  }
]
```

Only aggregate metrics belong in the manifest. Do not store raw PHI, prompts,
documents, or examples in benchmark or device result files.

When `download_sizes`, `script_eval`, and `script_coverage` are present, the
model-card generator publishes explicit download-size, per-script evaluation,
tokenizer-coverage, and license sections. This keeps release decisions tied to
the validated manifest instead of hand-maintained card prose.

## Refresh and enrich

Regenerate the base manifest from the Hugging Face org:

```bash
python scripts/manifest/generate_manifest.py --output models.jsonl
```

The refresh preserves existing enrichment fields by `repo_id`. If a refresh
adds a new PII-family model, manifest validation intentionally fails until the
tokenizer audit populates its script coverage. Run the complete audit with the
optional `hf` dependencies installed:

```bash
uv pip install -e ".[dev,hf]"
.venv/bin/python scripts/audit_pii_tokenizer_coverage.py \
  --update-manifest \
  --resume
```

This writes the machine-readable JSON report and the human-readable Markdown
table under `docs/`, then updates every PII manifest row only after all models
and all 11 scripts have completed successfully.

Merge benchmark and latency results into a new manifest:

```bash
python scripts/manifest/enrich_manifest.py \
  --manifest models.jsonl \
  --results benchmark-results.json \
  --output models.enriched.jsonl
```

The results JSON can be a list, a top-level `results` list, or an object keyed
by `repo_id`:

```json
{
  "results": [
    {
      "repo_id": "OpenMed/OpenMed-PII-Fixture-Tiny-65M",
      "download_mb": 131.794,
      "disk_mb": 131.794,
      "latency_ms": {"iphone_15_pro": 18.4, "m2_air": 7.0},
      "peak_ram_mb": {"iphone_15_pro": 512, "m2_air": 384},
      "recommended_tier": "phone",
      "benchmark": [
        {
          "suite": "shield",
          "dataset": "openmed-golden-pii",
          "micro_f1": 0.9823,
          "recall": 0.991,
          "leakage": 0.0
        }
      ]
    }
  ]
}
```

Rows whose `repo_id` has no measurement are written byte-identically to the
output. Rows with measurements are schema-validated after merging.

## Regenerate committed surfaces

After changing the committed manifest, regenerate the runtime-registry checks,
governed README counts, registry cards, and MkDocs catalog tables:

```bash
python scripts/manifest/regenerate_surfaces.py
```

This step reads only local committed inputs. Remote Hugging Face discovery is
limited to the explicit refresh command above.

### Intended use

The optional `regulatory_tier` field accepts `non_clinical`, `informational`,
`assistive_review` or `restricted`. The optional `capability` field identifies a
stable code from the packaged intended-use registry, such as `deidentify`.
Omit a field when its value is undeclared. Both fields survive manifest reads
and appear in `openmed models info` output. For older rows, the SDK reports
`regulatory_tier="unknown"` and applies the full restricted obligation set.
The existing `tier` field continues to describe the model's size tier.

Three individually reviewed `General/unknown` models use the `visual_qa`
capability and its `restricted` tier. These decisions are keyed by repository ID.
Other models with an unknown family/task pair still require individual review.

To preview the reviewed family/task rules against the current manifest, run
`python -m scripts.manifest.backfill_regulatory_tier --dry-run`. The report shows
the rule version, counts per tier and the IDs requiring individual review. Omit
`--dry-run` to fill missing declarations and then run
`python -m scripts.manifest.regenerate_surfaces` to refresh the derived catalog.

Generated model cards and evaluation datasheets show the capability, regulatory
tier, exclusions and oversight from the local registry. The effective safeguards
include the requirements of both the model and its capability. Missing tier or
capability metadata produces restricted safeguards and clinician review.
