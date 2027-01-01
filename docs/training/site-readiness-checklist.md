# Site readiness checklist for offline evaluation

Use this checklist before a hospital or research site joins an offline
evaluation. Each item maps to a current OpenMed interface or documented
behavior.

## Checklist

- [ ] **Supported Python is installed.** OpenMed requires Python 3.11.5 or
      newer (`requires-python = ">=3.11.5"` in `pyproject.toml`). Python 3.11
      through 3.14 are supported.
- [ ] **OpenMed is installed in an isolated environment.**

      ```bash
      python -m venv .venv
      .venv/bin/python -m pip install --upgrade pip
      .venv/bin/python -m pip install --upgrade "openmed[hf]"
      ```

      The `hf` extra provides the local Hugging Face runtime. Add `service`
      only if the site runs the REST service.
- [ ] **Model artifacts are downloaded before the site goes offline.** Point
      `HF_HOME` or `HF_HUB_CACHE` at a persistent location, or pass a local
      model directory as `model_id`. Confirm the required files are present
      before enabling offline mode. See
      [Offline & Air-Gapped Installation](../offline-install.md).
- [ ] **All four offline variables are set.** Set these to `1` in the site
      environment:

      | Variable | Effect |
      | --- | --- |
      | `OPENMED_OFFLINE` | OpenMed local-only mode: blocks outbound network access after model loading. |
      | `HF_HUB_OFFLINE` | Hugging Face Hub reads from the local cache only. |
      | `TRANSFORMERS_OFFLINE` | Transformers avoids remote model resolution. |
      | `HF_DATASETS_OFFLINE` | Datasets avoids remote dataset access. |

      `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, and `HF_DATASETS_OFFLINE` are
      the variables in `HF_OFFLINE_ENV_VARS`.
- [ ] **Diagnostics pass.**

      ```bash
      openmed doctor
      openmed doctor --json
      ```

      Review every `FAIL` check and the remediation `hint` values. The JSON
      form is suitable for a site readiness record. The `unicode_data` check
      reports the Unicode data version for offset reproducibility.
- [ ] **The holdout is committed before submissions are accepted.** Create
      digest-only manifests for `case`, `label`, `template`, and
      `randomization`, then publish the commitment digest:

      ```python
      from openmed.eval.governance import commit_holdout_manifests

      manifests = {
          "case": ("sha256:" + "1" * 64,),
          "label": ("sha256:" + "2" * 64,),
          "template": ("sha256:" + "3" * 64,),
          "randomization": ("sha256:" + "4" * 64,),
      }
      commitment = commit_holdout_manifests("site-eval-2026.01", manifests)
      published_json = commitment.to_json()
      ```

      Keep the private manifests and nonces at the evaluator site. See
      [Sealed Holdout Commitments](../evaluation/holdout-commitments.md) for
      the full flow.
- [ ] **Sealed evaluation command is understood.** A site operator runs a
      signed candidate against a local holdout manifest with
      [`openmed eval sealed`](sealed-evaluation-cli.md). Only the signed
      aggregate result envelope leaves the site boundary.
- [ ] **Disk and memory are sized.**
      - Reserve disk for the Python environment, the Hugging Face cache, and
        any local model directories. Cache location follows `HF_HUB_CACHE`,
        then `HF_HOME/hub`, then the platform default.
      - `openmed doctor` warns when effective memory is below 4 GiB. Between
        4 GiB and 8 GiB it suggests the low-resource profile. Set
        `OPENMED_PROFILE=low_resource` for CPU-only ONNX INT8 inference. See
        [Configuration Profiles](../profiles.md).
      - Close other applications before full de-identification on a
        low-memory host.

## Dataset boundary reminder

Every test fixture, example, and holdout used for the evaluation must be
synthetic or approved for the site. Never place real patient data in an issue,
pull request, or shared fixture.

## Related pages

- [Sealed Holdout Commitments](../evaluation/holdout-commitments.md)
- [Sealed Evaluation CLI](sealed-evaluation-cli.md)
- [Offline & Air-Gapped Installation](../offline-install.md)
- [Configuration Profiles](../profiles.md)
- [Federated Update Metadata](federated-update-metadata.md)
