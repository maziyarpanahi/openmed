# Local federated adapter training

!!! note "Experimental"
    `openmed.training.federated.local_trainer` is part of experimental
    private learning. It may change in a minor release until general
    availability, targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

`FederatedLocalAdapterTrainer` runs one site's share of a federated round. It
does not add a new model-training loop. It owns the round contract around
local LoRA-style adapter training: what must be true before the site trains,
what the training backend sees, and what may leave the site. Raw examples,
tokens, per-example gradients, losses, optimizer state, seeds and exact
example counts stay on the site.

```python
from openmed.training.adapters.recipe import (
    LocalTrainingAsset,
    ParameterEfficientAdapterConfig,
)
from openmed.training.federated.local_trainer import (
    FederatedLocalAdapterTrainer,
    FederatedLocalTrainingConfig,
)
from openmed.training.federated.protocol import DEFAULT_FEDERATED_PROTOCOL_PROFILE

trainer = FederatedLocalAdapterTrainer(
    backend=backend,  # a FederatedAdapterTrainingBackend, for example torch
    config=FederatedLocalTrainingConfig(
        base_model=LocalTrainingAsset("base", "models/base"),
        adapter=ParameterEfficientAdapterConfig(
            rank=8, alpha=16, dropout=0.05, target_modules=("query", "value")
        ),
        max_local_examples=5_000,
        max_local_steps=2_000,
        seed=site_seed,  # private; never leaves the site
    ),
    transforms=(clipping, noise),  # hooks for the round's privacy mechanisms
)
result = trainer.train(
    manifest_json,
    expected_manifest_digest=trusted_digest,
    profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    lifecycle=lifecycle,
    now=current_utc_time,
    capabilities=capabilities,
    examples=local_examples,
)
payload = result.update.encode_delta()  # the only tensor bytes that leave
report = result.update.report.to_json()  # value-free description
```

## Checks before training

The trainer reads no example until every check passes:

1. The [round manifest](federated-round-manifests.md) matches the trusted
   digest and the [protocol profile](federated-protocol-profile.md), and
   `check_round_executable()` confirms the round is `collecting` inside its
   update-submission window. The caller supplies the time; the trainer never
   reads a clock.
2. The [capability envelope](federated-client-capabilities.md) supports the
   profile, lists the backend kind and the round's adapter format, can run
   deterministic kernels (unless `require_deterministic_kernels=False`), and
   the round meets the site's privacy limits: a minimum group size at least
   the site's, clipping and noise when the site requires them, and an epsilon
   and delta no larger than the site accepts.
3. One update transform is supplied for each privacy mechanism the round
   uses, and none for a mechanism it does not use.
4. The local example count is between 1 and `max_local_examples`, its
   [example-count band](federated-client-capabilities.md) is at least the
   cohort minimum, and the planned steps (epochs times batches) are at most
   `max_local_steps`.

## Training

The plan the backend receives binds the manifest digest, the base-model
digest, the parameter allowlist, the LoRA shape, and an
`AdapterTrainingSchedule` built from the manifest's epochs, batch size and
learning rate. The schedule's seed is derived from the private site seed and
the manifest digest, so the same inputs give the same run, and every round
gets a different order. The trainer orders examples with a keyed hash, which
does not depend on the Python version, and issues every step itself.

The trainer blocks network egress for the whole session with
`block_network_egress()` from `openmed.training.recipe`. A backend must load
artifacts that are already present locally; a backend that tries to download
one fails with `network_egress_attempted`. The session must report the digest
of the base model it loaded, and a different model fails with
`model_digest_mismatch` before any step. A non-finite step loss aborts with
`non_finite_loss`; losses are otherwise discarded.

## What leaves the site

`result.update` is a `FederatedLocalAdapterUpdate`:

- `delta`: one `FederatedAdapterTensor` per allowlisted parameter, with the
  exact shape and dtype of the round's update policy and only finite values.
  An extra entry (for example a base-model tensor, optimizer state or
  per-example gradients), a missing parameter, a wrong shape or dtype, or a
  non-tensor attachment fails closed.
- `report`: a `FederatedLocalUpdateReport` with the manifest and capability
  digests, the backend kind, the applied privacy mechanisms, the banded
  example count, and the released [update metadata](federated-update-metadata.md),
  whose `update_digest` is the SHA-256 of `encode_delta()`.

`result.local_steps` and `result.example_count` are for local records only.

`encode_adapter_delta()` writes the canonical safetensors layout: an 8-byte
little-endian header length, a compact JSON header with sorted keys padded to
eight bytes, then the tensor bytes in name order. `decode_adapter_delta()`
reads it back and requires it to match a trusted parameter allowlist exactly.
`FederatedAdapterTensor` exposes `shape`, `dtype`, `nbytes` and
`all_finite()`, so allowlist screening reads it without a numerical library.

## Hook points

| Protocol | Implemented by |
| --- | --- |
| `FederatedAdapterTrainingBackend` / `FederatedAdapterTrainingSession` | A framework backend, for example torch with PEFT from the `hf` extra, imported lazily by the backend itself. This module imports no framework. |
| `FederatedUpdateTransform` | L2 update clipping (#2825) and Gaussian differential-privacy noise (#2826, #3686). Transforms run clipping first and their output is re-validated. The transform context never includes the training seed, so noise must come from a secure random source. |

The trainer marks the update `clipped` only when a clipping transform ran.

## Errors

Every refusal raises `FederatedLocalTrainingError` with a stable `code` from
`FEDERATED_LOCAL_TRAINER_ERROR_CODES`. Manifest and capability rejections keep
`FederatedRoundManifestError` and `FederatedCapabilityError`. Backend and hook
failures are replaced by `backend_failed` or `update_transform_failed` with no
chained exception, so text from an example cannot reach a log through an
error message or traceback.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_local_trainer.py -q
```
