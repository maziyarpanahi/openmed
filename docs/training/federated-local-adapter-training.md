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
payload = result.update.encode_delta()  # the only tensor bytes that leave (OMFU)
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
   uses, and none for a mechanism it does not use. Gaussian noise that a
   later stage adds is declared with `noise_placement` instead of a hook
   (see [Noise added after training](#noise-added-after-training)).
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
  digests, the backend kind, the privacy mechanisms the trainer applied and
  those it left to a later stage (`deferred_mechanisms`), the banded example
  count, and the released [update metadata](federated-update-metadata.md),
  whose `update_digest` is the canonical update digest of `encode_delta()`.

`result.local_steps` and `result.example_count` are for local records only.

`encode_delta()` returns the update in the canonical
[update encoding](federated-update-metadata.md#canonical-update-encoding-and-digest-binding) of
`openmed.training.federated_update_encoding` (`OMFU` version 1: no metadata,
no padding, entries in name order), the same bytes `encode_adapter_update()`
writes. `update_digest` is that module's domain-separated digest of those
bytes (`adapter_update_digest()`), so a coordinator binds the declaration to
the payload with `admit_federated_update()` before aggregation.
`decode_adapter_update()` reads received update bytes and requires them to
match a trusted parameter allowlist exactly; any other layout is refused.

`encode_adapter_delta()` writes the same tensors as a local safetensors
adapter file, the file a site stores and loads (for example the
`adapter_model.safetensors` that
[adapter materialization](federated-adapter-materialization.md) stages): an
8-byte little-endian header length, a compact JSON header with sorted keys
padded to eight bytes, then the tensor bytes in name order.
`decode_adapter_delta()` reads it back against the allowlist. This file never
defines `update_digest`. `FederatedAdapterTensor` exposes `shape`, `dtype`,
`nbytes` and `all_finite()`, so allowlist screening reads it without a
numerical library.

## Hook points

| Protocol | Implemented by |
| --- | --- |
| `FederatedAdapterTrainingBackend` / `FederatedAdapterTrainingSession` | A framework backend, for example torch with PEFT from the `hf` extra, imported lazily by the backend itself. This module imports no framework. |
| `FederatedUpdateTransform` | L2 update clipping (#2825) and Gaussian differential-privacy noise (#2826, #3686). Transforms run clipping first and their output is re-validated. The transform context never includes the training seed, so noise must come from a secure random source. |
| `FederatedResumableTrainingSession`, `FederatedCheckpointCipher`, `FederatedCheckpointStore`, `FederatedPrivacyAccountant` | Resumable sessions, the site's key provider and local storage, and the privacy accountant (#2826), as described under [Resuming interrupted training](#resuming-interrupted-training). |

The trainer marks the update `clipped` only when a clipping transform ran.

## Noise added after training

A `GAUSSIAN_DP_NOISE` transform adds noise to the float delta on the site.
With the [federated DP mechanism](federated-dp-mechanism.md) (#3686) the noise
is added elsewhere: by the coordinator to the aggregate (central), or by the
site as an exact discrete Gaussian share on the fixed-point encoded update,
after the trainer returns (distributed). Declare that placement instead of
registering a hook:

```python
from openmed.training.federated.mechanism_compatibility import FederatedDpPlacement

trainer = FederatedLocalAdapterTrainer(
    backend=backend,
    config=config,
    transforms=(clipping,),                        # no noise hook
    noise_placement=FederatedDpPlacement.DISTRIBUTED,
)
```

The round must declare noise (`noise_placement_mismatch` otherwise), a noise
transform is refused so the noise is never added twice
(`unexpected_update_transform`), and `none` is not a placement
(`invalid_config`). The report lists `gaussian_dp_noise` under
`deferred_mechanisms` and never under `applied_mechanisms`, so it does not
claim noise the trainer did not add. A checkpointed attempt still treats the
release as noised and charges the privacy accountant, because the stage after
it noises every release.

## Resuming interrupted training

Pass a `FederatedTrainingCheckpointer` from
`openmed.training.federated.local_checkpoint` to resume an interrupted
attempt instead of starting over. The backend's sessions must then implement
`FederatedResumableTrainingSession`: `completed_steps`,
`export_private_state()` and `restore_private_state()`.

```python
from openmed.training.federated.local_checkpoint import (
    AesGcmCheckpointCipher,
    FederatedTrainingCheckpointer,
    LocalDirectoryCheckpointStore,
)

checkpointer = FederatedTrainingCheckpointer(
    store=LocalDirectoryCheckpointStore("state/federated"),
    cipher=AesGcmCheckpointCipher(key_from_site_keystore),
    data_policy_digest=training_use_policy_digest,
    dataset_digest=local_dataset_snapshot_digest,
    accountant=privacy_accountant,  # required when the round adds noise
    checkpoint_every_steps=50,
)
trainer = FederatedLocalAdapterTrainer(
    backend=backend, config=config, transforms=(clipping, noise),
    checkpointer=checkpointer,
)
result = trainer.train(...)  # resumes a compatible checkpoint if one exists
submit(result.update)
checkpointer.discard()  # after the update has been submitted
```

The trainer saves after every `checkpoint_every_steps` steps and before each
release. A checkpoint is a digest-only header and a sealed body:

- The header binds the base model, round manifest, training-use policy, local
  dataset snapshot, optimizer and training plan (optimizer settings, LoRA
  shape, backend kind, parameter allowlist, schedule, example count and step
  count) and the accountant identity. The cipher authenticates it.
- The sealed body holds a random attempt reference, a keyed commitment to the
  private seed, the phase, the completed steps, the release index and the
  backend's opaque state. It never holds example text or noise randomness.

A checkpoint that differs in any bound identity is refused before a session
opens, with `checkpoint_model_mismatch`, `checkpoint_round_mismatch`,
`checkpoint_policy_mismatch`, `checkpoint_dataset_mismatch`,
`checkpoint_optimizer_mismatch`, `checkpoint_accountant_mismatch` or
`checkpoint_seed_mismatch`. A damaged or wrongly keyed checkpoint fails with
`checkpoint_unreadable`. The checkpoint stays in place; discard it
deliberately to start a fresh attempt. After a restore, the session must
report the checkpoint's completed steps, and at the end the planned steps,
or training fails with `checkpoint_step_mismatch`. Only the remaining steps
run, in the same order as an uninterrupted run, so the outbound update is the
same.

### Releases and privacy expenditure

Before update transforms run, the trainer checkpoints the release as pending
and, for a noised round, charges the `FederatedPrivacyAccountant`
(`charge_release`, idempotent per attempt and release index; the Renyi
accountant of #2826 supplies the real one). Noise is drawn only after the
charge succeeds, and a refused charge fails with `privacy_charge_refused`.

A resumed attempt that finds a pending noised release cannot know whether
that update left the site. With the default
`FederatedUnknownExpenditurePolicy.ABORT` it fails with
`privacy_expenditure_unknown` before training. With `ACCOUNT_CONSERVATIVELY`
it charges the pending release again, then releases under the next
`release_index` (passed to transforms in the context) with fresh noise.
Noise randomness is never checkpointed or derived from the seed, so a retry
cannot reuse it. A noiseless round simply releases the same update again.

`AesGcmCheckpointCipher` uses AES-GCM from `cryptography`, imported on first
use, with a fresh nonce for every seal. `LocalDirectoryCheckpointStore`
writes owner-only files through a temporary file and an atomic rename. Both
can be replaced by any object that implements `FederatedCheckpointCipher` or
`FederatedCheckpointStore`, for example one backed by a platform keystore.

## Errors

Every refusal raises `FederatedLocalTrainingError` with a stable `code` from
`FEDERATED_LOCAL_TRAINER_ERROR_CODES`. Manifest and capability rejections keep
`FederatedRoundManifestError` and `FederatedCapabilityError`. Backend and hook
failures are replaced by `backend_failed` or `update_transform_failed` with no
chained exception, so text from an example cannot reach a log through an
error message or traceback.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_local_trainer.py tests/unit/training/federated/test_local_checkpoint.py -q
```
