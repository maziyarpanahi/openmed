# Federated adapter materialization

!!! note "Experimental"
    `openmed.training.federated.adapter_materializer` is part of experimental
    private learning. It may change in a minor release until general
    availability, targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

After a federated round, the coordinator publishes an aggregate adapter and
a promotion decision says whether to accept it. `FederatedAdapterMaterializer`
installs an accepted adapter on one site, against the exact local base model,
so that the site always has a usable model. It writes a new inactive
generation, runs the site's local checks on it, and only then switches the
active generation with one atomic rename. The previous generation is kept for
rollback.

Materializing an adapter installs it on this site only. It does not upload
or register the model, and it does not make the model clinically qualified.
Outputs still require validation by qualified users.

```python
from openmed.training.federated.adapter_materializer import (
    FederatedAdapterMaterializer,
)

from openmed.training.federated.local_trainer import (
    decode_adapter_delta,
    decode_adapter_update,
    encode_adapter_delta,
)

materializer = FederatedAdapterMaterializer(
    root="models/generations",
    base_model_digest=local_base_model_digest,
    reader=decode_adapter_delta,  # reads the safetensors adapter file
    checks=(smoke_test,),  # required local checks, run with the network blocked
)
# An aggregate received in the canonical update encoding becomes the local
# adapter file first.
adapter_bytes = encode_adapter_delta(
    decode_adapter_update(received_update, parameters=parameters)
)
receipt = materializer.apply(
    adapter_bytes,
    manifest=verified_manifest,  # from verify_round_manifest()
    decision=verified_decision,  # a verified PrivateModelPromotionDecision
)
active = materializer.active_generation()  # verified; use active.adapter_path
```

## What must hold before anything is written

1. The decision's `outcome` is `promote`. A `hold` or `reject` fails with
   `decision_not_promoted`.
2. The decision's `candidate_digest` equals the canonical candidate digest of
   the adapter as it will be staged,
   `adapter_candidate_digest(adapter_bytes)` from
   `openmed.training.federated.candidate_digest`, so a stale or reused
   approval cannot activate different bytes (`candidate_digest_mismatch`).
   It is the digest the [publication gate](private-learning-publication.md)
   computes for a checkpoint that holds this adapter as
   `adapter_model.safetensors`, so one promotion decision covers both. A
   plain SHA-256 of the bytes is a different value and is refused.
3. The manifest's base-model digest equals the local base model
   (`base_model_mismatch`).
4. The reader decodes the adapter, and the round's
   [update allowlist](federated-update-allowlists.md) accepts every tensor:
   allowlisted names only, exact shapes and dtypes, matching byte sizes and
   finite values. Otherwise the call fails with `adapter_quarantined`, and
   `error.reasons` lists the quarantine reasons.

The decision is consumed through the `FederatedPromotionDecision` protocol,
whose attribute names match `PrivateModelPromotionDecision`: `decision_id`,
`candidate_digest`, `outcome` and `reason_codes`. Verify the decision and the
manifest before calling `apply()`. This module checks only the outcome, the
candidate digest, the base model and the tensors.

## Generations

Each site keeps its generations for one base model under `root`:

```text
root/
  ACTIVE                        # {"generation_id", "previous_generation_id"}
  generations/<generation_id>/
    adapter_model.safetensors   # the exact accepted bytes, canonical name
    generation.json             # value-free generation record
```

The adapter file name is fixed. The candidate digest covers the staged
adapter file alone (`candidate_digest(active.adapter_path)`), never
`generation.json`, which records it.

The generation identifier is derived from the base-model, round-manifest and
candidate digests. `apply()` writes the adapter and its record into a staging
directory, flushes both to disk and renames the directory into
`generations/`. It then runs every check on the inactive generation. A check
returns failure reason codes (an empty sequence passes) and runs with network
egress blocked. Last, `apply()` writes a new `ACTIVE` pointer to a temporary
file and renames it into place.

- A failed or partial write leaves `ACTIVE` unchanged and removes the staged
  files (`generation_write_failed`). Leftovers from a crash are swept on the
  next call.
- A failed check removes the new generation and leaves `ACTIVE` unchanged
  (`local_check_failed`, with the check's reason codes). The current and
  previous generations are never removed.
- An interrupted activation leaves the previous generation active
  (`activation_failed`). Applying the same adapter again reuses the verified
  generation, reruns the checks and activates it.
- Applying the adapter that is already active returns `already_active` and
  writes nothing.
- A damaged generation is detected by its record and adapter digest
  (`generation_corrupt`). Applying the same accepted adapter again rebuilds
  it.

`rollback()` reactivates the previous generation and keeps the current one
as the new previous. `active_generation()` returns the active generation
after verifying its record and adapter digest.

## Receipts

`apply()` and `rollback()` return a `FederatedMaterializationReceipt`. It
holds the outcome, the active and previous generation identifiers, the
candidate digest, the decision identifier, the base-model and round-manifest
digests, and the number of checks passed. It always records
`clinically_qualified: false` and `uploaded: false`. Receipts and generation
records never contain tensor values or local paths.

Every refusal raises `FederatedAdapterMaterializationError` with a stable
`code` from `FEDERATED_MATERIALIZATION_ERROR_CODES` and leaves the previous
generation active. Reader, check and file-system errors are replaced without
chaining, so their text and paths never reach a log.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_adapter_materializer.py -q
```
