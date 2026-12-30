# Federated update allowlists

!!! note "Experimental"
    `openmed.training.federated.update_allowlist` is part of experimental
    private learning. It may change in a minor release until general
    availability, targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

The released [update metadata](federated-update-metadata.md) contract checks
what a client *declares* about its update. The allowlist checks what the
client actually *sent*. A compromised or misconfigured client might include
base-model tensors, optimizer state, extra tensors or covert attachments.
Screening quarantines such an update before it can reach aggregation.

```python
from openmed.training.federated.update_allowlist import FederatedUpdateAllowlist

# manifest was verified with verify_round_manifest() against its trusted digest.
allowlist = FederatedUpdateAllowlist.from_manifest(manifest)
screening = allowlist.screen(received_update)  # {name: tensor}
if not screening.accepted:
    quarantine(screening.to_json())  # value-free record; skip aggregation
```

## What is checked

The allowlist is the parameter list of the verified
[round manifest](federated-round-manifests.md)'s update policy. Every entry of
a received update must pass all of these checks:

| Check | Quarantine reason |
| --- | --- |
| At most 4,096 entries in the update | `entry_limit_exceeded` |
| Entry name is a string | `invalid_entry_name` |
| Name is allowlisted | `unexpected_parameter`, or `non_tensor_attachment` for a non-tensor value |
| Value is a tensor view | `non_tensor_attachment` |
| Exact shape | `shape_mismatch` |
| Exact dtype | `dtype_mismatch` |
| Byte size equals elements times the dtype size | `byte_size_mismatch` |
| Every value is finite | `non_finite_values` |
| Reading the tensor does not fail | `unreadable_tensor` |
| Every allowlisted parameter is present | `missing_parameter` |

One failed check quarantines the whole update. The record lists every reason
found, sorted. Dtype sizes are `float16` and `bfloat16` (2 bytes), `float32`
(4) and `float64` (8), the dtypes the update policy accepts.

Tensors are read through the `FederatedTensor` protocol: `shape`, `dtype`
(an update-policy dtype name), `nbytes` and `all_finite()`. The module imports
no numerical library. Adapters for array libraries implement the protocol
outside it. `FederatedDenseTensor` is a standard-library implementation for
small and synthetic updates. The protocol check looks attributes up
statically, so a hostile tensor object cannot run code just by being
inspected. Its getters run only inside the guarded read, and a failure there
reports `unreadable_tensor`.

## Screening record

`FederatedUpdateScreening` holds:

- the manifest digest;
- the `accepted` or `quarantined` decision;
- the sorted reasons;
- `(parameter, reason)` findings for allowlisted parameters;
- the number of unexpected entries;
- the number of parameters that passed.

`to_json()` is byte-stable. The record never contains tensor values,
attachment contents, or the names of unexpected entries, because a malicious
client could choose those names to carry data. Only the coordinator's own
allowlisted parameter names appear.

Signature verification of the round contract is part of signed transfer
(#2837). Build the allowlist only from a manifest whose digest has already
been verified.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_update_allowlist.py -q
```
