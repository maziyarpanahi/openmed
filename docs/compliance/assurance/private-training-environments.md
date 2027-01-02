# Private-training environment locks

Site results from a private-training round can only be compared when every
participant trained with the same interpreter, numerical packages, tokenizer,
hardware class, backend runtimes, kernel-determinism settings and starting
model. Drift in any of them can change results without anyone noticing.

`openmed.compliance.assurance.training_environment` records those declarations
in a signed, digest-identified `TrainingEnvironmentLock`. The coordinator signs
the lock for a round. Each site captures its own environment and calls
`verify_training_environment` before it trains; promotion checks the same lock
digest afterwards.

The module is experimental (`private_learning`, GA target 7.0). Its fields and
reason codes may change in a minor release until the feature reaches GA. It is
not a compliance certification and makes no clinical claim.

## Lock shape

`TrainingEnvironmentLock.to_dict()` returns a closed mapping:

| Field | Content |
|---|---|
| `schema_version` | `openmed.compliance.training_environment_lock.v1` |
| `interpreter` | `implementation` (for example `cpython`) and `version` |
| `platform` | `system`, `machine`, `hardware_class` (`cpu`, `cuda`, `mps`, `rocm`, `tpu`, `xpu`) and an optional coarse `accelerator_capability` such as `sm_80` |
| `packages` | PEP 503-normalized distribution names mapped to versions |
| `backends` | Runtime backends such as `cuda` or `cudnn` mapped to versions |
| `kernel_flags` | Booleans for `deterministic_algorithms`, `cudnn_deterministic`, `cudnn_benchmark`, `tf32_matmul` and `tf32_cudnn` |
| `model_digest` | `sha256:` digest of the base model artifact |
| `adapter_digest` | Digest of the adapter the round starts from, or `null` |
| `tokenizer_digest` | Digest of the tokenizer files, or `null` |
| `dependency_lock_digest` | Digest of the resolved dependency lock, or `null` |
| `lock_digest` | Digest of every field above |
| `signature` | `algorithm`, `key_id` and `value`, or `null` |

The lock never records paths, host names, user names, environment variables,
device names, serials or UUIDs. `TrainingEnvironmentLock.from_dict` accepts only
this field set and recomputes the digest, so an edited lock is rejected with
`lock_digest_mismatch`.

`lock.lock_digest` is the value to pass as `env_lock_digest` to
`openmed.core.repro_hash.compute_reproducibility_hash` and the training
provenance helpers, so a checkpoint's reproducibility hash changes whenever its
environment does.

## Building and capturing

```python
from openmed.compliance.assurance.training_environment import (
    HmacEnvironmentLockKey,
    capture_training_environment,
    compute_tokenizer_digest,
)

key = HmacEnvironmentLockKey("coordinator-2026-11", coordinator_secret)
kernel_flags = {
    "deterministic_algorithms": True,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "tf32_matmul": False,
    "tf32_cudnn": False,
}
tokenizer_digest = compute_tokenizer_digest({"tokenizer.json": tokenizer_path})
round_lock = capture_training_environment(
    model_digest=model_digest,
    hardware_class="cuda",
    accelerator_capability="sm_80",
    backends={"cuda": "12.4", "cudnn": "9.1.0"},
    kernel_flags=kernel_flags,
    tokenizer_digest=tokenizer_digest,
    dependency_lock="uv.lock",
    signer=key,
)
stored = round_lock.to_dict()
```

`capture_training_environment` reads only the interpreter implementation and
version, the operating-system family, the machine architecture and installed
distribution versions through `importlib.metadata`. It does not import the
packages it describes, probe devices or make any network call. Hardware class,
backends, kernel flags and digests come from the trainer, which already
configured them. `build_training_environment_lock` takes every declaration
explicitly for tests and coordinators that build locks elsewhere.

Digests reuse the shared reproducibility helpers:
`compute_canonical_payload_hash` from `openmed.core.repro_hash` identifies the
lock, `compute_dependency_lock_digest` from
[reproducible release provenance](../reproducible-release.md) hashes the
dependency lock, and `compute_artifact_hashes` hashes tokenizer files by
path-free identifier, so the same files at different paths give the same
digest.

## Signing

Signatures cover a domain-separated payload built from the lock digest, so
signing never changes `lock_digest`. `HmacEnvironmentLockKey` signs and verifies
with a shared key of at least 32 bytes and never shows the key in `repr` or
output. Production key custody, rotation and revocation plug in through the
`TrainingEnvironmentSigner` and `TrainingEnvironmentSignatureVerifier`
protocols, which signed round evidence (#2875) will implement.

## Verifying before a round

```python
from openmed.compliance.assurance.training_environment import (
    capture_training_environment,
    verify_training_environment,
)

candidate = capture_training_environment(
    model_digest=model_digest,
    hardware_class="cuda",
    accelerator_capability="sm_80",
    backends={"cuda": "12.4", "cudnn": "9.1.0"},
    kernel_flags=kernel_flags,
    tokenizer_digest=tokenizer_digest,
    dependency_lock="uv.lock",
)
result = verify_training_environment(stored, candidate, verifier=key)
result.raise_if_disallowed()
```

The result's `decision` is one of:

- `equivalent`: the canonical lock content is identical.
- `tolerated`: every difference is accepted by the policy.
- `disallowed`: at least one difference is not.

| Difference | Reason code | Default |
|---|---|---|
| Patch release of an unpinned package | `package_patch_changed` | tolerated |
| Extra unpinned package | `package_added` | tolerated |
| Interpreter patch release | `interpreter_patch_changed` | tolerated |
| Pinned package changed, or unpinned minor/major change | `package_version_changed` | disallowed |
| Pinned package added | `package_added` | disallowed |
| Package missing | `package_removed` | disallowed |
| Backend version changed, added or removed | `backend_version_changed`, `backend_added`, `backend_removed` | disallowed |
| Backend patch release, with `backend_patch_drift=True` | `backend_patch_changed` | tolerated |
| Interpreter implementation or minor version | `interpreter_changed` | disallowed |
| Machine architecture or operating system | `platform_changed` | disallowed |
| Hardware class | `hardware_class_changed` | disallowed |
| Accelerator capability | `accelerator_capability_changed` | disallowed |
| Dependency lock digest | `dependency_lock_changed` | disallowed |
| Tokenizer, model or starting adapter | `tokenizer_changed`, `model_digest_changed`, `adapter_digest_changed` | disallowed |
| Any kernel flag | `kernel_flags_changed` | disallowed |
| Candidate does not declare deterministic kernels | `nondeterministic_kernels` | disallowed |
| Unsigned lock, no verifier, or bad signature | `signature_missing`, `signature_unverifiable`, `signature_invalid` | disallowed |
| Malformed, open or edited lock | `invalid_lock`, `schema_version_mismatch`, `lock_digest_mismatch` | disallowed |

Deterministic kernels mean `deterministic_algorithms` is true and none of
`cudnn_benchmark`, `tf32_matmul` or `tf32_cudnn` is true. Versions compare by
their leading `major.minor` release; a version without a minor component never
counts as patch drift.

`TrainingEnvironmentPolicy` changes the defaults: `pinned_packages` (by default
numerical, kernel, quantization and protocol packages such as `torch`,
`transformers`, `tokenizers`, `peft`, `bitsandbytes`, `numpy` and
`cryptography`), `package_patch_drift`, `interpreter_patch_drift`,
`backend_patch_drift`, `tolerate_dependency_lock_change`,
`tolerate_platform_system_change`, `require_deterministic_kernels` and
`require_signature`.

Malformed or tampered locks are reported as `disallowed` rather than raised, so
a site can record why it refused a round. A verifier that raises counts as an
invalid signature.

## Value-free reports

`TrainingEnvironmentVerification.to_dict()` contains the decision, sorted reason
codes, the changes as field name, reason and decision, and the two lock
digests. Field names are fixed lock fields plus package and backend names from
the lock. Versions, digests and other submitted values never appear in a
change, a report or an exception message.

## Focused validation

```bash
.venv/bin/python -m pytest tests/unit/compliance/assurance/test_training_environment.py -q
```
