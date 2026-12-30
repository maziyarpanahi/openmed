"""Signed, reproducible environment locks for private-training rounds.

Site results are only comparable when every participant trains with the same
interpreter, numerical packages, tokenizer, hardware class, backend runtimes,
kernel-determinism settings and starting model. A
:class:`TrainingEnvironmentLock` records those declarations as a closed,
digest-identified document. The coordinator signs the lock for a round; each
site captures its own environment and calls
:func:`verify_training_environment` before it trains, and promotion checks the
same digest afterwards.

Verification sorts every difference into one of three outcomes:

* ``equivalent``: the canonical lock content is identical;
* ``tolerated``: only changes the policy accepts, such as a patch release of
  an unpinned package, an extra package or a patch-level interpreter update;
* ``disallowed``: anything else, including a pinned package, tokenizer,
  model, adapter, backend, hardware-class or kernel-flag change, a missing or
  invalid signature, or a tampered lock.

The lock never records paths, host names, user names, environment variables,
device serials or other site-identifying values. Verification reports carry
field names and reason codes only, never versions or digests. Capture reads
installed distribution metadata through :mod:`importlib.metadata`; it does not
import the packages it describes and performs no network call.

Digests reuse the shared reproducibility helpers:
:func:`openmed.core.repro_hash.compute_canonical_payload_hash` identifies the
lock, :func:`openmed.compliance.reproducible_release.compute_dependency_lock_digest`
hashes a dependency lock file, and
:func:`openmed.compliance.reproducible_release.compute_artifact_hashes` hashes
tokenizer files. ``lock.lock_digest`` is the value to pass as
``env_lock_digest`` to :func:`openmed.core.repro_hash.compute_reproducibility_hash`.
"""

from __future__ import annotations

import hmac
import platform
import re
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from importlib import metadata
from os import PathLike
from types import MappingProxyType
from typing import Any, Final, Protocol, runtime_checkable

from openmed.compliance.reproducible_release import (
    ReleaseProvenanceError,
    compute_artifact_hashes,
    compute_dependency_lock_digest,
)
from openmed.core.errors import LegacyRootedError
from openmed.core.repro_hash import compute_canonical_payload_hash

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

TRAINING_ENVIRONMENT_LOCK_SCHEMA_VERSION: Final = (
    "openmed.compliance.training_environment_lock.v1"
)
TRAINING_ENVIRONMENT_VERIFICATION_SCHEMA_VERSION: Final = (
    "openmed.compliance.training_environment_verification.v1"
)
HMAC_SHA256: Final = "hmac-sha256"

HARDWARE_CLASSES: Final = ("cpu", "cuda", "mps", "rocm", "tpu", "xpu")
"""Closed hardware-class vocabulary; no device model, serial or UUID."""

DETERMINISTIC_KERNEL_FLAGS: Final = (
    "cudnn_benchmark",
    "cudnn_deterministic",
    "deterministic_algorithms",
    "tf32_cudnn",
    "tf32_matmul",
)
"""Kernel-determinism declarations a lock may carry, all booleans."""

_NONDETERMINISTIC_WHEN_TRUE: Final = frozenset(
    {"cudnn_benchmark", "tf32_cudnn", "tf32_matmul"}
)

DEFAULT_PINNED_PACKAGES: Final = frozenset(
    {
        "accelerate",
        "autoawq",
        "bitsandbytes",
        "cryptography",
        "flash-attn",
        "flwr",
        "mlx",
        "numpy",
        "onnxruntime",
        "openmed",
        "opacus",
        "optimum",
        "peft",
        "safetensors",
        "tokenizers",
        "torch",
        "transformers",
        "triton",
        "xformers",
    }
)
"""Numerical, kernel, quantization and protocol packages pinned exactly."""

_LOCK_DOMAIN: Final = b"openmed.compliance.training_environment_lock.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_PACKAGE: Final = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
_NAME: Final = re.compile(r"[a-z][a-z0-9_]{0,31}\Z")
_VERSION: Final = re.compile(r"[0-9][0-9A-Za-z.+!_-]{0,63}\Z")
_RELEASE: Final = re.compile(r"([0-9]+)(?:\.([0-9]+))?")
_TOKEN: Final = re.compile(r"[a-z0-9][a-z0-9_.-]{0,31}\Z")
_KEY_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}\Z")
_HEX_SIGNATURE: Final = re.compile(r"[0-9a-f]{64}\Z")
_MACHINE_ALIASES: Final = MappingProxyType(
    {"aarch64": "arm64", "amd64": "x86_64", "x64": "x86_64"}
)
_LOCK_FIELDS: Final = frozenset(
    {
        "adapter_digest",
        "backends",
        "dependency_lock_digest",
        "interpreter",
        "kernel_flags",
        "lock_digest",
        "model_digest",
        "packages",
        "platform",
        "schema_version",
        "signature",
        "tokenizer_digest",
    }
)
_INTERPRETER_FIELDS: Final = frozenset({"implementation", "version"})
_PLATFORM_FIELDS: Final = frozenset(
    {"accelerator_capability", "hardware_class", "machine", "system"}
)
_SIGNATURE_FIELDS: Final = frozenset({"algorithm", "key_id", "value"})
_MAX_PACKAGES: Final = 512
_MAX_BACKENDS: Final = 32


class EnvironmentDecision(str, Enum):
    """Outcome of comparing a candidate environment with a round's lock."""

    EQUIVALENT = "equivalent"
    TOLERATED = "tolerated"
    DISALLOWED = "disallowed"


class EnvironmentReason(str, Enum):
    """Closed reason codes reported for environment differences."""

    INVALID_LOCK = "invalid_lock"
    LOCK_DIGEST_MISMATCH = "lock_digest_mismatch"
    SCHEMA_VERSION_MISMATCH = "schema_version_mismatch"
    SIGNATURE_MISSING = "signature_missing"
    SIGNATURE_INVALID = "signature_invalid"
    SIGNATURE_UNVERIFIABLE = "signature_unverifiable"
    INTERPRETER_CHANGED = "interpreter_changed"
    INTERPRETER_PATCH_CHANGED = "interpreter_patch_changed"
    PLATFORM_CHANGED = "platform_changed"
    HARDWARE_CLASS_CHANGED = "hardware_class_changed"
    ACCELERATOR_CAPABILITY_CHANGED = "accelerator_capability_changed"
    PACKAGE_VERSION_CHANGED = "package_version_changed"
    PACKAGE_PATCH_CHANGED = "package_patch_changed"
    PACKAGE_REMOVED = "package_removed"
    PACKAGE_ADDED = "package_added"
    BACKEND_VERSION_CHANGED = "backend_version_changed"
    BACKEND_PATCH_CHANGED = "backend_patch_changed"
    BACKEND_REMOVED = "backend_removed"
    BACKEND_ADDED = "backend_added"
    DEPENDENCY_LOCK_CHANGED = "dependency_lock_changed"
    TOKENIZER_CHANGED = "tokenizer_changed"
    MODEL_DIGEST_CHANGED = "model_digest_changed"
    ADAPTER_DIGEST_CHANGED = "adapter_digest_changed"
    KERNEL_FLAGS_CHANGED = "kernel_flags_changed"
    NONDETERMINISTIC_KERNELS = "nondeterministic_kernels"


class TrainingEnvironmentLockError(ValueError, LegacyRootedError):
    """Raised with a closed reason code for an invalid or tampered lock.

    Attributes:
        code: The reason code. The message is derived from the code only and
            never carries a submitted value.
    """

    def __init__(self, code: EnvironmentReason) -> None:
        self.code = code
        super().__init__(f"training environment lock rejected: {code.value}")


class TrainingEnvironmentDisallowedError(ValueError, LegacyRootedError):
    """Raised by :meth:`TrainingEnvironmentVerification.raise_if_disallowed`."""


@dataclass(frozen=True, slots=True)
class TrainingEnvironmentSignature:
    """A detached signature over a lock digest.

    Attributes:
        algorithm: Signature algorithm identifier, for example ``hmac-sha256``.
        key_id: Public identifier of the signing key.
        value: Lowercase hexadecimal signature value.
    """

    algorithm: str
    key_id: str
    value: str

    def __post_init__(self) -> None:
        if (
            type(self.algorithm) is not str
            or _TOKEN.fullmatch(self.algorithm) is None
            or type(self.key_id) is not str
            or _KEY_ID.fullmatch(self.key_id) is None
            or type(self.value) is not str
            or re.fullmatch(r"[0-9a-f]{16,1024}", self.value) is None
        ):
            raise TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK)

    def to_dict(self) -> dict[str, str]:
        """Return the signature as a fresh mapping."""
        return {"algorithm": self.algorithm, "key_id": self.key_id, "value": self.value}


@runtime_checkable
class TrainingEnvironmentSigner(Protocol):
    """Signs domain-separated lock payloads with coordinator-held keys.

    Signed round evidence and key custody (#2875) supply production signers;
    :class:`HmacEnvironmentLockKey` covers shared-key and air-gapped use.
    """

    def sign(self, payload: bytes) -> TrainingEnvironmentSignature:
        """Return a detached signature over ``payload``."""
        ...


@runtime_checkable
class TrainingEnvironmentSignatureVerifier(Protocol):
    """Verifies detached lock signatures against trusted, unrevoked keys."""

    def verify(self, payload: bytes, signature: TrainingEnvironmentSignature) -> bool:
        """Return whether ``signature`` is valid for ``payload``."""
        ...


@dataclass(frozen=True, slots=True)
class HmacEnvironmentLockKey:
    """A shared HMAC-SHA256 key that both signs and verifies locks.

    Args:
        key_id: Public key identifier recorded in signatures.
        secret: At least 32 bytes of key material. It is never included in
            ``repr`` or any serialized output.
    """

    key_id: str
    secret: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.key_id) is not str or _KEY_ID.fullmatch(self.key_id) is None:
            raise ValueError("invalid environment lock key identifier")
        if type(self.secret) is not bytes or len(self.secret) < 32:
            raise ValueError("environment lock key must be at least 32 bytes")

    def sign(self, payload: bytes) -> TrainingEnvironmentSignature:
        """Return the HMAC-SHA256 signature of ``payload``."""
        return TrainingEnvironmentSignature(
            algorithm=HMAC_SHA256,
            key_id=self.key_id,
            value=hmac.new(self.secret, payload, "sha256").hexdigest(),
        )

    def verify(self, payload: bytes, signature: TrainingEnvironmentSignature) -> bool:
        """Return whether ``signature`` came from this key over ``payload``."""
        if (
            not isinstance(signature, TrainingEnvironmentSignature)
            or signature.algorithm != HMAC_SHA256
            or signature.key_id != self.key_id
            or _HEX_SIGNATURE.fullmatch(signature.value) is None
        ):
            return False
        expected = hmac.new(self.secret, payload, "sha256").hexdigest()
        return hmac.compare_digest(expected, signature.value)


@dataclass(frozen=True, slots=True)
class TrainingEnvironmentLock:
    """A closed, digest-identified training environment declaration.

    Build locks with :func:`build_training_environment_lock` or
    :func:`capture_training_environment`; parse stored locks with
    :meth:`from_dict`.

    Attributes:
        interpreter: ``implementation`` and ``version`` of the interpreter.
        platform: ``system``, ``machine``, ``hardware_class`` and an optional
            coarse ``accelerator_capability`` such as ``sm_80``.
        packages: Normalized distribution names mapped to versions.
        backends: Runtime backends, such as ``cuda`` or ``cudnn``, mapped to
            versions.
        kernel_flags: Kernel-determinism declarations from
            :data:`DETERMINISTIC_KERNEL_FLAGS`.
        model_digest: Digest of the base model artifact.
        adapter_digest: Digest of the adapter the round starts from, if any.
        tokenizer_digest: Digest of the tokenizer files, if any.
        dependency_lock_digest: Digest of the resolved dependency lock, if any.
        signature: Detached signature over the lock digest, if signed.
        schema_version: Lock schema identifier.
    """

    interpreter: Mapping[str, str]
    platform: Mapping[str, str | None]
    packages: Mapping[str, str]
    backends: Mapping[str, str]
    kernel_flags: Mapping[str, bool]
    model_digest: str
    adapter_digest: str | None = None
    tokenizer_digest: str | None = None
    dependency_lock_digest: str | None = None
    signature: TrainingEnvironmentSignature | None = None
    schema_version: str = TRAINING_ENVIRONMENT_LOCK_SCHEMA_VERSION

    def __post_init__(self) -> None:
        set_field = object.__setattr__
        set_field(self, "interpreter", _check_interpreter(self.interpreter))
        set_field(self, "platform", _check_platform(self.platform))
        set_field(self, "packages", _check_versions(self.packages, package=True))
        set_field(self, "backends", _check_versions(self.backends, package=False))
        set_field(self, "kernel_flags", _check_kernel_flags(self.kernel_flags))
        _require_digest(self.model_digest)
        for value in (
            self.adapter_digest,
            self.tokenizer_digest,
            self.dependency_lock_digest,
        ):
            if value is not None:
                _require_digest(value)
        if self.signature is not None and not isinstance(
            self.signature, TrainingEnvironmentSignature
        ):
            raise TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK)
        if self.schema_version != TRAINING_ENVIRONMENT_LOCK_SCHEMA_VERSION:
            raise TrainingEnvironmentLockError(
                EnvironmentReason.SCHEMA_VERSION_MISMATCH
            )

    @property
    def lock_digest(self) -> str:
        """Return the ``sha256:`` digest of the lock content, signature excluded.

        Use it as ``env_lock_digest`` in training provenance.
        """

        return compute_canonical_payload_hash(
            {"kind": "openmed.training_environment_lock", **self._content()}
        )

    @property
    def signing_payload(self) -> bytes:
        """Return the domain-separated bytes a signer signs."""
        return _LOCK_DOMAIN + self.lock_digest.encode("ascii")

    @property
    def deterministic(self) -> bool:
        """Return whether the kernel flags declare deterministic execution."""
        flags = self.kernel_flags
        return flags.get("deterministic_algorithms") is True and not any(
            flags.get(name) is True for name in _NONDETERMINISTIC_WHEN_TRUE
        )

    def signed(self, signer: TrainingEnvironmentSigner) -> TrainingEnvironmentLock:
        """Return a copy of this lock signed by ``signer``.

        Raises:
            TrainingEnvironmentLockError: If the signer does not return a
                :class:`TrainingEnvironmentSignature`.
        """

        signature = signer.sign(self.signing_payload)
        if not isinstance(signature, TrainingEnvironmentSignature):
            raise TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK)
        return replace(self, signature=signature)

    def to_dict(self) -> dict[str, Any]:
        """Return the lock with its digest and signature as a fresh mapping."""
        payload = self._content()
        payload["lock_digest"] = self.lock_digest
        payload["signature"] = (
            None if self.signature is None else self.signature.to_dict()
        )
        return payload

    @classmethod
    def from_dict(cls, payload: Any) -> TrainingEnvironmentLock:
        """Parse a stored lock and check its recorded digest.

        Raises:
            TrainingEnvironmentLockError: ``invalid_lock`` for a malformed or
                open field set, ``schema_version_mismatch`` for another schema,
                and ``lock_digest_mismatch`` when the content was altered.
        """

        if not isinstance(payload, Mapping) or set(payload) != _LOCK_FIELDS:
            raise TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK)
        if payload["schema_version"] != TRAINING_ENVIRONMENT_LOCK_SCHEMA_VERSION:
            raise TrainingEnvironmentLockError(
                EnvironmentReason.SCHEMA_VERSION_MISMATCH
            )
        signature = payload["signature"]
        if signature is not None:
            if not isinstance(signature, Mapping) or set(signature) != (
                _SIGNATURE_FIELDS
            ):
                raise TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK)
            signature = TrainingEnvironmentSignature(
                algorithm=signature["algorithm"],
                key_id=signature["key_id"],
                value=signature["value"],
            )
        try:
            lock = cls(
                interpreter=payload["interpreter"],
                platform=payload["platform"],
                packages=payload["packages"],
                backends=payload["backends"],
                kernel_flags=payload["kernel_flags"],
                model_digest=payload["model_digest"],
                adapter_digest=payload["adapter_digest"],
                tokenizer_digest=payload["tokenizer_digest"],
                dependency_lock_digest=payload["dependency_lock_digest"],
                signature=signature,
            )
        except (TypeError, ValueError) as error:
            if isinstance(error, TrainingEnvironmentLockError):
                raise
            raise TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK) from None
        recorded = payload["lock_digest"]
        if type(recorded) is not str or not hmac.compare_digest(
            recorded, lock.lock_digest
        ):
            raise TrainingEnvironmentLockError(EnvironmentReason.LOCK_DIGEST_MISMATCH)
        return lock

    def _content(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "interpreter": dict(self.interpreter),
            "platform": dict(self.platform),
            "packages": dict(self.packages),
            "backends": dict(self.backends),
            "kernel_flags": dict(self.kernel_flags),
            "model_digest": self.model_digest,
            "adapter_digest": self.adapter_digest,
            "tokenizer_digest": self.tokenizer_digest,
            "dependency_lock_digest": self.dependency_lock_digest,
        }


@dataclass(frozen=True, slots=True)
class TrainingEnvironmentPolicy:
    """Which environment differences a round tolerates.

    Args:
        pinned_packages: Distribution names that must match exactly. Any other
            package may change at patch level when ``package_patch_drift``.
        package_patch_drift: Tolerate patch releases of unpinned packages.
        interpreter_patch_drift: Tolerate patch releases of the interpreter.
        backend_patch_drift: Tolerate patch releases of backend runtimes.
        tolerate_dependency_lock_change: Tolerate a different dependency lock
            digest when every declared package still satisfies the policy.
        tolerate_platform_system_change: Tolerate a different operating system
            on the same machine architecture and hardware class.
        require_deterministic_kernels: Disallow a candidate whose kernel flags
            do not declare deterministic execution.
        require_signature: Disallow an unsigned lock, or a signed lock when no
            verifier is supplied.
    """

    pinned_packages: frozenset[str] = DEFAULT_PINNED_PACKAGES
    package_patch_drift: bool = True
    interpreter_patch_drift: bool = True
    backend_patch_drift: bool = False
    tolerate_dependency_lock_change: bool = False
    tolerate_platform_system_change: bool = False
    require_deterministic_kernels: bool = True
    require_signature: bool = True

    def __post_init__(self) -> None:
        pinned = frozenset(_normalise_package(name) for name in self.pinned_packages)
        object.__setattr__(self, "pinned_packages", pinned)
        for name in (
            "package_patch_drift",
            "interpreter_patch_drift",
            "backend_patch_drift",
            "tolerate_dependency_lock_change",
            "tolerate_platform_system_change",
            "require_deterministic_kernels",
            "require_signature",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError("invalid training environment policy")


@dataclass(frozen=True, slots=True)
class EnvironmentChange:
    """One value-free difference between a lock and a candidate.

    Attributes:
        field: Dotted field name, such as ``packages.torch`` or
            ``platform.hardware_class``. Package and backend names come from
            the lock; versions and digests are never included.
        reason: Closed reason code.
        decision: ``tolerated`` or ``disallowed``.
    """

    field: str
    reason: EnvironmentReason
    decision: EnvironmentDecision

    def to_dict(self) -> dict[str, str]:
        """Return the change as a fresh mapping."""
        return {
            "field": self.field,
            "reason": self.reason.value,
            "decision": self.decision.value,
        }


@dataclass(frozen=True, slots=True)
class TrainingEnvironmentVerification:
    """The value-free result of checking a candidate against a round's lock.

    Attributes:
        decision: The worst outcome across all changes.
        changes: Sorted differences; empty when equivalent.
        expected_lock_digest: Digest of the round's lock, or ``None`` when it
            could not be parsed.
        candidate_lock_digest: Digest of the candidate, or ``None`` when it
            could not be parsed.
        schema_version: Report schema identifier.
    """

    decision: EnvironmentDecision
    changes: tuple[EnvironmentChange, ...]
    expected_lock_digest: str | None
    candidate_lock_digest: str | None
    schema_version: str = TRAINING_ENVIRONMENT_VERIFICATION_SCHEMA_VERSION

    @property
    def allowed(self) -> bool:
        """Return whether the candidate may train in this round."""
        return self.decision is not EnvironmentDecision.DISALLOWED

    @property
    def reason_codes(self) -> tuple[str, ...]:
        """Return the sorted distinct reason codes."""
        return tuple(sorted({change.reason.value for change in self.changes}))

    def raise_if_disallowed(self) -> None:
        """Raise with reason codes only when the candidate is disallowed."""
        if not self.allowed:
            raise TrainingEnvironmentDisallowedError(
                "training environment disallowed: " + ", ".join(self.reason_codes)
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a fresh JSON-compatible mapping."""
        return {
            "schema_version": self.schema_version,
            "decision": self.decision.value,
            "allowed": self.allowed,
            "reason_codes": list(self.reason_codes),
            "changes": [change.to_dict() for change in self.changes],
            "expected_lock_digest": self.expected_lock_digest,
            "candidate_lock_digest": self.candidate_lock_digest,
        }


def build_training_environment_lock(
    *,
    interpreter: Mapping[str, str],
    platform: Mapping[str, str | None],
    packages: Mapping[str, str],
    model_digest: str,
    backends: Mapping[str, str] | None = None,
    kernel_flags: Mapping[str, bool] | None = None,
    adapter_digest: str | None = None,
    tokenizer_digest: str | None = None,
    dependency_lock_digest: str | None = None,
    dependency_lock: bytes | str | PathLike[str] | None = None,
    signer: TrainingEnvironmentSigner | None = None,
) -> TrainingEnvironmentLock:
    """Build a lock from explicit declarations, optionally signing it.

    Args:
        interpreter: ``implementation`` and ``version``.
        platform: ``system``, ``machine``, ``hardware_class`` and optional
            ``accelerator_capability``.
        packages: Distribution names mapped to versions; names are normalized
            as in PEP 503.
        model_digest: ``sha256:`` digest of the base model artifact.
        backends: Backend runtime names mapped to versions.
        kernel_flags: Kernel-determinism declarations.
        adapter_digest: Digest of the starting adapter, if any.
        tokenizer_digest: Digest from :func:`compute_tokenizer_digest`.
        dependency_lock_digest: Digest of the dependency lock, if known.
        dependency_lock: Local lock bytes or path to hash instead.
        signer: Optional signer; the returned lock carries its signature.

    Returns:
        A validated lock.

    Raises:
        TrainingEnvironmentLockError: If a declaration is malformed.
    """

    if dependency_lock is not None:
        if dependency_lock_digest is not None:
            raise TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK)
        try:
            dependency_lock_digest = compute_dependency_lock_digest(dependency_lock)
        except ReleaseProvenanceError:
            raise TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK) from None
    lock = TrainingEnvironmentLock(
        interpreter=interpreter,
        platform=platform,
        packages=packages,
        backends={} if backends is None else backends,
        kernel_flags={} if kernel_flags is None else kernel_flags,
        model_digest=model_digest,
        adapter_digest=adapter_digest,
        tokenizer_digest=tokenizer_digest,
        dependency_lock_digest=dependency_lock_digest,
    )
    return lock if signer is None else lock.signed(signer)


def capture_training_environment(
    *,
    model_digest: str,
    hardware_class: str = "cpu",
    accelerator_capability: str | None = None,
    packages: Iterable[str] = DEFAULT_PINNED_PACKAGES,
    backends: Mapping[str, str] | None = None,
    kernel_flags: Mapping[str, bool] | None = None,
    adapter_digest: str | None = None,
    tokenizer_digest: str | None = None,
    dependency_lock: bytes | str | PathLike[str] | None = None,
    signer: TrainingEnvironmentSigner | None = None,
) -> TrainingEnvironmentLock:
    """Capture the running interpreter, platform and installed package versions.

    Only the interpreter implementation and version, the operating-system
    family, the machine architecture and installed distribution versions are
    read. Packages are looked up with :func:`importlib.metadata.version`
    without importing them; packages that are not installed are omitted.
    Hardware class, backends, kernel flags and digests come from the caller,
    which already configured them, so capture never imports a training
    framework or probes devices.

    Args:
        model_digest: ``sha256:`` digest of the base model artifact.
        hardware_class: One of :data:`HARDWARE_CLASSES`.
        accelerator_capability: Optional coarse capability, such as ``sm_80``.
        packages: Distribution names to record.
        backends: Backend runtime names mapped to versions.
        kernel_flags: Kernel-determinism declarations.
        adapter_digest: Digest of the starting adapter, if any.
        tokenizer_digest: Digest from :func:`compute_tokenizer_digest`.
        dependency_lock: Local dependency lock bytes or path to hash.
        signer: Optional signer.

    Returns:
        A validated lock for the running process.
    """

    versions: dict[str, str] = {}
    for name in sorted({_normalise_package(name) for name in packages}):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return build_training_environment_lock(
        interpreter={
            "implementation": sys.implementation.name,
            "version": platform.python_version(),
        },
        platform={
            "system": platform.system().casefold() or "unknown",
            "machine": _normalise_machine(platform.machine()),
            "hardware_class": hardware_class,
            "accelerator_capability": accelerator_capability,
        },
        packages=versions,
        model_digest=model_digest,
        backends=backends,
        kernel_flags=kernel_flags,
        adapter_digest=adapter_digest,
        tokenizer_digest=tokenizer_digest,
        dependency_lock=dependency_lock,
        signer=signer,
    )


def compute_tokenizer_digest(
    files: Mapping[str, bytes | str | PathLike[str]],
) -> str:
    """Return one digest over named tokenizer files.

    Args:
        files: Path-free file identifiers, such as ``tokenizer.json``, mapped
            to bytes or local paths. Only identifiers and content digests enter
            the result; paths are not recorded.

    Raises:
        TrainingEnvironmentLockError: If an identifier is unsafe or a file
            cannot be read.
    """

    try:
        hashes = compute_artifact_hashes(files)
    except ReleaseProvenanceError:
        raise TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK) from None
    if not hashes:
        raise TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK)
    return compute_canonical_payload_hash(
        {"kind": "openmed.training_environment_tokenizer", "files": hashes}
    )


def verify_training_environment(
    expected: TrainingEnvironmentLock | Mapping[str, Any],
    candidate: TrainingEnvironmentLock | Mapping[str, Any],
    *,
    verifier: TrainingEnvironmentSignatureVerifier | None = None,
    policy: TrainingEnvironmentPolicy | None = None,
) -> TrainingEnvironmentVerification:
    """Check a candidate environment against a round's lock before training.

    Args:
        expected: The round's lock, normally signed by the coordinator.
        candidate: The environment the site captured for this attempt.
        verifier: Verifies lock signatures. A candidate signature, when
            present, is verified too.
        policy: Drift policy; defaults to :class:`TrainingEnvironmentPolicy`.

    Returns:
        A deterministic, value-free report. Malformed or tampered locks are
        reported as disallowed rather than raised.
    """

    policy = TrainingEnvironmentPolicy() if policy is None else policy
    if not isinstance(policy, TrainingEnvironmentPolicy):
        raise TypeError("policy must be a TrainingEnvironmentPolicy")
    changes: list[EnvironmentChange] = []
    expected_lock = _coerce_lock(expected, "expected", changes)
    candidate_lock = _coerce_lock(candidate, "candidate", changes)
    if expected_lock is not None:
        _check_signature(expected_lock, "expected", verifier, policy, changes)
    if candidate_lock is not None and candidate_lock.signature is not None:
        _check_signature(candidate_lock, "candidate", verifier, policy, changes)
    if expected_lock is not None and candidate_lock is not None:
        _compare_locks(expected_lock, candidate_lock, policy, changes)
    if (
        candidate_lock is not None
        and policy.require_deterministic_kernels
        and not candidate_lock.deterministic
    ):
        _disallow(changes, "kernel_flags", EnvironmentReason.NONDETERMINISTIC_KERNELS)
    unique = {(change.field, change.reason): change for change in changes}
    ordered = tuple(
        sorted(unique.values(), key=lambda item: (item.field, item.reason.value))
    )
    if any(change.decision is EnvironmentDecision.DISALLOWED for change in ordered):
        decision = EnvironmentDecision.DISALLOWED
    elif ordered:
        decision = EnvironmentDecision.TOLERATED
    else:
        decision = EnvironmentDecision.EQUIVALENT
    return TrainingEnvironmentVerification(
        decision=decision,
        changes=ordered,
        expected_lock_digest=None
        if expected_lock is None
        else expected_lock.lock_digest,
        candidate_lock_digest=(
            None if candidate_lock is None else candidate_lock.lock_digest
        ),
    )


def _coerce_lock(
    value: TrainingEnvironmentLock | Mapping[str, Any],
    role: str,
    changes: list[EnvironmentChange],
) -> TrainingEnvironmentLock | None:
    if isinstance(value, TrainingEnvironmentLock):
        return value
    try:
        return TrainingEnvironmentLock.from_dict(value)
    except TrainingEnvironmentLockError as error:
        _disallow(changes, role, error.code)
        return None


def _check_signature(
    lock: TrainingEnvironmentLock,
    role: str,
    verifier: TrainingEnvironmentSignatureVerifier | None,
    policy: TrainingEnvironmentPolicy,
    changes: list[EnvironmentChange],
) -> None:
    field_name = f"{role}.signature"
    if lock.signature is None:
        if policy.require_signature:
            _disallow(changes, field_name, EnvironmentReason.SIGNATURE_MISSING)
        return
    if verifier is None:
        if policy.require_signature:
            _disallow(changes, field_name, EnvironmentReason.SIGNATURE_UNVERIFIABLE)
        return
    try:
        valid = verifier.verify(lock.signing_payload, lock.signature) is True
    except Exception:  # a failing verifier must fail closed
        valid = False
    if not valid:
        _disallow(changes, field_name, EnvironmentReason.SIGNATURE_INVALID)


def _compare_locks(
    expected: TrainingEnvironmentLock,
    candidate: TrainingEnvironmentLock,
    policy: TrainingEnvironmentPolicy,
    changes: list[EnvironmentChange],
) -> None:
    left, right = expected.interpreter, candidate.interpreter
    if left["implementation"] != right["implementation"]:
        _disallow(changes, "interpreter", EnvironmentReason.INTERPRETER_CHANGED)
    elif left["version"] != right["version"]:
        if policy.interpreter_patch_drift and _same_minor(
            left["version"], right["version"]
        ):
            _tolerate(
                changes, "interpreter", EnvironmentReason.INTERPRETER_PATCH_CHANGED
            )
        else:
            _disallow(changes, "interpreter", EnvironmentReason.INTERPRETER_CHANGED)

    left_platform, right_platform = expected.platform, candidate.platform
    if left_platform["machine"] != right_platform["machine"]:
        _disallow(changes, "platform.machine", EnvironmentReason.PLATFORM_CHANGED)
    if left_platform["system"] != right_platform["system"]:
        if policy.tolerate_platform_system_change:
            _tolerate(changes, "platform.system", EnvironmentReason.PLATFORM_CHANGED)
        else:
            _disallow(changes, "platform.system", EnvironmentReason.PLATFORM_CHANGED)
    if left_platform["hardware_class"] != right_platform["hardware_class"]:
        _disallow(
            changes,
            "platform.hardware_class",
            EnvironmentReason.HARDWARE_CLASS_CHANGED,
        )
    if (
        left_platform["accelerator_capability"]
        != (right_platform["accelerator_capability"])
    ):
        _disallow(
            changes,
            "platform.accelerator_capability",
            EnvironmentReason.ACCELERATOR_CAPABILITY_CHANGED,
        )

    for name in sorted(set(expected.packages) | set(candidate.packages)):
        field_name = f"packages.{name}"
        old, new = expected.packages.get(name), candidate.packages.get(name)
        if old == new:
            continue
        if new is None:
            _disallow(changes, field_name, EnvironmentReason.PACKAGE_REMOVED)
        elif old is None:
            if name in policy.pinned_packages:
                _disallow(changes, field_name, EnvironmentReason.PACKAGE_ADDED)
            else:
                _tolerate(changes, field_name, EnvironmentReason.PACKAGE_ADDED)
        elif (
            name not in policy.pinned_packages
            and policy.package_patch_drift
            and _same_minor(old, new)
        ):
            _tolerate(changes, field_name, EnvironmentReason.PACKAGE_PATCH_CHANGED)
        else:
            _disallow(changes, field_name, EnvironmentReason.PACKAGE_VERSION_CHANGED)

    for name in sorted(set(expected.backends) | set(candidate.backends)):
        field_name = f"backends.{name}"
        old, new = expected.backends.get(name), candidate.backends.get(name)
        if old == new:
            continue
        if new is None:
            _disallow(changes, field_name, EnvironmentReason.BACKEND_REMOVED)
        elif old is None:
            _disallow(changes, field_name, EnvironmentReason.BACKEND_ADDED)
        elif policy.backend_patch_drift and _same_minor(old, new):
            _tolerate(changes, field_name, EnvironmentReason.BACKEND_PATCH_CHANGED)
        else:
            _disallow(changes, field_name, EnvironmentReason.BACKEND_VERSION_CHANGED)

    if expected.dependency_lock_digest != candidate.dependency_lock_digest:
        if policy.tolerate_dependency_lock_change:
            _tolerate(
                changes,
                "dependency_lock_digest",
                EnvironmentReason.DEPENDENCY_LOCK_CHANGED,
            )
        else:
            _disallow(
                changes,
                "dependency_lock_digest",
                EnvironmentReason.DEPENDENCY_LOCK_CHANGED,
            )
    for field_name, reason in (
        ("tokenizer_digest", EnvironmentReason.TOKENIZER_CHANGED),
        ("model_digest", EnvironmentReason.MODEL_DIGEST_CHANGED),
        ("adapter_digest", EnvironmentReason.ADAPTER_DIGEST_CHANGED),
    ):
        if getattr(expected, field_name) != getattr(candidate, field_name):
            _disallow(changes, field_name, reason)
    for name in sorted(set(expected.kernel_flags) | set(candidate.kernel_flags)):
        if expected.kernel_flags.get(name) != candidate.kernel_flags.get(name):
            _disallow(
                changes, f"kernel_flags.{name}", EnvironmentReason.KERNEL_FLAGS_CHANGED
            )


def _disallow(
    changes: list[EnvironmentChange], field_name: str, reason: EnvironmentReason
) -> None:
    changes.append(
        EnvironmentChange(field_name, reason, EnvironmentDecision.DISALLOWED)
    )


def _tolerate(
    changes: list[EnvironmentChange], field_name: str, reason: EnvironmentReason
) -> None:
    changes.append(EnvironmentChange(field_name, reason, EnvironmentDecision.TOLERATED))


def _same_minor(old: str, new: str) -> bool:
    """Return whether two versions share the same major.minor release."""
    left, right = _RELEASE.match(old), _RELEASE.match(new)
    if left is None or right is None:
        return False
    if left.group(2) is None or right.group(2) is None:
        return False
    return left.group(1, 2) == right.group(1, 2)


def _invalid() -> TrainingEnvironmentLockError:
    return TrainingEnvironmentLockError(EnvironmentReason.INVALID_LOCK)


def _require_digest(value: Any) -> None:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        raise _invalid()


def _require_version(value: Any) -> str:
    if type(value) is not str or _VERSION.fullmatch(value) is None:
        raise _invalid()
    return value


def _require_token(value: Any) -> str:
    if type(value) is not str or _TOKEN.fullmatch(value) is None:
        raise _invalid()
    return value


def _check_interpreter(value: Any) -> Mapping[str, str]:
    if not isinstance(value, Mapping) or set(value) != _INTERPRETER_FIELDS:
        raise _invalid()
    return MappingProxyType(
        {
            "implementation": _require_token(value["implementation"]),
            "version": _require_version(value["version"]),
        }
    )


def _check_platform(value: Any) -> Mapping[str, str | None]:
    if not isinstance(value, Mapping) or not (
        {"hardware_class", "machine", "system"} <= set(value) <= _PLATFORM_FIELDS
    ):
        raise _invalid()
    hardware_class = value["hardware_class"]
    if hardware_class not in HARDWARE_CLASSES:
        raise _invalid()
    capability = value.get("accelerator_capability")
    if capability is not None:
        _require_token(capability)
    return MappingProxyType(
        {
            "system": _require_token(value["system"]),
            "machine": _require_token(value["machine"]),
            "hardware_class": hardware_class,
            "accelerator_capability": capability,
        }
    )


def _check_versions(value: Any, *, package: bool) -> Mapping[str, str]:
    limit = _MAX_PACKAGES if package else _MAX_BACKENDS
    if not isinstance(value, Mapping) or len(value) > limit:
        raise _invalid()
    checked: dict[str, str] = {}
    for name, version in value.items():
        if package:
            key = _normalise_package(name)
        elif type(name) is str and _NAME.fullmatch(name) is not None:
            key = name
        else:
            raise _invalid()
        if key in checked:
            raise _invalid()
        checked[key] = _require_version(version)
    return MappingProxyType(dict(sorted(checked.items())))


def _check_kernel_flags(value: Any) -> Mapping[str, bool]:
    if not isinstance(value, Mapping) or not set(value) <= set(
        DETERMINISTIC_KERNEL_FLAGS
    ):
        raise _invalid()
    if any(type(flag) is not bool for flag in value.values()):
        raise _invalid()
    return MappingProxyType(dict(sorted(value.items())))


def _normalise_package(name: Any) -> str:
    if type(name) is not str or not 1 <= len(name) <= 128:
        raise _invalid()
    normalised = re.sub(r"[-_.]+", "-", name).casefold()
    if _PACKAGE.fullmatch(normalised) is None:
        raise _invalid()
    return normalised


def _normalise_machine(machine: str) -> str:
    value = machine.casefold() or "unknown"
    return _MACHINE_ALIASES.get(value, value)


__all__ = [
    "DEFAULT_PINNED_PACKAGES",
    "DETERMINISTIC_KERNEL_FLAGS",
    "HARDWARE_CLASSES",
    "HMAC_SHA256",
    "TRAINING_ENVIRONMENT_LOCK_SCHEMA_VERSION",
    "TRAINING_ENVIRONMENT_VERIFICATION_SCHEMA_VERSION",
    "EnvironmentChange",
    "EnvironmentDecision",
    "EnvironmentReason",
    "HmacEnvironmentLockKey",
    "TrainingEnvironmentDisallowedError",
    "TrainingEnvironmentLock",
    "TrainingEnvironmentLockError",
    "TrainingEnvironmentPolicy",
    "TrainingEnvironmentSignature",
    "TrainingEnvironmentSignatureVerifier",
    "TrainingEnvironmentSigner",
    "TrainingEnvironmentVerification",
    "build_training_environment_lock",
    "capture_training_environment",
    "compute_tokenizer_digest",
    "verify_training_environment",
]
