"""Local-only federated adapter training around a verified round contract.

This module does not implement a new training loop for a model. It owns the
federated contract around local adapter training: what has to be true before a
site trains, what the training backend may see, and what may leave the site.

Before any example is read, :class:`FederatedLocalAdapterTrainer` verifies the
round manifest against a trusted digest and protocol profile, checks that the
round is collecting inside its update-submission window, and checks that the
client capability envelope can run the round: protocol version, adapter
format, training backend, deterministic kernels and the site's privacy limits.
It then enforces the local example and step limits, binds the base model by
digest, and runs every step with network egress blocked.

The heavy work happens behind the :class:`FederatedAdapterTrainingBackend`
protocol, so this module imports no numerical framework. A torch, MLX or other
backend opens a session over local artifacts, takes opaque example batches
and returns the adapter delta for the declared parameters. Only that delta
leaves, as :class:`FederatedAdapterTensor` values in the parameter allowlist
of the round's update policy, together with a value-free
:class:`FederatedLocalUpdateReport`. Examples, tokens, per-example gradients,
losses, optimizer state, seeds and exact example counts never leave.

The delta leaves in the canonical update encoding of
:mod:`openmed.training.federated_update_encoding` (``OMFU`` version 1), and
the released update metadata's ``update_digest`` is that module's
domain-separated digest of those bytes, so a coordinator can bind the
declaration to the payload with ``admit_federated_update``.
:func:`encode_adapter_delta` writes the same tensors as a local safetensors
adapter file, which is what a site stores and loads; that file never defines
``update_digest``.

Update clipping and differential-privacy noise are separate concerns. They
plug in as :class:`FederatedUpdateTransform` hooks, and the trainer refuses a
round whose privacy settings need a mechanism no hook provides. Noise that a
later stage adds, the coordinator for central noise or the site after
fixed-point encoding for distributed noise, is declared with
``noise_placement`` instead; the trainer then refuses a noise hook and its
report lists the noise as deferred, never as applied.

Every rejection raises :class:`FederatedLocalTrainingError` with a stable
``code`` and a message that never contains examples, tensor values, parameter
names from the backend, paths or seeds. Manifest and capability rejections
keep their own error types and codes.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NoReturn, Protocol, TypeVar

from openmed.core.errors import LegacyRootedError
from openmed.training.adapters.recipe import (
    AdapterTrainingSchedule,
    LocalTrainingAsset,
    ParameterEfficientAdapterConfig,
)
from openmed.training.federated.capabilities import (
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedTrainingBackend,
    example_count_band,
    require_profile_support,
)
from openmed.training.federated.mechanism_compatibility import FederatedDpPlacement
from openmed.training.federated.protocol import (
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated.round_manifest import (
    FederatedOptimizerSettings,
    FederatedRoundManifest,
    FederatedRoundPrivacy,
    check_round_executable,
    verify_round_manifest,
)
from openmed.training.federated_round import FederatedRoundLifecycle
from openmed.training.federated_update_encoding import (
    FederatedUpdateEncodingError,
    decode_federated_update,
    digest_federated_update,
    encode_federated_update,
)
from openmed.training.federated_update_metadata import (
    FederatedParameterMetadata,
    FederatedUpdateMetadata,
    FederatedUpdateMetadataError,
)
from openmed.utils.stability import experimental

if TYPE_CHECKING:
    from openmed.training.federated.local_checkpoint import (
        FederatedTrainingAttempt,
        FederatedTrainingCheckpointer,
    )

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_LOCAL_UPDATE_SCHEMA_VERSION: Final = (
    "openmed.training.federated.local_update.v1"
)
FEDERATED_ADAPTER_DELTA_SCHEMA_VERSION: Final = (
    "openmed.training.federated.adapter_delta.v1"
)
MAX_FEDERATED_LOCAL_EXAMPLES: Final = 10_000_000
MAX_FEDERATED_LOCAL_STEPS: Final = 10_000_000
FEDERATED_UPDATE_TRANSFORM_ORDER: Final = (
    FederatedMechanism.L2_UPDATE_CLIPPING,
    FederatedMechanism.GAUSSIAN_DP_NOISE,
)
"""Mechanisms an update transform may provide, in the order they must run."""

FEDERATED_ADAPTER_DTYPE_ITEMSIZES: Final[Mapping[str, int]] = MappingProxyType(
    {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}
)
"""Bytes per element for every dtype the update policy accepts."""

FEDERATED_LOCAL_TRAINER_ERROR_CODES: Final = frozenset(
    {
        "invalid_config",
        "invalid_backend",
        "invalid_update_transform",
        "invalid_examples",
        "no_local_examples",
        "local_example_limit_exceeded",
        "local_step_limit_exceeded",
        "example_count_below_cohort_minimum",
        "unsupported_adapter_format",
        "unsupported_training_backend",
        "nondeterministic_kernels",
        "privacy_limits_not_met",
        "missing_update_transform",
        "unexpected_update_transform",
        "noise_placement_mismatch",
        "model_digest_mismatch",
        "non_finite_loss",
        "backend_failed",
        "network_egress_attempted",
        "update_transform_failed",
        "undeclared_parameter",
        "missing_parameter",
        "tensor_mismatch",
        "non_finite_update",
        "invalid_adapter_delta",
        "update_metadata_rejected",
        "invalid_checkpointer",
        "backend_not_resumable",
        "checkpoint_store_failed",
        "checkpoint_unreadable",
        "checkpoint_model_mismatch",
        "checkpoint_round_mismatch",
        "checkpoint_policy_mismatch",
        "checkpoint_dataset_mismatch",
        "checkpoint_optimizer_mismatch",
        "checkpoint_accountant_mismatch",
        "checkpoint_seed_mismatch",
        "checkpoint_step_mismatch",
        "missing_privacy_accountant",
        "privacy_expenditure_unknown",
        "privacy_charge_refused",
    }
)
"""Closed set of stable rejection codes."""

_SEED_DOMAIN: Final = b"openmed.training.federated.local_trainer.seed.v1\0"
_MAX_RANK: Final = 8
_MAX_DELTA_HEADER_BYTES: Final = 1024 * 1024
_SAFETENSORS_DTYPES: Final = MappingProxyType(
    {"float16": "F16", "bfloat16": "BF16", "float32": "F32", "float64": "F64"}
)
_DTYPES_BY_SAFETENSORS: Final = MappingProxyType(
    {code: dtype for dtype, code in _SAFETENSORS_DTYPES.items()}
)
_DELTA_METADATA: Final = MappingProxyType(
    {"openmed.schema": FEDERATED_ADAPTER_DELTA_SCHEMA_VERSION}
)
_STRUCT_CODES: Final = MappingProxyType(
    {"float16": "e", "float32": "f", "float64": "d"}
)
# A value is non-finite exactly when every exponent bit is set. Each entry
# lists (byte offset within a little-endian element, exponent-bit mask).
_EXPONENT_BYTES: Final = MappingProxyType(
    {
        "float16": ((1, 0x7C),),
        "bfloat16": ((1, 0x7F), (0, 0x80)),
        "float32": ((3, 0x7F), (2, 0x80)),
        "float64": ((7, 0x7F), (6, 0xF0)),
    }
)
_MASK_TABLES: Final = MappingProxyType(
    {
        mask: bytes(1 if byte & mask == mask else 0 for byte in range(256))
        for checks in _EXPONENT_BYTES.values()
        for _, mask in checks
    }
)
_COUNT_BANDS: Final = tuple(FederatedExampleCountBand)
_T = TypeVar("_T")


class FederatedLocalTrainingError(ValueError, LegacyRootedError):
    """Raised when local training is refused, without echoing private values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable code from :data:`FEDERATED_LOCAL_TRAINER_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


@dataclass(frozen=True, slots=True)
class FederatedAdapterTensor:
    """One dense adapter tensor as little-endian bytes.

    The tensor exposes ``shape``, ``dtype``, ``nbytes`` and ``all_finite()``,
    so allowlist screening can read it without a numerical library. ``data``
    is excluded from ``repr`` so tensor values never reach a log line.

    Args:
        shape: One to eight positive dimensions.
        dtype: ``float16``, ``bfloat16``, ``float32`` or ``float64``.
        data: Row-major little-endian element bytes; the length must equal the
            element count times the dtype size.

    Raises:
        FederatedLocalTrainingError: With ``tensor_mismatch`` for an invalid
            shape, dtype or byte length.
    """

    shape: tuple[int, ...]
    dtype: str
    data: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if (
            type(self.shape) is not tuple
            or not 1 <= len(self.shape) <= _MAX_RANK
            or any(type(item) is not int or item < 1 for item in self.shape)
        ):
            _fail("tensor_mismatch", "invalid adapter tensor shape")
        if (
            type(self.dtype) is not str
            or self.dtype not in FEDERATED_ADAPTER_DTYPE_ITEMSIZES
        ):
            _fail("tensor_mismatch", "unsupported adapter tensor dtype")
        expected = math.prod(self.shape) * FEDERATED_ADAPTER_DTYPE_ITEMSIZES[self.dtype]
        if type(self.data) is not bytes or len(self.data) != expected:
            _fail("tensor_mismatch", "adapter tensor bytes do not match its shape")

    @property
    def element_count(self) -> int:
        """Return the product of the dimensions."""

        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Return the size of the tensor data in bytes."""

        return len(self.data)

    def all_finite(self) -> bool:
        """Return whether every element is finite.

        The check reads exponent bits directly, so it needs no numerical
        library and runs at C speed on large tensors.
        """

        size = FEDERATED_ADAPTER_DTYPE_ITEMSIZES[self.dtype]
        flags = -1
        for offset, mask in _EXPONENT_BYTES[self.dtype]:
            column = self.data[offset::size].translate(_MASK_TABLES[mask])
            flags &= int.from_bytes(column, "little")
        return flags == 0

    def to_values(self) -> tuple[float, ...]:
        """Return the elements as Python floats in row-major order."""

        count = self.element_count
        if self.dtype == "bfloat16":
            widened = b"".join(
                b"\x00\x00" + self.data[index : index + 2]
                for index in range(0, len(self.data), 2)
            )
            return struct.unpack(f"<{count}f", widened)
        return struct.unpack(f"<{count}{_STRUCT_CODES[self.dtype]}", self.data)

    @classmethod
    def from_values(
        cls, shape: tuple[int, ...], dtype: str, values: Sequence[float]
    ) -> FederatedAdapterTensor:
        """Pack row-major Python numbers into a tensor.

        ``bfloat16`` values are rounded to nearest, ties to even.

        Raises:
            FederatedLocalTrainingError: With ``tensor_mismatch`` if the values
                do not match the shape or do not fit the dtype.
        """

        if (
            type(dtype) is not str
            or dtype not in FEDERATED_ADAPTER_DTYPE_ITEMSIZES
            or isinstance(values, (str, bytes))
        ):
            _fail("tensor_mismatch", "invalid adapter tensor values")
        numbers = tuple(values)
        if any(type(item) not in (int, float) for item in numbers):
            _fail("tensor_mismatch", "adapter tensor values must be numbers")
        data = _pack(numbers, dtype)
        if data is None:
            _fail("tensor_mismatch", "adapter tensor values do not fit the dtype")
        return cls(shape, dtype, data)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedLocalTrainingConfig:
    """Site-owned settings for local adapter training.

    The seed and the base-model asset stay on the site. They are excluded
    from ``repr`` and never appear in the outbound update.

    Args:
        base_model: Local base-model asset. Remote references are rejected by
            :class:`~openmed.training.adapters.recipe.LocalTrainingAsset`.
        adapter: LoRA shape the backend trains.
        max_local_examples: Largest local example count the site will train
            on, 1 to :data:`MAX_FEDERATED_LOCAL_EXAMPLES`.
        max_local_steps: Largest number of optimizer steps the site will run,
            1 to :data:`MAX_FEDERATED_LOCAL_STEPS`.
        seed: Private non-negative seed. The round's training seed is derived
            from it and the manifest digest.
        require_deterministic_kernels: Refuse a client whose capability
            envelope cannot run deterministic kernels.

    Raises:
        FederatedLocalTrainingError: With ``invalid_config``.
    """

    base_model: LocalTrainingAsset = field(repr=False)
    adapter: ParameterEfficientAdapterConfig
    max_local_examples: int
    max_local_steps: int
    seed: int = field(repr=False)
    require_deterministic_kernels: bool = True

    def __post_init__(self) -> None:
        if type(self.base_model) is not LocalTrainingAsset:
            _fail("invalid_config", "base model must be a LocalTrainingAsset")
        if type(self.adapter) is not ParameterEfficientAdapterConfig:
            _fail("invalid_config", "adapter must be a ParameterEfficientAdapterConfig")
        for value, maximum in (
            (self.max_local_examples, MAX_FEDERATED_LOCAL_EXAMPLES),
            (self.max_local_steps, MAX_FEDERATED_LOCAL_STEPS),
        ):
            if type(value) is not int or not 1 <= value <= maximum:
                _fail("invalid_config", "local limit is out of range")
        if type(self.seed) is not int or self.seed < 0:
            _fail("invalid_config", "seed must be a non-negative integer")
        if type(self.require_deterministic_kernels) is not bool:
            _fail("invalid_config", "invalid deterministic kernel setting")


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedLocalTrainingPlan:
    """What a training backend receives for one round. It stays on the site.

    Attributes:
        round_manifest_digest: Digest of the verified round manifest.
        model_digest: Base-model digest the backend must load.
        parameters: Parameter allowlist the delta must match exactly.
        base_model: Local base-model asset.
        adapter: LoRA shape to train.
        optimizer: Optimizer settings from the manifest.
        schedule: Epochs, batch size and learning rate from the manifest, with
            the derived private training seed.
        example_count: Exact local example count.
        planned_steps: Optimizer steps the trainer will issue.
    """

    round_manifest_digest: str
    model_digest: str
    parameters: tuple[FederatedParameterMetadata, ...]
    base_model: LocalTrainingAsset = field(repr=False)
    adapter: ParameterEfficientAdapterConfig
    optimizer: FederatedOptimizerSettings
    schedule: AdapterTrainingSchedule = field(repr=False)
    example_count: int
    planned_steps: int


class FederatedAdapterTrainingSession(Protocol):
    """One open training session of a backend over local artifacts."""

    @property
    def loaded_model_digest(self) -> str:
        """Return the ``sha256:`` digest of the base model actually loaded."""

    def train_step(self, batch: Sequence[object]) -> float:
        """Run one optimizer step on a batch and return its finite loss.

        The trainer checks the loss for finiteness and then discards it.
        """

    def adapter_delta(self) -> Mapping[str, FederatedAdapterTensor]:
        """Return the trained adapter minus its starting values, by name."""

    def close(self) -> None:
        """Release the session's resources."""


class FederatedAdapterTrainingBackend(Protocol):
    """A training backend, such as torch with PEFT, behind a lazy import.

    Backends must load artifacts from local paths only. The trainer blocks
    network egress for the whole session, so a backend that tries to fetch
    a missing artifact fails with ``network_egress_attempted``.
    """

    @property
    def backend_kind(self) -> FederatedTrainingBackend:
        """Return the backend kind the client capability envelope must list."""

    def open_session(
        self, plan: FederatedLocalTrainingPlan
    ) -> FederatedAdapterTrainingSession:
        """Load the base model and a fresh adapter for ``plan``."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedUpdateTransformContext:
    """Round facts an update transform may use. It stays on the site.

    The context never carries the training seed, so a noise transform cannot
    derive its randomness from it.

    Attributes:
        round_manifest_digest: Digest of the verified round manifest.
        privacy: The round's privacy settings, including the clipping norm
            and noise multiplier.
        parameters: Parameter allowlist the transformed delta must match.
        local_steps: Optimizer steps run for this update.
        example_count: Exact local example count, for local accounting only.
        release_index: Zero-based index of this release attempt for the
            training attempt. A resumed attempt that releases again gets a
            new index, and a noise transform must draw fresh randomness.
    """

    round_manifest_digest: str
    privacy: FederatedRoundPrivacy
    parameters: tuple[FederatedParameterMetadata, ...]
    local_steps: int
    example_count: int
    release_index: int = 0


class FederatedUpdateTransform(Protocol):
    """Hook that transforms the adapter delta before it leaves the site.

    L2 update clipping and Gaussian differential-privacy noise plug in here.
    The trainer runs transforms in :data:`FEDERATED_UPDATE_TRANSFORM_ORDER`
    and re-validates each output against the parameter allowlist. A noise
    transform must draw fresh randomness from a secure source on every call.
    """

    @property
    def mechanism(self) -> FederatedMechanism:
        """Return the protocol mechanism this transform implements."""

    def apply(
        self,
        delta: Mapping[str, FederatedAdapterTensor],
        *,
        context: FederatedUpdateTransformContext,
    ) -> Mapping[str, FederatedAdapterTensor]:
        """Return the transformed delta for the same parameters."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedLocalUpdateReport:
    """Value-free description of one outbound adapter update.

    Attributes:
        round_manifest_digest: Digest of the round manifest trained against.
        capabilities_digest: Digest of the capability envelope checked.
        training_backend: Backend kind that ran.
        applied_mechanisms: Update transforms applied, in order.
        deferred_mechanisms: Mechanisms the round declares that run after the
            update leaves the trainer: Gaussian noise added by the
            coordinator or after fixed-point encoding.
        example_count_band: Banded local example count, never the exact count.
        update_metadata: Released update metadata, including the delta digest.
        schema_version: Report schema identifier.
    """

    round_manifest_digest: str
    capabilities_digest: str
    training_backend: FederatedTrainingBackend
    applied_mechanisms: tuple[FederatedMechanism, ...]
    example_count_band: FederatedExampleCountBand
    update_metadata: FederatedUpdateMetadata
    deferred_mechanisms: tuple[FederatedMechanism, ...] = ()
    schema_version: str = FEDERATED_LOCAL_UPDATE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned, value-free mapping."""

        return {
            "schema_version": self.schema_version,
            "round_manifest_digest": self.round_manifest_digest,
            "capabilities_digest": self.capabilities_digest,
            "training_backend": self.training_backend.value,
            "applied_mechanisms": [item.value for item in self.applied_mechanisms],
            "deferred_mechanisms": [item.value for item in self.deferred_mechanisms],
            "example_count_band": self.example_count_band.value,
            "update_metadata": self.update_metadata.to_dict(),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return (
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


@dataclass(frozen=True, slots=True)
class FederatedLocalAdapterUpdate:
    """The only artifact that leaves the site after local training.

    Attributes:
        report: Value-free report; its update metadata's ``update_digest`` is
            the canonical update digest of :meth:`encode_delta`.
        delta: Read-only mapping from allowlisted parameter name to tensor.
    """

    report: FederatedLocalUpdateReport
    delta: Mapping[str, FederatedAdapterTensor]

    @property
    def metadata(self) -> FederatedUpdateMetadata:
        """Return the released update metadata."""

        return self.report.update_metadata

    def encode_delta(self) -> bytes:
        """Return the delta in the canonical update encoding that is sent.

        These are the ``OMFU`` bytes of :func:`encode_adapter_update`; the
        update metadata's ``update_digest`` is their digest.
        """

        return encode_adapter_update(self.delta)


@dataclass(frozen=True, slots=True)
class FederatedLocalTrainingResult:
    """Outcome of one local training run.

    Only :attr:`update` may leave the site. The other fields are for local
    records; ``example_count`` is excluded from ``repr``.

    Attributes:
        update: The outbound update.
        local_steps: Optimizer steps the update reflects.
        example_count: Exact local example count.
        resumed_from_step: Completed steps restored from a checkpoint, or
            ``None`` for a fresh attempt.
        release_index: Release attempt index used for the update.
    """

    update: FederatedLocalAdapterUpdate
    local_steps: int
    example_count: int = field(repr=False)
    resumed_from_step: int | None = None
    release_index: int = 0


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class FederatedLocalAdapterTrainer:
    """Run local adapter training for one verified federated round.

    Args:
        backend: Training backend that opens sessions over local artifacts.
        config: Site-owned limits, LoRA shape, base model and private seed.
        transforms: Update transforms, one per privacy mechanism the round
            uses, in :data:`FEDERATED_UPDATE_TRANSFORM_ORDER`.
        noise_placement: Who adds the round's Gaussian noise when no
            ``GAUSSIAN_DP_NOISE`` transform on this site does:
            :attr:`FederatedDpPlacement.CENTRAL` (the coordinator noises the
            aggregate) or :attr:`FederatedDpPlacement.DISTRIBUTED` (the site
            adds a discrete share to the encoded update, see
            :mod:`openmed.training.federated.dp_mechanism`). The round must
            declare noise, a noise transform is refused so noise is never
            added twice, and the report lists the noise under
            ``deferred_mechanisms``. ``None`` (default) requires the
            transform.
        network_guard: Factory for a context manager that blocks network
            egress by raising ``NetworkEgressBlockedError`` from
            :mod:`openmed.training.recipe`. Defaults to that module's
            ``block_network_egress``.
        checkpointer: Optional
            :class:`~openmed.training.federated.local_checkpoint.FederatedTrainingCheckpointer`.
            With it, training saves encrypted local checkpoints and resumes
            only the exact compatible attempt; the backend's sessions must
            implement ``FederatedResumableTrainingSession``.

    Raises:
        FederatedLocalTrainingError: With ``invalid_config``,
            ``invalid_backend`` or ``invalid_update_transform``.
    """

    def __init__(
        self,
        *,
        backend: FederatedAdapterTrainingBackend,
        config: FederatedLocalTrainingConfig,
        transforms: Sequence[FederatedUpdateTransform] = (),
        network_guard: Callable[[], AbstractContextManager[object]] | None = None,
        checkpointer: FederatedTrainingCheckpointer | None = None,
        noise_placement: FederatedDpPlacement | None = None,
    ) -> None:
        if type(config) is not FederatedLocalTrainingConfig:
            _fail("invalid_config", "config must be FederatedLocalTrainingConfig")
        if not callable(getattr(backend, "open_session", None)):
            _fail("invalid_backend", "backend does not implement open_session")
        if isinstance(transforms, (str, bytes)) or not isinstance(transforms, Sequence):
            _fail("invalid_update_transform", "transforms must be a sequence")
        for transform in transforms:
            if not callable(getattr(transform, "apply", None)):
                _fail("invalid_update_transform", "transform does not implement apply")
        if network_guard is not None and not callable(network_guard):
            _fail("invalid_config", "network guard must be callable")
        if noise_placement is not None:
            known = {member.value: member for member in FederatedDpPlacement}
            if type(noise_placement) is not FederatedDpPlacement and (
                type(noise_placement) is not str or noise_placement not in known
            ):
                _fail("invalid_config", "unknown noise placement")
            noise_placement = known[str(noise_placement)]
            if noise_placement is FederatedDpPlacement.NONE:
                _fail("invalid_config", "a deferred noise placement must add noise")
        self._noise_placement = noise_placement
        if checkpointer is not None:
            from openmed.training.federated.local_checkpoint import (
                FederatedTrainingCheckpointer,
            )

            if type(checkpointer) is not FederatedTrainingCheckpointer:
                _fail("invalid_checkpointer", "invalid training checkpointer")
        self._checkpointer = checkpointer
        self._backend = backend
        self._config = config
        self._transforms = tuple(transforms)
        self._network_guard = network_guard or _default_network_guard

    def train(
        self,
        manifest_payload: str,
        *,
        expected_manifest_digest: str,
        profile: FederatedProtocolProfile,
        lifecycle: FederatedRoundLifecycle,
        now: datetime,
        capabilities: FederatedClientCapabilities,
        examples: Iterable[object],
    ) -> FederatedLocalTrainingResult:
        """Verify the round contract, train locally and return the update.

        Args:
            manifest_payload: Round manifest JSON from an untrusted channel.
            expected_manifest_digest: Trusted ``sha256:`` manifest reference.
            profile: Verified protocol profile the manifest must reference.
            lifecycle: Current round lifecycle; it must be ``collecting``.
            now: Caller-supplied UTC time inside the submission window. The
                trainer never reads a clock.
            capabilities: This client's capability envelope.
            examples: Local training examples. They are passed to the backend
                in batches and are never inspected, copied out or logged.

        Returns:
            The outbound update plus local-only step and example counts.

        Raises:
            FederatedRoundManifestError: If the manifest, profile, lifecycle
                or time is rejected.
            FederatedCapabilityError: If the envelope does not support the
                profile.
            FederatedLocalTrainingError: For every other refusal, before or
                after training.
        """

        manifest = verify_round_manifest(
            manifest_payload, expected_digest=expected_manifest_digest, profile=profile
        )
        check_round_executable(manifest, lifecycle=lifecycle, now=now)
        require_profile_support(capabilities, profile)
        backend_kind = self._check_capabilities(manifest, capabilities)
        transforms = self._check_transforms(manifest)
        deferred = self._deferred_mechanisms()
        pool = self._load_examples(examples)
        band = example_count_band(len(pool))
        minimum = manifest.cohort.minimum_example_count_band
        if _COUNT_BANDS.index(band) < _COUNT_BANDS.index(minimum):
            _fail(
                "example_count_below_cohort_minimum",
                "local example count is below the cohort minimum band",
            )
        key = _round_key(self._config.seed, manifest.digest)
        plan = self._plan(manifest, len(pool), key)
        attempt = None
        if self._checkpointer is not None:
            attempt = self._checkpointer.open_attempt(
                plan=plan,
                backend_kind=backend_kind,
                seed_commitment=_seed_commitment(key),
                uses_noise=FederatedMechanism.GAUSSIAN_DP_NOISE
                in transforms + deferred,
            )
        delta, final_state = self._run(plan, pool, key, attempt)

        def context_for(release_index: int) -> FederatedUpdateTransformContext:
            return FederatedUpdateTransformContext(
                round_manifest_digest=manifest.digest,
                privacy=manifest.privacy,
                parameters=plan.parameters,
                local_steps=plan.planned_steps,
                example_count=plan.example_count,
                release_index=release_index,
            )

        with self._network_guard():
            release_index = (
                0
                if attempt is None
                else attempt.prepare_release(final_state, context_for)
            )
            delta = self._transform(delta, transforms, context_for(release_index))
        policy = manifest.update_policy
        update_digest = adapter_update_digest(delta)
        try:
            metadata = FederatedUpdateMetadata(
                model_digest=policy.model_digest,
                adapter_format=policy.adapter_format,
                parameters=policy.parameters,
                total_elements=sum(item.element_count for item in delta.values()),
                update_digest=update_digest,
                clipped=FederatedMechanism.L2_UPDATE_CLIPPING in transforms,
                policy=policy,
            )
        except FederatedUpdateMetadataError:
            _fail("update_metadata_rejected", "update metadata does not match policy")
        report = FederatedLocalUpdateReport(
            round_manifest_digest=manifest.digest,
            capabilities_digest=capabilities.digest,
            training_backend=backend_kind,
            applied_mechanisms=tuple(transforms),
            deferred_mechanisms=deferred,
            example_count_band=band,
            update_metadata=metadata,
        )
        return FederatedLocalTrainingResult(
            update=FederatedLocalAdapterUpdate(report, delta),
            local_steps=plan.planned_steps,
            example_count=plan.example_count,
            resumed_from_step=None if attempt is None else attempt.resumed_from_step,
            release_index=release_index,
        )

    def _check_capabilities(
        self,
        manifest: FederatedRoundManifest,
        capabilities: FederatedClientCapabilities,
    ) -> FederatedTrainingBackend:
        backend_kind = _guarded(lambda: self._backend.backend_kind, "invalid_backend")
        if type(backend_kind) is not FederatedTrainingBackend:
            _fail("invalid_backend", "backend kind is invalid")
        if backend_kind not in capabilities.training_backends:
            _fail("unsupported_training_backend", "client does not list the backend")
        formats = {item.value for item in capabilities.adapter_formats}
        if manifest.update_policy.adapter_format not in formats:
            _fail("unsupported_adapter_format", "client does not list the format")
        if (
            self._config.require_deterministic_kernels
            and not capabilities.deterministic_kernels
        ):
            _fail("nondeterministic_kernels", "client cannot run deterministic kernels")
        limits = capabilities.privacy_limits
        privacy = manifest.privacy
        if (
            privacy.minimum_group_size < limits.minimum_group_size
            or (limits.requires_clipping and privacy.clipping_norm is None)
            or (
                limits.requires_dp_noise
                and (
                    privacy.noise_multiplier is None
                    or privacy.target_epsilon > limits.max_epsilon
                    or privacy.target_delta > limits.max_delta
                )
            )
        ):
            _fail("privacy_limits_not_met", "round does not meet the site limits")
        return backend_kind

    def _check_transforms(
        self, manifest: FederatedRoundManifest
    ) -> tuple[FederatedMechanism, ...]:
        mechanisms = []
        for transform in self._transforms:
            mechanism = _guarded(
                lambda: transform.mechanism, "invalid_update_transform"
            )
            if type(mechanism) is not FederatedMechanism:
                _fail("invalid_update_transform", "transform mechanism is invalid")
            mechanisms.append(mechanism)
        required = tuple(
            item
            for item in FEDERATED_UPDATE_TRANSFORM_ORDER
            if item in manifest.privacy.mechanisms
        )
        if self._noise_placement is not None:
            if FederatedMechanism.GAUSSIAN_DP_NOISE not in required:
                _fail(
                    "noise_placement_mismatch",
                    "the round declares no noise for a later stage to add",
                )
            required = tuple(
                item
                for item in required
                if item is not FederatedMechanism.GAUSSIAN_DP_NOISE
            )
        if tuple(mechanisms) == required:
            return required
        if any(item not in mechanisms for item in required):
            _fail("missing_update_transform", "a required update transform is missing")
        _fail("unexpected_update_transform", "update transforms do not fit the round")

    def _deferred_mechanisms(self) -> tuple[FederatedMechanism, ...]:
        if self._noise_placement is None:
            return ()
        return (FederatedMechanism.GAUSSIAN_DP_NOISE,)

    def _load_examples(self, examples: Iterable[object]) -> list[object]:
        if isinstance(examples, (str, bytes, bytearray, Mapping)):
            _fail("invalid_examples", "examples must be an iterable of records")
        iterator = _guarded(lambda: iter(examples), "invalid_examples")
        limit = self._config.max_local_examples
        pool: list[object] = []
        overflow = unreadable = False
        try:
            for item in iterator:
                if len(pool) == limit:
                    overflow = True
                    break
                pool.append(item)
        except Exception:
            unreadable = True
        if unreadable:
            _fail("invalid_examples", "local examples could not be read")
        if overflow:
            _fail(
                "local_example_limit_exceeded",
                "local examples exceed the configured limit",
            )
        if not pool:
            _fail("no_local_examples", "no local examples were provided")
        return pool

    def _plan(
        self, manifest: FederatedRoundManifest, example_count: int, key: bytes
    ) -> FederatedLocalTrainingPlan:
        optimizer = manifest.optimizer
        steps_per_epoch = -(-example_count // optimizer.batch_size)
        planned_steps = optimizer.local_epochs * steps_per_epoch
        if planned_steps > self._config.max_local_steps:
            _fail("local_step_limit_exceeded", "planned steps exceed the local limit")
        schedule = AdapterTrainingSchedule(
            epochs=optimizer.local_epochs,
            batch_size=optimizer.batch_size,
            learning_rate=optimizer.learning_rate,
            seed=int.from_bytes(key[:8], "big") >> 1,
        )
        return FederatedLocalTrainingPlan(
            round_manifest_digest=manifest.digest,
            model_digest=manifest.update_policy.model_digest,
            parameters=manifest.update_policy.parameters,
            base_model=self._config.base_model,
            adapter=self._config.adapter,
            optimizer=optimizer,
            schedule=schedule,
            example_count=example_count,
            planned_steps=planned_steps,
        )

    def _run(
        self,
        plan: FederatedLocalTrainingPlan,
        pool: list[object],
        key: bytes,
        attempt: FederatedTrainingAttempt | None,
    ) -> tuple[Mapping[str, FederatedAdapterTensor], bytes | None]:
        batch_size = plan.optimizer.batch_size
        final_state = None
        with self._network_guard():
            session = _guarded(lambda: self._backend.open_session(plan))
            try:
                loaded = _guarded(lambda: session.loaded_model_digest)
                if type(loaded) is not str or not hmac.compare_digest(
                    loaded, plan.model_digest
                ):
                    _fail("model_digest_mismatch", "loaded base model differs")
                completed = 0
                if attempt is not None:
                    completed = _restore(session, attempt)
                step = 0
                for epoch in range(plan.optimizer.local_epochs):
                    order = _epoch_order(key, epoch, len(pool))
                    for start in range(0, len(order), batch_size):
                        step += 1
                        if step <= completed:
                            continue
                        batch = tuple(
                            pool[index] for index in order[start : start + batch_size]
                        )
                        loss = _guarded(lambda: session.train_step(batch))
                        if type(loss) not in (int, float) or not math.isfinite(loss):
                            _fail("non_finite_loss", "a training step was non-finite")
                        if attempt is not None and attempt.should_checkpoint(step):
                            attempt.save_progress(step, _export_state(session))
                if attempt is not None:
                    _reconcile_steps(session, plan.planned_steps)
                    final_state = _export_state(session)
                raw = _guarded(session.adapter_delta)
            finally:
                _guarded(session.close)
        return _validated_delta(raw, plan.parameters), final_state

    def _transform(
        self,
        delta: Mapping[str, FederatedAdapterTensor],
        mechanisms: tuple[FederatedMechanism, ...],
        context: FederatedUpdateTransformContext,
    ) -> Mapping[str, FederatedAdapterTensor]:
        if not mechanisms:
            return delta
        for transform in self._transforms:
            output = _guarded(
                lambda: transform.apply(delta, context=context),
                "update_transform_failed",
            )
            delta = _validated_delta(output, context.parameters)
        return delta


def encode_adapter_update(delta: Mapping[str, FederatedAdapterTensor]) -> bytes:
    """Encode a delta in the canonical update encoding sent to the coordinator.

    The bytes are the ``OMFU`` version 1 layout of
    :func:`openmed.training.federated_update_encoding.encode_federated_update`:
    no metadata, no padding, entries in name order. The same delta always
    encodes to the same bytes.

    Args:
        delta: Mapping from parameter name to tensor.

    Returns:
        The canonical update bytes.

    Raises:
        FederatedLocalTrainingError: With ``invalid_adapter_delta`` if the
            mapping is empty, holds anything but named tensors, or cannot be
            encoded (for example a name the encoding does not accept).
    """

    _require_delta(delta)
    failed = False
    try:
        encoded = encode_federated_update(
            {
                name: (tensor.dtype, tensor.shape, tensor.data)
                for name, tensor in delta.items()
            }
        )
    except FederatedUpdateEncodingError:
        failed = True
    if failed:
        _fail("invalid_adapter_delta", "adapter delta cannot be encoded")
    return encoded


def adapter_update_digest(delta: Mapping[str, FederatedAdapterTensor]) -> str:
    """Return the ``update_digest`` of a delta.

    It is the domain-separated digest of :func:`encode_adapter_update` bytes
    from :func:`openmed.training.federated_update_encoding.digest_federated_update`,
    so ``admit_federated_update`` accepts the metadata with those bytes.

    Args:
        delta: Mapping from parameter name to tensor.

    Returns:
        ``sha256:`` followed by 64 lowercase hexadecimal digits.

    Raises:
        FederatedLocalTrainingError: With ``invalid_adapter_delta`` as
            :func:`encode_adapter_update` does.
    """

    return digest_federated_update(encode_adapter_update(delta))


def decode_adapter_update(
    payload: bytes, *, parameters: Sequence[FederatedParameterMetadata]
) -> Mapping[str, FederatedAdapterTensor]:
    """Decode received update bytes and require them to match the allowlist.

    Args:
        payload: Bytes in the canonical update encoding written by
            :func:`encode_adapter_update`. Any other layout, including the
            safetensors file layout, is refused.
        parameters: Trusted parameter allowlist, for example from the round
            manifest's update policy.

    Returns:
        A read-only mapping from parameter name to tensor, in name order.

    Raises:
        FederatedLocalTrainingError: With ``invalid_adapter_delta`` for a
            non-canonical encoding, ``undeclared_parameter``,
            ``missing_parameter``, ``tensor_mismatch`` or
            ``non_finite_update``. Messages never include names or values
            from the payload.
    """

    expected = _allowlist(parameters)
    if type(payload) is not bytes:
        _fail("invalid_adapter_delta", "adapter update is malformed")
    entries = None
    try:
        entries = decode_federated_update(payload)
    except FederatedUpdateEncodingError:
        pass
    if entries is None:
        _fail("invalid_adapter_delta", "adapter update is malformed")
    if any(entry.name not in expected for entry in entries):
        _fail("undeclared_parameter", "the update contains an undeclared parameter")
    if len(entries) != len(expected):
        _fail("missing_parameter", "the update is missing a declared parameter")
    tensors: dict[str, FederatedAdapterTensor] = {}
    for entry in entries:
        parameter = expected[entry.name]
        if entry.shape != parameter.shape or entry.dtype != parameter.dtype:
            _fail("tensor_mismatch", "a tensor does not match the allowlist")
        tensors[entry.name] = FederatedAdapterTensor(
            parameter.shape, parameter.dtype, bytes(entry.data)
        )
    return _validated_delta(tensors, tuple(expected.values()))


def encode_adapter_delta(delta: Mapping[str, FederatedAdapterTensor]) -> bytes:
    """Encode a delta as a local safetensors adapter file.

    This is the file a site stores and loads, for example the
    ``adapter_model.safetensors`` that adapter materialization stages. The
    bytes sent to the coordinator are :func:`encode_adapter_update`, and
    ``update_digest`` is never computed over this layout.

    The layout is an 8-byte little-endian header length, a compact JSON
    header with sorted keys padded with spaces to a multiple of eight bytes,
    and the tensor bytes concatenated in name order. The same delta always
    encodes to the same bytes, and the file loads with any safetensors reader.

    Raises:
        FederatedLocalTrainingError: With ``invalid_adapter_delta`` if the
            mapping is empty or holds anything but named tensors.
    """

    _require_delta(delta)
    names = sorted(delta)
    header: dict[str, Any] = {"__metadata__": dict(_DELTA_METADATA)}
    offset = 0
    for name in names:
        tensor = delta[name]
        header[name] = {
            "dtype": _SAFETENSORS_DTYPES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + tensor.nbytes],
        }
        offset += tensor.nbytes
    raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    return (
        len(raw).to_bytes(8, "little")
        + raw
        + b"".join(delta[name].data for name in names)
    )


def decode_adapter_delta(
    payload: bytes, *, parameters: Sequence[FederatedParameterMetadata]
) -> Mapping[str, FederatedAdapterTensor]:
    """Decode a local safetensors adapter file against the allowlist exactly.

    Args:
        payload: Bytes in the layout written by :func:`encode_adapter_delta`.
        parameters: Trusted parameter allowlist, for example from the round
            manifest's update policy.

    Returns:
        A read-only mapping from parameter name to tensor, in name order.

    Raises:
        FederatedLocalTrainingError: With ``invalid_adapter_delta`` for a
            malformed layout, ``undeclared_parameter``, ``missing_parameter``,
            ``tensor_mismatch`` or ``non_finite_update``. Messages never
            include names, offsets or values from the payload.
    """

    if type(payload) is not bytes or len(payload) < 8:
        _fail("invalid_adapter_delta", "adapter delta is malformed")
    expected = _allowlist(parameters)
    size = int.from_bytes(payload[:8], "little")
    if size > _MAX_DELTA_HEADER_BYTES or size % 8 or 8 + size > len(payload):
        _fail("invalid_adapter_delta", "adapter delta header is malformed")
    header = _parse_header(payload[8 : 8 + size])
    if type(header) is not dict or header.pop("__metadata__", None) != dict(
        _DELTA_METADATA
    ):
        _fail("invalid_adapter_delta", "adapter delta header is malformed")
    if any(name not in expected for name in header):
        _fail("undeclared_parameter", "the update contains an undeclared parameter")
    if len(header) != len(expected):
        _fail("missing_parameter", "the update is missing a declared parameter")
    body = payload[8 + size :]
    offset = 0
    tensors: dict[str, FederatedAdapterTensor] = {}
    for name in sorted(header):
        entry = header[name]
        if type(entry) is not dict or entry.keys() != {
            "dtype",
            "shape",
            "data_offsets",
        }:
            _fail("invalid_adapter_delta", "adapter delta header is malformed")
        dtype = _DTYPES_BY_SAFETENSORS.get(entry["dtype"])
        shape = entry["shape"]
        offsets = entry["data_offsets"]
        parameter = expected[name]
        if (
            not _int_list(shape)
            or tuple(shape) != parameter.shape
            or dtype != parameter.dtype
        ):
            _fail("tensor_mismatch", "a tensor does not match the allowlist")
        end = (
            offset + parameter.element_count * FEDERATED_ADAPTER_DTYPE_ITEMSIZES[dtype]
        )
        if not _int_list(offsets) or offsets != [offset, end] or end > len(body):
            _fail("invalid_adapter_delta", "adapter delta offsets are malformed")
        tensors[name] = FederatedAdapterTensor(parameter.shape, dtype, body[offset:end])
        offset = end
    if offset != len(body):
        _fail("invalid_adapter_delta", "adapter delta has trailing bytes")
    return _validated_delta(tensors, tuple(expected.values()))


def _require_delta(delta: object) -> None:
    if not isinstance(delta, Mapping) or not delta:
        _fail("invalid_adapter_delta", "adapter delta must be a non-empty mapping")
    if any(type(name) is not str for name in delta) or any(
        type(tensor) is not FederatedAdapterTensor for tensor in delta.values()
    ):
        _fail("invalid_adapter_delta", "adapter delta must map names to tensors")


def _default_network_guard() -> AbstractContextManager[object]:
    from openmed.training.recipe import block_network_egress

    return block_network_egress()


def _is_egress_error(error: BaseException) -> bool:
    from openmed.training.recipe import NetworkEgressBlockedError

    return isinstance(error, NetworkEgressBlockedError)


_FAILURE_MESSAGES: Final = MappingProxyType(
    {
        "backend_failed": "the local training backend failed",
        "invalid_backend": "the local training backend is invalid",
        "invalid_examples": "local examples could not be read",
        "invalid_update_transform": "an update transform is invalid",
        "update_transform_failed": "an update transform failed",
        "network_egress_attempted": "local training attempted network egress",
        "tensor_mismatch": "the update could not be read",
        "backend_not_resumable": "the training session cannot be checkpointed",
        "checkpoint_store_failed": "the checkpoint could not be written",
        "checkpoint_unreadable": "the checkpoint could not be read",
        "privacy_charge_refused": "the privacy accountant refused the release",
        "invalid_checkpointer": "the training checkpointer is invalid",
    }
)


def _guarded(call: Callable[[], _T], code: str = "backend_failed") -> _T:
    # Backend and hook errors can carry arbitrary text, including example
    # content, so none of them is propagated or chained. The replacement is
    # raised after the except block, which leaves no __context__ behind.
    failure = code
    try:
        return call()
    except Exception as error:
        if _is_egress_error(error):
            failure = "network_egress_attempted"
    _fail(failure, _FAILURE_MESSAGES[failure])


def _seed_commitment(key: bytes) -> str:
    return hmac.new(key, b"checkpoint-seed-commitment", hashlib.sha256).hexdigest()


def _restore(session: object, attempt: FederatedTrainingAttempt) -> int:
    resumable = _guarded(
        lambda: all(
            callable(getattr(session, name, None))
            for name in ("export_private_state", "restore_private_state")
        ),
        "backend_not_resumable",
    )
    if not resumable:
        _fail("backend_not_resumable", "the training session cannot be checkpointed")
    state = attempt.session_state
    if state is not None:
        _guarded(lambda: session.restore_private_state(state))
    _reconcile_steps(session, attempt.completed_steps)
    return attempt.completed_steps


def _reconcile_steps(session: object, expected: int) -> None:
    completed = _guarded(lambda: session.completed_steps)
    if type(completed) is not int or completed != expected:
        _fail("checkpoint_step_mismatch", "session steps do not match the attempt")


def _export_state(session: object) -> bytes:
    state = _guarded(session.export_private_state)
    if type(state) is not bytes:
        _fail("backend_not_resumable", "the training session cannot be checkpointed")
    return state


def _round_key(seed: int, manifest_digest: str) -> bytes:
    return hmac.new(
        _SEED_DOMAIN + str(seed).encode("ascii"),
        manifest_digest.encode("ascii"),
        hashlib.sha256,
    ).digest()


def _epoch_order(key: bytes, epoch: int, count: int) -> list[int]:
    # A keyed hash ordering is a permutation that does not depend on the
    # Python version, unlike random.shuffle.
    prefix = hashlib.sha256(key + b"order" + epoch.to_bytes(4, "big"))

    def rank(index: int) -> bytes:
        digest = prefix.copy()
        digest.update(index.to_bytes(8, "big"))
        return digest.digest()

    return sorted(range(count), key=rank)


def _allowlist(
    parameters: Sequence[FederatedParameterMetadata],
) -> dict[str, FederatedParameterMetadata]:
    if (
        isinstance(parameters, (str, bytes))
        or not isinstance(parameters, Sequence)
        or not parameters
        or any(type(item) is not FederatedParameterMetadata for item in parameters)
        or len({item.name for item in parameters}) != len(parameters)
    ):
        raise TypeError(
            "parameters must be a non-empty FederatedParameterMetadata list"
        )
    return {item.name: item for item in sorted(parameters, key=lambda item: item.name)}


def _validated_delta(
    delta: object, parameters: Sequence[FederatedParameterMetadata]
) -> Mapping[str, FederatedAdapterTensor]:
    expected = _allowlist(parameters)
    if not isinstance(delta, Mapping):
        _fail("tensor_mismatch", "the update is not a mapping of tensors")
    entries = _guarded(lambda: dict(delta.items()), "tensor_mismatch")
    if any(type(name) is not str or name not in expected for name in entries):
        _fail("undeclared_parameter", "the update contains an undeclared parameter")
    if len(entries) != len(expected):
        _fail("missing_parameter", "the update is missing a declared parameter")
    for name, parameter in expected.items():
        tensor = entries[name]
        if (
            type(tensor) is not FederatedAdapterTensor
            or tensor.shape != parameter.shape
            or tensor.dtype != parameter.dtype
        ):
            _fail("tensor_mismatch", "a tensor does not match the allowlist")
        if not tensor.all_finite():
            _fail("non_finite_update", "the update has a non-finite value")
    return MappingProxyType({name: entries[name] for name in expected})


def _pack(numbers: tuple[float, ...], dtype: str) -> bytes | None:
    try:
        if dtype == "bfloat16":
            words = struct.unpack(
                f"<{len(numbers)}I", struct.pack(f"<{len(numbers)}f", *numbers)
            )
            return b"".join(_bfloat16_word(word) for word in words)
        return struct.pack(f"<{len(numbers)}{_STRUCT_CODES[dtype]}", *numbers)
    except (OverflowError, struct.error):
        return None


def _parse_header(raw: bytes) -> object:
    try:
        return json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):
        pass
    _fail("invalid_adapter_delta", "adapter delta header is malformed")


def _int_list(value: object) -> bool:
    return type(value) is list and all(type(item) is int for item in value)


def _bfloat16_word(word: int) -> bytes:
    if word & 0x7F800000 == 0x7F800000 and word & 0x007FFFFF:
        upper = (word >> 16) | 0x0040
    else:
        upper = (word + 0x7FFF + ((word >> 16) & 1)) >> 16
    return (upper & 0xFFFF).to_bytes(2, "little")


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_adapter_delta", "adapter delta header is malformed")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    _fail("invalid_adapter_delta", "adapter delta header is malformed")


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedLocalTrainingError(code, message)


__all__ = [
    "FEDERATED_ADAPTER_DELTA_SCHEMA_VERSION",
    "FEDERATED_ADAPTER_DTYPE_ITEMSIZES",
    "FEDERATED_LOCAL_TRAINER_ERROR_CODES",
    "FEDERATED_LOCAL_UPDATE_SCHEMA_VERSION",
    "FEDERATED_UPDATE_TRANSFORM_ORDER",
    "MAX_FEDERATED_LOCAL_EXAMPLES",
    "MAX_FEDERATED_LOCAL_STEPS",
    "FederatedAdapterTensor",
    "FederatedAdapterTrainingBackend",
    "FederatedAdapterTrainingSession",
    "FederatedLocalAdapterTrainer",
    "FederatedLocalAdapterUpdate",
    "FederatedLocalTrainingConfig",
    "FederatedLocalTrainingError",
    "FederatedLocalTrainingPlan",
    "FederatedLocalTrainingResult",
    "FederatedLocalUpdateReport",
    "FederatedUpdateTransform",
    "FederatedUpdateTransformContext",
    "adapter_update_digest",
    "decode_adapter_delta",
    "decode_adapter_update",
    "encode_adapter_delta",
    "encode_adapter_update",
]
