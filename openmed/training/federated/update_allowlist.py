"""Screen received adapter updates against a round's parameter allowlist.

The released :mod:`openmed.training.federated_update_metadata` contract checks
what a client *declares*. This module checks what it actually *sent*. A
received update is a mapping from entry name to tensor. Every entry must be
an allowlisted adapter parameter from the verified round manifest, with the
exact shape and dtype, a byte size that matches them, and only finite values.
Anything else quarantines the whole update before aggregation. That includes
an unexpected parameter (for example a base-model tensor or optimizer state),
a missing parameter, or a non-tensor attachment.

Tensors are read through the small :class:`FederatedTensor` protocol, so this
module imports no numerical library. :class:`FederatedDenseTensor` is a
standard-library implementation for small and synthetic updates. Screening
results carry codes, counts and allowlisted parameter names only. They never
include tensor values or the names of unexpected entries, which a malicious
client could use as a covert channel.
"""

from __future__ import annotations

import inspect
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, Protocol, runtime_checkable

from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated_update_metadata import FederatedParameterMetadata
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_UPDATE_SCREENING_SCHEMA_VERSION: Final = (
    "openmed.training.federated.update_screening.v1"
)
FEDERATED_DTYPE_ITEMSIZES: Final[Mapping[str, int]] = MappingProxyType(
    {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}
)
"""Bytes per element for every dtype the update policy accepts."""

MAX_FEDERATED_UPDATE_ENTRIES: Final = 4096
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")


@runtime_checkable
class FederatedTensor(Protocol):
    """Read-only view of one received tensor.

    Adapters for numerical libraries implement this protocol outside this
    module. ``dtype`` must use the update-policy names, such as ``float32``.
    """

    @property
    def shape(self) -> tuple[int, ...]:
        """Dimensions of the tensor."""

    @property
    def dtype(self) -> str:
        """Element dtype name."""

    @property
    def nbytes(self) -> int:
        """Size of the tensor data in bytes."""

    def all_finite(self) -> bool:
        """Return whether every element is finite."""


class FederatedUpdateDecision(str, Enum):
    """Whether an update may enter aggregation."""

    ACCEPTED = "accepted"
    QUARANTINED = "quarantined"

    def __str__(self) -> str:
        return self.value


class FederatedQuarantineReason(str, Enum):
    """Stable reasons an update is quarantined."""

    ENTRY_LIMIT_EXCEEDED = "entry_limit_exceeded"
    INVALID_ENTRY_NAME = "invalid_entry_name"
    UNEXPECTED_PARAMETER = "unexpected_parameter"
    NON_TENSOR_ATTACHMENT = "non_tensor_attachment"
    MISSING_PARAMETER = "missing_parameter"
    SHAPE_MISMATCH = "shape_mismatch"
    DTYPE_MISMATCH = "dtype_mismatch"
    BYTE_SIZE_MISMATCH = "byte_size_mismatch"
    NON_FINITE_VALUES = "non_finite_values"
    UNREADABLE_TENSOR = "unreadable_tensor"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class FederatedDenseTensor:
    """A small dense tensor backed by a tuple of Python numbers.

    Args:
        shape: Positive dimensions.
        dtype: An update-policy dtype name.
        values: Row-major element values; their count must match ``shape``.

    Raises:
        ValueError: If the shape, dtype or value count is invalid. The message
            never includes values.
    """

    shape: tuple[int, ...]
    dtype: str
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if (
            type(self.shape) is not tuple
            or not self.shape
            or any(type(item) is not int or item < 1 for item in self.shape)
        ):
            raise ValueError("invalid dense tensor shape")
        if self.dtype not in FEDERATED_DTYPE_ITEMSIZES:
            raise ValueError("unsupported dense tensor dtype")
        if type(self.values) is not tuple or len(self.values) != math.prod(self.shape):
            raise ValueError("dense tensor value count does not match its shape")
        if any(type(item) not in (int, float) for item in self.values):
            raise ValueError("dense tensor values must be numbers")

    @property
    def nbytes(self) -> int:
        """Return the element count times the dtype item size."""

        return len(self.values) * FEDERATED_DTYPE_ITEMSIZES[self.dtype]

    def all_finite(self) -> bool:
        """Return whether every value is finite."""

        return all(math.isfinite(item) for item in self.values)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedUpdateScreening:
    """Value-free outcome of screening one update.

    Attributes:
        manifest_digest: Digest of the round manifest the allowlist came from.
        decision: ``accepted`` only when no reason was found.
        reasons: Sorted, unique quarantine reasons.
        parameter_findings: ``(allowlisted name, reason)`` pairs, sorted.
        unexpected_entry_count: Entries that are not allowlisted, including
            attachments and invalid names.
        accepted_parameter_count: Allowlisted parameters that passed every
            check.
        schema_version: Screening record schema identifier.
    """

    manifest_digest: str
    decision: FederatedUpdateDecision
    reasons: tuple[FederatedQuarantineReason, ...]
    parameter_findings: tuple[tuple[str, FederatedQuarantineReason], ...]
    unexpected_entry_count: int
    accepted_parameter_count: int
    schema_version: str = FEDERATED_UPDATE_SCREENING_SCHEMA_VERSION

    @property
    def accepted(self) -> bool:
        """Return whether the update may enter aggregation."""

        return self.decision is FederatedUpdateDecision.ACCEPTED

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned, value-free mapping."""

        return {
            "schema_version": self.schema_version,
            "manifest_digest": self.manifest_digest,
            "decision": self.decision.value,
            "reasons": [reason.value for reason in self.reasons],
            "parameter_findings": [
                {"parameter": name, "reason": reason.value}
                for name, reason in self.parameter_findings
            ],
            "unexpected_entry_count": self.unexpected_entry_count,
            "accepted_parameter_count": self.accepted_parameter_count,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


@dataclass(frozen=True, slots=True)
class FederatedUpdateAllowlist:
    """The parameter allowlist of one verified round manifest.

    Build it with :meth:`from_manifest` after the manifest has been verified
    against its trusted digest.
    """

    manifest_digest: str
    parameters: tuple[FederatedParameterMetadata, ...]

    def __post_init__(self) -> None:
        if type(self.manifest_digest) is not str or not _DIGEST.fullmatch(
            self.manifest_digest
        ):
            raise ValueError("invalid manifest digest reference")
        if (
            type(self.parameters) is not tuple
            or not self.parameters
            or any(
                type(item) is not FederatedParameterMetadata for item in self.parameters
            )
            or len({item.name for item in self.parameters}) != len(self.parameters)
        ):
            raise ValueError("invalid parameter allowlist")

    @classmethod
    def from_manifest(
        cls, manifest: FederatedRoundManifest
    ) -> FederatedUpdateAllowlist:
        """Return the allowlist the manifest's update policy declares.

        Raises:
            TypeError: If ``manifest`` is not a :class:`FederatedRoundManifest`.
        """

        if type(manifest) is not FederatedRoundManifest:
            raise TypeError("manifest must be FederatedRoundManifest")
        return cls(manifest.digest, manifest.update_policy.parameters)

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def screen(self, update: Mapping[object, object]) -> FederatedUpdateScreening:
        """Screen a received update and decide whether to quarantine it.

        Args:
            update: Mapping from entry name to tensor, as received.

        Returns:
            A value-free screening record. Quarantined updates must not be
            aggregated.
        """

        if not isinstance(update, Mapping):
            return self._result(
                {FederatedQuarantineReason.NON_TENSOR_ATTACHMENT}, [], 1, 0
            )
        try:
            size = len(update)
        except Exception:
            size = MAX_FEDERATED_UPDATE_ENTRIES + 1
        if size > MAX_FEDERATED_UPDATE_ENTRIES:
            return self._result(
                {FederatedQuarantineReason.ENTRY_LIMIT_EXCEEDED}, [], size, 0
            )

        expected = {parameter.name: parameter for parameter in self.parameters}
        reasons: set[FederatedQuarantineReason] = set()
        findings: list[tuple[str, FederatedQuarantineReason]] = []
        unexpected = 0
        accepted = 0
        seen: set[str] = set()
        try:
            entries = list(update.items())
        except Exception:
            return self._result({FederatedQuarantineReason.UNREADABLE_TENSOR}, [], 0, 0)
        for name, tensor in entries:
            if type(name) is not str:
                reasons.add(FederatedQuarantineReason.INVALID_ENTRY_NAME)
                unexpected += 1
                continue
            parameter = expected.get(name)
            if parameter is None:
                reasons.add(
                    FederatedQuarantineReason.UNEXPECTED_PARAMETER
                    if _is_tensor(tensor)
                    else FederatedQuarantineReason.NON_TENSOR_ATTACHMENT
                )
                unexpected += 1
                continue
            seen.add(name)
            problem = _tensor_problem(parameter, tensor)
            if problem is None:
                accepted += 1
            else:
                reasons.add(problem)
                findings.append((name, problem))
        for name in sorted(set(expected) - seen):
            reasons.add(FederatedQuarantineReason.MISSING_PARAMETER)
            findings.append((name, FederatedQuarantineReason.MISSING_PARAMETER))
        return self._result(reasons, findings, unexpected, accepted)

    def _result(
        self,
        reasons: set[FederatedQuarantineReason],
        findings: Sequence[tuple[str, FederatedQuarantineReason]],
        unexpected: int,
        accepted: int,
    ) -> FederatedUpdateScreening:
        return FederatedUpdateScreening(
            manifest_digest=self.manifest_digest,
            decision=(
                FederatedUpdateDecision.QUARANTINED
                if reasons
                else FederatedUpdateDecision.ACCEPTED
            ),
            reasons=tuple(sorted(reasons, key=lambda reason: reason.value)),
            parameter_findings=tuple(
                sorted(findings, key=lambda item: (item[0], item[1].value))
            ),
            unexpected_entry_count=unexpected,
            accepted_parameter_count=accepted,
        )


def _is_tensor(value: object) -> bool:
    # Look attributes up statically: a protocol isinstance() check runs property
    # getters on Python 3.11, and an untrusted getter may raise.
    sentinel = object()
    try:
        return all(
            inspect.getattr_static(value, name, sentinel) is not sentinel
            for name in ("shape", "dtype", "nbytes", "all_finite")
        )
    except Exception:
        return False


def _tensor_problem(
    parameter: FederatedParameterMetadata, tensor: object
) -> FederatedQuarantineReason | None:
    if not _is_tensor(tensor):
        return FederatedQuarantineReason.NON_TENSOR_ATTACHMENT
    try:
        shape = tensor.shape
        dtype = tensor.dtype
        nbytes = tensor.nbytes
        if not isinstance(shape, tuple) or any(type(item) is not int for item in shape):
            return FederatedQuarantineReason.SHAPE_MISMATCH
        if tuple(shape) != parameter.shape:
            return FederatedQuarantineReason.SHAPE_MISMATCH
        if type(dtype) is not str or dtype != parameter.dtype:
            return FederatedQuarantineReason.DTYPE_MISMATCH
        expected_bytes = parameter.element_count * FEDERATED_DTYPE_ITEMSIZES[dtype]
        if type(nbytes) is not int or nbytes != expected_bytes:
            return FederatedQuarantineReason.BYTE_SIZE_MISMATCH
        if tensor.all_finite() is not True:
            return FederatedQuarantineReason.NON_FINITE_VALUES
    except Exception:
        return FederatedQuarantineReason.UNREADABLE_TENSOR
    return None


__all__ = [
    "FEDERATED_DTYPE_ITEMSIZES",
    "FEDERATED_UPDATE_SCREENING_SCHEMA_VERSION",
    "MAX_FEDERATED_UPDATE_ENTRIES",
    "FederatedDenseTensor",
    "FederatedQuarantineReason",
    "FederatedTensor",
    "FederatedUpdateAllowlist",
    "FederatedUpdateDecision",
    "FederatedUpdateScreening",
]
