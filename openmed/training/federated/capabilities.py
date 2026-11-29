"""Versioned, content-free capability envelopes for federated clients.

A site describes what it can run, never what it holds. The envelope covers the
protocol versions and mechanisms it supports, its training backends and
adapter formats, a coarse compute class, a banded example count, and the
privacy limits it insists on. It has no field for a site identifier, path,
endpoint, exact count, metric, or example, and strict parsing rejects any
extra field, so an over-disclosing report fails closed.

Every rejection raises :class:`FederatedCapabilityError` with a stable
``code`` from :data:`FEDERATED_CAPABILITY_ERROR_CODES` and a message that
never contains submitted values. Comparing an envelope with a round's
requirements is a separate concern; this module only validates the envelope
and its support for a protocol profile.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, NoReturn, TypeVar

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.protocol import (
    REQUIRED_FEDERATED_MECHANISMS,
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated_status import DEFAULT_FEDERATED_MINIMUM_GROUP_SIZE
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_CLIENT_CAPABILITIES_SCHEMA_VERSION: Final = (
    "openmed.training.federated.client_capabilities.v1"
)
MAX_FEDERATED_MINIMUM_GROUP_SIZE: Final = 10_000
MAX_FEDERATED_EPSILON: Final = 100.0
MAX_FEDERATED_DELTA: Final = 1e-3

FEDERATED_CAPABILITY_ERROR_CODES: Final = frozenset(
    {
        "invalid_fields",
        "invalid_json",
        "unsupported_schema",
        "invalid_protocol_versions",
        "invalid_mechanisms",
        "missing_required_mechanism",
        "invalid_training_backends",
        "invalid_adapter_formats",
        "invalid_resource_class",
        "invalid_deterministic_kernels",
        "invalid_example_count",
        "invalid_privacy_limits",
        "inconsistent_privacy_limits",
        "unsupported_protocol_version",
        "privacy_limits_not_allowed",
    }
)
"""Closed set of stable rejection codes."""

_DOMAIN: Final = b"openmed.training.federated.client_capabilities.v1\0"
_PROTOCOL_VERSION: Final = re.compile(r"v[1-9][0-9]{0,3}\Z")
_MAX_PROTOCOL_VERSIONS: Final = 8
_MAX_JSON_CHARACTERS: Final = 16 * 1024
_FIELDS: Final = frozenset(
    {
        "schema_version",
        "protocol_versions",
        "mechanisms",
        "training_backends",
        "adapter_formats",
        "resource_class",
        "deterministic_kernels",
        "example_count_band",
        "privacy_limits",
    }
)
_LIMIT_FIELDS: Final = frozenset(
    {
        "minimum_group_size",
        "requires_clipping",
        "requires_dp_noise",
        "max_epsilon",
        "max_delta",
    }
)


class FederatedCapabilityError(ValueError, LegacyRootedError):
    """Raised for an invalid capability envelope without echoing its values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable rejection code from :data:`FEDERATED_CAPABILITY_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


class FederatedTrainingBackend(str, Enum):
    """Training backends a client can run."""

    TORCH = "torch"
    MLX = "mlx"
    ONNX = "onnx"
    COREML = "coreml"

    def __str__(self) -> str:
        return self.value


class FederatedAdapterFormat(str, Enum):
    """Adapter update representations a client can submit."""

    DENSE = "dense"

    def __str__(self) -> str:
        return self.value


class FederatedResourceClass(str, Enum):
    """Ordered, coarse compute classes; no hardware detail is reported."""

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    XLARGE = "xlarge"

    def __str__(self) -> str:
        return self.value


class FederatedExampleCountBand(str, Enum):
    """Coarse bands that replace an exact local example count."""

    BELOW_100 = "below_100"
    FROM_100_TO_999 = "100_to_999"
    FROM_1000_TO_9999 = "1000_to_9999"
    FROM_10000_TO_99999 = "10000_to_99999"
    AT_LEAST_100000 = "100000_or_more"

    def __str__(self) -> str:
        return self.value


_BAND_FLOORS: Final = (
    (100_000, FederatedExampleCountBand.AT_LEAST_100000),
    (10_000, FederatedExampleCountBand.FROM_10000_TO_99999),
    (1_000, FederatedExampleCountBand.FROM_1000_TO_9999),
    (100, FederatedExampleCountBand.FROM_100_TO_999),
)

_Member = TypeVar("_Member", bound=Enum)


def example_count_band(count: int) -> FederatedExampleCountBand:
    """Return the band for a local example count, computed on the site.

    Call this locally and report only the band; the exact count never enters
    an envelope.

    Raises:
        FederatedCapabilityError: If ``count`` is not a non-negative integer.
    """

    if type(count) is not int or count < 0:
        raise FederatedCapabilityError(
            "invalid_example_count", "example count must be a non-negative integer"
        )
    for floor, band in _BAND_FLOORS:
        if count >= floor:
            return band
    return FederatedExampleCountBand.BELOW_100


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedPrivacyLimits:
    """Privacy limits a site requires before it will contribute.

    Args:
        minimum_group_size: Smallest group the site accepts for any release,
            at least ``DEFAULT_FEDERATED_MINIMUM_GROUP_SIZE``.
        requires_clipping: Whether updates must be L2 clipped.
        requires_dp_noise: Whether rounds must add Gaussian noise; implies
            clipping.
        max_epsilon: Largest per-round epsilon accepted; required with noise.
        max_delta: Largest per-round delta accepted; required with noise.
    """

    minimum_group_size: int
    requires_clipping: bool
    requires_dp_noise: bool
    max_epsilon: float | None = None
    max_delta: float | None = None

    def __post_init__(self) -> None:
        if (
            type(self.minimum_group_size) is not int
            or not DEFAULT_FEDERATED_MINIMUM_GROUP_SIZE
            <= self.minimum_group_size
            <= MAX_FEDERATED_MINIMUM_GROUP_SIZE
        ):
            _fail("invalid_privacy_limits", "invalid minimum group size")
        if type(self.requires_clipping) is not bool:
            _fail("invalid_privacy_limits", "invalid clipping requirement")
        if type(self.requires_dp_noise) is not bool:
            _fail("invalid_privacy_limits", "invalid noise requirement")
        if self.requires_dp_noise:
            if not self.requires_clipping:
                _fail("inconsistent_privacy_limits", "noise requires clipping")
            epsilon = _bounded_float(self.max_epsilon, MAX_FEDERATED_EPSILON)
            delta = _bounded_float(self.max_delta, MAX_FEDERATED_DELTA)
            object.__setattr__(self, "max_epsilon", epsilon)
            object.__setattr__(self, "max_delta", delta)
        elif self.max_epsilon is not None or self.max_delta is not None:
            _fail("inconsistent_privacy_limits", "privacy budget requires noise")

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the limits."""

        return {
            "minimum_group_size": self.minimum_group_size,
            "requires_clipping": self.requires_clipping,
            "requires_dp_noise": self.requires_dp_noise,
            "max_epsilon": self.max_epsilon,
            "max_delta": self.max_delta,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedClientCapabilities:
    """An immutable, content-free description of what one client can run.

    Set-valued fields are normalized to sorted order. Field names
    ``training_backends``, ``adapter_formats``, ``resource_class`` and
    ``deterministic_kernels`` follow the capability-compatibility preflight
    planned for round requirements.

    Args:
        protocol_versions: Supported protocol versions such as ``v1``.
        mechanisms: Supported mechanisms; must include every
            :data:`REQUIRED_FEDERATED_MECHANISMS` member.
        training_backends: Supported training backends.
        adapter_formats: Supported adapter update formats.
        resource_class: Coarse compute class.
        deterministic_kernels: Whether the client can run deterministic kernels.
        example_count_band: Banded local example count.
        privacy_limits: Limits the site requires.
        schema_version: Exact supported envelope schema identifier.

    Raises:
        FederatedCapabilityError: If a field is malformed or the declared
            privacy limits need a mechanism the client does not support.
    """

    protocol_versions: tuple[str, ...]
    mechanisms: tuple[FederatedMechanism, ...]
    training_backends: tuple[FederatedTrainingBackend, ...]
    adapter_formats: tuple[FederatedAdapterFormat, ...]
    resource_class: FederatedResourceClass
    deterministic_kernels: bool
    example_count_band: FederatedExampleCountBand
    privacy_limits: FederatedPrivacyLimits
    schema_version: str = FEDERATED_CLIENT_CAPABILITIES_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not str
            or self.schema_version != FEDERATED_CLIENT_CAPABILITIES_SCHEMA_VERSION
        ):
            _fail("unsupported_schema", "unsupported capability schema")
        versions = self.protocol_versions
        if (
            type(versions) is not tuple
            or not 1 <= len(versions) <= _MAX_PROTOCOL_VERSIONS
            or any(
                type(item) is not str or _PROTOCOL_VERSION.fullmatch(item) is None
                for item in versions
            )
            or len(set(versions)) != len(versions)
        ):
            _fail("invalid_protocol_versions", "invalid protocol versions")
        mechanisms = _members(
            self.mechanisms, FederatedMechanism, "invalid_mechanisms", "mechanisms"
        )
        if not REQUIRED_FEDERATED_MECHANISMS <= set(mechanisms):
            _fail("missing_required_mechanism", "a required mechanism is missing")
        backends = _members(
            self.training_backends,
            FederatedTrainingBackend,
            "invalid_training_backends",
            "training backends",
        )
        formats = _members(
            self.adapter_formats,
            FederatedAdapterFormat,
            "invalid_adapter_formats",
            "adapter formats",
        )
        if type(self.resource_class) is not FederatedResourceClass:
            _fail("invalid_resource_class", "invalid resource class")
        if type(self.deterministic_kernels) is not bool:
            _fail("invalid_deterministic_kernels", "invalid deterministic kernels")
        if type(self.example_count_band) is not FederatedExampleCountBand:
            _fail("invalid_example_count", "invalid example count band")
        limits = self.privacy_limits
        if type(limits) is not FederatedPrivacyLimits:
            _fail("invalid_privacy_limits", "invalid privacy limits")
        if limits.requires_clipping and (
            FederatedMechanism.L2_UPDATE_CLIPPING not in mechanisms
        ):
            _fail("inconsistent_privacy_limits", "clipping is required but missing")
        if limits.requires_dp_noise and (
            FederatedMechanism.GAUSSIAN_DP_NOISE not in mechanisms
        ):
            _fail("inconsistent_privacy_limits", "noise is required but missing")
        object.__setattr__(self, "protocol_versions", tuple(sorted(versions)))
        object.__setattr__(self, "mechanisms", mechanisms)
        object.__setattr__(self, "training_backends", backends)
        object.__setattr__(self, "adapter_formats", formats)

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the envelope."""

        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        return "sha256:" + hashlib.sha256(_DOMAIN + canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping in canonical member order."""

        return {
            "schema_version": self.schema_version,
            "protocol_versions": list(self.protocol_versions),
            "mechanisms": [member.value for member in self.mechanisms],
            "training_backends": [member.value for member in self.training_backends],
            "adapter_formats": [member.value for member in self.adapter_formats],
            "resource_class": self.resource_class.value,
            "deterministic_kernels": self.deterministic_kernels,
            "example_count_band": self.example_count_band.value,
            "privacy_limits": self.privacy_limits.to_dict(),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return (
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> FederatedClientCapabilities:
        """Validate a JSON-style mapping with exactly the envelope fields.

        Raises:
            FederatedCapabilityError: With ``invalid_fields`` for any missing or
                extra field, including identifying or value-bearing ones.
        """

        payload = _require_fields(payload, _FIELDS)
        limits = _require_fields(payload["privacy_limits"], _LIMIT_FIELDS)
        versions = payload["protocol_versions"]
        if type(versions) is not list:
            _fail("invalid_protocol_versions", "invalid protocol versions")
        return cls(
            schema_version=payload["schema_version"],
            protocol_versions=tuple(versions),
            mechanisms=_parse(
                payload["mechanisms"], FederatedMechanism, "invalid_mechanisms"
            ),
            training_backends=_parse(
                payload["training_backends"],
                FederatedTrainingBackend,
                "invalid_training_backends",
            ),
            adapter_formats=_parse(
                payload["adapter_formats"],
                FederatedAdapterFormat,
                "invalid_adapter_formats",
            ),
            resource_class=_parse_one(
                payload["resource_class"],
                FederatedResourceClass,
                "invalid_resource_class",
            ),
            deterministic_kernels=payload["deterministic_kernels"],
            example_count_band=_parse_one(
                payload["example_count_band"],
                FederatedExampleCountBand,
                "invalid_example_count",
            ),
            privacy_limits=FederatedPrivacyLimits(**limits),
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FederatedClientCapabilities:
        """Parse bounded JSON, rejecting duplicate keys and non-finite numbers.

        Raises:
            FederatedCapabilityError: On invalid JSON or an invalid envelope.
        """

        if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
            _fail("invalid_json", "invalid capability JSON")
        try:
            decoded = json.loads(
                payload,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
        except FederatedCapabilityError as error:
            raise FederatedCapabilityError(error.code, str(error)) from None
        except (ValueError, RecursionError):
            raise FederatedCapabilityError(
                "invalid_json", "invalid capability JSON"
            ) from None
        return cls.from_dict(decoded)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def require_profile_support(
    capabilities: FederatedClientCapabilities, profile: FederatedProtocolProfile
) -> None:
    """Fail unless a client can take part in rounds under ``profile``.

    The client must support the profile's protocol version, and the profile
    must allow every mechanism the client's privacy limits require.

    Raises:
        FederatedCapabilityError: With ``unsupported_protocol_version`` or
            ``privacy_limits_not_allowed``.
        TypeError: If either argument has the wrong type.
    """

    if type(capabilities) is not FederatedClientCapabilities:
        raise TypeError("capabilities must be FederatedClientCapabilities")
    if type(profile) is not FederatedProtocolProfile:
        raise TypeError("profile must be FederatedProtocolProfile")
    if profile.protocol_version not in capabilities.protocol_versions:
        _fail("unsupported_protocol_version", "protocol version is not supported")
    limits = capabilities.privacy_limits
    required = []
    if limits.requires_clipping:
        required.append(FederatedMechanism.L2_UPDATE_CLIPPING)
    if limits.requires_dp_noise:
        required.append(FederatedMechanism.GAUSSIAN_DP_NOISE)
    if not all(profile.allows(mechanism) for mechanism in required):
        _fail("privacy_limits_not_allowed", "profile does not allow required privacy")


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedCapabilityError(code, message)


def _bounded_float(value: object, maximum: float) -> float:
    if type(value) not in (int, float) or isinstance(value, bool):
        _fail("invalid_privacy_limits", "invalid privacy budget")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number) or not 0.0 < number <= maximum:
        _fail("invalid_privacy_limits", "invalid privacy budget")
    return number


def _members(
    value: object, kind: type[_Member], code: str, field: str
) -> tuple[_Member, ...]:
    if (
        type(value) is not tuple
        or not value
        or any(type(member) is not kind for member in value)
        or len(set(value)) != len(value)
    ):
        _fail(code, f"invalid {field}")
    return tuple(sorted(value, key=lambda member: member.value))


def _parse(value: object, kind: type[_Member], code: str) -> tuple[_Member, ...]:
    if type(value) is not list or not 1 <= len(value) <= len(kind):
        _fail(code, "invalid capability list")
    return tuple(_parse_one(item, kind, code) for item in value)


def _parse_one(value: object, kind: type[_Member], code: str) -> _Member:
    known = {member.value: member for member in kind}
    if type(value) is not str or value not in known:
        _fail(code, "unknown capability value")
    return known[value]


def _require_fields(payload: object, expected: frozenset[str]) -> dict[str, Any]:
    if (
        type(payload) is not dict
        or any(type(key) is not str for key in payload)
        or payload.keys() != expected
    ):
        _fail("invalid_fields", "invalid capability fields")
    return payload


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_json", "duplicate capability fields")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    _fail("invalid_json", "non-finite capability number")


__all__ = [
    "FEDERATED_CAPABILITY_ERROR_CODES",
    "FEDERATED_CLIENT_CAPABILITIES_SCHEMA_VERSION",
    "MAX_FEDERATED_DELTA",
    "MAX_FEDERATED_EPSILON",
    "MAX_FEDERATED_MINIMUM_GROUP_SIZE",
    "FederatedAdapterFormat",
    "FederatedCapabilityError",
    "FederatedClientCapabilities",
    "FederatedExampleCountBand",
    "FederatedPrivacyLimits",
    "FederatedResourceClass",
    "FederatedTrainingBackend",
    "example_count_band",
    "require_profile_support",
]
