"""Versioned, digest-identified protocol profile for experimental private learning.

A protocol profile declares which protocol version, mechanisms, round phases,
trust assumptions and threats a federation runs under. Round manifests and
other private-learning records reference a profile by its ``digest`` instead of
copying it, so a changed profile can never be mistaken for the reviewed one.

The profile is a declaration, not an enforcement point: each mechanism is
enforced by the module that implements it. Custom cryptographic primitives are
not allowed; :data:`FEDERATED_CRYPTOGRAPHIC_PRIMITIVES` names the only approved
implementations. See ``docs/training/federated-protocol-profile.md`` and the
draft threat model in ``docs/security/federated-learning-threat-model.md``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, Mapping, TypeVar

from openmed.core.errors import LegacyRootedError
from openmed.training.federated_schedule import (
    FEDERATED_SCHEDULE_PHASES,
    FederatedSchedulePhase,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_PROTOCOL_PROFILE_SCHEMA_VERSION: Final = (
    "openmed.training.federated.protocol_profile.v1"
)
FEDERATED_PROTOCOL_VERSION: Final = "v1"
SUPPORTED_FEDERATED_PROTOCOL_VERSIONS: Final = frozenset({FEDERATED_PROTOCOL_VERSION})

_DOMAIN: Final = b"openmed.training.federated.protocol_profile.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_MAX_JSON_CHARACTERS: Final = 64 * 1024
_FIELDS: Final = frozenset(
    {
        "schema_version",
        "protocol_version",
        "mechanisms",
        "round_phases",
        "trust_assumptions",
        "threats",
    }
)


class FederatedProtocolError(ValueError, LegacyRootedError):
    """Raised for an invalid protocol profile without echoing submitted values.

    It is a :class:`ValueError` and is rooted under ``OpenMedError`` with the
    stable code ``federated_protocol_error``.
    """


class FederatedMechanism(str, Enum):
    """Closed catalogue of privacy and integrity mechanisms a profile may allow."""

    SHA256_DIGEST = "sha256_digest"
    ED25519_SIGNATURE = "ed25519_signature"
    PARAMETER_ALLOWLIST = "parameter_allowlist"
    MINIMUM_GROUP_THRESHOLD = "minimum_group_threshold"
    L2_UPDATE_CLIPPING = "l2_update_clipping"
    GAUSSIAN_DP_NOISE = "gaussian_dp_noise"

    def __str__(self) -> str:
        return self.value


class FederatedTrustAssumption(str, Enum):
    """Assumptions every security claim of the v1 protocol depends on."""

    SITE_RETAINS_RAW_DATA = "site_retains_raw_data"
    SITE_HOLDS_SIGNING_KEY = "site_holds_signing_key"
    COORDINATOR_HONEST_BUT_CURIOUS = "coordinator_honest_but_curious"
    PINNED_BASE_MODEL = "pinned_base_model"
    AUTHENTICATED_TRANSPORT = "authenticated_transport"
    COLLUSION_BELOW_GROUP_THRESHOLD = "collusion_below_group_threshold"
    LOOSELY_SYNCHRONIZED_CLOCKS = "loosely_synchronized_clocks"
    DISTINCT_ENROLLED_SITES = "distinct_enrolled_sites"

    def __str__(self) -> str:
        return self.value


class FederatedThreat(str, Enum):
    """Threat identifiers from the federated-learning threat model."""

    HONEST_BUT_CURIOUS_CLIENT = "honest_but_curious_client"
    MALICIOUS_CLIENT = "malicious_client"
    COORDINATOR_COMPROMISE = "coordinator_compromise"
    COLLUSION = "collusion"
    DROPOUT = "dropout"
    REPLAY = "replay"
    DOWNGRADE = "downgrade"
    METADATA_LEAKAGE = "metadata_leakage"
    MODEL_POISONING = "model_poisoning"
    KEY_COMPROMISE = "key_compromise"
    AVAILABILITY = "availability"
    MALICIOUS_COORDINATOR = "malicious_coordinator"
    SYBIL_SITES = "sybil_sites"
    UPDATE_INVERSION = "update_inversion"
    DIFFERENCING = "differencing"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True)
class FederatedCryptographicPrimitive:
    """An approved, pinned implementation of a cryptographic mechanism.

    Args:
        mechanism: Mechanism the implementation provides.
        implementation: Importable module path of the implementation.
        requirement: Distribution requirement; ``python-stdlib`` for the
            Python standard library.
        license: SPDX license expression of the distribution.
    """

    mechanism: FederatedMechanism
    implementation: str
    requirement: str
    license: str


FEDERATED_CRYPTOGRAPHIC_PRIMITIVES: Final[
    Mapping[FederatedMechanism, FederatedCryptographicPrimitive]
] = MappingProxyType(
    {
        FederatedMechanism.SHA256_DIGEST: FederatedCryptographicPrimitive(
            FederatedMechanism.SHA256_DIGEST, "hashlib", "python-stdlib", "PSF-2.0"
        ),
        FederatedMechanism.ED25519_SIGNATURE: FederatedCryptographicPrimitive(
            FederatedMechanism.ED25519_SIGNATURE,
            "cryptography.hazmat.primitives.asymmetric.ed25519",
            "cryptography>=50,<51",
            "Apache-2.0 OR BSD-3-Clause",
        ),
    }
)
"""The only approved cryptographic implementations; custom primitives are banned."""

APPROVED_FEDERATED_CRYPTO_MODULES: Final = frozenset(
    {"cryptography", "hashlib", "hmac", "secrets"}
)
"""Top-level modules private-learning code may use for cryptography."""

REQUIRED_FEDERATED_MECHANISMS: Final = frozenset(
    {
        FederatedMechanism.SHA256_DIGEST,
        FederatedMechanism.ED25519_SIGNATURE,
        FederatedMechanism.PARAMETER_ALLOWLIST,
        FederatedMechanism.MINIMUM_GROUP_THRESHOLD,
    }
)
"""Mechanisms every v1 profile must allow."""

_MECHANISM_PREREQUISITES: Final = MappingProxyType(
    {FederatedMechanism.GAUSSIAN_DP_NOISE: FederatedMechanism.L2_UPDATE_CLIPPING}
)

_Member = TypeVar("_Member", bound=Enum)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedProtocolProfile:
    """An immutable protocol declaration identified by its canonical digest.

    Set-valued fields are normalized to sorted order, so the digest does not
    depend on the order in which a caller lists members. Round phases keep
    chronological order. A v1 profile must declare every v1 round phase,
    trust assumption and threat: dropping one would claim more than the
    protocol provides.

    Args:
        protocol_version: Supported protocol version, currently only ``v1``.
        mechanisms: Allowed mechanisms; must include
            :data:`REQUIRED_FEDERATED_MECHANISMS`, and Gaussian noise requires
            L2 update clipping.
        round_phases: Round phases in chronological order.
        trust_assumptions: Assumptions the security claims depend on.
        threats: Threat identifiers the profile is assessed against.
        schema_version: Exact supported profile schema identifier.

    Raises:
        FederatedProtocolError: If a field is malformed or incomplete.
    """

    protocol_version: str
    mechanisms: tuple[FederatedMechanism, ...]
    round_phases: tuple[FederatedSchedulePhase, ...]
    trust_assumptions: tuple[FederatedTrustAssumption, ...]
    threats: tuple[FederatedThreat, ...]
    schema_version: str = FEDERATED_PROTOCOL_PROFILE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not str
            or self.schema_version != FEDERATED_PROTOCOL_PROFILE_SCHEMA_VERSION
        ):
            raise FederatedProtocolError("unsupported protocol profile schema")
        if (
            type(self.protocol_version) is not str
            or self.protocol_version not in SUPPORTED_FEDERATED_PROTOCOL_VERSIONS
        ):
            raise FederatedProtocolError("unsupported protocol version")
        mechanisms = _members(self.mechanisms, FederatedMechanism, "mechanisms")
        if not REQUIRED_FEDERATED_MECHANISMS <= set(mechanisms):
            raise FederatedProtocolError("protocol profile omits a required mechanism")
        for mechanism, prerequisite in _MECHANISM_PREREQUISITES.items():
            if mechanism in mechanisms and prerequisite not in mechanisms:
                raise FederatedProtocolError("mechanism prerequisite is not allowed")
        if self.round_phases != FEDERATED_SCHEDULE_PHASES or any(
            type(phase) is not FederatedSchedulePhase for phase in self.round_phases
        ):
            raise FederatedProtocolError("round phases do not match the protocol")
        assumptions = _members(
            self.trust_assumptions, FederatedTrustAssumption, "trust assumptions"
        )
        if set(assumptions) != set(FederatedTrustAssumption):
            raise FederatedProtocolError("protocol profile omits a trust assumption")
        threats = _members(self.threats, FederatedThreat, "threats")
        if set(threats) != set(FederatedThreat):
            raise FederatedProtocolError("protocol profile omits a threat")
        object.__setattr__(self, "mechanisms", mechanisms)
        object.__setattr__(self, "trust_assumptions", assumptions)
        object.__setattr__(self, "threats", threats)

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the profile."""

        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        return "sha256:" + hashlib.sha256(_DOMAIN + canonical).hexdigest()

    def allows(self, mechanism: FederatedMechanism) -> bool:
        """Return whether the profile allows ``mechanism``."""

        return mechanism in self.mechanisms

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping in canonical member order."""

        return {
            "schema_version": self.schema_version,
            "protocol_version": self.protocol_version,
            "mechanisms": [member.value for member in self.mechanisms],
            "round_phases": [member.value for member in self.round_phases],
            "trust_assumptions": [member.value for member in self.trust_assumptions],
            "threats": [member.value for member in self.threats],
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> FederatedProtocolProfile:
        """Validate a JSON-style mapping with exactly the profile fields.

        Args:
            payload: Built-in dictionary whose list fields hold member values.

        Returns:
            A validated profile in canonical order.

        Raises:
            FederatedProtocolError: On unknown, missing or malformed fields.
        """

        if (
            type(payload) is not dict
            or any(type(key) is not str for key in payload)
            or payload.keys() != _FIELDS
        ):
            raise FederatedProtocolError("invalid protocol profile fields")
        return cls(
            schema_version=payload["schema_version"],
            protocol_version=payload["protocol_version"],
            mechanisms=_parse(payload["mechanisms"], FederatedMechanism, "mechanisms"),
            round_phases=_parse(
                payload["round_phases"], FederatedSchedulePhase, "round phases"
            ),
            trust_assumptions=_parse(
                payload["trust_assumptions"],
                FederatedTrustAssumption,
                "trust assumptions",
            ),
            threats=_parse(payload["threats"], FederatedThreat, "threats"),
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FederatedProtocolProfile:
        """Parse bounded JSON, rejecting duplicate keys and every number.

        Raises:
            FederatedProtocolError: On invalid JSON or an invalid profile.
                Errors never include submitted keys, values or parser excerpts.
        """

        if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
            raise FederatedProtocolError("invalid protocol profile JSON")
        try:
            decoded = json.loads(
                payload,
                object_pairs_hook=_strict_object,
                parse_int=_reject_number,
                parse_float=_reject_number,
                parse_constant=_reject_number,
            )
        except (ValueError, RecursionError):
            raise FederatedProtocolError("invalid protocol profile JSON") from None
        return cls.from_dict(decoded)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def verify_protocol_profile(
    payload: str, *, expected_digest: str
) -> FederatedProtocolProfile:
    """Parse a profile and require it to match a trusted digest reference.

    Args:
        payload: Profile JSON received from an untrusted channel.
        expected_digest: ``sha256:`` reference obtained from a trusted record,
            such as a verified round manifest.

    Returns:
        The validated profile.

    Raises:
        FederatedProtocolError: If the reference is malformed, the payload is
            invalid, or the digests differ. The error names neither digest.
    """

    if type(expected_digest) is not str or _DIGEST.fullmatch(expected_digest) is None:
        raise FederatedProtocolError("invalid protocol profile digest reference")
    profile = FederatedProtocolProfile.from_json(payload)
    if not hmac.compare_digest(profile.digest, expected_digest):
        raise FederatedProtocolError("protocol profile digest does not match")
    return profile


def _members(value: object, kind: type[_Member], field: str) -> tuple[_Member, ...]:
    if (
        type(value) is not tuple
        or not value
        or any(type(member) is not kind for member in value)
    ):
        raise FederatedProtocolError(f"invalid protocol profile {field}")
    if len(set(value)) != len(value):
        raise FederatedProtocolError(f"duplicate protocol profile {field}")
    return tuple(sorted(value, key=lambda member: member.value))


def _parse(value: object, kind: type[_Member], field: str) -> tuple[_Member, ...]:
    if type(value) is not list or not 1 <= len(value) <= len(kind):
        raise FederatedProtocolError(f"invalid protocol profile {field}")
    known = {member.value: member for member in kind}
    if any(type(item) is not str or item not in known for item in value):
        raise FederatedProtocolError(f"unknown protocol profile {field}")
    return tuple(known[item] for item in value)


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FederatedProtocolError("duplicate protocol profile fields")
        result[key] = value
    return result


def _reject_number(value: str) -> None:
    raise FederatedProtocolError("unexpected protocol profile number")


DEFAULT_FEDERATED_PROTOCOL_PROFILE: Final = FederatedProtocolProfile(
    protocol_version=FEDERATED_PROTOCOL_VERSION,
    mechanisms=tuple(FederatedMechanism),
    round_phases=FEDERATED_SCHEDULE_PHASES,
    trust_assumptions=tuple(FederatedTrustAssumption),
    threats=tuple(FederatedThreat),
)
"""The v1 profile with every catalogued mechanism allowed."""


__all__ = [
    "APPROVED_FEDERATED_CRYPTO_MODULES",
    "DEFAULT_FEDERATED_PROTOCOL_PROFILE",
    "FEDERATED_CRYPTOGRAPHIC_PRIMITIVES",
    "FEDERATED_PROTOCOL_PROFILE_SCHEMA_VERSION",
    "FEDERATED_PROTOCOL_VERSION",
    "REQUIRED_FEDERATED_MECHANISMS",
    "SUPPORTED_FEDERATED_PROTOCOL_VERSIONS",
    "FederatedCryptographicPrimitive",
    "FederatedMechanism",
    "FederatedProtocolError",
    "FederatedProtocolProfile",
    "FederatedThreat",
    "FederatedTrustAssumption",
    "verify_protocol_profile",
]
