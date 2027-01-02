"""Capability-compatibility preflight for experimental federated rounds.

A round publishes a :class:`FederatedRoundRequirement`: the protocol version it
runs, the protocol mechanisms every client must support, the training backends
and adapter format it accepts, the smallest resource class it needs and its
deterministic-kernel policy. A site describes itself with the v4.2 capability
envelope,
:class:`~openmed.training.federated.capabilities.FederatedClientCapabilities`.
:func:`check_federated_compatibility` compares the two before enrollment and
returns a deterministic, metadata-only :class:`FederatedRequirementReport`
whose verdict is ``compatible``, ``review_required`` or ``incompatible``, with
a stable reason code for every compared field. A client that offers more than
the round needs stays ``compatible``; the extra capability is reported as an
informational ``additional_capability`` finding.

A requirement is identified by its domain-separated ``sha256:``
:attr:`FederatedRoundRequirement.digest`, which a round manifest binds as
``capability_requirements_digest``. :func:`verify_round_requirement` parses a
requirement received from an untrusted channel and requires that digest, and
:func:`check_federated_compatibility` refuses a requirement that the given
manifest does not bind.

Reports carry field names, reason codes and record digests only. They never
echo a client-declared value and have no field for a client identifier, site
name, hardware detail, path, endpoint, count, metric or example. Every
rejection raises :class:`FederatedRequirementError` with a stable ``code`` and
a value-free message. See ``docs/training/federated-compatibility.md``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, NoReturn, TypeVar

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedResourceClass,
    FederatedTrainingBackend,
)
from openmed.training.federated.protocol import (
    REQUIRED_FEDERATED_MECHANISMS,
    FederatedMechanism,
)
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_COMPATIBILITY_SCHEMA_VERSION: Final = (
    "openmed.training.federated_compatibility.v1"
)
"""Schema identifier shared by round requirements and their reports."""

FEDERATED_REQUIREMENT_FIELDS: Final[tuple[str, ...]] = (
    "protocol_version",
    "mechanisms",
    "privacy_limits",
    "training_backends",
    "adapter_format",
    "resource_class",
    "deterministic_kernels",
    "example_count_band",
)
"""Compared fields, in report order. ``example_count_band`` needs a manifest."""

FEDERATED_REQUIREMENT_ERROR_CODES: Final = frozenset(
    {
        "invalid_fields",
        "invalid_json",
        "unsupported_schema",
        "invalid_protocol_version",
        "invalid_mechanisms",
        "missing_required_mechanism",
        "missing_mechanism_prerequisite",
        "invalid_training_backends",
        "invalid_adapter_format",
        "invalid_resource_class",
        "invalid_deterministic_kernels",
        "invalid_digest",
        "digest_mismatch",
        "requirement_not_bound",
        "invalid_finding",
        "invalid_report",
    }
)
"""Closed set of stable rejection codes."""

_DOMAIN: Final = b"openmed.training.federated_compatibility.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_PROTOCOL_VERSION: Final = re.compile(r"v[1-9][0-9]{0,3}\Z")
_MAX_JSON_CHARACTERS: Final = 16 * 1024
_MAX_JSON_DEPTH: Final = 4
_REQUIREMENT_FIELDS: Final = frozenset(
    {
        "schema_version",
        "protocol_version",
        "mechanisms",
        "training_backends",
        "adapter_format",
        "resource_class",
        "deterministic_kernels",
    }
)
_MECHANISM_PREREQUISITES: Final = MappingProxyType(
    {FederatedMechanism.GAUSSIAN_DP_NOISE: FederatedMechanism.L2_UPDATE_CLIPPING}
)
_RESOURCE_ORDER: Final = tuple(FederatedResourceClass)
_BAND_ORDER: Final = tuple(FederatedExampleCountBand)

_Member = TypeVar("_Member", bound=Enum)


class FederatedRequirementError(ValueError, LegacyRootedError):
    """Raised for an invalid requirement or report without echoing its values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable rejection code from
            :data:`FEDERATED_REQUIREMENT_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


class FederatedKernelRequirement(str, Enum):
    """How strongly a round asks for deterministic kernels.

    ``required`` refuses a client without them, ``preferred`` sends such a
    client to review, and ``not_required`` accepts any client.
    """

    REQUIRED = "required"
    PREFERRED = "preferred"
    NOT_REQUIRED = "not_required"

    def __str__(self) -> str:
        return self.value


class FederatedRequirementVerdict(str, Enum):
    """Closed enrollment verdicts for one client and one round."""

    COMPATIBLE = "compatible"
    REVIEW_REQUIRED = "review_required"
    INCOMPATIBLE = "incompatible"

    def __str__(self) -> str:
        return self.value


class FederatedRequirementReasonCode(str, Enum):
    """Stable field-level reason codes emitted by the comparison."""

    PROTOCOL_VERSION_SUPPORTED = "protocol_version_supported"
    PROTOCOL_VERSION_UNSUPPORTED = "protocol_version_unsupported"
    MECHANISMS_SUPPORTED = "mechanisms_supported"
    MECHANISM_UNSUPPORTED = "mechanism_unsupported"
    PRIVACY_LIMITS_COVERED = "privacy_limits_covered"
    PRIVACY_LIMITS_NOT_COVERED = "privacy_limits_not_covered"
    TRAINING_BACKEND_SUPPORTED = "training_backend_supported"
    TRAINING_BACKEND_UNSUPPORTED = "training_backend_unsupported"
    ADAPTER_FORMAT_SUPPORTED = "adapter_format_supported"
    ADAPTER_FORMAT_UNSUPPORTED = "adapter_format_unsupported"
    RESOURCE_CLASS_SUFFICIENT = "resource_class_sufficient"
    RESOURCE_CLASS_INSUFFICIENT = "resource_class_insufficient"
    DETERMINISTIC_KERNELS_SATISFIED = "deterministic_kernels_satisfied"
    DETERMINISTIC_KERNELS_MISSING = "deterministic_kernels_missing"
    DETERMINISTIC_KERNELS_PREFERRED = "deterministic_kernels_preferred"
    EXAMPLE_COUNT_BAND_SUFFICIENT = "example_count_band_sufficient"
    EXAMPLE_COUNT_BAND_INSUFFICIENT = "example_count_band_insufficient"
    ADDITIONAL_CAPABILITY = "additional_capability"

    def __str__(self) -> str:
        return self.value


_Reason = FederatedRequirementReasonCode
_Verdict = FederatedRequirementVerdict

FEDERATED_REQUIREMENT_REASON_CODES: Final[tuple[_Reason, ...]] = tuple(
    sorted(_Reason, key=lambda code: code.value)
)
"""Every reason code, in value order."""

_VERDICTS: Final[MappingProxyType[_Reason, _Verdict]] = MappingProxyType(
    {
        _Reason.PROTOCOL_VERSION_SUPPORTED: _Verdict.COMPATIBLE,
        _Reason.PROTOCOL_VERSION_UNSUPPORTED: _Verdict.INCOMPATIBLE,
        _Reason.MECHANISMS_SUPPORTED: _Verdict.COMPATIBLE,
        _Reason.MECHANISM_UNSUPPORTED: _Verdict.INCOMPATIBLE,
        _Reason.PRIVACY_LIMITS_COVERED: _Verdict.COMPATIBLE,
        _Reason.PRIVACY_LIMITS_NOT_COVERED: _Verdict.INCOMPATIBLE,
        _Reason.TRAINING_BACKEND_SUPPORTED: _Verdict.COMPATIBLE,
        _Reason.TRAINING_BACKEND_UNSUPPORTED: _Verdict.INCOMPATIBLE,
        _Reason.ADAPTER_FORMAT_SUPPORTED: _Verdict.COMPATIBLE,
        _Reason.ADAPTER_FORMAT_UNSUPPORTED: _Verdict.INCOMPATIBLE,
        _Reason.RESOURCE_CLASS_SUFFICIENT: _Verdict.COMPATIBLE,
        _Reason.RESOURCE_CLASS_INSUFFICIENT: _Verdict.INCOMPATIBLE,
        _Reason.DETERMINISTIC_KERNELS_SATISFIED: _Verdict.COMPATIBLE,
        _Reason.DETERMINISTIC_KERNELS_MISSING: _Verdict.INCOMPATIBLE,
        _Reason.DETERMINISTIC_KERNELS_PREFERRED: _Verdict.REVIEW_REQUIRED,
        _Reason.EXAMPLE_COUNT_BAND_SUFFICIENT: _Verdict.COMPATIBLE,
        _Reason.EXAMPLE_COUNT_BAND_INSUFFICIENT: _Verdict.INCOMPATIBLE,
        _Reason.ADDITIONAL_CAPABILITY: _Verdict.COMPATIBLE,
    }
)

# The outcome reasons each compared field may carry. A field has exactly one
# outcome finding and, where listed in _ADDITIONAL_FIELDS, at most one
# informational ``additional_capability`` finding after it.
_FIELD_OUTCOMES: Final[MappingProxyType[str, frozenset[_Reason]]] = MappingProxyType(
    {
        "protocol_version": frozenset(
            {_Reason.PROTOCOL_VERSION_SUPPORTED, _Reason.PROTOCOL_VERSION_UNSUPPORTED}
        ),
        "mechanisms": frozenset(
            {_Reason.MECHANISMS_SUPPORTED, _Reason.MECHANISM_UNSUPPORTED}
        ),
        "privacy_limits": frozenset(
            {_Reason.PRIVACY_LIMITS_COVERED, _Reason.PRIVACY_LIMITS_NOT_COVERED}
        ),
        "training_backends": frozenset(
            {_Reason.TRAINING_BACKEND_SUPPORTED, _Reason.TRAINING_BACKEND_UNSUPPORTED}
        ),
        "adapter_format": frozenset(
            {_Reason.ADAPTER_FORMAT_SUPPORTED, _Reason.ADAPTER_FORMAT_UNSUPPORTED}
        ),
        "resource_class": frozenset(
            {_Reason.RESOURCE_CLASS_SUFFICIENT, _Reason.RESOURCE_CLASS_INSUFFICIENT}
        ),
        "deterministic_kernels": frozenset(
            {
                _Reason.DETERMINISTIC_KERNELS_SATISFIED,
                _Reason.DETERMINISTIC_KERNELS_MISSING,
                _Reason.DETERMINISTIC_KERNELS_PREFERRED,
            }
        ),
        "example_count_band": frozenset(
            {
                _Reason.EXAMPLE_COUNT_BAND_SUFFICIENT,
                _Reason.EXAMPLE_COUNT_BAND_INSUFFICIENT,
            }
        ),
    }
)
_ADDITIONAL_FIELDS: Final = frozenset(
    {
        "protocol_version",
        "mechanisms",
        "training_backends",
        "adapter_format",
        "resource_class",
        "deterministic_kernels",
    }
)
# Fields every report compares; the band needs a manifest.
_ALWAYS_COMPARED: Final = tuple(
    field for field in FEDERATED_REQUIREMENT_FIELDS if field != "example_count_band"
)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedRoundRequirement:
    """What one federated round requires from an enrolling client.

    Set-valued fields are normalized to sorted order, so the digest does not
    depend on the order in which a caller lists members.

    Args:
        protocol_version: Protocol version the round runs, such as ``v1``; it
            is the round's protocol-profile version.
        mechanisms: Protocol mechanisms every client must support. They must
            include :data:`REQUIRED_FEDERATED_MECHANISMS`, and Gaussian noise
            requires L2 update clipping, as in the protocol profile.
        training_backends: Backends the round accepts; a client needs one.
        adapter_format: Adapter update format every update uses.
        resource_class: Smallest compute class the round accepts.
        deterministic_kernels: Whether deterministic kernels are required,
            preferred or not required.
        schema_version: Exact supported requirement schema identifier.

    Raises:
        FederatedRequirementError: If a field is malformed or incomplete.
    """

    protocol_version: str
    mechanisms: tuple[FederatedMechanism, ...]
    training_backends: tuple[FederatedTrainingBackend, ...]
    adapter_format: FederatedAdapterFormat
    resource_class: FederatedResourceClass
    deterministic_kernels: FederatedKernelRequirement
    schema_version: str = FEDERATED_COMPATIBILITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version)
        if (
            type(self.protocol_version) is not str
            or _PROTOCOL_VERSION.fullmatch(self.protocol_version) is None
        ):
            _fail("invalid_protocol_version", "invalid protocol version")
        mechanisms = _members(
            self.mechanisms, FederatedMechanism, "invalid_mechanisms", "mechanisms"
        )
        if not REQUIRED_FEDERATED_MECHANISMS <= set(mechanisms):
            _fail("missing_required_mechanism", "a required mechanism is missing")
        for mechanism, prerequisite in _MECHANISM_PREREQUISITES.items():
            if mechanism in mechanisms and prerequisite not in mechanisms:
                _fail(
                    "missing_mechanism_prerequisite",
                    "a mechanism prerequisite is missing",
                )
        backends = _members(
            self.training_backends,
            FederatedTrainingBackend,
            "invalid_training_backends",
            "training backends",
        )
        if type(self.adapter_format) is not FederatedAdapterFormat:
            _fail("invalid_adapter_format", "invalid adapter format")
        if type(self.resource_class) is not FederatedResourceClass:
            _fail("invalid_resource_class", "invalid resource class")
        if type(self.deterministic_kernels) is not FederatedKernelRequirement:
            _fail("invalid_deterministic_kernels", "invalid deterministic kernels")
        object.__setattr__(self, "mechanisms", mechanisms)
        object.__setattr__(self, "training_backends", backends)

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the requirement.

        A round manifest binds this value as ``capability_requirements_digest``.
        """

        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("ascii")
        return "sha256:" + hashlib.sha256(_DOMAIN + canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping in canonical member order."""

        return {
            "schema_version": self.schema_version,
            "protocol_version": self.protocol_version,
            "mechanisms": [member.value for member in self.mechanisms],
            "training_backends": [member.value for member in self.training_backends],
            "adapter_format": self.adapter_format.value,
            "resource_class": self.resource_class.value,
            "deterministic_kernels": self.deterministic_kernels.value,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return (
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> FederatedRoundRequirement:
        """Validate a JSON-style mapping with exactly the requirement fields.

        Args:
            payload: Built-in dictionary whose enum fields hold member values.

        Returns:
            A validated requirement in canonical order.

        Raises:
            FederatedRequirementError: With ``invalid_fields`` for any missing
                or extra field, including identifying ones, or the code of the
                first malformed field.
        """

        if (
            type(payload) is not dict
            or any(type(key) is not str for key in payload)
            or payload.keys() != _REQUIREMENT_FIELDS
        ):
            _fail("invalid_fields", "invalid round requirement fields")
        return cls(
            schema_version=payload["schema_version"],
            protocol_version=payload["protocol_version"],
            mechanisms=_parse(
                payload["mechanisms"], FederatedMechanism, "invalid_mechanisms"
            ),
            training_backends=_parse(
                payload["training_backends"],
                FederatedTrainingBackend,
                "invalid_training_backends",
            ),
            adapter_format=_parse_one(
                payload["adapter_format"],
                FederatedAdapterFormat,
                "invalid_adapter_format",
            ),
            resource_class=_parse_one(
                payload["resource_class"],
                FederatedResourceClass,
                "invalid_resource_class",
            ),
            deterministic_kernels=_parse_one(
                payload["deterministic_kernels"],
                FederatedKernelRequirement,
                "invalid_deterministic_kernels",
            ),
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FederatedRoundRequirement:
        """Parse bounded, strict JSON into a requirement.

        The text may hold at most 16 KiB and four levels of nesting. Duplicate
        keys and every number are rejected: a requirement has no numeric
        field.

        Raises:
            FederatedRequirementError: With ``invalid_json`` for oversized,
                too deeply nested, duplicate-key or malformed text, or a
                field code for an invalid requirement. Errors never include
                submitted keys, values or parser excerpts.
        """

        if (
            type(payload) is not str
            or len(payload) > _MAX_JSON_CHARACTERS
            or _exceeds_depth(payload, _MAX_JSON_DEPTH)
        ):
            _fail("invalid_json", "invalid round requirement JSON")
        try:
            decoded = json.loads(
                payload,
                object_pairs_hook=_strict_object,
                parse_int=_reject_number,
                parse_float=_reject_number,
                parse_constant=_reject_number,
            )
        except FederatedRequirementError as error:
            raise FederatedRequirementError(error.code, str(error)) from None
        except (ValueError, RecursionError):
            raise FederatedRequirementError(
                "invalid_json", "invalid round requirement JSON"
            ) from None
        return cls.from_dict(decoded)


@dataclass(frozen=True, slots=True)
class FederatedRequirementFinding:
    """One field-level outcome of the comparison.

    Args:
        field: Compared field from :data:`FEDERATED_REQUIREMENT_FIELDS`.
        reason: Stable reason code; it must be one this field can carry.

    Raises:
        FederatedRequirementError: With ``invalid_finding`` if the field or
            reason is unknown or the two do not belong together.
    """

    field: str
    reason: FederatedRequirementReasonCode

    def __post_init__(self) -> None:
        if type(self.field) is not str or self.field not in _FIELD_OUTCOMES:
            _fail("invalid_finding", "finding field is not a compared field")
        if type(self.reason) is not FederatedRequirementReasonCode:
            _fail("invalid_finding", "finding reason is not a reason code")
        if self.reason is _Reason.ADDITIONAL_CAPABILITY:
            if self.field not in _ADDITIONAL_FIELDS:
                _fail("invalid_finding", "finding reason does not fit the field")
        elif self.reason not in _FIELD_OUTCOMES[self.field]:
            _fail("invalid_finding", "finding reason does not fit the field")

    @property
    def verdict(self) -> FederatedRequirementVerdict:
        """Return the verdict this finding contributes."""

        return _VERDICTS[self.reason]

    @property
    def informational(self) -> bool:
        """Return whether the finding only reports an extra client capability."""

        return self.reason is _Reason.ADDITIONAL_CAPABILITY

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the finding."""

        return {"field": self.field, "reason": self.reason.value}


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedRequirementReport:
    """Deterministic, metadata-only enrollment verdict for one client.

    The verdict and the field lists are derived from the findings, so a report
    cannot contradict itself.

    Args:
        requirement_digest: Digest of the requirement the client was checked
            against.
        findings: One outcome finding per compared field, in
            :data:`FEDERATED_REQUIREMENT_FIELDS` order, each optionally
            followed by an ``additional_capability`` finding.
        round_manifest_digest: Digest of the manifest that binds the
            requirement, or ``None`` when no manifest was checked. Exactly
            then the findings include ``example_count_band``.
        schema_version: Exact supported report schema identifier.

    Raises:
        FederatedRequirementError: With ``invalid_report`` if the findings
            are not a complete, ordered comparison or a digest is malformed.
    """

    requirement_digest: str
    findings: tuple[FederatedRequirementFinding, ...]
    round_manifest_digest: str | None = None
    schema_version: str = FEDERATED_COMPATIBILITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_schema(self.schema_version)
        _require_report_digest(self.requirement_digest)
        if self.round_manifest_digest is not None:
            _require_report_digest(self.round_manifest_digest)
        findings = self.findings
        if type(findings) is not tuple or any(
            type(item) is not FederatedRequirementFinding for item in findings
        ):
            _fail("invalid_report", "invalid report findings")
        compared = (
            _ALWAYS_COMPARED
            if self.round_manifest_digest is None
            else FEDERATED_REQUIREMENT_FIELDS
        )
        if findings != _canonical_findings(findings) or tuple(
            item.field for item in findings if not item.informational
        ) != tuple(compared):
            _fail("invalid_report", "report findings are not a complete comparison")
        # An extra capability is only reported next to a satisfied field.
        for previous, item in zip(findings, findings[1:]):
            if item.informational and previous.verdict is not _Verdict.COMPATIBLE:
                _fail("invalid_report", "additional capability on an unmet field")

    @property
    def verdict(self) -> FederatedRequirementVerdict:
        """Return ``incompatible``, else ``review_required``, else ``compatible``."""

        verdicts = {item.verdict for item in self.findings}
        for verdict in (_Verdict.INCOMPATIBLE, _Verdict.REVIEW_REQUIRED):
            if verdict in verdicts:
                return verdict
        return _Verdict.COMPATIBLE

    @property
    def ok(self) -> bool:
        """Return whether the client is compatible without review."""

        return self.verdict is _Verdict.COMPATIBLE

    @property
    def incompatible_fields(self) -> tuple[str, ...]:
        """Return the fields with a hard incompatibility, in field order."""

        return _fields_with(self.findings, _Verdict.INCOMPATIBLE)

    @property
    def review_fields(self) -> tuple[str, ...]:
        """Return the fields that need a reviewer's decision, in field order."""

        return _fields_with(self.findings, _Verdict.REVIEW_REQUIRED)

    @property
    def additional_fields(self) -> tuple[str, ...]:
        """Return the fields where the client offers more than required."""

        return tuple(item.field for item in self.findings if item.informational)

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping that carries no client metadata."""

        return {
            "schema_version": self.schema_version,
            "requirement_digest": self.requirement_digest,
            "round_manifest_digest": self.round_manifest_digest,
            "verdict": self.verdict.value,
            "findings": [item.to_dict() for item in self.findings],
            "incompatible_fields": list(self.incompatible_fields),
            "review_fields": list(self.review_fields),
            "additional_fields": list(self.additional_fields),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return (
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def verify_round_requirement(
    payload: str, *, expected_digest: str
) -> FederatedRoundRequirement:
    """Parse a requirement and require it to match a trusted digest reference.

    Args:
        payload: Requirement JSON received from an untrusted channel.
        expected_digest: Trusted ``sha256:`` reference, normally the
            ``capability_requirements_digest`` of a verified round manifest.

    Returns:
        The verified requirement.

    Raises:
        FederatedRequirementError: With ``invalid_digest``, ``digest_mismatch``
            or a parsing code. No digest or value is included in the message.
    """

    if type(expected_digest) is not str or _DIGEST.fullmatch(expected_digest) is None:
        _fail("invalid_digest", "invalid sha256 digest reference")
    requirement = FederatedRoundRequirement.from_json(payload)
    if not hmac.compare_digest(requirement.digest, expected_digest):
        _fail("digest_mismatch", "round requirement digest does not match")
    return requirement


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def check_federated_compatibility(
    requirement: FederatedRoundRequirement,
    capabilities: FederatedClientCapabilities,
    *,
    manifest: FederatedRoundManifest | None = None,
) -> FederatedRequirementReport:
    """Compare one client capability envelope with one round requirement.

    Every requirement field is mandatory and fails closed: a missing protocol
    version, mechanism, backend or adapter format, or a smaller resource class,
    is ``incompatible``. A client whose privacy limits need clipping or noise
    the round does not use is ``incompatible`` too; group-size and budget
    limits are compared with the manifest's privacy settings at enrollment and
    by the local trainer. Preferred deterministic kernels a client lacks give
    ``review_required``. Capabilities beyond the requirement keep the client
    ``compatible`` and add an ``additional_capability`` finding.

    Args:
        requirement: The round's requirement record.
        capabilities: The client's validated capability envelope.
        manifest: The round's verified manifest. When given, it must bind
            ``requirement`` through ``capability_requirements_digest``, and
            the client's example-count band is compared with the cohort
            minimum.

    Returns:
        A value-free report bound to the requirement digest, and to the
        manifest digest when a manifest was given.

    Raises:
        FederatedRequirementError: With ``requirement_not_bound`` if the
            manifest binds a different requirement.
        TypeError: If an argument has the wrong type.
    """

    if type(requirement) is not FederatedRoundRequirement:
        raise TypeError("requirement must be FederatedRoundRequirement")
    if type(capabilities) is not FederatedClientCapabilities:
        raise TypeError("capabilities must be FederatedClientCapabilities")
    if manifest is not None and type(manifest) is not FederatedRoundManifest:
        raise TypeError("manifest must be FederatedRoundManifest or None")
    requirement_digest = requirement.digest
    if manifest is not None and not hmac.compare_digest(
        requirement_digest, manifest.capability_requirements_digest
    ):
        _fail("requirement_not_bound", "manifest binds a different requirement")

    findings: list[FederatedRequirementFinding] = []
    _compare(
        findings,
        "protocol_version",
        requirement.protocol_version in capabilities.protocol_versions,
        _Reason.PROTOCOL_VERSION_SUPPORTED,
        _Reason.PROTOCOL_VERSION_UNSUPPORTED,
        additional=set(capabilities.protocol_versions) - {requirement.protocol_version},
    )
    _compare(
        findings,
        "mechanisms",
        set(requirement.mechanisms) <= set(capabilities.mechanisms),
        _Reason.MECHANISMS_SUPPORTED,
        _Reason.MECHANISM_UNSUPPORTED,
        additional=set(capabilities.mechanisms) - set(requirement.mechanisms),
    )
    _compare(
        findings,
        "privacy_limits",
        _client_limits(capabilities) <= set(requirement.mechanisms),
        _Reason.PRIVACY_LIMITS_COVERED,
        _Reason.PRIVACY_LIMITS_NOT_COVERED,
    )
    _compare(
        findings,
        "training_backends",
        bool(set(requirement.training_backends) & set(capabilities.training_backends)),
        _Reason.TRAINING_BACKEND_SUPPORTED,
        _Reason.TRAINING_BACKEND_UNSUPPORTED,
        additional=set(capabilities.training_backends)
        - set(requirement.training_backends),
    )
    _compare(
        findings,
        "adapter_format",
        requirement.adapter_format in capabilities.adapter_formats,
        _Reason.ADAPTER_FORMAT_SUPPORTED,
        _Reason.ADAPTER_FORMAT_UNSUPPORTED,
        additional=set(capabilities.adapter_formats) - {requirement.adapter_format},
    )
    offered = _RESOURCE_ORDER.index(capabilities.resource_class)
    needed = _RESOURCE_ORDER.index(requirement.resource_class)
    _compare(
        findings,
        "resource_class",
        offered >= needed,
        _Reason.RESOURCE_CLASS_SUFFICIENT,
        _Reason.RESOURCE_CLASS_INSUFFICIENT,
        additional=offered > needed,
    )
    findings.extend(_kernel_findings(requirement, capabilities))
    if manifest is not None:
        minimum = manifest.cohort.minimum_example_count_band
        _compare(
            findings,
            "example_count_band",
            _BAND_ORDER.index(capabilities.example_count_band)
            >= _BAND_ORDER.index(minimum),
            _Reason.EXAMPLE_COUNT_BAND_SUFFICIENT,
            _Reason.EXAMPLE_COUNT_BAND_INSUFFICIENT,
        )
    return FederatedRequirementReport(
        requirement_digest=requirement_digest,
        findings=tuple(findings),
        round_manifest_digest=None if manifest is None else manifest.digest,
    )


def _compare(
    findings: list[FederatedRequirementFinding],
    field: str,
    satisfied: bool,
    supported: FederatedRequirementReasonCode,
    unsupported: FederatedRequirementReasonCode,
    *,
    additional: object = False,
) -> None:
    findings.append(
        FederatedRequirementFinding(field, supported if satisfied else unsupported)
    )
    if satisfied and additional:
        findings.append(
            FederatedRequirementFinding(field, _Reason.ADDITIONAL_CAPABILITY)
        )


def _kernel_findings(
    requirement: FederatedRoundRequirement,
    capabilities: FederatedClientCapabilities,
) -> list[FederatedRequirementFinding]:
    policy = requirement.deterministic_kernels
    offered = capabilities.deterministic_kernels
    if offered or policy is FederatedKernelRequirement.NOT_REQUIRED:
        reason = _Reason.DETERMINISTIC_KERNELS_SATISFIED
    elif policy is FederatedKernelRequirement.PREFERRED:
        reason = _Reason.DETERMINISTIC_KERNELS_PREFERRED
    else:
        reason = _Reason.DETERMINISTIC_KERNELS_MISSING
    findings = [FederatedRequirementFinding("deterministic_kernels", reason)]
    if offered and policy is FederatedKernelRequirement.NOT_REQUIRED:
        findings.append(
            FederatedRequirementFinding(
                "deterministic_kernels", _Reason.ADDITIONAL_CAPABILITY
            )
        )
    return findings


def _client_limits(
    capabilities: FederatedClientCapabilities,
) -> set[FederatedMechanism]:
    limits = capabilities.privacy_limits
    required = set()
    if limits.requires_clipping:
        required.add(FederatedMechanism.L2_UPDATE_CLIPPING)
    if limits.requires_dp_noise:
        required.add(FederatedMechanism.GAUSSIAN_DP_NOISE)
    return required


def _canonical_findings(
    findings: tuple[FederatedRequirementFinding, ...],
) -> tuple[FederatedRequirementFinding, ...]:
    order = {field: index for index, field in enumerate(FEDERATED_REQUIREMENT_FIELDS)}
    unique = {(item.field, item.reason): item for item in findings}
    return tuple(
        sorted(
            unique.values(),
            key=lambda item: (order[item.field], item.informational),
        )
    )


def _fields_with(
    findings: tuple[FederatedRequirementFinding, ...],
    verdict: FederatedRequirementVerdict,
) -> tuple[str, ...]:
    return tuple(item.field for item in findings if item.verdict is verdict)


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedRequirementError(code, message)


def _require_schema(value: object) -> None:
    if type(value) is not str or value != FEDERATED_COMPATIBILITY_SCHEMA_VERSION:
        _fail("unsupported_schema", "unsupported federated compatibility schema")


def _require_report_digest(value: object) -> None:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        _fail("invalid_report", "invalid report digest reference")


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
        _fail(code, "invalid requirement list")
    return tuple(_parse_one(item, kind, code) for item in value)


def _parse_one(value: object, kind: type[_Member], code: str) -> _Member:
    known = {member.value: member for member in kind}
    if type(value) is not str or value not in known:
        _fail(code, "unknown requirement value")
    return known[value]


def _exceeds_depth(text: str, limit: int) -> bool:
    depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > limit:
                return True
        elif char in "]}":
            depth -= 1
    return False


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_json", "duplicate round requirement fields")
        result[key] = value
    return result


def _reject_number(value: str) -> NoReturn:
    _fail("invalid_json", "unexpected round requirement number")


__all__ = [
    "FEDERATED_COMPATIBILITY_SCHEMA_VERSION",
    "FEDERATED_REQUIREMENT_ERROR_CODES",
    "FEDERATED_REQUIREMENT_FIELDS",
    "FEDERATED_REQUIREMENT_REASON_CODES",
    "FederatedKernelRequirement",
    "FederatedRequirementError",
    "FederatedRequirementFinding",
    "FederatedRequirementReasonCode",
    "FederatedRequirementReport",
    "FederatedRequirementVerdict",
    "FederatedRoundRequirement",
    "check_federated_compatibility",
    "verify_round_requirement",
]
