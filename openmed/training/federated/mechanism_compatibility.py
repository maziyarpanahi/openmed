"""Executable information-access check for aggregation and privacy mechanisms.

Pairwise masked secure aggregation
(:mod:`openmed.training.federated.secure_shares`) shows the coordinator only
the sum of the clients' updates. Robust aggregation rules such as the
coordinate-wise trimmed mean or the norm-clipped mean, per-client contribution
scoring and coordinator clipping need individual updates, and differential-privacy noise placed by
clients only protects anything once it is summed under a mask. This module
declares, in a versioned :class:`FederatedMechanismMatrix`, what each
mechanism must observe and what each secure-aggregation protocol reveals, and
checks a round's :class:`FederatedAggregationConfiguration` against the
verified round manifest and protocol profile before the round starts.

A configuration passes only when every mechanism's observations are available
(or a reviewed protocol computes that mechanism over hidden updates), every
cross-mechanism rule holds, the manifest and profile agree, and the
combination is one the matrix lists as reviewed. The check never edits a
configuration: it does not fall back to plaintext aggregation, drop masking or
lower a quorum to make a combination pass. Every finding is a controlled
reason code from :data:`FEDERATED_MECHANISM_REASON_CODES`, and the decision
binds the configuration, matrix, manifest and profile digests.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, NoReturn

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.protocol import (
    FederatedMechanism,
    FederatedProtocolProfile,
    FederatedTrustAssumption,
)
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated.secure_shares import SecureAggregationParameters
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_MECHANISM_MATRIX_SCHEMA_VERSION: Final = (
    "openmed.training.federated.mechanism_matrix.v1"
)
FEDERATED_AGGREGATION_CONFIGURATION_SCHEMA_VERSION: Final = (
    "openmed.training.federated.aggregation_configuration.v1"
)
FEDERATED_MECHANISM_DECISION_SCHEMA_VERSION: Final = (
    "openmed.training.federated.mechanism_decision.v1"
)

FEDERATED_MECHANISM_ERROR_CODES: Final = frozenset(
    {
        "unsupported_schema",
        "invalid_json",
        "invalid_configuration",
        "invalid_matrix",
        "incompatible_mechanisms",
    }
)
"""Closed set of error codes."""

_CONFIGURATION_DOMAIN: Final = (
    b"openmed.training.federated.aggregation_configuration.v1\0"
)
_MATRIX_DOMAIN: Final = b"openmed.training.federated.mechanism_matrix.v1\0"
_DECISION_DOMAIN: Final = b"openmed.training.federated.mechanism_decision.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_ROW_ID: Final = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
_MAX_JSON_CHARACTERS: Final = 64 * 1024


class FederatedMechanismCompatibilityError(ValueError, LegacyRootedError):
    """Raised for an invalid or incompatible configuration without values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable code from :data:`FEDERATED_MECHANISM_ERROR_CODES`.
        reason_codes: Sorted reason codes from
            :data:`FEDERATED_MECHANISM_REASON_CODES` for
            ``incompatible_mechanisms``; empty otherwise.
    """

    def __init__(
        self, code: str, message: str, reason_codes: tuple[str, ...] = ()
    ) -> None:
        super().__init__(message)
        self.code = code
        self.reason_codes = reason_codes

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self), self.reason_codes))


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedMechanismCompatibilityError(code, message)


class _Token(str, Enum):
    def __str__(self) -> str:
        return self.value


class FederatedSecureAggregationProtocol(_Token):
    """How client updates reach the coordinator."""

    NONE = "none"
    """Plaintext: the coordinator receives every update."""

    PAIRWISE_MASKED_SUM_V1 = "pairwise_masked_sum_v1"
    """Pairwise masked sum (#2828): the coordinator learns only the sum."""


class FederatedAggregationRule(_Token):
    """How the coordinator combines updates.

    Only rules OpenMed implements are listed: the sum and mean, and the
    robust strategies of :mod:`openmed.training.federated.robust_aggregate`.
    A rule such as the coordinate median or Krum gets a token together with
    its implementation and a new matrix version.
    """

    SUM = "sum"
    MEAN = "mean"
    COORDINATE_TRIMMED_MEAN = "coordinate_trimmed_mean"
    NORM_CLIPPED_MEAN = "norm_clipped_mean"


class FederatedContributionScoring(_Token):
    """Whether, and over what, contributions are scored."""

    NONE = "none"
    PER_CLIENT = "per_client"
    AGGREGATE_ONLY = "aggregate_only"


class FederatedClippingPlacement(_Token):
    """Who applies the round's L2 clipping norm."""

    NONE = "none"
    CLIENT = "client"
    COORDINATOR = "coordinator"


class FederatedDpPlacement(_Token):
    """Who adds the round's Gaussian differential-privacy noise.

    The one placement vocabulary of private learning: this check and the DP
    mechanism (:mod:`openmed.training.federated.dp_mechanism`, which
    re-exports it) use the same members.
    """

    NONE = "none"
    """No differential-privacy noise; a DP mechanism declaration refuses it."""

    CENTRAL = "central"
    """The coordinator adds noise to the aggregate it sees."""

    DISTRIBUTED = "distributed"
    """Each client adds a share; only the masked sum carries full noise."""


class FederatedObservation(_Token):
    """What the coordinator can see during aggregation."""

    INDIVIDUAL_UPDATES = "individual_updates"
    AGGREGATE_SUM = "aggregate_sum"
    CONTRIBUTOR_COUNT = "contributor_count"


class FederatedNoiseTrustBoundary(_Token):
    """Who the declared noise protects against."""

    RELEASE_ONLY = "release_only"
    """Consumers of the released aggregate; the coordinator sees it unnoised."""

    COORDINATOR_AND_RELEASE = "coordinator_and_release"
    """Also the coordinator, while enough honest clients add their share."""


_DIMENSIONS: Final = MappingProxyType(
    {
        "aggregation_rule": FederatedAggregationRule,
        "contribution_scoring": FederatedContributionScoring,
        "clipping": FederatedClippingPlacement,
        "noise": FederatedDpPlacement,
    }
)

FEDERATED_MECHANISM_REASON_CODES: Final = frozenset(
    {f"{member.value}_unavailable" for member in FederatedObservation}
    | {
        "masking_required",
        "noise_requires_sum_aggregation",
        "noise_requires_clipping",
        "noise_not_declared",
        "declared_noise_unplaced",
        "clipping_not_declared",
        "declared_clipping_unplaced",
        "profile_mismatch",
        "profile_disallows_mechanism",
        "trust_assumption_missing",
        "threshold_required",
        "threshold_without_masking",
        "quorum_weakened",
        "threshold_exceeds_cohort",
        "fixed_point_codec_required",
        "codec_without_masking",
        "parameters_mismatch",
        "combination_not_reviewed",
    }
)
"""Closed set of compatibility reason codes."""


def _key(dimension: str, member: Enum) -> str:
    return f"{dimension}:{member.value}"


def _require_member(value: object, kind: type[_Token], code: str) -> Any:
    if type(value) is kind:
        return value
    known = {member.value: member for member in kind}
    if type(value) is not str or value not in known:
        _fail(code, "unknown mechanism token")
    return known[value]


def _frozen_members(value: object, kind: type[_Token]) -> frozenset[Any]:
    if type(value) not in (frozenset, set, tuple, list):
        _fail("invalid_matrix", "matrix sets must be collections")
    return frozenset(_require_member(item, kind, "invalid_matrix") for item in value)  # type: ignore[union-attr]


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def _sorted_values(members: frozenset[Enum]) -> list[str]:
    return sorted(member.value for member in members)


# Matrix -----------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedProtocolCapability:
    """What a secure-aggregation protocol reveals and assumes.

    Args:
        protocol: The protocol.
        observations: What the coordinator can see under it.
        secure_operations: Mechanism keys (``"dimension:value"``) the
            protocol itself computes over hidden updates, so they need no
            individual observation; empty in v1.
        masks_individual_updates: Whether the coordinator never sees one
            client's update.
        requires_fixed_point_codec: Whether updates must be ring residues.
        trust_assumptions: Profile trust assumptions its guarantee needs.
    """

    protocol: FederatedSecureAggregationProtocol
    observations: frozenset[FederatedObservation]
    secure_operations: frozenset[str] = frozenset()
    masks_individual_updates: bool = False
    requires_fixed_point_codec: bool = False
    trust_assumptions: frozenset[FederatedTrustAssumption] = frozenset()

    def __post_init__(self) -> None:
        if type(self.protocol) is not FederatedSecureAggregationProtocol:
            _fail("invalid_matrix", "invalid protocol row")
        object.__setattr__(
            self,
            "observations",
            _frozen_members(self.observations, FederatedObservation),
        )
        if type(self.secure_operations) is not frozenset or any(
            type(item) is not str or not _valid_key(item)
            for item in self.secure_operations
        ):
            _fail("invalid_matrix", "invalid secure operation")
        if type(self.masks_individual_updates) is not bool or (
            type(self.requires_fixed_point_codec) is not bool
        ):
            _fail("invalid_matrix", "invalid protocol flags")
        if self.masks_individual_updates and (
            FederatedObservation.INDIVIDUAL_UPDATES in self.observations
        ):
            _fail("invalid_matrix", "a masking protocol cannot reveal updates")
        if type(self.trust_assumptions) not in (frozenset, set, tuple, list) or any(
            type(item) is not FederatedTrustAssumption
            for item in self.trust_assumptions
        ):
            _fail("invalid_matrix", "invalid trust assumptions")
        object.__setattr__(self, "trust_assumptions", frozenset(self.trust_assumptions))

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical mapping of the row."""

        return {
            "protocol": self.protocol.value,
            "observations": _sorted_values(self.observations),
            "secure_operations": sorted(self.secure_operations),
            "masks_individual_updates": self.masks_individual_updates,
            "requires_fixed_point_codec": self.requires_fixed_point_codec,
            "trust_assumptions": _sorted_values(self.trust_assumptions),
        }


def _valid_key(key: str) -> bool:
    dimension, _, value = key.partition(":")
    kind = _DIMENSIONS.get(dimension)
    return kind is not None and value in {member.value for member in kind}


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedMechanismRequirement:
    """What one mechanism must observe, keyed ``"dimension:value"``.

    Args:
        mechanism: Mechanism key, for example
            ``"aggregation_rule:coordinate_trimmed_mean"``.
        observations: Coordinator observations the mechanism needs.
        profile_mechanism: The protocol-profile mechanism it uses, if any.
        requires_masking: Whether it is only sound under a masking protocol.
        noise_trust_boundary: For a noise placement, who it protects against.
    """

    mechanism: str
    observations: frozenset[FederatedObservation] = frozenset()
    profile_mechanism: FederatedMechanism | None = None
    requires_masking: bool = False
    noise_trust_boundary: FederatedNoiseTrustBoundary | None = None

    def __post_init__(self) -> None:
        if type(self.mechanism) is not str or not _valid_key(self.mechanism):
            _fail("invalid_matrix", "invalid mechanism key")
        object.__setattr__(
            self,
            "observations",
            _frozen_members(self.observations, FederatedObservation),
        )
        if self.profile_mechanism is not None and (
            type(self.profile_mechanism) is not FederatedMechanism
        ):
            _fail("invalid_matrix", "invalid profile mechanism")
        if type(self.requires_masking) is not bool:
            _fail("invalid_matrix", "invalid masking flag")
        if self.noise_trust_boundary is not None and (
            type(self.noise_trust_boundary) is not FederatedNoiseTrustBoundary
        ):
            _fail("invalid_matrix", "invalid noise trust boundary")

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical mapping of the row."""

        return {
            "mechanism": self.mechanism,
            "observations": _sorted_values(self.observations),
            "profile_mechanism": (
                None if self.profile_mechanism is None else self.profile_mechanism.value
            ),
            "requires_masking": self.requires_masking,
            "noise_trust_boundary": (
                None
                if self.noise_trust_boundary is None
                else self.noise_trust_boundary.value
            ),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedReviewedCombination:
    """A reviewed family of combinations: every product of its sets.

    Args:
        combination_id: Stable row identifier recorded in decisions.
        protocol: The secure-aggregation protocol.
        aggregation_rules: Admitted aggregation rules.
        contribution_scoring: Admitted scoring modes.
        clipping: Admitted clipping placements.
        noise: Admitted noise placements.
    """

    combination_id: str
    protocol: FederatedSecureAggregationProtocol
    aggregation_rules: frozenset[FederatedAggregationRule]
    contribution_scoring: frozenset[FederatedContributionScoring]
    clipping: frozenset[FederatedClippingPlacement]
    noise: frozenset[FederatedDpPlacement]

    def __post_init__(self) -> None:
        if (
            type(self.combination_id) is not str
            or _ROW_ID.fullmatch(self.combination_id) is None
        ):
            _fail("invalid_matrix", "invalid combination identifier")
        if type(self.protocol) is not FederatedSecureAggregationProtocol:
            _fail("invalid_matrix", "invalid combination protocol")
        for name, kind in (
            ("aggregation_rules", FederatedAggregationRule),
            ("contribution_scoring", FederatedContributionScoring),
            ("clipping", FederatedClippingPlacement),
            ("noise", FederatedDpPlacement),
        ):
            members = _frozen_members(getattr(self, name), kind)
            if not members:
                _fail("invalid_matrix", "combination sets must be non-empty")
            object.__setattr__(self, name, members)

    def admits(self, configuration: FederatedAggregationConfiguration) -> bool:
        """Return whether the configuration falls inside this family."""

        return (
            configuration.secure_aggregation is self.protocol
            and configuration.aggregation_rule in self.aggregation_rules
            and configuration.contribution_scoring in self.contribution_scoring
            and configuration.clipping in self.clipping
            and configuration.noise in self.noise
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical mapping of the row."""

        return {
            "combination_id": self.combination_id,
            "protocol": self.protocol.value,
            "aggregation_rules": _sorted_values(self.aggregation_rules),
            "contribution_scoring": _sorted_values(self.contribution_scoring),
            "clipping": _sorted_values(self.clipping),
            "noise": _sorted_values(self.noise),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedMechanismMatrix:
    """A versioned, digest-identified mechanism compatibility matrix.

    Args:
        protocols: One capability row per secure-aggregation protocol.
        requirements: One requirement row per mechanism key.
        reviewed: Reviewed combination families.
        schema_version: Exact supported matrix schema identifier.

    Raises:
        FederatedMechanismCompatibilityError: With ``invalid_matrix`` when a
            protocol or mechanism lacks a row, or a row is malformed.
    """

    protocols: tuple[FederatedProtocolCapability, ...]
    requirements: tuple[FederatedMechanismRequirement, ...]
    reviewed: tuple[FederatedReviewedCombination, ...]
    schema_version: str = FEDERATED_MECHANISM_MATRIX_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_MECHANISM_MATRIX_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported matrix schema")
        for name, kind in (
            ("protocols", FederatedProtocolCapability),
            ("requirements", FederatedMechanismRequirement),
            ("reviewed", FederatedReviewedCombination),
        ):
            rows = getattr(self, name)
            if type(rows) is not tuple or any(type(row) is not kind for row in rows):
                _fail("invalid_matrix", "invalid matrix rows")
        protocols = [row.protocol for row in self.protocols]
        if sorted(protocols, key=str) != sorted(
            FederatedSecureAggregationProtocol, key=str
        ):
            _fail("invalid_matrix", "every protocol needs exactly one row")
        keys = [row.mechanism for row in self.requirements]
        expected = [
            _key(dimension, member)
            for dimension, kind in _DIMENSIONS.items()
            for member in kind
        ]
        if sorted(keys) != sorted(expected):
            _fail("invalid_matrix", "every mechanism needs exactly one row")
        identifiers = [row.combination_id for row in self.reviewed]
        if len(set(identifiers)) != len(identifiers):
            _fail("invalid_matrix", "duplicate combination identifier")
        object.__setattr__(
            self,
            "protocols",
            tuple(sorted(self.protocols, key=lambda row: row.protocol.value)),
        )
        object.__setattr__(
            self,
            "requirements",
            tuple(sorted(self.requirements, key=lambda row: row.mechanism)),
        )

    def protocol(
        self, protocol: FederatedSecureAggregationProtocol
    ) -> FederatedProtocolCapability:
        """Return the capability row of ``protocol``."""

        return next(row for row in self.protocols if row.protocol is protocol)

    def requirement(self, mechanism: str) -> FederatedMechanismRequirement:
        """Return the requirement row of a ``"dimension:value"`` key."""

        return next(row for row in self.requirements if row.mechanism == mechanism)

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the matrix."""

        return (
            "sha256:"
            + hashlib.sha256(_MATRIX_DOMAIN + _canonical(self.to_dict())).hexdigest()
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping in canonical order."""

        return {
            "schema_version": self.schema_version,
            "protocols": [row.to_dict() for row in self.protocols],
            "requirements": [row.to_dict() for row in self.requirements],
            "reviewed": [row.to_dict() for row in self.reviewed],
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


_A = FederatedObservation.AGGREGATE_SUM
_C = FederatedObservation.CONTRIBUTOR_COUNT
_I = FederatedObservation.INDIVIDUAL_UPDATES
_R = FederatedAggregationRule
_S = FederatedContributionScoring
_P = FederatedClippingPlacement
_N = FederatedDpPlacement


def _requirement(
    dimension: str, member: Enum, *observations: FederatedObservation, **extra: Any
) -> FederatedMechanismRequirement:
    return FederatedMechanismRequirement(
        mechanism=_key(dimension, member),
        observations=frozenset(observations),
        **extra,
    )


DEFAULT_FEDERATED_MECHANISM_MATRIX: Final = FederatedMechanismMatrix(
    protocols=(
        FederatedProtocolCapability(
            protocol=FederatedSecureAggregationProtocol.NONE,
            observations=frozenset({_I, _A, _C}),
        ),
        FederatedProtocolCapability(
            protocol=FederatedSecureAggregationProtocol.PAIRWISE_MASKED_SUM_V1,
            observations=frozenset({_A, _C}),
            masks_individual_updates=True,
            requires_fixed_point_codec=True,
            trust_assumptions=frozenset(
                {
                    FederatedTrustAssumption.COORDINATOR_HONEST_BUT_CURIOUS,
                    FederatedTrustAssumption.COLLUSION_BELOW_GROUP_THRESHOLD,
                    FederatedTrustAssumption.AUTHENTICATED_TRANSPORT,
                }
            ),
        ),
    ),
    requirements=(
        _requirement("aggregation_rule", _R.SUM, _A),
        _requirement("aggregation_rule", _R.MEAN, _A, _C),
        _requirement("aggregation_rule", _R.COORDINATE_TRIMMED_MEAN, _I),
        _requirement("aggregation_rule", _R.NORM_CLIPPED_MEAN, _I),
        _requirement("contribution_scoring", _S.NONE),
        _requirement("contribution_scoring", _S.PER_CLIENT, _I),
        _requirement("contribution_scoring", _S.AGGREGATE_ONLY, _A),
        _requirement("clipping", _P.NONE),
        _requirement(
            "clipping",
            _P.CLIENT,
            profile_mechanism=FederatedMechanism.L2_UPDATE_CLIPPING,
        ),
        _requirement(
            "clipping",
            _P.COORDINATOR,
            _I,
            profile_mechanism=FederatedMechanism.L2_UPDATE_CLIPPING,
        ),
        _requirement("noise", _N.NONE),
        _requirement(
            "noise",
            _N.CENTRAL,
            _A,
            profile_mechanism=FederatedMechanism.GAUSSIAN_DP_NOISE,
            noise_trust_boundary=FederatedNoiseTrustBoundary.RELEASE_ONLY,
        ),
        _requirement(
            "noise",
            _N.DISTRIBUTED,
            profile_mechanism=FederatedMechanism.GAUSSIAN_DP_NOISE,
            requires_masking=True,
            noise_trust_boundary=FederatedNoiseTrustBoundary.COORDINATOR_AND_RELEASE,
        ),
    ),
    reviewed=(
        FederatedReviewedCombination(
            combination_id="plaintext-sum",
            protocol=FederatedSecureAggregationProtocol.NONE,
            aggregation_rules=frozenset({_R.SUM, _R.MEAN}),
            contribution_scoring=frozenset(_S),
            clipping=frozenset(_P),
            noise=frozenset({_N.NONE, _N.CENTRAL}),
        ),
        FederatedReviewedCombination(
            combination_id="plaintext-robust",
            protocol=FederatedSecureAggregationProtocol.NONE,
            aggregation_rules=frozenset(
                {_R.COORDINATE_TRIMMED_MEAN, _R.NORM_CLIPPED_MEAN}
            ),
            contribution_scoring=frozenset({_S.NONE, _S.PER_CLIENT}),
            clipping=frozenset(_P),
            noise=frozenset({_N.NONE}),
        ),
        FederatedReviewedCombination(
            combination_id="masked-sum",
            protocol=FederatedSecureAggregationProtocol.PAIRWISE_MASKED_SUM_V1,
            aggregation_rules=frozenset({_R.SUM, _R.MEAN}),
            contribution_scoring=frozenset({_S.NONE, _S.AGGREGATE_ONLY}),
            clipping=frozenset({_P.NONE, _P.CLIENT}),
            noise=frozenset(_N),
        ),
    ),
)
"""The v1 matrix. Its ``digest`` is recorded in every decision."""


# Configuration ----------------------------------------------------------

_CONFIGURATION_FIELDS: Final = frozenset(
    {
        "schema_version",
        "secure_aggregation",
        "aggregation_rule",
        "contribution_scoring",
        "clipping",
        "noise",
        "secure_aggregation_threshold",
        "fixed_point_codec_digest",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedAggregationConfiguration:
    """The aggregation, robustness and privacy mechanisms a round selects.

    Args:
        secure_aggregation: How updates reach the coordinator.
        aggregation_rule: How updates are combined.
        clipping: Who applies the round's clipping norm.
        contribution_scoring: Whether contributions are scored.
        noise: Who adds the round's Gaussian noise.
        secure_aggregation_threshold: Smallest survivor set a masking
            protocol may reveal; ``None`` for plaintext aggregation.
        fixed_point_codec_digest: Digest of the round's fixed-point codec
            (#3689) under a masking protocol; ``None`` for plaintext.
        schema_version: Exact supported configuration schema identifier.

    Raises:
        FederatedMechanismCompatibilityError: With ``invalid_configuration``
            when a field is malformed.
    """

    secure_aggregation: FederatedSecureAggregationProtocol
    aggregation_rule: FederatedAggregationRule
    clipping: FederatedClippingPlacement
    contribution_scoring: FederatedContributionScoring = (
        FederatedContributionScoring.NONE
    )
    noise: FederatedDpPlacement = FederatedDpPlacement.NONE
    secure_aggregation_threshold: int | None = None
    fixed_point_codec_digest: str | None = None
    schema_version: str = FEDERATED_AGGREGATION_CONFIGURATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_AGGREGATION_CONFIGURATION_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported configuration schema")
        for name, kind in (
            ("secure_aggregation", FederatedSecureAggregationProtocol),
            ("aggregation_rule", FederatedAggregationRule),
            ("clipping", FederatedClippingPlacement),
            ("contribution_scoring", FederatedContributionScoring),
            ("noise", FederatedDpPlacement),
        ):
            object.__setattr__(
                self,
                name,
                _require_member(getattr(self, name), kind, "invalid_configuration"),
            )
        threshold = self.secure_aggregation_threshold
        if threshold is not None and (
            type(threshold) is not int or not 2 <= threshold <= 100_000
        ):
            _fail("invalid_configuration", "invalid secure-aggregation threshold")
        codec = self.fixed_point_codec_digest
        if codec is not None and (
            type(codec) is not str or not _DIGEST.fullmatch(codec)
        ):
            _fail("invalid_configuration", "invalid codec digest reference")

    def mechanism_keys(self) -> tuple[str, ...]:
        """Return the selected ``"dimension:value"`` mechanism keys."""

        return (
            _key("aggregation_rule", self.aggregation_rule),
            _key("contribution_scoring", self.contribution_scoring),
            _key("clipping", self.clipping),
            _key("noise", self.noise),
        )

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference."""

        return (
            "sha256:"
            + hashlib.sha256(
                _CONFIGURATION_DOMAIN + _canonical(self.to_dict())
            ).hexdigest()
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "secure_aggregation": self.secure_aggregation.value,
            "aggregation_rule": self.aggregation_rule.value,
            "contribution_scoring": self.contribution_scoring.value,
            "clipping": self.clipping.value,
            "noise": self.noise.value,
            "secure_aggregation_threshold": self.secure_aggregation_threshold,
            "fixed_point_codec_digest": self.fixed_point_codec_digest,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> FederatedAggregationConfiguration:
        """Validate a JSON-style mapping with exactly the configuration fields."""

        if (
            type(payload) is not dict
            or any(type(key) is not str for key in payload)
            or payload.keys() != _CONFIGURATION_FIELDS
        ):
            _fail("invalid_configuration", "invalid configuration fields")
        return cls(**payload)

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FederatedAggregationConfiguration:
        """Parse bounded JSON, rejecting duplicate keys and fractional numbers."""

        if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
            _fail("invalid_json", "invalid configuration JSON")
        try:
            decoded = json.loads(
                payload,
                object_pairs_hook=_strict_object,
                parse_float=_reject_number,
                parse_constant=_reject_number,
            )
        except FederatedMechanismCompatibilityError:
            raise
        except (ValueError, RecursionError):
            raise FederatedMechanismCompatibilityError(
                "invalid_json", "invalid configuration JSON"
            ) from None
        return cls.from_dict(decoded)


# Decision ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FederatedCompatibilityFinding:
    """One controlled reason a configuration is not admitted.

    Attributes:
        code: Reason code from :data:`FEDERATED_MECHANISM_REASON_CODES`.
        subject: The mechanism key, protocol-profile mechanism, trust
            assumption or record the finding concerns; a controlled token,
            never a value.
    """

    code: str
    subject: str

    def to_dict(self) -> dict[str, str]:
        """Return the finding as a mapping."""

        return {"code": self.code, "subject": self.subject}


@dataclass(frozen=True, slots=True)
class FederatedMechanismDecision:
    """The value-free outcome of checking one configuration for one round.

    Attributes:
        compatible: Whether the round may start with this configuration.
        findings: Sorted findings; empty exactly when compatible.
        reviewed_combination: Identifier of the reviewed family that admits
            the configuration, when compatible.
        noise_trust_boundary: Who the declared noise protects against, when
            noise is placed.
        configuration_digest: Digest of the checked configuration.
        matrix_digest: Digest of the matrix version used.
        manifest_digest: Digest of the round manifest.
        profile_digest: Digest of the protocol profile.
    """

    compatible: bool
    findings: tuple[FederatedCompatibilityFinding, ...]
    reviewed_combination: str | None
    noise_trust_boundary: FederatedNoiseTrustBoundary | None
    configuration_digest: str
    matrix_digest: str
    manifest_digest: str
    profile_digest: str

    @property
    def reason_codes(self) -> tuple[str, ...]:
        """Return the sorted, distinct reason codes."""

        return tuple(sorted({finding.code for finding in self.findings}))

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": FEDERATED_MECHANISM_DECISION_SCHEMA_VERSION,
            "compatible": self.compatible,
            "findings": [finding.to_dict() for finding in self.findings],
            "reviewed_combination": self.reviewed_combination,
            "noise_trust_boundary": (
                None
                if self.noise_trust_boundary is None
                else self.noise_trust_boundary.value
            ),
            "configuration_digest": self.configuration_digest,
            "matrix_digest": self.matrix_digest,
            "manifest_digest": self.manifest_digest,
            "profile_digest": self.profile_digest,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the decision."""

        return (
            "sha256:"
            + hashlib.sha256(_DECISION_DOMAIN + _canonical(self.to_dict())).hexdigest()
        )


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def check_mechanism_compatibility(
    configuration: FederatedAggregationConfiguration,
    *,
    manifest: FederatedRoundManifest,
    profile: FederatedProtocolProfile,
    secure_aggregation: SecureAggregationParameters | None = None,
    matrix: FederatedMechanismMatrix = DEFAULT_FEDERATED_MECHANISM_MATRIX,
) -> FederatedMechanismDecision:
    """Check a round's mechanism configuration before the round starts.

    Pass the manifest and profile only after verifying them against trusted
    digests. The check is deterministic, reads no clock or network, and never
    changes the configuration.

    Args:
        configuration: The mechanisms the round selects.
        manifest: The verified round manifest.
        profile: The verified protocol profile the manifest references.
        secure_aggregation: The round's secure-aggregation parameters, when
            already derived; they must match the manifest and threshold.
        matrix: Compatibility matrix version; the v1 matrix by default.

    Returns:
        The decision, with every finding when the configuration is not
        admitted.
    """

    if type(configuration) is not FederatedAggregationConfiguration:
        raise TypeError("configuration must be FederatedAggregationConfiguration")
    if type(manifest) is not FederatedRoundManifest:
        raise TypeError("manifest must be FederatedRoundManifest")
    if type(profile) is not FederatedProtocolProfile:
        raise TypeError("profile must be FederatedProtocolProfile")
    if type(matrix) is not FederatedMechanismMatrix:
        raise TypeError("matrix must be FederatedMechanismMatrix")
    if secure_aggregation is not None and (
        type(secure_aggregation) is not SecureAggregationParameters
    ):
        raise TypeError("secure_aggregation must be SecureAggregationParameters")

    findings: set[FederatedCompatibilityFinding] = set()

    def find(code: str, subject: str) -> None:
        findings.add(FederatedCompatibilityFinding(code, subject))

    protocol = matrix.protocol(configuration.secure_aggregation)
    protocol_key = f"secure_aggregation:{protocol.protocol.value}"
    requirements = [matrix.requirement(key) for key in configuration.mechanism_keys()]

    # Information access: every mechanism must see what it needs.
    for requirement in requirements:
        if requirement.mechanism in protocol.secure_operations:
            continue
        for observation in sorted(
            requirement.observations - protocol.observations, key=str
        ):
            find(f"{observation.value}_unavailable", requirement.mechanism)
        if requirement.requires_masking and not protocol.masks_individual_updates:
            find("masking_required", requirement.mechanism)

    # Noise is calibrated for a clipped sum.
    noise_key = _key("noise", configuration.noise)
    if configuration.noise is not FederatedDpPlacement.NONE:
        if configuration.aggregation_rule not in (
            FederatedAggregationRule.SUM,
            FederatedAggregationRule.MEAN,
        ):
            find(
                "noise_requires_sum_aggregation",
                _key("aggregation_rule", configuration.aggregation_rule),
            )
        if configuration.clipping is FederatedClippingPlacement.NONE:
            find("noise_requires_clipping", noise_key)

    # The manifest's privacy settings must be placed, and only those.
    privacy = manifest.privacy
    has_noise = configuration.noise is not FederatedDpPlacement.NONE
    if has_noise and privacy.noise_multiplier is None:
        find("noise_not_declared", noise_key)
    if not has_noise and privacy.noise_multiplier is not None:
        find("declared_noise_unplaced", noise_key)
    clipping_key = _key("clipping", configuration.clipping)
    has_clipping = configuration.clipping is not FederatedClippingPlacement.NONE
    if has_clipping and privacy.clipping_norm is None:
        find("clipping_not_declared", clipping_key)
    if not has_clipping and privacy.clipping_norm is not None:
        find("declared_clipping_unplaced", clipping_key)

    # The profile must be the manifest's and allow every mechanism used.
    if not hmac.compare_digest(profile.digest, manifest.protocol_profile_digest):
        find("profile_mismatch", "protocol_profile")
    used = {FederatedMechanism.MINIMUM_GROUP_THRESHOLD} | {
        requirement.profile_mechanism
        for requirement in requirements
        if requirement.profile_mechanism is not None
    }
    for mechanism in sorted(used, key=str):
        if not profile.allows(mechanism):
            find("profile_disallows_mechanism", mechanism.value)
    for assumption in sorted(protocol.trust_assumptions, key=str):
        if assumption not in profile.trust_assumptions:
            find("trust_assumption_missing", assumption.value)

    # Masking needs a quorum no weaker than the round's, and a codec.
    threshold = configuration.secure_aggregation_threshold
    if protocol.masks_individual_updates:
        if threshold is None:
            find("threshold_required", protocol_key)
        else:
            if (
                threshold < manifest.cohort.minimum_participants
                or threshold < privacy.minimum_group_size
            ):
                find("quorum_weakened", protocol_key)
            if threshold > manifest.cohort.maximum_participants:
                find("threshold_exceeds_cohort", protocol_key)
    elif threshold is not None:
        find("threshold_without_masking", protocol_key)
    codec = configuration.fixed_point_codec_digest
    if protocol.requires_fixed_point_codec and codec is None:
        find("fixed_point_codec_required", protocol_key)
    if not protocol.requires_fixed_point_codec and codec is not None:
        find("codec_without_masking", protocol_key)
    if secure_aggregation is not None and (
        not protocol.masks_individual_updates
        or not hmac.compare_digest(secure_aggregation.round_id, manifest.digest)
        or secure_aggregation.threshold != threshold
        or secure_aggregation.max_participants > manifest.cohort.maximum_participants
    ):
        find("parameters_mismatch", "secure_aggregation_parameters")

    reviewed = next((row for row in matrix.reviewed if row.admits(configuration)), None)
    if not findings and reviewed is None:
        find("combination_not_reviewed", protocol_key)
    compatible = not findings
    ordered = tuple(sorted(findings, key=lambda item: (item.code, item.subject)))
    return FederatedMechanismDecision(
        compatible=compatible,
        findings=ordered,
        reviewed_combination=(
            reviewed.combination_id if compatible and reviewed else None
        ),
        noise_trust_boundary=matrix.requirement(noise_key).noise_trust_boundary,
        configuration_digest=configuration.digest,
        matrix_digest=matrix.digest,
        manifest_digest=manifest.digest,
        profile_digest=profile.digest,
    )


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def require_mechanism_compatibility(
    configuration: FederatedAggregationConfiguration,
    *,
    manifest: FederatedRoundManifest,
    profile: FederatedProtocolProfile,
    secure_aggregation: SecureAggregationParameters | None = None,
    matrix: FederatedMechanismMatrix = DEFAULT_FEDERATED_MECHANISM_MATRIX,
) -> FederatedMechanismDecision:
    """Return the decision, or fail closed when the round may not start.

    Raises:
        FederatedMechanismCompatibilityError: With ``incompatible_mechanisms``
            and the decision's reason codes.
    """

    decision = check_mechanism_compatibility(
        configuration,
        manifest=manifest,
        profile=profile,
        secure_aggregation=secure_aggregation,
        matrix=matrix,
    )
    if not decision.compatible:
        raise FederatedMechanismCompatibilityError(
            "incompatible_mechanisms",
            "the selected mechanisms are not compatible for this round",
            decision.reason_codes,
        )
    return decision


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_json", "duplicate configuration fields")
        result[key] = value
    return result


def _reject_number(value: str) -> NoReturn:
    _fail("invalid_json", "unexpected fractional number")


__all__ = [
    "DEFAULT_FEDERATED_MECHANISM_MATRIX",
    "FEDERATED_AGGREGATION_CONFIGURATION_SCHEMA_VERSION",
    "FEDERATED_MECHANISM_DECISION_SCHEMA_VERSION",
    "FEDERATED_MECHANISM_ERROR_CODES",
    "FEDERATED_MECHANISM_MATRIX_SCHEMA_VERSION",
    "FEDERATED_MECHANISM_REASON_CODES",
    "FederatedAggregationConfiguration",
    "FederatedAggregationRule",
    "FederatedClippingPlacement",
    "FederatedCompatibilityFinding",
    "FederatedContributionScoring",
    "FederatedDpPlacement",
    "FederatedMechanismCompatibilityError",
    "FederatedMechanismDecision",
    "FederatedMechanismMatrix",
    "FederatedMechanismRequirement",
    "FederatedNoiseTrustBoundary",
    "FederatedObservation",
    "FederatedProtocolCapability",
    "FederatedReviewedCombination",
    "FederatedSecureAggregationProtocol",
    "check_mechanism_compatibility",
    "require_mechanism_compatibility",
]
