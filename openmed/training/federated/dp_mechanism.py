"""Declared Gaussian differential privacy for clipped federated model updates.

A round manifest declares an L2 clipping norm ``C`` and a Gaussian noise
multiplier ``z``. This module turns that declaration into noise actually
applied to the round's aggregate, under a :class:`FederatedDpDeclaration` that
states the privacy unit, the adjacency relation, how clients were sampled and
who adds the noise:

* **Central**: the coordinator adds ``N(0, sigma**2)`` to every coordinate of
  the sum of clipped updates. The coordinator sees the sum before noise, so
  the guarantee protects the released aggregate, not the update stream.
* **Distributed**: every client adds exact discrete Gaussian noise to its
  fixed-point encoded update before pairwise masking
  (:mod:`openmed.training.federated.secure_shares`). Only the masked sum
  carries the full noise, so the guarantee also holds against the
  coordinator while at least the declared number of honest clients add a
  share. The privacy loss of the summed shares follows Kairouz, Liu and
  Steinke (ICML 2021), arXiv:2102.06387v4, Proposition 14 eq. (17), for
  add-or-remove adjacency only.

Sensitivity is ``C`` for add-or-remove adjacency and ``2 * C`` for replacing
one client, plus the fixed-point codec's rounding inflation when updates are
encoded, and the noise standard deviation is ``z`` times that sensitivity.
The mechanism refuses to run unless the per-round epsilon and delta targets of
the manifest hold for the unsampled mechanism, checked with
:func:`openmed.risk.differential_privacy.gaussian_privacy_delta` for central
noise and a concentrated-DP conversion for distributed noise.

Only client-level protection is supported: one client's whole update is the
privacy unit. Record-level protection needs per-example clipping inside local
training and is refused. Accounting goes through a caller-supplied
:class:`FederatedDpAccountant`; the round-aware Renyi accountant (#2826)
consumes :meth:`FederatedDpAccountingCharge.renyi_round` unchanged. The
accountant is charged before noise is drawn or a release is authorized.

Noise draws, seeds and update values never appear in evidence, errors or
``repr``. Operational noise comes from the operating system; seeded noise is
available only through :meth:`FederatedDpRandomness.for_testing` and never
yields eligible evidence. Each randomness source serves exactly one release.
"""

from __future__ import annotations

import functools
import hashlib
import hmac
import json
import math
import numbers
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Final, NoReturn, Protocol

from openmed.core.errors import LegacyRootedError
from openmed.risk.differential_privacy import gaussian_privacy_delta
from openmed.training.federated.fixed_point import discrete_gaussian_noise_headroom
from openmed.training.federated.mechanism_compatibility import FederatedDpPlacement
from openmed.training.federated.protocol import (
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated.secure_shares import (
    SecureAggregationParameters,
    UnmaskRequest,
)
from openmed.training.federated.update_clipping import FederatedClippingReport
from openmed.training.federated_participant_sampling import (
    ParticipantSamplingDeclaration,
    ParticipantSamplingError,
    ParticipantSelectionProcedure,
    require_accountant_rate,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_DP_DECLARATION_SCHEMA_VERSION: Final = (
    "openmed.training.federated.dp_declaration.v1"
)
FEDERATED_DP_MECHANISM_SCHEMA_VERSION: Final = (
    "openmed.training.federated.dp_mechanism.v1"
)
FEDERATED_DP_EVIDENCE_SCHEMA_VERSION: Final = (
    "openmed.training.federated.dp_evidence.v1"
)
FEDERATED_DP_SHARE_RECEIPT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.dp_share_receipt.v1"
)
DISTRIBUTED_NOISE_HEADROOM_FAILURE_PROBABILITY: Final = 2.0**-64
"""Largest probability that summed distributed noise leaves the codec headroom.

The required ``noise_headroom`` is the discrete Gaussian tail bound of
:func:`~openmed.training.federated.fixed_point.discrete_gaussian_noise_headroom`
at this probability, over every coordinate and the largest roster.
"""

FEDERATED_DP_ERROR_CODES: Final = frozenset(
    {
        "unsupported_schema",
        "invalid_json",
        "invalid_declaration",
        "unsupported_privacy_unit",
        "unsupported_sampling",
        "sampling_not_declared",
        "sampling_mismatch",
        "profile_mismatch",
        "profile_disallows_mechanism",
        "noise_not_declared",
        "clipping_not_declared",
        "noise_below_target",
        "share_parameter_too_small",
        "non_integer_sensitivity",
        "unsupported_adjacency",
        "encoding_required",
        "encoding_mismatch",
        "insufficient_noise_headroom",
        "parameters_required",
        "parameters_mismatch",
        "placement_mismatch",
        "clipping_evidence_missing",
        "clipping_mismatch",
        "insufficient_contributors",
        "insufficient_noise_contributors",
        "receipt_mismatch",
        "invalid_update",
        "randomness_required",
        "randomness_reused",
        "invalid_noise_draw",
        "accounting_failed",
        "mechanism_used",
    }
)
"""Closed set of stable rejection codes."""

_DECLARATION_DOMAIN: Final = b"openmed.training.federated.dp_declaration.v1\0"
_MECHANISM_DOMAIN: Final = b"openmed.training.federated.dp_mechanism.v1\0"
_EVIDENCE_DOMAIN: Final = b"openmed.training.federated.dp_evidence.v1\0"
_RECEIPT_DOMAIN: Final = b"openmed.training.federated.dp_share_receipt.v1\0"
_CLIPPING_DOMAIN: Final = b"openmed.training.federated.dp_clipping_attestation.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_PARTICIPANT: Final = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_MAX_JSON_CHARACTERS: Final = 64 * 1024
_DECLARATION_FIELDS: Final = frozenset(
    {
        "schema_version",
        "privacy_unit",
        "adjacency",
        "sampling",
        "sampling_rate",
        "placement",
        "minimum_noise_contributors",
    }
)


class FederatedDpError(ValueError, LegacyRootedError):
    """Raised for a refused differential-privacy step without echoing values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable rejection code from :data:`FEDERATED_DP_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedDpError(code, message)


class _Token(str, Enum):
    def __str__(self) -> str:
        return self.value


class FederatedDpPrivacyUnit(_Token):
    """Whose contribution the guarantee protects."""

    CLIENT = "client"
    """One client's entire update: the only supported unit."""

    RECORD = "record"
    """One training record: needs per-example clipping, refused here."""


class FederatedDpAdjacency(_Token):
    """Which neighbouring rounds the guarantee compares."""

    ADD_REMOVE = "add_remove"
    """With or without one client; sensitivity is the clipping norm."""

    REPLACE_ONE = "replace_one"
    """One client's update replaced; sensitivity is twice the clipping norm."""


class FederatedDpSampling(_Token):
    """How the round's clients were selected."""

    POISSON = "poisson"
    """Each eligible client joins independently with ``sampling_rate``."""

    FULL_PARTICIPATION = "full_participation"
    """Every eligible client is asked; ``sampling_rate`` is 1."""

    FIXED_SIZE = "fixed_size"
    """A fixed-size sample; its amplification is not supported, refused."""


def _member(value: object, kind: type[_Token]) -> Any:
    if type(value) is kind:
        return value
    known = {member.value: member for member in kind}
    if type(value) is not str or value not in known:
        _fail("invalid_declaration", "unknown declaration token")
    return known[value]


def _canonical(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _digest(domain: bytes, payload: Any) -> str:
    return "sha256:" + hashlib.sha256(domain + _canonical(payload)).hexdigest()


def _require_digest(value: object, code: str) -> str:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        _fail(code, "invalid digest reference")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedDpDeclaration:
    """The reviewed assumptions a round's update mechanism runs under.

    Args:
        privacy_unit: Whose contribution is protected; only ``client``.
        adjacency: The neighbouring-round relation.
        sampling: How clients were selected.
        sampling_rate: Per-client inclusion probability, in ``(0, 1]``;
            exactly 1 for full participation.
        placement: Who adds the noise: ``central`` or ``distributed``. The
            enum is the mechanism compatibility check's
            :class:`~openmed.training.federated.mechanism_compatibility.FederatedDpPlacement`;
            ``none`` is refused.
        minimum_noise_contributors: For distributed noise, the number of
            honest clients whose shares together carry the full noise; at
            most the secure-aggregation threshold. ``None`` for central.
        schema_version: Exact supported declaration schema identifier.

    Raises:
        FederatedDpError: With ``invalid_declaration``,
            ``unsupported_privacy_unit`` or ``unsupported_sampling``.
    """

    privacy_unit: FederatedDpPrivacyUnit
    adjacency: FederatedDpAdjacency
    sampling: FederatedDpSampling
    sampling_rate: float
    placement: FederatedDpPlacement
    minimum_noise_contributors: int | None = None
    schema_version: str = FEDERATED_DP_DECLARATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_DP_DECLARATION_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported declaration schema")
        for name, kind in (
            ("privacy_unit", FederatedDpPrivacyUnit),
            ("adjacency", FederatedDpAdjacency),
            ("sampling", FederatedDpSampling),
            ("placement", FederatedDpPlacement),
        ):
            object.__setattr__(self, name, _member(getattr(self, name), kind))
        rate = self.sampling_rate
        if type(rate) not in (int, float) or not 0.0 < rate <= 1.0:  # type: ignore[operator]
            _fail("invalid_declaration", "sampling rate is out of range")
        object.__setattr__(self, "sampling_rate", float(rate))
        if self.placement is FederatedDpPlacement.NONE:
            _fail("invalid_declaration", "a DP mechanism needs a noise placement")
        if self.privacy_unit is not FederatedDpPrivacyUnit.CLIENT:
            _fail(
                "unsupported_privacy_unit",
                "record-level protection needs per-example clipping",
            )
        if self.sampling is FederatedDpSampling.FIXED_SIZE:
            _fail("unsupported_sampling", "fixed-size sampling is not supported")
        if (
            self.sampling is FederatedDpSampling.FULL_PARTICIPATION
            and self.sampling_rate != 1.0
        ):
            _fail("invalid_declaration", "full participation has sampling rate 1")
        honest = self.minimum_noise_contributors
        if (
            self.placement is FederatedDpPlacement.DISTRIBUTED
            and self.adjacency is not FederatedDpAdjacency.ADD_REMOVE
        ):
            _fail(
                "unsupported_adjacency",
                "the summed discrete Gaussian bound covers add-or-remove only",
            )
        if self.placement is FederatedDpPlacement.DISTRIBUTED:
            if type(honest) is not int or not 1 <= honest <= 100_000:
                _fail("invalid_declaration", "distributed noise needs contributors")
        elif honest is not None:
            _fail("invalid_declaration", "central noise takes no contributor count")

    @property
    def sensitivity_factor(self) -> int:
        """Return the L2 sensitivity in units of the clipping norm."""

        return 2 if self.adjacency is FederatedDpAdjacency.REPLACE_ONE else 1

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference."""

        return _digest(_DECLARATION_DOMAIN, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "privacy_unit": self.privacy_unit.value,
            "adjacency": self.adjacency.value,
            "sampling": self.sampling.value,
            "sampling_rate": self.sampling_rate,
            "placement": self.placement.value,
            "minimum_noise_contributors": self.minimum_noise_contributors,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FederatedDpDeclaration:
        """Parse bounded JSON with exactly the declaration fields.

        Raises:
            FederatedDpError: With ``invalid_json`` or a declaration code.
        """

        if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
            _fail("invalid_json", "invalid declaration JSON")
        try:
            data = json.loads(
                payload,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
        except FederatedDpError:
            raise
        except (ValueError, RecursionError):
            raise FederatedDpError("invalid_json", "invalid declaration JSON") from None
        if (
            type(data) is not dict
            or any(type(key) is not str for key in data)
            or data.keys() != _DECLARATION_FIELDS
        ):
            _fail("invalid_declaration", "invalid declaration fields")
        return cls(**data)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedClippingAttestation:
    """Value-free evidence that the summed updates were clipped.

    The update-clipping step (#2825) produces it; this module only checks it.
    Build it from that step's reports with :meth:`from_clipping_reports`,
    which attests the whole-update norm bound rather than a per-layer bound.

    Args:
        clipping_norm: The L2 bound every covered update was clipped to, as a
            whole update.
        clipped_updates: How many updates the attestation covers.
        evidence_digest: ``sha256:`` reference of the clipping reports.
    """

    clipping_norm: float
    clipped_updates: int
    evidence_digest: str

    def __post_init__(self) -> None:
        norm = self.clipping_norm
        if type(norm) not in (int, float) or not (
            math.isfinite(norm) and norm > 0  # type: ignore[arg-type]
        ):
            _fail("clipping_mismatch", "invalid clipping norm")
        object.__setattr__(self, "clipping_norm", float(norm))  # type: ignore[arg-type]
        if type(self.clipped_updates) is not int or self.clipped_updates < 1:
            _fail("clipping_mismatch", "invalid clipped update count")
        _require_digest(self.evidence_digest, "clipping_mismatch")

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_clipping_reports(
        cls, reports: Sequence[FederatedClippingReport]
    ) -> FederatedClippingAttestation:
        """Attest updates clipped by ``clip_federated_update`` (#2825).

        That step clips every layer to its own bound ``C_l``, so one update's
        L2 norm is bounded by its report's ``update_norm_bound``,
        ``sqrt(C_1**2 + ... + C_L**2)``, not by the policy's per-layer
        ``global_norm_bound``: ``L`` layers at a bound ``C`` reach
        ``C * sqrt(L)``. The attested ``clipping_norm`` is the smallest float
        whose square is at least the exact sum of squared layer bounds of
        every report, so the mechanism refuses a round whose updates can
        exceed the manifest's clipping norm (``clipping_mismatch``). Pick
        per-layer bounds whose squares sum to at most the manifest's
        ``C**2``, for example ``C / 2`` for four layers.

        Args:
            reports: One report per covered update, all under the same
                clipping policy.

        Returns:
            The attestation; its evidence digest binds the sorted report
            digests and does not depend on their order.

        Raises:
            FederatedDpError: With ``clipping_mismatch`` for no reports or
                reports under different policies.
            TypeError: If an item is not a ``FederatedClippingReport``.
        """

        if isinstance(reports, (str, bytes)) or not isinstance(reports, Sequence):
            raise TypeError("reports must be a sequence of FederatedClippingReport")
        if any(type(report) is not FederatedClippingReport for report in reports):
            raise TypeError("reports must be FederatedClippingReport")
        if not reports:
            _fail("clipping_mismatch", "no clipping reports were supplied")
        if len({report.policy_digest for report in reports}) != 1:
            _fail("clipping_mismatch", "clipping reports use different policies")
        squared = max(
            sum(Fraction(layer.norm_bound) ** 2 for layer in report.layers)
            for report in reports
        )
        norm = math.sqrt(float(squared))
        while Fraction(norm) ** 2 < squared:
            norm = math.nextafter(norm, math.inf)
        digests = sorted(
            "sha256:" + hashlib.sha256(_canonical(report.to_dict())).hexdigest()
            for report in reports
        )
        return cls(
            clipping_norm=norm,
            clipped_updates=len(reports),
            evidence_digest=_digest(_CLIPPING_DOMAIN, {"reports": digests}),
        )


class FederatedUpdateEncoding(Protocol):
    """The fixed-point codec facts the mechanism needs (#3689).

    ``FixedPointCodec`` from ``openmed.training.federated.fixed_point``
    satisfies this protocol.
    """

    @property
    def digest(self) -> str:
        """Return the codec's ``sha256:`` reference."""

    @property
    def parameters_digest(self) -> str:
        """Return the secure-aggregation parameters digest it belongs to."""

    @property
    def modulus_bits(self) -> int:
        """Return the ring size in bits."""

    @property
    def vector_length(self) -> int:
        """Return the encoded vector length."""

    @property
    def fractional_bits(self) -> int:
        """Return the scale exponent."""

    @property
    def clipping_norm(self) -> float | None:
        """Return the clipping norm the codec was declared for."""

    @property
    def l2_rounding_inflation(self) -> float:
        """Return how much rounding can grow an L2 norm, in value units."""

    @property
    def noise_headroom(self) -> int:
        """Return the ring magnitude reserved for integer noise."""


class FederatedDiscreteGaussianSampler(Protocol):
    """An exact discrete Gaussian sampler bound to approved randomness.

    It returns an integer ``y`` with ``P(y)`` proportional to
    ``exp(-y**2 / (2 * sigma_squared))``.
    :func:`openmed.risk.discrete_sampling.sample_discrete_gaussian` bound to a
    ``DPRandomSource`` fits, and is what :class:`FederatedDpRandomness` uses
    when no sampler is passed.
    """

    def __call__(self, sigma_squared: Fraction) -> int:
        """Return one draw."""


class FederatedDpAccountingResult(Protocol):
    """The part of an accountant's report the evidence records.

    ``RenyiAccountingReport`` from the round-aware Renyi accountant satisfies
    it.
    """

    @property
    def epsilon(self) -> float:
        """Return the composed epsilon."""

    @property
    def delta(self) -> float:
        """Return the delta the epsilon is reported at."""


class FederatedDpAccountant(Protocol):
    """Privacy accountant charged once per release, before it happens."""

    def charge(
        self, charge: FederatedDpAccountingCharge
    ) -> FederatedDpAccountingResult:
        """Record the round and return the composed guarantee.

        Raise to refuse the round, for example when it would exceed a budget.
        """


@dataclass(frozen=True, slots=True)
class FederatedDpAccountingCharge:
    """The exact parameters an accountant is charged for one release.

    Attributes:
        round_index: The manifest's round index.
        sampling_rate: Amplification the accountant may credit: the declared
            rate for central noise, 1 for distributed noise (the coordinator
            sees which clients took part).
        clipping_norm: The L2 sensitivity the noise is calibrated to.
        noise_multiplier: The effective noise multiplier: noise standard
            deviation over sensitivity, or its concentrated-DP equivalent for
            summed discrete shares.
        mechanism_digest: Digest of the mechanism that applied the noise.
        placement: Who added the noise.
        privacy_unit: Always ``client``.
    """

    round_index: int
    sampling_rate: float
    clipping_norm: float
    noise_multiplier: float
    mechanism_digest: str
    placement: FederatedDpPlacement
    privacy_unit: FederatedDpPrivacyUnit = FederatedDpPrivacyUnit.CLIENT

    def renyi_round(self) -> dict[str, Any]:
        """Return the fields of the Renyi accountant's ``FederatedRenyiRound``."""

        return {
            "round_index": self.round_index,
            "sampling_rate": self.sampling_rate,
            "clipping_norm": self.clipping_norm,
            "noise_multiplier": self.noise_multiplier,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a value-free mapping of the charge."""

        return {
            **self.renyi_round(),
            "mechanism_digest": self.mechanism_digest,
            "placement": self.placement.value,
            "privacy_unit": self.privacy_unit.value,
        }


class FederatedDpRandomness:
    """Randomness for exactly one noise application.

    ``FederatedDpRandomness()`` draws continuous Gaussian noise from the
    operating system (:class:`random.SystemRandom`) and accepts no seed. Its
    discrete draws for distributed noise come from the exact discrete
    Gaussian sampler of :mod:`openmed.risk.discrete_sampling` (Canonne, Kamath
    and Steinke, NeurIPS 2020, Algorithm 3) over an operating-system
    :class:`~openmed.risk.discrete_sampling.DPRandomSource`, unless another
    exact sampler is passed as ``discrete_sampler``. :meth:`for_testing`
    returns a seeded source for synthetic tests; evidence produced with it is
    never eligible.

    A source serves one release and then refuses reuse with
    ``randomness_reused``. It cannot be copied or pickled.
    """

    __slots__ = ("_continuous", "_discrete", "_test_mode", "_used")

    def __init__(
        self, *, discrete_sampler: FederatedDiscreteGaussianSampler | None = None
    ) -> None:
        if discrete_sampler is not None and not callable(discrete_sampler):
            raise TypeError("discrete_sampler must be callable")
        if discrete_sampler is None:
            # Imported here: the sampler module lives in the numpy-backed
            # ``openmed.risk`` package.
            from openmed.risk.discrete_sampling import (
                DPRandomSource,
                sample_discrete_gaussian,
            )

            discrete_sampler = functools.partial(
                sample_discrete_gaussian, rng=DPRandomSource()
            )
        self._continuous: random.Random = random.SystemRandom()
        self._discrete: FederatedDiscreteGaussianSampler = discrete_sampler
        self._test_mode = False
        self._used = False

    @classmethod
    def for_testing(cls, seed: int) -> FederatedDpRandomness:
        """Return a seeded, test-only source.

        Its discrete draws come from the same exact discrete Gaussian sampler
        as the operational source, over
        :meth:`~openmed.risk.discrete_sampling.DPRandomSource.for_testing`
        randomness, so seeded tests exercise the exact distribution. The
        draws are predictable: never use it outside synthetic tests.

        Raises:
            TypeError: If ``seed`` is not an integer.
        """

        if type(seed) is not int:
            raise TypeError("test seed must be an integer")
        from openmed.risk.discrete_sampling import (
            DPRandomSource,
            sample_discrete_gaussian,
        )

        source = cls(
            discrete_sampler=functools.partial(
                sample_discrete_gaussian, rng=DPRandomSource.for_testing(seed)
            )
        )
        source._continuous = random.Random(seed)
        source._test_mode = True
        return source

    @property
    def test_mode(self) -> bool:
        """Return whether this is a seeded, test-only source."""

        return self._test_mode

    @property
    def used(self) -> bool:
        """Return whether the source already served a release."""

        return self._used

    def _claim(self) -> None:
        if self._used:
            _fail("randomness_reused", "randomness already served a release")
        self._used = True

    def _gauss(self, sigma: float) -> float:
        draw = self._continuous.gauss(0.0, sigma)
        if type(draw) is not float or not math.isfinite(draw):
            _fail("invalid_noise_draw", "noise source returned an invalid draw")
        return draw

    def _discrete_gaussian(self, sigma_squared: Fraction) -> int:
        try:
            draw = self._discrete(sigma_squared)
        except Exception:
            raise FederatedDpError(
                "invalid_noise_draw", "noise source failed to draw"
            ) from None
        if type(draw) is not int:
            _fail("invalid_noise_draw", "noise source returned an invalid draw")
        return draw

    def __repr__(self) -> str:
        return f"FederatedDpRandomness(test_mode={self._test_mode})"

    def __reduce__(self) -> NoReturn:
        raise TypeError("FederatedDpRandomness cannot be serialized")

    def __copy__(self) -> NoReturn:
        raise TypeError("FederatedDpRandomness cannot be copied")

    def __deepcopy__(self, memo: object) -> NoReturn:
        raise TypeError("FederatedDpRandomness cannot be copied")


@dataclass(frozen=True, slots=True)
class FederatedDpEvidence:
    """Value-free record of one differentially private release.

    Attributes:
        mechanism_digest: Digest of the mechanism and its calibration.
        manifest_digest: Digest of the round manifest.
        profile_digest: Digest of the protocol profile.
        declaration_digest: Digest of the declaration.
        placement: Who added the noise.
        privacy_unit: Always ``client``.
        adjacency: The neighbouring-round relation.
        sampling: How clients were selected.
        sampling_rate: The declared inclusion probability.
        l2_sensitivity: Sensitivity the noise is calibrated to.
        noise_multiplier: The manifest's noise multiplier.
        effective_noise_multiplier: What the accountant was charged.
        noise_stddev: Standard deviation of the total noise per coordinate.
        contributor_count: How many clipped updates the sum contains.
        clipping_evidence_digest: Digest of the clipping attestation.
        encoding_digest: Digest of the fixed-point codec, if any.
        accounting: The accountant's charge and composed guarantee.
        test_randomness: Whether any noise came from a test-only source.
        eligible: Whether the release may be used as privacy evidence.
        ineligibility_reasons: Sorted reason codes when not eligible.
        participant_sampling_digest: Digest of the coordinator's sampling
            declaration (#3848), or ``None`` when none was supplied.
    """

    mechanism_digest: str
    manifest_digest: str
    profile_digest: str
    declaration_digest: str
    placement: FederatedDpPlacement
    privacy_unit: FederatedDpPrivacyUnit
    adjacency: FederatedDpAdjacency
    sampling: FederatedDpSampling
    sampling_rate: float
    l2_sensitivity: float
    noise_multiplier: float
    effective_noise_multiplier: float
    noise_stddev: float
    contributor_count: int
    clipping_evidence_digest: str
    encoding_digest: str | None
    accounting: Mapping[str, Any] = field(repr=False)
    test_randomness: bool
    eligible: bool
    ineligibility_reasons: tuple[str, ...]
    participant_sampling_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": FEDERATED_DP_EVIDENCE_SCHEMA_VERSION,
            "mechanism": "gaussian",
            "mechanism_digest": self.mechanism_digest,
            "manifest_digest": self.manifest_digest,
            "profile_digest": self.profile_digest,
            "declaration_digest": self.declaration_digest,
            "placement": self.placement.value,
            "privacy_unit": self.privacy_unit.value,
            "adjacency": self.adjacency.value,
            "sampling": self.sampling.value,
            "sampling_rate": self.sampling_rate,
            "l2_sensitivity": self.l2_sensitivity,
            "noise_multiplier": self.noise_multiplier,
            "effective_noise_multiplier": self.effective_noise_multiplier,
            "noise_stddev": self.noise_stddev,
            "contributor_count": self.contributor_count,
            "clipping_evidence_digest": self.clipping_evidence_digest,
            "encoding_digest": self.encoding_digest,
            "accounting": dict(self.accounting),
            "test_randomness": self.test_randomness,
            "eligible": self.eligible,
            "ineligibility_reasons": list(self.ineligibility_reasons),
            "participant_sampling_digest": self.participant_sampling_digest,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference."""

        return _digest(_EVIDENCE_DOMAIN, self.to_dict())


@dataclass(frozen=True, slots=True)
class FederatedDpRelease:
    """A centrally noised aggregate and its evidence.

    Attributes:
        values: The noisy sum of clipped updates, flat; divide by a public,
            declared denominator to average it.
        evidence: The value-free release evidence.
    """

    values: tuple[float, ...] = field(repr=False)
    evidence: FederatedDpEvidence


@dataclass(frozen=True, slots=True)
class FederatedDpShareReceipt:
    """A client's value-free note that it added its noise share.

    Attributes:
        mechanism_digest: Digest of the mechanism the share was drawn for.
        participant_id: The client's round pseudonym.
        test_randomness: Whether the share came from a test-only source.
    """

    mechanism_digest: str
    participant_id: str
    test_randomness: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a versioned mapping."""

        return {
            "schema_version": FEDERATED_DP_SHARE_RECEIPT_SCHEMA_VERSION,
            "mechanism_digest": self.mechanism_digest,
            "participant_id": self.participant_id,
            "test_randomness": self.test_randomness,
        }

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference."""

        return _digest(_RECEIPT_DOMAIN, self.to_dict())


@dataclass(frozen=True, slots=True)
class FederatedDpNoiseShare:
    """A client's encoded update with its noise share added, and its receipt.

    Attributes:
        values: Ring residues to pass to ``SecureAggregationClient.mask()``.
        receipt: The value-free receipt to send to the coordinator.
    """

    values: tuple[int, ...] = field(repr=False)
    receipt: FederatedDpShareReceipt


def _round_up(value: float) -> float:
    return math.nextafter(math.nextafter(value, math.inf), math.inf)


def _exact_up(value: float, exact: Fraction) -> float:
    """Return ``value`` or the next float up, whichever is at least ``exact``."""

    return value if Fraction(value) >= exact else math.nextafter(value, math.inf)


def _up(value: float) -> float:
    # One float operation errs by at most half an ulp; step one ulp up.
    return math.nextafter(value, math.inf)


def _fraction_up(value: Fraction) -> float:
    result = float(value)
    return result if Fraction(result) >= value else math.nextafter(result, math.inf)


def _sqrt_up(value: float) -> float:
    return math.nextafter(math.sqrt(value), math.inf)


def _distributed_epsilon(
    *,
    l2_sensitivity: int,
    l1_sensitivity: int,
    sigma_squared: Fraction,
    shares: int,
    dimension: int,
) -> float:
    """Return the concentrated-DP epsilon of ``shares`` summed discrete shares.

    Kairouz, Liu and Steinke (ICML 2021), arXiv:2102.06387v4, Proposition 14
    eq. (17), the bound behind Theorem 1 with ``gamma = 1`` (eq. (19) of that
    version is the randomized-rounding norm bound of Lemma 17, not this one):
    let ``X_ij ~ N_Z(0, s**2)`` be
    independent for ``i`` in ``[n]`` and ``j`` in ``[d]`` with ``s >= 1/2``,
    and let ``Z_n`` be the sum of the ``n`` vectors. For every integer shift
    ``Delta`` with ``||Delta||_2 <= D2`` and ``||Delta||_1 <= D1``, adding
    ``Z_n`` satisfies ``epsilon**2 / 2``-concentrated DP with ``epsilon`` the
    smallest of::

        sqrt(D2**2 / (n s**2) + 2 tau d)
        sqrt(D2**2 / (n s**2) + 2 (D1 / (sqrt(n) s)) tau + tau**2 d)
        D2 / (sqrt(n) s) + tau sqrt(d)

    where ``tau = 10 * sum_{k=1}^{n-1} exp(-2 pi**2 s**2 k / (k + 1))``. The
    adjacency is adding or removing one client's update, so ``Delta`` is one
    encoded update in integer grid units. Every intermediate is rounded up,
    so the result is never below the exact bound.

    Raises:
        FederatedDpError: With ``non_integer_sensitivity`` or
            ``share_parameter_too_small``.
    """

    for value in (l2_sensitivity, l1_sensitivity, shares, dimension):
        if type(value) is not int or value < 1:
            _fail(
                "non_integer_sensitivity",
                "sensitivities and counts must be positive integers",
            )
    if type(sigma_squared) is not Fraction or sigma_squared < Fraction(1, 4):
        _fail(
            "share_parameter_too_small",
            "discrete Gaussian shares need s at least 1/2 in grid units",
        )
    # Shrink the exponent slightly so every term, and so tau, is an upper bound.
    variance = float(sigma_squared) * (1.0 - 1e-15)
    total = 0.0
    for k in range(1, shares):
        exponent = 2.0 * math.pi**2 * variance * k / (k + 1) * (1.0 - 1e-15)
        # An underflowed term is replaced by the smallest positive float.
        total = _up(total + max(_up(_up(math.exp(-exponent))), 5e-324))
    tau = _up(10.0 * total)
    scale = Fraction(shares) * sigma_squared
    ratio_squared = _fraction_up(Fraction(l2_sensitivity) ** 2 / scale)
    l1_ratio = _sqrt_up(_fraction_up(Fraction(l1_sensitivity) ** 2 / scale))
    width = float(dimension)
    first = _sqrt_up(_up(ratio_squared + _up(_up(2.0 * tau) * width)))
    second = _sqrt_up(
        _up(
            _up(ratio_squared + _up(_up(2.0 * l1_ratio) * tau))
            + _up(_up(tau * tau) * width)
        )
    )
    third = _up(_sqrt_up(ratio_squared) + _up(tau * _sqrt_up(width)))
    return min(first, second, third)


def _zcdp_epsilon(rho: float, delta: float) -> float:
    """Return the (epsilon, delta) bound of rho-zCDP (Bun and Steinke, 2016)."""

    return _round_up(rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta)))


class FederatedDpMechanism:
    """The calibrated Gaussian mechanism for one round, used for one release.

    Build it with :meth:`from_round_manifest`. A mechanism authorizes exactly
    one release: :meth:`apply_central` for central noise, or
    :meth:`authorize_distributed_release` for distributed noise, whose
    clients each call :meth:`client_noise_share` on their own copy built from
    the same records.
    """

    def __init__(self, *, _state: dict[str, Any]) -> None:
        self._state = _state
        self._used = False

    # Construction -------------------------------------------------------

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_round_manifest(
        cls,
        manifest: FederatedRoundManifest,
        *,
        profile: FederatedProtocolProfile,
        declaration: FederatedDpDeclaration,
        encoding: FederatedUpdateEncoding | None = None,
        secure_aggregation: SecureAggregationParameters | None = None,
        participant_sampling: ParticipantSamplingDeclaration | None = None,
    ) -> FederatedDpMechanism:
        """Calibrate the declared mechanism from verified round records.

        Args:
            manifest: Round manifest verified against a trusted digest.
            profile: The verified protocol profile the manifest references.
            declaration: The reviewed mechanism assumptions.
            encoding: The round's fixed-point codec when updates are encoded
                for secure aggregation; required for distributed noise.
            secure_aggregation: The round's secure-aggregation parameters;
                required for distributed noise.
            participant_sampling: The coordinator's secret participant
                selection declaration for this round (#3848). Required for
                central noise with Poisson sampling, because only then does
                the accountant credit subsampling amplification: the
                declaration must permit amplification at exactly the declared
                rate. Optional otherwise; when given it must match the
                declared sampling. Its digest is recorded in the evidence.

        Raises:
            FederatedDpError: With ``profile_mismatch``,
                ``profile_disallows_mechanism``, ``noise_not_declared``,
                ``clipping_not_declared``, ``encoding_required``,
                ``encoding_mismatch``, ``parameters_required``,
                ``parameters_mismatch``, ``insufficient_noise_headroom``,
                ``noise_below_target``, ``sampling_not_declared`` or
                ``sampling_mismatch``.
        """

        return cls._calibrate(
            manifest,
            profile=profile,
            declaration=declaration,
            encoding=encoding,
            secure_aggregation=secure_aggregation,
            participant_sampling=participant_sampling,
            check_headroom=True,
        )

    @classmethod
    def _calibrate(
        cls,
        manifest: FederatedRoundManifest,
        *,
        profile: FederatedProtocolProfile,
        declaration: FederatedDpDeclaration,
        encoding: FederatedUpdateEncoding | None,
        secure_aggregation: SecureAggregationParameters | None,
        check_headroom: bool,
        participant_sampling: ParticipantSamplingDeclaration | None = None,
    ) -> FederatedDpMechanism:
        if type(manifest) is not FederatedRoundManifest:
            raise TypeError("manifest must be FederatedRoundManifest")
        if type(profile) is not FederatedProtocolProfile:
            raise TypeError("profile must be FederatedProtocolProfile")
        if type(declaration) is not FederatedDpDeclaration:
            raise TypeError("declaration must be FederatedDpDeclaration")
        if not hmac.compare_digest(profile.digest, manifest.protocol_profile_digest):
            _fail("profile_mismatch", "profile does not match the manifest")
        for mechanism in (
            FederatedMechanism.L2_UPDATE_CLIPPING,
            FederatedMechanism.GAUSSIAN_DP_NOISE,
        ):
            if not profile.allows(mechanism):
                _fail("profile_disallows_mechanism", "profile does not allow noise")
        privacy = manifest.privacy
        if privacy.noise_multiplier is None:
            _fail("noise_not_declared", "the manifest declares no noise")
        if privacy.clipping_norm is None:
            _fail("clipping_not_declared", "the manifest declares no clipping")
        assert privacy.target_epsilon is not None
        assert privacy.target_delta is not None
        clipping = privacy.clipping_norm
        multiplier = privacy.noise_multiplier
        vector_length = sum(
            parameter.element_count for parameter in manifest.update_policy.parameters
        )
        distributed = declaration.placement is FederatedDpPlacement.DISTRIBUTED
        if secure_aggregation is not None:
            if type(secure_aggregation) is not SecureAggregationParameters:
                raise TypeError(
                    "secure_aggregation must be SecureAggregationParameters"
                )
            if not hmac.compare_digest(
                secure_aggregation.round_id, manifest.digest
            ) or (secure_aggregation.vector_length != vector_length):
                _fail("parameters_mismatch", "parameters belong to another round")
        elif distributed:
            _fail("parameters_required", "distributed noise needs secure aggregation")
        inflation = 0.0
        if encoding is not None:
            inflation = _check_encoding(
                encoding, clipping, vector_length, secure_aggregation
            )
        elif distributed:
            _fail("encoding_required", "distributed noise needs a fixed-point codec")
        factor = declaration.sensitivity_factor
        bound = _exact_up(
            clipping + inflation, Fraction(clipping) + Fraction(inflation)
        )
        sensitivity = _exact_up(factor * bound, factor * Fraction(bound))
        stddev = _exact_up(
            multiplier * sensitivity, Fraction(multiplier) * Fraction(sensitivity)
        )
        state: dict[str, Any] = {
            "manifest": manifest,
            "profile_digest": profile.digest,
            "declaration": declaration,
            "encoding_digest": None if encoding is None else encoding.digest,
            "parameters": secure_aggregation,
            "vector_length": vector_length,
            "clipping_norm": clipping,
            "noise_multiplier": multiplier,
            "l2_sensitivity": sensitivity,
            "noise_stddev": stddev,
        }
        if distributed:
            assert encoding is not None and secure_aggregation is not None
            honest = declaration.minimum_noise_contributors
            assert honest is not None
            if honest > secure_aggregation.threshold:
                _fail(
                    "parameters_mismatch",
                    "noise contributors exceed the secure-aggregation threshold",
                )
            # Encoded updates are integer vectors in grid units of 2**-f. Bound
            # their L2 norm by an integer (scaling by a power of two is exact)
            # and their L1 norm by min(sqrt(d) * D2, D2**2), which holds for
            # every integer vector, rounded down to an integer like the norm.
            bits = encoding.fractional_bits
            l2_grid = math.ceil(math.ldexp(sensitivity, bits))
            l1_grid = min(math.isqrt(vector_length * l2_grid * l2_grid), l2_grid**2)
            share_variance = Fraction(multiplier) ** 2 * l2_grid**2 / honest
            if share_variance < Fraction(1, 4):
                _fail(
                    "share_parameter_too_small",
                    "discrete Gaussian shares need s at least 1/2 in grid units",
                )
            epsilon = _distributed_epsilon(
                l2_sensitivity=l2_grid,
                l1_sensitivity=l1_grid,
                sigma_squared=share_variance,
                shares=honest,
                dimension=vector_length,
            )
            sensitivity = math.ldexp(float(l2_grid), -bits)
            state["l2_sensitivity"] = sensitivity
            state["noise_stddev"] = math.ldexp(
                _exact_up(multiplier * l2_grid, Fraction(multiplier) * l2_grid), -bits
            )
            effective = math.nextafter(1.0 / epsilon, 0.0)
            per_round = _zcdp_epsilon(epsilon * epsilon / 2.0, privacy.target_delta)
            required = discrete_gaussian_noise_headroom(
                share_variance,
                shares=secure_aggregation.max_participants,
                dimension=vector_length,
                failure_probability=DISTRIBUTED_NOISE_HEADROOM_FAILURE_PROBABILITY,
            )
            if check_headroom and encoding.noise_headroom < required:
                _fail(
                    "insufficient_noise_headroom",
                    "the codec does not reserve room for the summed noise",
                )
            state.update(
                share_variance=share_variance,
                effective_noise_multiplier=effective,
                required_noise_headroom=required,
            )
            if per_round > privacy.target_epsilon:
                _fail("noise_below_target", "noise does not meet the round target")
        else:
            state["effective_noise_multiplier"] = multiplier
            if (
                gaussian_privacy_delta(multiplier, 1.0, privacy.target_epsilon)
                > privacy.target_delta
            ):
                _fail("noise_below_target", "noise does not meet the round target")
        mechanism = cls(_state=state)
        state["participant_sampling_digest"] = _check_sampling(
            mechanism, participant_sampling
        )
        return mechanism

    # Introspection ------------------------------------------------------

    @property
    def declaration(self) -> FederatedDpDeclaration:
        """Return the declaration."""

        return self._state["declaration"]

    @property
    def l2_sensitivity(self) -> float:
        """Return the L2 sensitivity in value units."""

        return self._state["l2_sensitivity"]

    @property
    def noise_stddev(self) -> float:
        """Return the total noise standard deviation per coordinate."""

        return self._state["noise_stddev"]

    @property
    def effective_noise_multiplier(self) -> float:
        """Return the noise multiplier the accountant is charged."""

        return self._state["effective_noise_multiplier"]

    @property
    def share_variance(self) -> Fraction | None:
        """Return each client's discrete noise parameter, ring units squared."""

        return self._state.get("share_variance")

    @property
    def required_noise_headroom(self) -> int | None:
        """Return the codec ``noise_headroom`` distributed noise needs, or ``None``.

        It is the discrete Gaussian tail bound for the largest roster at
        :data:`DISTRIBUTED_NOISE_HEADROOM_FAILURE_PROBABILITY`; ``None`` for
        central noise.
        """

        return self._state.get("required_noise_headroom")

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the mechanism."""

        state = self._state
        parameters = state["parameters"]
        share = state.get("share_variance")
        return _digest(
            _MECHANISM_DOMAIN,
            {
                "schema_version": FEDERATED_DP_MECHANISM_SCHEMA_VERSION,
                "manifest_digest": state["manifest"].digest,
                "profile_digest": state["profile_digest"],
                "declaration": state["declaration"].to_dict(),
                "encoding_digest": state["encoding_digest"],
                "parameters_digest": None if parameters is None else parameters.digest,
                "clipping_norm": state["clipping_norm"],
                "noise_multiplier": state["noise_multiplier"],
                "l2_sensitivity": state["l2_sensitivity"],
                "noise_stddev": state["noise_stddev"],
                "effective_noise_multiplier": state["effective_noise_multiplier"],
                "share_variance": (
                    None if share is None else [share.numerator, share.denominator]
                ),
            },
        )

    def accounting_charge(self) -> FederatedDpAccountingCharge:
        """Return the exact charge this mechanism makes to the accountant."""

        state = self._state
        declaration: FederatedDpDeclaration = state["declaration"]
        distributed = declaration.placement is FederatedDpPlacement.DISTRIBUTED
        return FederatedDpAccountingCharge(
            round_index=state["manifest"].round_index,
            sampling_rate=1.0 if distributed else declaration.sampling_rate,
            clipping_norm=state["l2_sensitivity"],
            noise_multiplier=state["effective_noise_multiplier"],
            mechanism_digest=self.digest,
            placement=declaration.placement,
        )

    # Central ------------------------------------------------------------

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def apply_central(
        self,
        aggregate_sum: Sequence[float],
        *,
        contributors: int,
        clipping: FederatedClippingAttestation | None,
        accountant: FederatedDpAccountant,
        randomness: FederatedDpRandomness,
    ) -> FederatedDpRelease:
        """Charge the accountant, then add calibrated noise to the sum.

        Args:
            aggregate_sum: Sum of the contributors' clipped updates, flat in
                the manifest's parameter order (for example a decoded secure
                aggregate).
            contributors: How many clipped updates the sum contains.
            clipping: Attestation that every summed update was clipped.
            accountant: Accountant charged before any noise is drawn.
            randomness: A fresh randomness source.

        Raises:
            FederatedDpError: With ``placement_mismatch``, ``mechanism_used``,
                ``clipping_evidence_missing``, ``clipping_mismatch``,
                ``insufficient_contributors``, ``invalid_update``,
                ``randomness_required``, ``randomness_reused``,
                ``accounting_failed`` or ``invalid_noise_draw``.
        """

        declaration = self.declaration
        if declaration.placement is not FederatedDpPlacement.CENTRAL:
            _fail("placement_mismatch", "the mechanism adds distributed noise")
        self._require_unused()
        values = _finite_vector(aggregate_sum, self._state["vector_length"])
        self._check_contributors(contributors)
        attestation = self._check_clipping(clipping, contributors)
        source = _require_randomness(randomness)
        source._claim()
        self._used = True
        accounting = self._charge(accountant)
        sigma = self.noise_stddev
        noisy = tuple(value + source._gauss(sigma) for value in values)
        evidence = self._evidence(
            contributors=contributors,
            clipping=attestation,
            accounting=accounting,
            test_randomness=source.test_mode,
        )
        return FederatedDpRelease(values=noisy, evidence=evidence)

    # Distributed --------------------------------------------------------

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def client_noise_share(
        self,
        residues: Sequence[int],
        *,
        participant_id: str,
        clipping: FederatedClippingAttestation | None,
        randomness: FederatedDpRandomness,
    ) -> FederatedDpNoiseShare:
        """Add this client's discrete Gaussian share to its encoded update.

        Args:
            residues: The client's clipped update, encoded by the round's
                fixed-point codec.
            participant_id: The client's round pseudonym.
            clipping: Attestation covering exactly this one update.
            randomness: A fresh source; its exact discrete sampler draws the
                share.

        Returns:
            Residues to mask, and a value-free receipt for the coordinator.

        Raises:
            FederatedDpError: With ``placement_mismatch``, ``mechanism_used``,
                ``clipping_evidence_missing``, ``clipping_mismatch``,
                ``invalid_update``, ``randomness_required``,
                ``randomness_reused`` or ``invalid_noise_draw``.
        """

        if self.declaration.placement is not FederatedDpPlacement.DISTRIBUTED:
            _fail("placement_mismatch", "the mechanism adds central noise")
        self._require_unused()
        if type(participant_id) is not str or not _PARTICIPANT.fullmatch(
            participant_id
        ):
            _fail("invalid_update", "invalid participant identifier")
        parameters: SecureAggregationParameters = self._state["parameters"]
        modulus = parameters.modulus
        if hasattr(residues, "tolist") and type(residues) not in (list, tuple):
            residues = residues.tolist()  # type: ignore[union-attr]
        if (
            type(residues) not in (list, tuple)
            or len(residues) != parameters.vector_length
            or any(
                type(item) is not int or not 0 <= item < modulus for item in residues
            )
        ):
            _fail("invalid_update", "update is not a vector of ring residues")
        self._check_clipping(clipping, 1)
        source = _require_randomness(randomness)
        source._claim()
        self._used = True
        variance = self._state["share_variance"]
        mask = modulus - 1
        noisy = tuple(
            (item + source._discrete_gaussian(variance)) & mask for item in residues
        )
        receipt = FederatedDpShareReceipt(
            mechanism_digest=self.digest,
            participant_id=participant_id,
            test_randomness=source.test_mode,
        )
        return FederatedDpNoiseShare(values=noisy, receipt=receipt)

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def authorize_distributed_release(
        self,
        request: UnmaskRequest,
        *,
        receipts: Iterable[FederatedDpShareReceipt],
        clipping: FederatedClippingAttestation | None,
        accountant: FederatedDpAccountant,
    ) -> FederatedDpEvidence:
        """Charge the accountant before the coordinator unmasks the sum.

        Call it after :meth:`SecureAggregationCoordinator.unmask_request`
        fixed the survivors and before ``finalize()`` reveals their sum.

        Args:
            request: The unmask request naming the survivors.
            receipts: One noise-share receipt per survivor.
            clipping: Attestation covering every survivor's update.
            accountant: Accountant charged before the release.

        Raises:
            FederatedDpError: With ``placement_mismatch``, ``mechanism_used``,
                ``parameters_mismatch``, ``insufficient_contributors``,
                ``insufficient_noise_contributors``, ``receipt_mismatch``,
                ``clipping_evidence_missing``, ``clipping_mismatch`` or
                ``accounting_failed``.
        """

        declaration = self.declaration
        if declaration.placement is not FederatedDpPlacement.DISTRIBUTED:
            _fail("placement_mismatch", "the mechanism adds central noise")
        self._require_unused()
        if type(request) is not UnmaskRequest:
            raise TypeError("request must be UnmaskRequest")
        parameters: SecureAggregationParameters = self._state["parameters"]
        if not hmac.compare_digest(request.parameters_digest, parameters.digest):
            _fail("parameters_mismatch", "request belongs to other parameters")
        survivors = request.survivors
        count = len(survivors)
        self._check_contributors(count)
        assert declaration.minimum_noise_contributors is not None
        if count < declaration.minimum_noise_contributors:
            _fail(
                "insufficient_noise_contributors",
                "fewer survivors than the declared noise contributors",
            )
        collected = list(receipts)
        digest = self.digest
        if (
            any(type(item) is not FederatedDpShareReceipt for item in collected)
            or sorted(item.participant_id for item in collected) != list(survivors)
            or any(
                not hmac.compare_digest(item.mechanism_digest, digest)
                for item in collected
            )
        ):
            _fail("receipt_mismatch", "receipts do not cover exactly the survivors")
        attestation = self._check_clipping(clipping, count)
        self._used = True
        accounting = self._charge(accountant)
        return self._evidence(
            contributors=count,
            clipping=attestation,
            accounting=accounting,
            test_randomness=any(item.test_randomness for item in collected),
        )

    # Helpers ------------------------------------------------------------

    def _require_unused(self) -> None:
        if self._used:
            _fail("mechanism_used", "the mechanism already authorized a release")

    def _check_contributors(self, contributors: object) -> None:
        cohort = self._state["manifest"].cohort
        if (
            type(contributors) is not int
            or not cohort.minimum_participants
            <= contributors
            <= cohort.maximum_participants
        ):
            _fail(
                "insufficient_contributors",
                "contributor count is outside the round's cohort",
            )

    def _check_clipping(
        self, clipping: FederatedClippingAttestation | None, count: int
    ) -> FederatedClippingAttestation:
        if clipping is None:
            _fail("clipping_evidence_missing", "no clipping evidence was supplied")
        if type(clipping) is not FederatedClippingAttestation:
            raise TypeError("clipping must be FederatedClippingAttestation")
        if clipping.clipping_norm > self._state["clipping_norm"]:
            _fail("clipping_mismatch", "updates were clipped to a larger norm")
        if clipping.clipped_updates != count:
            _fail("clipping_mismatch", "clipping evidence covers other updates")
        return clipping

    def _charge(self, accountant: FederatedDpAccountant) -> dict[str, Any]:
        charge = self.accounting_charge()
        if not callable(getattr(accountant, "charge", None)):
            raise TypeError("accountant must provide charge()")
        try:
            result = accountant.charge(charge)
            epsilon = float(result.epsilon)
            delta = float(result.delta)
        except FederatedDpError:
            raise
        except Exception:
            raise FederatedDpError(
                "accounting_failed", "the accountant refused or failed the charge"
            ) from None
        if not (math.isfinite(epsilon) and epsilon >= 0.0 and 0.0 < delta < 1.0):
            _fail("accounting_failed", "the accountant returned an invalid result")
        return {**charge.to_dict(), "epsilon": epsilon, "delta": delta}

    def _evidence(
        self,
        *,
        contributors: int,
        clipping: FederatedClippingAttestation,
        accounting: dict[str, Any],
        test_randomness: bool,
    ) -> FederatedDpEvidence:
        state = self._state
        declaration: FederatedDpDeclaration = state["declaration"]
        reasons = ("test_randomness",) if test_randomness else ()
        return FederatedDpEvidence(
            mechanism_digest=self.digest,
            manifest_digest=state["manifest"].digest,
            profile_digest=state["profile_digest"],
            declaration_digest=declaration.digest,
            placement=declaration.placement,
            privacy_unit=declaration.privacy_unit,
            adjacency=declaration.adjacency,
            sampling=declaration.sampling,
            sampling_rate=declaration.sampling_rate,
            l2_sensitivity=state["l2_sensitivity"],
            noise_multiplier=state["noise_multiplier"],
            effective_noise_multiplier=state["effective_noise_multiplier"],
            noise_stddev=state["noise_stddev"],
            contributor_count=contributors,
            clipping_evidence_digest=clipping.evidence_digest,
            encoding_digest=state["encoding_digest"],
            accounting=MappingProxyType(dict(accounting)),
            test_randomness=test_randomness,
            eligible=not reasons,
            ineligibility_reasons=reasons,
            participant_sampling_digest=state["participant_sampling_digest"],
        )

    def __repr__(self) -> str:
        return f"FederatedDpMechanism(<{self.declaration.placement.value}>)"

    def __reduce__(self) -> NoReturn:
        raise TypeError("FederatedDpMechanism cannot be serialized")


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def distributed_noise_headroom(
    manifest: FederatedRoundManifest,
    *,
    profile: FederatedProtocolProfile,
    declaration: FederatedDpDeclaration,
    encoding: FederatedUpdateEncoding,
    secure_aggregation: SecureAggregationParameters,
) -> int:
    """Return the ``noise_headroom`` the round's codec must reserve.

    The share variance depends on the codec's fractional bits and rounding
    inflation, not on its headroom. Build a provisional codec with any
    headroom (for example ``0``), call this, then build the round's codec with
    the result; :meth:`FederatedDpMechanism.from_round_manifest` accepts any
    codec that reserves at least this much.

    Args:
        manifest: Round manifest verified against a trusted digest.
        profile: The verified protocol profile the manifest references.
        declaration: A distributed-noise declaration.
        encoding: The provisional fixed-point codec.
        secure_aggregation: The round's secure-aggregation parameters.

    Raises:
        FederatedDpError: With ``placement_mismatch`` for central noise, or
            any :meth:`FederatedDpMechanism.from_round_manifest` code except
            ``insufficient_noise_headroom``.
    """

    if (
        type(declaration) is FederatedDpDeclaration
        and declaration.placement is not FederatedDpPlacement.DISTRIBUTED
    ):
        _fail("placement_mismatch", "central noise reserves no ring headroom")
    mechanism = FederatedDpMechanism._calibrate(
        manifest,
        profile=profile,
        declaration=declaration,
        encoding=encoding,
        secure_aggregation=secure_aggregation,
        check_headroom=False,
    )
    required = mechanism.required_noise_headroom
    assert required is not None
    return required


def _check_sampling(
    mechanism: FederatedDpMechanism,
    participant_sampling: ParticipantSamplingDeclaration | None,
) -> str | None:
    """Bind the declared sampling to the coordinator's selection declaration.

    Subsampling amplification holds only for secret, undisclosed Poisson
    selection (#3848), so a central Poisson charge needs a declaration whose
    accountant rate is exactly the charged rate. Distributed noise is charged
    at rate 1, so there the declaration only has to describe the same
    selection.
    """

    declaration = mechanism.declaration
    poisson = declaration.sampling is FederatedDpSampling.POISSON
    central = declaration.placement is FederatedDpPlacement.CENTRAL
    if participant_sampling is None:
        if poisson and central:
            _fail(
                "sampling_not_declared",
                "Poisson amplification needs a secret sampling declaration",
            )
        return None
    if type(participant_sampling) is not ParticipantSamplingDeclaration:
        raise TypeError("participant_sampling must be ParticipantSamplingDeclaration")
    if participant_sampling.round_index != mechanism._state["manifest"].round_index:
        _fail("sampling_mismatch", "sampling declaration covers another round")
    if poisson:
        if (
            participant_sampling.procedure is not ParticipantSelectionProcedure.POISSON
            or participant_sampling.selection_rate != declaration.sampling_rate
        ):
            _fail("sampling_mismatch", "sampling declaration describes other sampling")
        if central:
            try:
                require_accountant_rate(
                    participant_sampling, mechanism.accounting_charge()
                )
            except ParticipantSamplingError:
                raise FederatedDpError(
                    "sampling_mismatch",
                    "sampling declaration does not permit the charged rate",
                ) from None
    elif participant_sampling.accountant_sampling_rate != 1.0:
        _fail("sampling_mismatch", "full participation cannot be a Poisson sample")
    return participant_sampling.digest


def _check_encoding(
    encoding: FederatedUpdateEncoding,
    clipping: float,
    vector_length: int,
    parameters: SecureAggregationParameters | None,
) -> float:
    try:
        digest = encoding.digest
        inflation = encoding.l2_rounding_inflation
        codec_clipping = encoding.clipping_norm
        length = encoding.vector_length
        fractional_bits = encoding.fractional_bits
        headroom = encoding.noise_headroom
        parameters_digest = encoding.parameters_digest
        modulus_bits = encoding.modulus_bits
    except AttributeError:
        raise TypeError("encoding must provide the fixed-point codec fields") from None
    _require_digest(digest, "encoding_mismatch")
    if (
        type(inflation) is not float
        or not math.isfinite(inflation)
        or inflation < 0.0
        or type(fractional_bits) is not int
        or type(headroom) is not int
        or codec_clipping != clipping
        or length != vector_length
    ):
        _fail("encoding_mismatch", "codec does not match the round's clipping")
    if parameters is not None and (
        not hmac.compare_digest(str(parameters_digest), parameters.digest)
        or modulus_bits != parameters.modulus_bits
    ):
        _fail("encoding_mismatch", "codec belongs to other parameters")
    return inflation


def _require_randomness(randomness: object) -> FederatedDpRandomness:
    if randomness is None:
        _fail("randomness_required", "a randomness source is required")
    if type(randomness) is not FederatedDpRandomness:
        raise TypeError("randomness must be FederatedDpRandomness")
    return randomness


def _finite_vector(values: object, length: int) -> list[float]:
    if hasattr(values, "tolist") and type(values) not in (list, tuple):
        values = values.tolist()  # type: ignore[union-attr]
    if type(values) not in (list, tuple) or len(values) != length:  # type: ignore[arg-type]
        _fail("invalid_update", "aggregate does not have the round's length")
    result: list[float] = []
    for item in values:  # type: ignore[union-attr]
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            _fail("invalid_update", "aggregate values must be real numbers")
        try:
            number = float(item)
        except (OverflowError, ValueError, TypeError):
            raise FederatedDpError(
                "invalid_update", "aggregate values must be real numbers"
            ) from None
        if not math.isfinite(number):
            _fail("invalid_update", "aggregate has a non-finite value")
        result.append(number)
    return result


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_json", "duplicate declaration fields")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    _fail("invalid_json", "non-finite declaration number")


__all__ = [
    "DISTRIBUTED_NOISE_HEADROOM_FAILURE_PROBABILITY",
    "FEDERATED_DP_DECLARATION_SCHEMA_VERSION",
    "FEDERATED_DP_ERROR_CODES",
    "FEDERATED_DP_EVIDENCE_SCHEMA_VERSION",
    "FEDERATED_DP_MECHANISM_SCHEMA_VERSION",
    "FEDERATED_DP_SHARE_RECEIPT_SCHEMA_VERSION",
    "FederatedClippingAttestation",
    "FederatedDiscreteGaussianSampler",
    "FederatedDpAccountant",
    "FederatedDpAccountingCharge",
    "FederatedDpAccountingResult",
    "FederatedDpAdjacency",
    "FederatedDpDeclaration",
    "FederatedDpError",
    "FederatedDpEvidence",
    "FederatedDpMechanism",
    "FederatedDpNoiseShare",
    "FederatedDpPlacement",
    "FederatedDpPrivacyUnit",
    "FederatedDpRandomness",
    "FederatedDpRelease",
    "FederatedDpSampling",
    "FederatedDpShareReceipt",
    "FederatedUpdateEncoding",
    "distributed_noise_headroom",
]
