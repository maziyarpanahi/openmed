"""Bounded fixed-point encoding of adapter updates for secure aggregation.

Secure aggregation (:mod:`openmed.training.federated.secure_shares`) sums ring
residues modulo ``2**modulus_bits``. This module maps floating-point adapter
deltas to those residues and maps the revealed sum back, under a versioned
:class:`FixedPointCodec` that declares every numeric choice:

* the scale ``2**fractional_bits``, a power of two, so scaling a float is exact
  and only the rounding step introduces error;
* a per-coordinate bound ``coordinate_bound``, tied to the round's L2 clipping
  norm, and whether values beyond it are rejected or saturated;
* deterministic round-half-to-even rounding, or stochastic rounding with an
  injected random source;
* the two's complement convention for signed values; and
* the largest number of summed contributions, ``max_participants``.

The codec refuses any configuration whose aggregate bound it cannot prove:
with ``M = ceil(coordinate_bound * 2**fractional_bits)`` the largest encoded
magnitude, it requires ``max_participants * M + noise_headroom <
2**(modulus_bits - 1)``. The sum of up to ``max_participants`` encodings then
never wraps around the ring, and decoding interprets each residue as a two's
complement integer. Integer noise added in the ring stays inside
``noise_headroom`` only as far as its tail bound holds;
:func:`discrete_gaussian_noise_headroom` sizes it for summed discrete Gaussian
shares at a declared failure probability. A residue whose magnitude exceeds
what the declared number of contributions can produce is rejected instead of
being decoded, so a wrapped or forged sum is never mistaken for a valid
update.

Every rejection raises :class:`FixedPointCodecError` with a stable ``code`` and
a message that never contains values, shapes or parameter names.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Any, Final, NoReturn, Protocol

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated.secure_shares import (
    MAX_SECURE_AGGREGATION_MODULUS_BITS,
    MAX_SECURE_AGGREGATION_PARTICIPANTS,
    MAX_SECURE_AGGREGATION_VECTOR_LENGTH,
    MIN_SECURE_AGGREGATION_MODULUS_BITS,
    SecureAggregate,
    SecureAggregationParameters,
)
from openmed.training.federated_update_metadata import (
    FederatedParameterMetadata,
    FederatedUpdateMetadataError,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FIXED_POINT_CODEC_SCHEMA_VERSION: Final = (
    "openmed.training.federated.fixed_point_codec.v1"
)
FIXED_POINT_SIGNED_ENCODING: Final = "twos_complement"
MAX_FIXED_POINT_FRACTIONAL_BITS: Final = MAX_SECURE_AGGREGATION_MODULUS_BITS
MAX_FIXED_POINT_COORDINATE_BOUND: Final = 1e6
MAX_FIXED_POINT_LAYOUT_PARAMETERS: Final = 1024

FIXED_POINT_ERROR_CODES: Final = frozenset(
    {
        "unsupported_schema",
        "invalid_json",
        "invalid_codec",
        "invalid_layout",
        "aggregate_bound_unprovable",
        "clipping_undeclared",
        "coordinate_bound_below_clipping",
        "parameters_mismatch",
        "shape_mismatch",
        "length_mismatch",
        "missing_parameter",
        "unexpected_parameter",
        "invalid_value",
        "non_finite_value",
        "value_out_of_range",
        "rng_required",
        "rng_not_allowed",
        "invalid_rng",
        "invalid_residues",
        "contributor_count_out_of_range",
        "aggregate_out_of_range",
    }
)
"""Closed set of stable rejection codes."""

_DOMAIN: Final = b"openmed.training.federated.fixed_point_codec.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_MAX_JSON_CHARACTERS: Final = 1024 * 1024
_FLOAT_EXACT_INTEGER: Final = 1 << 53
_CODEC_FIELDS: Final = frozenset(
    {
        "schema_version",
        "parameters_digest",
        "modulus_bits",
        "max_participants",
        "layout",
        "fractional_bits",
        "coordinate_bound",
        "clipping_norm",
        "rounding",
        "range_policy",
        "noise_headroom",
        "signed_encoding",
    }
)
_LAYOUT_FIELDS: Final = frozenset({"name", "shape", "dtype"})


class FixedPointCodecError(ValueError, LegacyRootedError):
    """Raised for a codec failure without echoing values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable rejection code from :data:`FIXED_POINT_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


class FixedPointRounding(str, Enum):
    """How a scaled value is rounded to an integer."""

    NEAREST_EVEN = "nearest_even"
    """Round half to even: deterministic, error at most half a quantum."""

    STOCHASTIC = "stochastic"
    """Round up with probability equal to the fractional part: unbiased, error
    below one quantum, and needs an injected random source."""

    def __str__(self) -> str:
        return self.value


class FixedPointRangePolicy(str, Enum):
    """What happens to a value outside ``[-coordinate_bound, coordinate_bound]``."""

    REJECT = "reject"
    """Reject the whole update with ``value_out_of_range``."""

    SATURATE = "saturate"
    """Clamp the coordinate to the bound. Clamping never increases an
    update's L2 norm, but it changes the update."""

    def __str__(self) -> str:
        return self.value


class FixedPointRandomSource(Protocol):
    """Uniform float source for stochastic rounding.

    ``random.SystemRandom()`` is the operational choice; a seeded
    ``random.Random`` is for reproducible tests only. A 53-bit float draw
    rounds up with probability ``ceil(fraction * 2**53) / 2**53``, off from
    the fractional part by less than ``2**-53``; pass a
    :class:`FixedPointExactRandomSource` for exact probabilities.
    """

    def random(self) -> float:
        """Return a float in ``[0, 1)``."""


class FixedPointExactRandomSource(Protocol):
    """Uniform integer source for exactly unbiased stochastic rounding.

    :class:`openmed.risk.discrete_sampling.DPRandomSource` satisfies it:
    ``DPRandomSource()`` draws from the operating system and
    ``DPRandomSource.for_testing(seed)`` is for reproducible tests only. The
    fractional part of a scaled value is a dyadic rational ``p / 2**j``, so
    rounding up when ``randbelow(2**j) < p`` happens with probability exactly
    ``p / 2**j``.
    """

    def randbelow(self, upper: int) -> int:
        """Return a uniform integer in ``[0, upper)``."""


def _fail(code: str, message: str) -> NoReturn:
    raise FixedPointCodecError(code, message)


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _bounded_int(value: object, minimum: int, maximum: int, code: str) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        _fail(code, "integer setting is out of range")
    return value


def _positive_bound(value: object, code: str) -> float:
    if type(value) not in (int, float):
        _fail(code, "numeric setting is invalid")
    number = float(value)  # type: ignore[arg-type]
    if (
        not math.isfinite(number)
        or number <= 0.0
        or number > MAX_FIXED_POINT_COORDINATE_BOUND
    ):
        _fail(code, "numeric setting is out of range")
    return number


def _member(value: object, kind: type[Enum], code: str) -> Any:
    if type(value) is kind:
        return value
    known = {member.value: member for member in kind}
    if type(value) is not str or value not in known:
        _fail(code, "unknown codec option")
    return known[value]


def _layout(value: object) -> tuple[FederatedParameterMetadata, ...]:
    if (
        type(value) is not tuple
        or not 1 <= len(value) <= MAX_FIXED_POINT_LAYOUT_PARAMETERS
        or any(type(item) is not FederatedParameterMetadata for item in value)
    ):
        _fail("invalid_layout", "layout must be parameter metadata")
    if len({item.name for item in value}) != len(value):
        _fail("invalid_layout", "layout lists a parameter twice")
    ordered = tuple(sorted(value, key=lambda item: item.name))
    total = 0
    for item in ordered:
        total += item.element_count
        if total > MAX_SECURE_AGGREGATION_VECTOR_LENGTH:
            _fail("invalid_layout", "layout exceeds the secure-aggregation length")
    return ordered


@dataclass(frozen=True, slots=True, kw_only=True)
class FixedPointCodec:
    """A versioned, bounded fixed-point codec for one secure-aggregation round.

    Args:
        parameters_digest: Digest of the round's
            :class:`~openmed.training.federated.secure_shares.SecureAggregationParameters`.
        modulus_bits: Ring size in bits, equal to the parameters'.
        max_participants: Largest number of summed contributions, equal to the
            parameters' roster cap.
        layout: Adapter parameters in canonical name order; their row-major
            elements, concatenated, form the encoded vector.
        fractional_bits: Scale exponent: values are multiplied by
            ``2**fractional_bits`` before rounding.
        coordinate_bound: Largest absolute value a coordinate may have.
        clipping_norm: The round's L2 clipping norm, or ``None`` when updates
            are not clipped. With :attr:`FixedPointRangePolicy.REJECT` the
            coordinate bound must be at least the clipping norm, so a clipped
            update always encodes.
        rounding: Rounding rule.
        range_policy: Treatment of values beyond the coordinate bound.
        noise_headroom: Extra per-coordinate magnitude reserved for integer
            noise added in the ring; ``0`` when no noise is added. For
            discrete Gaussian noise, size it with
            :func:`discrete_gaussian_noise_headroom`.
        schema_version: Exact supported codec schema identifier.

    Raises:
        FixedPointCodecError: With ``invalid_codec``, ``invalid_layout``,
            ``coordinate_bound_below_clipping`` or
            ``aggregate_bound_unprovable``.
    """

    parameters_digest: str
    modulus_bits: int
    max_participants: int
    layout: tuple[FederatedParameterMetadata, ...] = field(repr=False)
    fractional_bits: int
    coordinate_bound: float
    clipping_norm: float | None = None
    rounding: FixedPointRounding = FixedPointRounding.NEAREST_EVEN
    range_policy: FixedPointRangePolicy = FixedPointRangePolicy.REJECT
    noise_headroom: int = 0
    schema_version: str = FIXED_POINT_CODEC_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FIXED_POINT_CODEC_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported codec schema")
        if (
            type(self.parameters_digest) is not str
            or _DIGEST.fullmatch(self.parameters_digest) is None
        ):
            _fail("invalid_codec", "invalid parameters digest reference")
        bits = _bounded_int(
            self.modulus_bits,
            MIN_SECURE_AGGREGATION_MODULUS_BITS,
            MAX_SECURE_AGGREGATION_MODULUS_BITS,
            "invalid_codec",
        )
        if bits % 8:
            _fail("invalid_codec", "modulus bits must be a multiple of 8")
        _bounded_int(
            self.max_participants,
            1,
            MAX_SECURE_AGGREGATION_PARTICIPANTS,
            "invalid_codec",
        )
        object.__setattr__(self, "layout", _layout(self.layout))
        _bounded_int(
            self.fractional_bits, 0, MAX_FIXED_POINT_FRACTIONAL_BITS, "invalid_codec"
        )
        bound = _positive_bound(self.coordinate_bound, "invalid_codec")
        object.__setattr__(self, "coordinate_bound", bound)
        if self.clipping_norm is not None:
            object.__setattr__(
                self,
                "clipping_norm",
                _positive_bound(self.clipping_norm, "invalid_codec"),
            )
        object.__setattr__(
            self,
            "rounding",
            _member(self.rounding, FixedPointRounding, "invalid_codec"),
        )
        object.__setattr__(
            self,
            "range_policy",
            _member(self.range_policy, FixedPointRangePolicy, "invalid_codec"),
        )
        _bounded_int(self.noise_headroom, 0, 1 << bits, "invalid_codec")
        if math.ldexp(bound, self.fractional_bits) < 1.0:
            _fail("invalid_codec", "the scale cannot resolve the coordinate bound")
        if (
            self.range_policy is FixedPointRangePolicy.REJECT
            and self.clipping_norm is not None
            and bound < self.clipping_norm
        ):
            _fail(
                "coordinate_bound_below_clipping",
                "a clipped update could exceed the coordinate bound",
            )
        if self.aggregate_bound >= 1 << (bits - 1):
            _fail(
                "aggregate_bound_unprovable",
                "the sum of the declared participants could wrap around the ring",
            )

    # Derived bounds -----------------------------------------------------

    @property
    def modulus(self) -> int:
        """Return the ring modulus ``2**modulus_bits``."""

        return 1 << self.modulus_bits

    @property
    def scale(self) -> int:
        """Return the scale ``2**fractional_bits``."""

        return 1 << self.fractional_bits

    @property
    def vector_length(self) -> int:
        """Return the number of encoded ring elements."""

        return sum(item.element_count for item in self.layout)

    @property
    def max_encoded_magnitude(self) -> int:
        """Return ``M = ceil(coordinate_bound * scale)``, the largest |encoding|."""

        return math.ceil(math.ldexp(self.coordinate_bound, self.fractional_bits))

    @property
    def aggregate_bound(self) -> int:
        """Return the largest |signed aggregate| a valid round can produce.

        It is ``max_participants * M + noise_headroom`` and is strictly below
        ``2**(modulus_bits - 1)``.
        """

        return self.max_participants * self.max_encoded_magnitude + (
            self.noise_headroom
        )

    @property
    def quantization_error_bound(self) -> float:
        """Return the largest per-coordinate rounding error, in value units.

        Half a quantum, ``2**-(fractional_bits + 1)``, for round-half-to-even;
        one quantum (a strict upper bound) for stochastic rounding.
        """

        exponent = self.fractional_bits + (
            1 if self.rounding is FixedPointRounding.NEAREST_EVEN else 0
        )
        return math.ldexp(1.0, -exponent)

    @property
    def l2_rounding_inflation(self) -> float:
        """Return an upper bound on how much rounding can grow an L2 norm.

        ``sqrt(vector_length) * quantization_error_bound``, rounded up. A
        differential-privacy mechanism applied to encoded updates must add it
        to the clipping norm when it calibrates sensitivity.
        """

        return math.nextafter(
            math.sqrt(self.vector_length) * self.quantization_error_bound, math.inf
        )

    @property
    def l2_sensitivity_bound(self) -> float | None:
        """Return the L2 norm bound of one encoded clipped update, in value units.

        ``clipping_norm + l2_rounding_inflation``, or ``None`` when the round
        does not clip updates and no sensitivity bound exists.
        """

        if self.clipping_norm is None:
            return None
        return math.nextafter(self.clipping_norm + self.l2_rounding_inflation, math.inf)

    def aggregate_error_bound(self, contributors: int) -> float:
        """Return the bound on |decoded sum - exact sum of the inputs|.

        It covers rounding of every contribution and the final conversion to
        a binary64 float, and assumes values within the coordinate bound
        (saturated values differ from their inputs by the clamping distance).

        Raises:
            FixedPointCodecError: With ``contributor_count_out_of_range``.
        """

        count = self._contributors(contributors)
        rounding = count * self.quantization_error_bound
        largest = count * self.max_encoded_magnitude + self.noise_headroom
        conversion = (
            0.0
            if largest <= _FLOAT_EXACT_INTEGER
            else math.ulp(math.ldexp(float(largest), -self.fractional_bits))
        )
        return math.nextafter(rounding + conversion, math.inf)

    # Serialization ------------------------------------------------------

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the codec.

        Any change to a codec field, including the layout, changes it, so
        records that reference a codec by digest stop matching.
        """

        return (
            "sha256:" + hashlib.sha256(_DOMAIN + _canonical(self.to_dict())).hexdigest()
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping in canonical order."""

        return {
            "schema_version": self.schema_version,
            "parameters_digest": self.parameters_digest,
            "modulus_bits": self.modulus_bits,
            "max_participants": self.max_participants,
            "layout": [item.to_dict() for item in self.layout],
            "fractional_bits": self.fractional_bits,
            "coordinate_bound": self.coordinate_bound,
            "clipping_norm": self.clipping_norm,
            "rounding": self.rounding.value,
            "range_policy": self.range_policy.value,
            "noise_headroom": self.noise_headroom,
            "signed_encoding": FIXED_POINT_SIGNED_ENCODING,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return (
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> FixedPointCodec:
        """Validate a JSON-style mapping with exactly the codec fields.

        Raises:
            FixedPointCodecError: On missing, extra or malformed fields.
        """

        if (
            type(payload) is not dict
            or any(type(key) is not str for key in payload)
            or payload.keys() != _CODEC_FIELDS
        ):
            _fail("invalid_codec", "invalid codec fields")
        if payload["signed_encoding"] != FIXED_POINT_SIGNED_ENCODING:
            _fail("invalid_codec", "unsupported signed encoding")
        layout = payload["layout"]
        if type(layout) is not list:
            _fail("invalid_layout", "layout must be a list")
        parsed = []
        for item in layout:
            if (
                type(item) is not dict
                or any(type(key) is not str for key in item)
                or item.keys() != _LAYOUT_FIELDS
                or type(item["shape"]) is not list
            ):
                _fail("invalid_layout", "invalid layout entry")
            try:
                parsed.append(
                    FederatedParameterMetadata(
                        name=item["name"],
                        shape=tuple(item["shape"]),
                        dtype=item["dtype"],
                    )
                )
            except FederatedUpdateMetadataError:
                _fail("invalid_layout", "invalid layout entry")
        return cls(
            schema_version=payload["schema_version"],
            parameters_digest=payload["parameters_digest"],
            modulus_bits=payload["modulus_bits"],
            max_participants=payload["max_participants"],
            layout=tuple(parsed),
            fractional_bits=payload["fractional_bits"],
            coordinate_bound=payload["coordinate_bound"],
            clipping_norm=payload["clipping_norm"],
            rounding=payload["rounding"],
            range_policy=payload["range_policy"],
            noise_headroom=payload["noise_headroom"],
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FixedPointCodec:
        """Parse bounded JSON, rejecting duplicate keys and non-finite numbers.

        Raises:
            FixedPointCodecError: On invalid JSON or an invalid codec.
        """

        if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
            _fail("invalid_json", "invalid codec JSON")
        try:
            decoded = json.loads(
                payload,
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
        except FixedPointCodecError:
            raise
        except (ValueError, RecursionError):
            raise FixedPointCodecError("invalid_json", "invalid codec JSON") from None
        return cls.from_dict(decoded)

    # Construction from round records ------------------------------------

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def for_parameters(
        cls,
        parameters: SecureAggregationParameters,
        *,
        layout: tuple[FederatedParameterMetadata, ...],
        fractional_bits: int,
        coordinate_bound: float,
        clipping_norm: float | None = None,
        rounding: FixedPointRounding = FixedPointRounding.NEAREST_EVEN,
        range_policy: FixedPointRangePolicy = FixedPointRangePolicy.REJECT,
        noise_headroom: int = 0,
    ) -> FixedPointCodec:
        """Declare a codec for the given secure-aggregation parameters.

        Raises:
            FixedPointCodecError: With ``parameters_mismatch`` when the layout
                does not have the parameters' vector length, or any
                construction code.
        """

        if type(parameters) is not SecureAggregationParameters:
            raise TypeError("parameters must be SecureAggregationParameters")
        codec = cls(
            parameters_digest=parameters.digest,
            modulus_bits=parameters.modulus_bits,
            max_participants=parameters.max_participants,
            layout=layout,
            fractional_bits=fractional_bits,
            coordinate_bound=coordinate_bound,
            clipping_norm=clipping_norm,
            rounding=rounding,
            range_policy=range_policy,
            noise_headroom=noise_headroom,
        )
        codec.check_parameters(parameters)
        return codec

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_round_manifest(
        cls,
        manifest: FederatedRoundManifest,
        parameters: SecureAggregationParameters,
        *,
        fractional_bits: int,
        coordinate_bound: float | None = None,
        rounding: FixedPointRounding = FixedPointRounding.NEAREST_EVEN,
        range_policy: FixedPointRangePolicy = FixedPointRangePolicy.REJECT,
        noise_headroom: int = 0,
    ) -> FixedPointCodec:
        """Derive a codec from a verified round manifest.

        The layout is the manifest's adapter allowlist and the clipping norm
        is the manifest's. The coordinate bound defaults to the clipping norm,
        which bounds every coordinate of a clipped update; a manifest without
        clipping needs an explicit bound, because no safe default exists.

        Args:
            manifest: Round manifest verified against a trusted digest.
            parameters: Secure-aggregation parameters derived from it.
            fractional_bits: Scale exponent.
            coordinate_bound: Optional per-coordinate bound.
            rounding: Rounding rule.
            range_policy: Treatment of out-of-range values.
            noise_headroom: Magnitude reserved for integer noise in the ring.

        Raises:
            FixedPointCodecError: With ``parameters_mismatch`` when the
                parameters belong to another round, ``clipping_undeclared``
                without any bound, or any construction code.
        """

        if type(manifest) is not FederatedRoundManifest:
            raise TypeError("manifest must be FederatedRoundManifest")
        if type(parameters) is not SecureAggregationParameters:
            raise TypeError("parameters must be SecureAggregationParameters")
        if not hmac.compare_digest(parameters.round_id, manifest.digest):
            _fail("parameters_mismatch", "parameters belong to another round")
        clipping = manifest.privacy.clipping_norm
        if coordinate_bound is None:
            if clipping is None:
                _fail(
                    "clipping_undeclared",
                    "an unclipped round needs an explicit coordinate bound",
                )
            coordinate_bound = clipping
        return cls.for_parameters(
            parameters,
            layout=manifest.update_policy.parameters,
            fractional_bits=fractional_bits,
            coordinate_bound=coordinate_bound,
            clipping_norm=clipping,
            rounding=rounding,
            range_policy=range_policy,
            noise_headroom=noise_headroom,
        )

    def check_parameters(self, parameters: SecureAggregationParameters) -> None:
        """Fail unless ``parameters`` are the ones this codec was declared for.

        Raises:
            FixedPointCodecError: With ``parameters_mismatch``.
        """

        if type(parameters) is not SecureAggregationParameters:
            raise TypeError("parameters must be SecureAggregationParameters")
        if (
            not hmac.compare_digest(parameters.digest, self.parameters_digest)
            or parameters.modulus_bits != self.modulus_bits
            or parameters.vector_length != self.vector_length
            or parameters.max_participants != self.max_participants
        ):
            _fail("parameters_mismatch", "codec does not match the parameters")

    # Encoding -----------------------------------------------------------

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def encode(
        self,
        values: object,
        *,
        rng: FixedPointRandomSource | FixedPointExactRandomSource | None = None,
    ) -> tuple[int, ...]:
        """Encode a flat vector of ``vector_length`` values into ring residues.

        Args:
            values: Finite real numbers in layout order (row-major within each
                parameter); a sequence or an object with ``tolist()``.
            rng: Random source, required for stochastic rounding and refused
                otherwise. A source with ``randbelow()``, such as a
                ``DPRandomSource``, rounds with exact probabilities; one with
                only ``random()`` compares a float draw.

        Returns:
            Ring residues in ``[0, 2**modulus_bits)``, ready for
            :meth:`SecureAggregationClient.mask`.

        Raises:
            FixedPointCodecError: With ``length_mismatch``, ``invalid_value``,
                ``non_finite_value``, ``value_out_of_range``,
                ``rng_required``, ``rng_not_allowed`` or ``invalid_rng``.
        """

        items = _sequence(values, "length_mismatch")
        if len(items) != self.vector_length:
            _fail("length_mismatch", "update does not have the codec length")
        return self._encode([_real(item) for item in items], rng)

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def encode_update(
        self,
        tensors: Mapping[str, object],
        *,
        rng: FixedPointRandomSource | FixedPointExactRandomSource | None = None,
    ) -> tuple[int, ...]:
        """Encode one value per layout parameter into a single residue vector.

        Each tensor is a nested sequence with exactly the declared shape, or
        an object with a ``shape`` attribute and either ``tolist()`` (such as
        a NumPy array) or a flat row-major ``values`` tuple (such as
        ``FederatedDenseTensor``).

        Raises:
            FixedPointCodecError: With ``missing_parameter``,
                ``unexpected_parameter``, ``shape_mismatch`` or any
                :meth:`encode` code.
        """

        if not isinstance(tensors, Mapping):
            _fail("invalid_value", "update must map parameter names to tensors")
        names = {item.name for item in self.layout}
        if any(type(name) is not str for name in tensors):
            _fail("unexpected_parameter", "update names an unexpected parameter")
        if set(tensors) - names:
            _fail("unexpected_parameter", "update names an unexpected parameter")
        if names - set(tensors):
            _fail("missing_parameter", "update omits a declared parameter")
        flat: list[float] = []
        for item in self.layout:
            flat.extend(_flatten_tensor(tensors[item.name], item.shape))
        return self._encode([_real(value) for value in flat], rng)

    def _encode(
        self,
        values: list[float],
        rng: FixedPointRandomSource | FixedPointExactRandomSource | None,
    ) -> tuple[int, ...]:
        stochastic = self.rounding is FixedPointRounding.STOCHASTIC
        if stochastic and rng is None:
            _fail("rng_required", "stochastic rounding needs a random source")
        if not stochastic and rng is not None:
            _fail("rng_not_allowed", "deterministic rounding takes no random source")
        exact = stochastic and callable(getattr(rng, "randbelow", None))
        if stochastic and not exact and not callable(getattr(rng, "random", None)):
            _fail("invalid_rng", "random source has no draw method")
        bound = self.coordinate_bound
        saturate = self.range_policy is FixedPointRangePolicy.SATURATE
        for value in values:
            if not math.isfinite(value):
                _fail("non_finite_value", "update has a non-finite value")
            if not saturate and abs(value) > bound:
                _fail("value_out_of_range", "update exceeds the coordinate bound")
        bits = self.fractional_bits
        mask = self.modulus - 1
        encoded: list[int] = []
        for value in values:
            if saturate:
                value = min(max(value, -bound), bound)
            # Scaling by a power of two is exact for every finite value here.
            scaled = math.ldexp(value, bits)
            if exact:
                low = math.floor(scaled)
                # The fractional part is p / 2**j: an exact Bernoulli(p / 2**j).
                fraction = Fraction(scaled) - low
                count = rng.randbelow(fraction.denominator)  # type: ignore[union-attr]
                if type(count) is not int or not 0 <= count < fraction.denominator:
                    _fail("invalid_rng", "random source returned an invalid draw")
                integer = low + 1 if count < fraction.numerator else low
            elif stochastic:
                assert rng is not None
                low = math.floor(scaled)
                draw = rng.random()  # type: ignore[union-attr]
                if type(draw) is not float or not 0.0 <= draw < 1.0:
                    _fail("invalid_rng", "random source returned an invalid draw")
                # Exact rational comparison: no float rounding in the coin flip.
                integer = low + 1 if draw < Fraction(scaled) - low else low
            else:
                integer = round(scaled)
            encoded.append(integer & mask)
        return tuple(encoded)

    # Decoding -----------------------------------------------------------

    def _contributors(self, contributors: object) -> int:
        if (
            type(contributors) is not int
            or not 1 <= contributors <= self.max_participants
        ):
            _fail(
                "contributor_count_out_of_range",
                "contributor count is outside the declared participant limit",
            )
        return contributors

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def decode_signed(self, residues: object, *, contributors: int) -> tuple[int, ...]:
        """Interpret summed residues as exact signed integers.

        Each residue ``r`` decodes to ``r`` below ``2**(modulus_bits - 1)`` and
        to ``r - 2**modulus_bits`` otherwise. A result whose magnitude exceeds
        ``contributors * M + noise_headroom`` cannot come from ``contributors``
        valid encodings and is rejected.

        Raises:
            FixedPointCodecError: With ``invalid_residues``,
                ``contributor_count_out_of_range`` or
                ``aggregate_out_of_range``.
        """

        count = self._contributors(contributors)
        items = _sequence(residues, "invalid_residues")
        modulus = self.modulus
        if len(items) != self.vector_length or any(
            type(item) is not int or not 0 <= item < modulus for item in items
        ):
            _fail("invalid_residues", "aggregate is not a vector of ring residues")
        half = modulus >> 1
        limit = count * self.max_encoded_magnitude + self.noise_headroom
        signed = [item - modulus if item >= half else item for item in items]
        if any(abs(value) > limit for value in signed):
            _fail(
                "aggregate_out_of_range",
                "aggregate exceeds what the contributors can produce",
            )
        return tuple(signed)

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def decode(self, residues: object, *, contributors: int) -> tuple[float, ...]:
        """Decode summed residues to floats, the sum of the encoded values.

        The error against the exact sum of the inputs is at most
        :meth:`aggregate_error_bound`.

        Raises:
            FixedPointCodecError: With any :meth:`decode_signed` code.
        """

        bits = self.fractional_bits
        return tuple(
            math.ldexp(float(value), -bits)
            for value in self.decode_signed(residues, contributors=contributors)
        )

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def decode_aggregate(self, aggregate: SecureAggregate) -> DecodedAggregate:
        """Decode a revealed secure aggregate of this codec's round.

        Raises:
            FixedPointCodecError: With ``parameters_mismatch`` or any
                :meth:`decode_signed` code.
        """

        if type(aggregate) is not SecureAggregate:
            raise TypeError("aggregate must be SecureAggregate")
        if (
            not hmac.compare_digest(aggregate.parameters_digest, self.parameters_digest)
            or aggregate.modulus_bits != self.modulus_bits
        ):
            _fail("parameters_mismatch", "aggregate belongs to other parameters")
        count = aggregate.contributor_count
        return DecodedAggregate(
            codec_digest=self.digest,
            aggregate_digest=aggregate.digest,
            contributor_count=count,
            error_bound=self.aggregate_error_bound(count),
            values=self.decode(aggregate.values, contributors=count),
        )

    def split(self, values: Sequence[float]) -> dict[str, tuple[float, ...]]:
        """Split a decoded flat vector into row-major values per parameter.

        Raises:
            FixedPointCodecError: With ``length_mismatch``.
        """

        items = _sequence(values, "length_mismatch")
        if len(items) != self.vector_length:
            _fail("length_mismatch", "vector does not have the codec length")
        result: dict[str, tuple[float, ...]] = {}
        offset = 0
        for item in self.layout:
            count = item.element_count
            result[item.name] = tuple(items[offset : offset + count])
            offset += count
        return result


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def discrete_gaussian_noise_headroom(
    sigma_squared: int | float | Fraction,
    *,
    shares: int,
    dimension: int,
    failure_probability: float,
) -> int:
    """Return a ``noise_headroom`` that summed discrete Gaussian noise stays in.

    Canonne, Kamath and Steinke, "The Discrete Gaussian for Differential
    Privacy" (NeurIPS 2020), arXiv:2004.00010v6, Lemma 16: for
    ``X ~ N_Z(0, sigma**2)`` and every real ``t``,
    ``E[exp(t X)] <= exp(t**2 sigma**2 / 2)``, so ``X`` is
    ``sigma**2``-subgaussian (their Corollary 17 states the resulting tail
    ``P[X >= lambda] <= exp(-lambda**2 / (2 sigma**2))``). Moment generating
    functions of independent draws multiply, so the sum ``S`` of ``shares``
    draws is ``shares * sigma**2``-subgaussian, and the Chernoff bound at
    ``t = lambda / (shares * sigma**2)`` gives
    ``P[S >= lambda] <= exp(-lambda**2 / (2 shares sigma**2))``. The
    distribution is symmetric, so a union bound over both signs and
    ``dimension`` coordinates gives::

        P[max_j |S_j| >= lambda] <= 2 d exp(-lambda**2 / (2 n sigma**2))

    with ``n = shares`` and ``d = dimension``, which is at most
    ``beta = failure_probability`` for::

        lambda = sqrt(2 n sigma**2 ln(2 d / beta))

    The result is the smallest integer at least ``lambda``, computed with
    exact rational arithmetic after rounding the logarithm up. With that
    headroom the summed noise of every coordinate stays within it, so the
    noisy sum neither wraps nor fails to decode, except with probability at
    most ``failure_probability``.

    Args:
        sigma_squared: Each share's discrete Gaussian parameter, in squared
            ring units; floats are converted exactly.
        shares: Largest number of shares summed per coordinate.
        dimension: Number of noised coordinates.
        failure_probability: Probability, in ``(0, 1)``, that the bound may
            fail for some coordinate.

    Returns:
        The non-negative integer headroom.

    Raises:
        FixedPointCodecError: With ``invalid_codec`` for an invalid argument.
    """

    if isinstance(sigma_squared, bool) or type(sigma_squared) not in (
        int,
        float,
        Fraction,
    ):
        _fail("invalid_codec", "noise parameter must be a real number")
    if type(sigma_squared) is float and not math.isfinite(sigma_squared):
        _fail("invalid_codec", "noise parameter must be finite")
    variance = Fraction(sigma_squared)
    if variance <= 0:
        _fail("invalid_codec", "noise parameter must be positive")
    _bounded_int(shares, 1, MAX_SECURE_AGGREGATION_PARTICIPANTS, "invalid_codec")
    _bounded_int(dimension, 1, MAX_SECURE_AGGREGATION_VECTOR_LENGTH, "invalid_codec")
    if type(failure_probability) is not float or not (0.0 < failure_probability < 1.0):
        _fail("invalid_codec", "failure probability must be in (0, 1)")
    # Both logarithms are positive terms of the sum and each is within one ulp,
    # so a 2**-40 relative margin keeps the rounded value above the exact one.
    logarithm = math.log(2 * dimension) - math.log(failure_probability)
    squared = 2 * shares * variance * Fraction(logarithm) * (1 + Fraction(1, 1 << 40))
    ceiling = -(-squared.numerator // squared.denominator)
    headroom = math.isqrt(ceiling)
    return headroom if headroom * headroom >= ceiling else headroom + 1


@dataclass(frozen=True, slots=True)
class DecodedAggregate:
    """A decoded secure aggregate and the bound on its decoding error.

    Attributes:
        codec_digest: Digest of the codec that decoded it.
        aggregate_digest: Digest of the revealed secure aggregate.
        contributor_count: How many encoded updates the sum contains.
        error_bound: Bound on |values - exact sum of the inputs| per
            coordinate, from :meth:`FixedPointCodec.aggregate_error_bound`.
        values: Decoded sum, flat, in layout order.
    """

    codec_digest: str
    aggregate_digest: str
    contributor_count: int
    error_bound: float
    values: tuple[float, ...] = field(repr=False)


def _sequence(values: object, code: str) -> list[Any]:
    if hasattr(values, "tolist") and type(values) not in (list, tuple):
        values = values.tolist()  # type: ignore[union-attr]
    if type(values) not in (list, tuple):
        _fail(code, "expected a flat sequence")
    return list(values)  # type: ignore[call-overload]


def _real(value: object) -> float:
    if type(value) is float:
        return value
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("invalid_value", "update values must be real numbers")
    try:
        return float(value)
    except (OverflowError, ValueError, TypeError):
        raise FixedPointCodecError(
            "invalid_value", "update values must be real numbers"
        ) from None


def _flatten_tensor(tensor: object, shape: tuple[int, ...]) -> list[Any]:
    size = math.prod(shape)
    declared = getattr(tensor, "shape", None)
    if declared is not None and type(tensor) not in (list, tuple):
        try:
            observed = tuple(int(dimension) for dimension in declared)
        except (TypeError, ValueError):
            _fail("shape_mismatch", "tensor shape is malformed")
        if observed != shape:
            _fail("shape_mismatch", "tensor shape does not match the layout")
        if callable(getattr(tensor, "tolist", None)):
            nested = tensor.tolist()  # type: ignore[attr-defined]
            return _flatten_nested(nested, shape)
        flat = getattr(tensor, "values", None)
        if type(flat) not in (list, tuple) or len(flat) != size:  # type: ignore[arg-type]
            _fail("shape_mismatch", "tensor values do not match its shape")
        if any(type(item) in (list, tuple) for item in flat):  # type: ignore[union-attr]
            _fail("shape_mismatch", "tensor values must be flat")
        return list(flat)  # type: ignore[arg-type]
    return _flatten_nested(tensor, shape)


def _flatten_nested(values: object, shape: tuple[int, ...]) -> list[Any]:
    if type(values) not in (list, tuple) or len(values) != shape[0]:  # type: ignore[arg-type]
        _fail("shape_mismatch", "tensor does not have the declared shape")
    if len(shape) == 1:
        if any(type(item) in (list, tuple) for item in values):  # type: ignore[union-attr]
            _fail("shape_mismatch", "tensor does not have the declared shape")
        return list(values)  # type: ignore[call-overload]
    flat: list[Any] = []
    for item in values:  # type: ignore[union-attr]
        flat.extend(_flatten_nested(item, shape[1:]))
    return flat


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_json", "duplicate codec fields")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    _fail("invalid_json", "non-finite codec number")


__all__ = [
    "FIXED_POINT_CODEC_SCHEMA_VERSION",
    "FIXED_POINT_ERROR_CODES",
    "FIXED_POINT_SIGNED_ENCODING",
    "MAX_FIXED_POINT_COORDINATE_BOUND",
    "MAX_FIXED_POINT_FRACTIONAL_BITS",
    "MAX_FIXED_POINT_LAYOUT_PARAMETERS",
    "DecodedAggregate",
    "FixedPointCodec",
    "FixedPointCodecError",
    "FixedPointExactRandomSource",
    "FixedPointRandomSource",
    "FixedPointRangePolicy",
    "FixedPointRounding",
    "discrete_gaussian_noise_headroom",
]
