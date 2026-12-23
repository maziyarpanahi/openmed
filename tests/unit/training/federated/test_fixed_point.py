"""Offline tests for the bounded fixed-point secure-aggregation codec.

Inputs are synthetic floats and synthetic round records. The property tests
run under a named Hypothesis profile with no deadline and no example database,
so a run is reproducible and needs no network.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import random
from dataclasses import dataclass
from fractions import Fraction
from importlib.util import find_spec

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from openmed.core.errors import OpenMedError
from openmed.training.federated.fixed_point import (
    FIXED_POINT_ERROR_CODES,
    DecodedAggregate,
    FixedPointCodec,
    FixedPointCodecError,
    FixedPointRangePolicy,
    FixedPointRounding,
    discrete_gaussian_noise_headroom,
)
from openmed.training.federated.secure_shares import (
    SecureAggregate,
    SecureAggregationClient,
    SecureAggregationCoordinator,
    SecureAggregationParameters,
)
from openmed.training.federated_update_metadata import FederatedParameterMetadata
from tests.fixtures.federated_round_manifests import synthetic_round_manifest
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)
requires_cryptography = pytest.mark.skipif(
    find_spec("cryptography") is None,
    reason='requires the cryptography package from "openmed[federated]"',
)

ROUND = "sha256:" + hashlib.sha256(b"synthetic-fixed-point-round").hexdigest()
LAYOUT = (FederatedParameterMetadata("adapter.delta", (10,), "float32"),)
QUANTUM = 2.0**-8
# Pins the codec's canonical form: any change to a field or to the encoding of
# the record changes this digest and invalidates records that reference it.
REFERENCE_CODEC_DIGEST = (
    "sha256:1df49845de56a4f1a6ccae5a3cb1ae661f665cc0d2393e7d0076062e649d6344"
)
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]

CONTRACT_PROFILE = "openmed-fixed-point-codec-contract"
settings.register_profile(
    CONTRACT_PROFILE,
    deadline=None,
    max_examples=80,
    database=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)


def _parameters(**changes: object) -> SecureAggregationParameters:
    values: dict[str, object] = {
        "round_id": ROUND,
        "modulus_bits": 16,
        "vector_length": 10,
        "threshold": 2,
        "max_participants": 127,
    }
    values.update(changes)
    return SecureAggregationParameters(**values)


def _codec(**changes: object) -> FixedPointCodec:
    parameters = changes.pop("parameters", None) or _parameters()
    values: dict[str, object] = {
        "layout": LAYOUT,
        "fractional_bits": 8,
        "coordinate_bound": 1.0,
        "clipping_norm": 1.0,
    }
    values.update(changes)
    return FixedPointCodec.for_parameters(parameters, **values)  # type: ignore[arg-type]


def _code(error: pytest.ExceptionInfo[FixedPointCodecError]) -> str:
    assert error.value.code in FIXED_POINT_ERROR_CODES
    return error.value.code


def _add(*vectors: tuple[int, ...], modulus: int) -> tuple[int, ...]:
    return tuple(sum(column) % modulus for column in zip(*vectors))


# Reference vectors ------------------------------------------------------


def test_reference_vectors_cover_negatives_extremes_and_rounding_ties() -> None:
    codec = _codec()
    values = [
        0.0,
        -1.0,  # negative extreme
        1.0,  # positive extreme
        0.5 * QUANTUM,  # tie rounds to even 0
        1.5 * QUANTUM,  # tie rounds to even 2
        -1.5 * QUANTUM,  # negative tie rounds to even -2
        2.5 * QUANTUM,  # tie rounds to even 2
        -0.5 * QUANTUM,  # negative tie rounds to 0
        5e-324,  # smallest subnormal
        -0.0,
    ]
    encoded = codec.encode(values)
    assert encoded == (0, 65280, 256, 0, 2, 65534, 2, 0, 0, 0)
    assert codec.decode(encoded, contributors=1) == (
        0.0,
        -1.0,
        1.0,
        0.0,
        2 * QUANTUM,
        -2 * QUANTUM,
        2 * QUANTUM,
        0.0,
        0.0,
        0.0,
    )
    assert codec.max_encoded_magnitude == 256
    assert codec.aggregate_bound == 127 * 256
    assert codec.quantization_error_bound == 2.0**-9


def test_maximum_quorum_sums_without_wraparound() -> None:
    codec = _codec()
    modulus = codec.modulus
    positive = codec.encode([1.0] * 10)
    negative = codec.encode([-1.0] * 10)
    assert _add(*[positive] * 127, modulus=modulus)[0] == 32512
    assert codec.decode(_add(*[positive] * 127, modulus=modulus), contributors=127) == (
        (127.0,) * 10
    )
    assert codec.decode(_add(*[negative] * 127, modulus=modulus), contributors=127) == (
        (-127.0,) * 10
    )
    mixed = _add(*([positive] * 64 + [negative] * 63), modulus=modulus)
    assert codec.decode(mixed, contributors=127) == (1.0,) * 10


@pytest.mark.parametrize("residue", [32513, 32767, 32768, 33023])
def test_wrapped_or_forged_aggregate_is_never_decoded(residue: int) -> None:
    codec = _codec()
    with pytest.raises(FixedPointCodecError) as error:
        codec.decode([residue] + [0] * 9, contributors=127)
    assert _code(error) == "aggregate_out_of_range"


def test_aggregate_range_depends_on_the_declared_contributor_count() -> None:
    codec = _codec()
    two = _add(codec.encode([1.0] * 10), codec.encode([1.0] * 10), modulus=65536)
    assert codec.decode(two, contributors=2) == (2.0,) * 10
    with pytest.raises(FixedPointCodecError) as error:
        codec.decode(two, contributors=1)
    assert _code(error) == "aggregate_out_of_range"
    for count in (0, 128, True, 1.0):
        with pytest.raises(FixedPointCodecError) as error:
            codec.decode(two, contributors=count)  # type: ignore[arg-type]
        assert _code(error) == "contributor_count_out_of_range"


def test_reference_codec_digest_is_pinned() -> None:
    assert _codec().digest == REFERENCE_CODEC_DIGEST


# Configuration ----------------------------------------------------------


def test_unprovable_aggregate_bound_is_refused() -> None:
    # 128 participants times 256 equals 2**15: the sum could wrap.
    with pytest.raises(FixedPointCodecError) as error:
        _codec(parameters=_parameters(max_participants=128))
    assert _code(error) == "aggregate_bound_unprovable"
    with pytest.raises(FixedPointCodecError) as error:
        _codec(fractional_bits=9)
    assert _code(error) == "aggregate_bound_unprovable"
    with pytest.raises(FixedPointCodecError) as error:
        _codec(noise_headroom=256)
    assert _code(error) == "aggregate_bound_unprovable"
    assert _codec(noise_headroom=255).aggregate_bound == (1 << 15) - 1


def test_non_integer_scaled_bound_rounds_the_magnitude_up() -> None:
    codec = _codec(coordinate_bound=0.3, clipping_norm=0.3)
    assert codec.max_encoded_magnitude == math.ceil(Fraction(0.3) * 256)
    assert codec.encode([0.3] + [-0.3] + [0.0] * 8)[:2] == (77, 65536 - 77)


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"fractional_bits": -1}, "invalid_codec"),
        ({"fractional_bits": 129}, "invalid_codec"),
        ({"fractional_bits": True}, "invalid_codec"),
        ({"coordinate_bound": 0.0}, "invalid_codec"),
        ({"coordinate_bound": math.inf}, "invalid_codec"),
        ({"coordinate_bound": math.nan}, "invalid_codec"),
        ({"coordinate_bound": 2e6, "clipping_norm": None}, "invalid_codec"),
        ({"coordinate_bound": "1.0"}, "invalid_codec"),
        ({"coordinate_bound": 1e-4, "clipping_norm": None}, "invalid_codec"),
        ({"clipping_norm": -1.0}, "invalid_codec"),
        ({"rounding": "truncate"}, "invalid_codec"),
        ({"range_policy": "wrap"}, "invalid_codec"),
        ({"noise_headroom": -1}, "invalid_codec"),
        ({"coordinate_bound": 0.5}, "coordinate_bound_below_clipping"),
        ({"layout": ()}, "invalid_layout"),
        ({"layout": LAYOUT + LAYOUT}, "invalid_layout"),
        ({"layout": [LAYOUT[0]]}, "invalid_layout"),
    ],
)
def test_malformed_configurations_are_rejected(
    changes: dict[str, object], code: str
) -> None:
    with pytest.raises(FixedPointCodecError) as error:
        _codec(**changes)
    assert _code(error) == code


def test_saturation_allows_a_coordinate_bound_below_the_clipping_norm() -> None:
    codec = _codec(coordinate_bound=0.5, range_policy=FixedPointRangePolicy.SATURATE)
    encoded = codec.encode([0.9, -0.9, 0.5, -0.5] + [0.0] * 6)
    assert codec.decode(encoded, contributors=1)[:4] == (0.5, -0.5, 0.5, -0.5)


def test_layout_must_match_the_parameters() -> None:
    other = (FederatedParameterMetadata("adapter.delta", (11,), "float32"),)
    with pytest.raises(FixedPointCodecError) as error:
        _codec(layout=other)
    assert _code(error) == "parameters_mismatch"
    codec = _codec()
    with pytest.raises(FixedPointCodecError) as error:
        codec.check_parameters(_parameters(threshold=3))
    assert _code(error) == "parameters_mismatch"


def test_manifest_codec_binds_the_round_clipping_and_layout() -> None:
    manifest = synthetic_round_manifest()
    parameters = SecureAggregationParameters.from_round_manifest(
        manifest, modulus_bits=32
    )
    codec = FixedPointCodec.from_round_manifest(
        manifest, parameters, fractional_bits=16
    )
    assert codec.layout == manifest.update_policy.parameters
    assert codec.vector_length == parameters.vector_length == 128
    assert codec.coordinate_bound == codec.clipping_norm == 1.0
    assert codec.max_participants == manifest.cohort.maximum_participants
    assert codec.l2_sensitivity_bound == pytest.approx(1.0 + math.sqrt(128) * 2.0**-17)
    assert codec.l2_sensitivity_bound > 1.0 + math.sqrt(128) * 2.0**-17
    other_round = SecureAggregationParameters.from_round_manifest(
        synthetic_round_manifest(round_index=1, previous_manifest_digest=ROUND),
        modulus_bits=32,
    )
    with pytest.raises(FixedPointCodecError) as error:
        FixedPointCodec.from_round_manifest(manifest, other_round, fractional_bits=16)
    assert _code(error) == "parameters_mismatch"
    with pytest.raises(FixedPointCodecError) as error:
        FixedPointCodec.from_round_manifest(
            manifest, parameters, fractional_bits=16, coordinate_bound=0.5
        )
    assert _code(error) == "coordinate_bound_below_clipping"


def test_unclipped_manifest_needs_an_explicit_coordinate_bound() -> None:
    from openmed.training.federated.round_manifest import FederatedRoundPrivacy
    from tests.fixtures.federated_round_manifests import synthetic_update_policy

    manifest = synthetic_round_manifest(
        update_policy=synthetic_update_policy(require_clipped=False),
        privacy=FederatedRoundPrivacy(minimum_group_size=10),
    )
    parameters = SecureAggregationParameters.from_round_manifest(
        manifest, modulus_bits=32
    )
    with pytest.raises(FixedPointCodecError) as error:
        FixedPointCodec.from_round_manifest(manifest, parameters, fractional_bits=16)
    assert _code(error) == "clipping_undeclared"
    codec = FixedPointCodec.from_round_manifest(
        manifest, parameters, fractional_bits=16, coordinate_bound=2.0
    )
    assert codec.clipping_norm is None
    assert codec.l2_sensitivity_bound is None


# Digest and serialization -----------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"fractional_bits": 7},
        {"coordinate_bound": 1.0 + QUANTUM},
        {"clipping_norm": None},
        {"rounding": FixedPointRounding.STOCHASTIC},
        {"range_policy": FixedPointRangePolicy.SATURATE},
        {"noise_headroom": 1},
        {"layout": (FederatedParameterMetadata("adapter.other", (10,), "float32"),)},
        {"layout": (FederatedParameterMetadata("adapter.delta", (2, 5), "float32"),)},
        {"parameters": _parameters(threshold=3)},
        {"parameters": _parameters(modulus_bits=24)},
    ],
)
def test_every_codec_change_changes_the_digest(changes: dict[str, object]) -> None:
    assert _codec(**changes).digest != _codec().digest


def test_codec_json_round_trips_and_rejects_tampering() -> None:
    codec = _codec(rounding=FixedPointRounding.STOCHASTIC, noise_headroom=12)
    text = codec.to_json()
    assert FixedPointCodec.from_json(text) == codec
    assert FixedPointCodec.from_json(text).digest == codec.digest
    payload = json.loads(text)
    payload["extra"] = 1
    with pytest.raises(FixedPointCodecError) as error:
        FixedPointCodec.from_dict(payload)
    assert _code(error) == "invalid_codec"
    payload = json.loads(text)
    payload["signed_encoding"] = "offset_binary"
    with pytest.raises(FixedPointCodecError) as error:
        FixedPointCodec.from_dict(payload)
    assert _code(error) == "invalid_codec"
    payload = json.loads(text)
    payload["layout"][0]["shape"] = [0]
    with pytest.raises(FixedPointCodecError) as error:
        FixedPointCodec.from_dict(payload)
    assert _code(error) == "invalid_layout"
    for bad in ('{"a": 1, "a": 2}', "[NaN]", "{", 7):
        with pytest.raises(FixedPointCodecError) as error:
            FixedPointCodec.from_json(bad)  # type: ignore[arg-type]
        assert _code(error) == "invalid_json"
    payload = json.loads(text)
    payload["schema_version"] = "openmed.training.federated.fixed_point_codec.v2"
    with pytest.raises(FixedPointCodecError) as error:
        FixedPointCodec.from_dict(payload)
    assert _code(error) == "unsupported_schema"


# Input validation -------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "code"),
    [
        ([0.0] * 9, "length_mismatch"),
        ([0.0] * 11, "length_mismatch"),
        ([math.nan] + [0.0] * 9, "non_finite_value"),
        ([math.inf] + [0.0] * 9, "non_finite_value"),
        ([-math.inf] + [0.0] * 9, "non_finite_value"),
        ([True] + [0.0] * 9, "invalid_value"),
        (["0.5"] + [0.0] * 9, "invalid_value"),
        ([None] + [0.0] * 9, "invalid_value"),
        ([10**400] + [0.0] * 9, "invalid_value"),
        ([1.0000001] + [0.0] * 9, "value_out_of_range"),
        ([-1.5] + [0.0] * 9, "value_out_of_range"),
        ("0123456789", "length_mismatch"),
    ],
)
def test_invalid_values_are_rejected(values: object, code: str) -> None:
    with pytest.raises(FixedPointCodecError) as error:
        _codec().encode(values)
    assert _code(error) == code


def test_saturation_never_accepts_non_finite_values() -> None:
    codec = _codec(range_policy=FixedPointRangePolicy.SATURATE)
    with pytest.raises(FixedPointCodecError) as error:
        codec.encode([math.inf] + [0.0] * 9)
    assert _code(error) == "non_finite_value"


@dataclass(frozen=True)
class _DenseTensor:
    """A FederatedDenseTensor-shaped stand-in: shape plus flat values."""

    shape: tuple[int, ...]
    values: tuple[float, ...]


def _matrix_codec() -> FixedPointCodec:
    layout = (
        FederatedParameterMetadata("adapter.b", (2, 3), "float32"),
        FederatedParameterMetadata("adapter.a", (4,), "float16"),
    )
    return _codec(layout=layout)


def test_update_encoding_follows_the_canonical_layout() -> None:
    codec = _matrix_codec()
    update = {
        "adapter.b": [[0.5, -0.5, 0.25], [0.0, 1.0, -1.0]],
        "adapter.a": [0.125, 0.0, -0.125, 0.75],
    }
    encoded = codec.encode_update(update)
    flat = [0.125, 0.0, -0.125, 0.75, 0.5, -0.5, 0.25, 0.0, 1.0, -1.0]
    assert encoded == codec.encode(flat)
    decoded = codec.decode(encoded, contributors=1)
    assert codec.split(decoded) == {
        "adapter.a": (0.125, 0.0, -0.125, 0.75),
        "adapter.b": (0.5, -0.5, 0.25, 0.0, 1.0, -1.0),
    }
    dense = {
        "adapter.b": _DenseTensor((2, 3), (0.5, -0.5, 0.25, 0.0, 1.0, -1.0)),
        "adapter.a": _DenseTensor((4,), (0.125, 0.0, -0.125, 0.75)),
    }
    assert codec.encode_update(dense) == encoded


def test_numpy_arrays_encode_like_lists() -> None:
    numpy = pytest.importorskip("numpy")
    codec = _matrix_codec()
    update = {
        "adapter.b": numpy.array([[0.5, -0.5, 0.25], [0.0, 1.0, -1.0]], "float32"),
        "adapter.a": numpy.array([0.125, 0.0, -0.125, 0.75], "float16"),
    }
    flat = [0.125, 0.0, -0.125, 0.75, 0.5, -0.5, 0.25, 0.0, 1.0, -1.0]
    assert codec.encode_update(update) == codec.encode(flat)
    assert codec.encode(numpy.array(flat)) == codec.encode(flat)


@pytest.mark.parametrize(
    ("update", "code"),
    [
        ({"adapter.a": [0.0] * 4}, "missing_parameter"),
        (
            {"adapter.a": [0.0] * 4, "adapter.b": [[0.0] * 3] * 2, "adapter.c": [0]},
            "unexpected_parameter",
        ),
        ({"adapter.a": [0.0] * 4, "adapter.b": [0.0] * 6}, "shape_mismatch"),
        ({"adapter.a": [0.0] * 4, "adapter.b": [[0.0] * 2] * 3}, "shape_mismatch"),
        ({"adapter.a": [[0.0]] * 4, "adapter.b": [[0.0] * 3] * 2}, "shape_mismatch"),
        (
            {"adapter.a": [0.0] * 4, "adapter.b": _DenseTensor((3, 2), (0.0,) * 6)},
            "shape_mismatch",
        ),
        (
            {"adapter.a": [0.0] * 4, "adapter.b": _DenseTensor((2, 3), (0.0,) * 5)},
            "shape_mismatch",
        ),
        ({"adapter.a": 0.0, "adapter.b": [[0.0] * 3] * 2}, "shape_mismatch"),
        ([("adapter.a", [0.0] * 4)], "invalid_value"),
    ],
)
def test_malformed_updates_are_rejected(update: object, code: str) -> None:
    with pytest.raises(FixedPointCodecError) as error:
        _matrix_codec().encode_update(update)  # type: ignore[arg-type]
    assert _code(error) == code


def test_random_source_is_required_exactly_for_stochastic_rounding() -> None:
    values = [0.3] * 10
    with pytest.raises(FixedPointCodecError) as error:
        _codec().encode(values, rng=random.Random(1))
    assert _code(error) == "rng_not_allowed"
    stochastic = _codec(rounding=FixedPointRounding.STOCHASTIC)
    with pytest.raises(FixedPointCodecError) as error:
        stochastic.encode(values)
    assert _code(error) == "rng_required"

    class _Broken:
        def __init__(self, draw: object) -> None:
            self.draw = draw

        def random(self) -> object:
            return self.draw

    for draw in (1.0, -0.1, 0, math.nan):
        with pytest.raises(FixedPointCodecError) as error:
            stochastic.encode(values, rng=_Broken(draw))  # type: ignore[arg-type]
        assert _code(error) == "invalid_rng"


def test_stochastic_rounding_is_unbiased_on_a_synthetic_sample() -> None:
    codec = _codec(rounding=FixedPointRounding.STOCHASTIC)
    rng = random.Random(20261129)
    value = 0.25 * QUANTUM  # a quarter of the way from 0 to 1 quantum
    total = 0
    trials = 4000
    for _ in range(trials):
        total += sum(
            codec.decode_signed(codec.encode([value] * 10, rng=rng), contributors=1)
        )
    mean = total / (10 * trials)
    # Binomial(40000, 0.25): five standard deviations is about 0.011.
    assert abs(mean - 0.25) < 0.011


class _CountingRandbelow:
    """An integer source that returns a fixed draw and records each bound."""

    def __init__(self, draw: object) -> None:
        self.draw = draw
        self.bounds: list[int] = []

    def randbelow(self, upper: int) -> object:
        self.bounds.append(upper)
        return self.draw if self.draw is not None else upper - 1


def test_integer_source_rounds_with_exact_dyadic_probabilities() -> None:
    codec = _codec(rounding=FixedPointRounding.STOCHASTIC)
    # A quarter quantum has fractional part 1/4: exactly one of the four
    # equally likely draws rounds up.
    ups = 0
    for draw in range(4):
        source = _CountingRandbelow(draw)
        encoded = codec.encode([0.25 * QUANTUM] * 10, rng=source)
        assert set(source.bounds) == {4}
        ups += encoded == (1,) * 10
        assert encoded in ((0,) * 10, (1,) * 10)
    assert ups == 1
    # A fractional part of 2**-60 is drawn against 2**60 outcomes; a 53-bit
    # float draw cannot express that probability.
    source = _CountingRandbelow(None)
    assert codec.encode([2.0**-68] * 10, rng=source) == (0,) * 10
    assert set(source.bounds) == {1 << 60}
    assert codec.encode([2.0**-68] * 10, rng=_CountingRandbelow(0)) == (1,) * 10
    # Values on the grid still consume one draw each and never move.
    source = _CountingRandbelow(None)
    assert (
        codec.decode_signed(
            codec.encode([3 * QUANTUM] * 10, rng=source), contributors=1
        )
        == (3,) * 10
    )
    assert source.bounds == [1] * 10
    for draw in (-1, 4, 1.0, True, "1"):
        with pytest.raises(FixedPointCodecError) as error:
            codec.encode([0.25 * QUANTUM] * 10, rng=_CountingRandbelow(draw))
        assert _code(error) == "invalid_rng"
    with pytest.raises(FixedPointCodecError) as error:
        codec.encode([0.25 * QUANTUM] * 10, rng=object())  # type: ignore[arg-type]
    assert _code(error) == "invalid_rng"


def test_dp_random_source_rounding_is_unbiased_on_a_synthetic_sample() -> None:
    from openmed.risk.discrete_sampling import DPRandomSource

    codec = _codec(rounding=FixedPointRounding.STOCHASTIC)
    rng = DPRandomSource.for_testing(20261129)
    total = 0
    trials = 4000
    for _ in range(trials):
        total += sum(
            codec.decode_signed(
                codec.encode([0.25 * QUANTUM] * 10, rng=rng), contributors=1
            )
        )
    # Binomial(40000, 0.25): five standard deviations is about 0.011.
    assert abs(total / (10 * trials) - 0.25) < 0.011
    operational = codec.encode([0.5 * QUANTUM] * 10, rng=DPRandomSource())
    assert set(operational) <= {0, 1}


def test_deterministic_rounding_is_reproducible() -> None:
    codec = _codec()
    values = [random.Random(index).uniform(-1, 1) for index in range(10)]
    assert codec.encode(values) == codec.encode(list(values))


@pytest.mark.parametrize(
    "residues",
    [[0] * 9, [0] * 11, [65536] + [0] * 9, [-1] + [0] * 9, [True] + [0] * 9, "x"],
)
def test_invalid_residues_are_rejected(residues: object) -> None:
    with pytest.raises(FixedPointCodecError) as error:
        _codec().decode(residues, contributors=1)
    assert _code(error) == "invalid_residues"


# Noise headroom ---------------------------------------------------------


def test_noise_headroom_is_the_smallest_integer_above_the_tail_bound() -> None:
    from decimal import Decimal, getcontext

    getcontext().prec = 60
    for variance, shares, dimension, failure in (
        (Fraction(1), 1, 1, 0.5),
        (Fraction(9, 4), 3, 10, 0.01),
        (Fraction(10**14), 6, 8, 2.0**-64),
        (Fraction(123456789, 7), 127, 1 << 20, 1e-12),
    ):
        headroom = discrete_gaussian_noise_headroom(
            variance, shares=shares, dimension=dimension, failure_probability=failure
        )
        # lambda**2 = 2 n sigma**2 ln(2 d / beta), in 60-digit arithmetic.
        squared = (
            2
            * shares
            * Decimal(variance.numerator)
            / Decimal(variance.denominator)
            * (Decimal(2 * dimension) / Decimal(failure)).ln()
        )
        assert (headroom - 1) ** 2 < squared <= headroom**2
    assert discrete_gaussian_noise_headroom(
        9, shares=3, dimension=10, failure_probability=0.01
    ) == discrete_gaussian_noise_headroom(
        9.0, shares=3, dimension=10, failure_probability=0.01
    )


def test_noise_headroom_bounds_summed_exact_discrete_gaussian_draws() -> None:
    from openmed.risk.discrete_sampling import DPRandomSource, sample_discrete_gaussian

    variance, shares, dimension, failure = Fraction(4), 3, 4, 0.1
    headroom = discrete_gaussian_noise_headroom(
        variance, shares=shares, dimension=dimension, failure_probability=failure
    )
    rng = DPRandomSource.for_testing(20261129)
    trials = 2000
    peaks = [
        max(
            abs(sum(sample_discrete_gaussian(variance, rng=rng) for _ in range(shares)))
            for _ in range(dimension)
        )
        for _ in range(trials)
    ]
    assert sum(peak > headroom for peak in peaks) / trials <= failure
    # Negative control: half the headroom is exceeded far more often.
    assert sum(peak > headroom // 2 for peak in peaks) / trials > failure


@pytest.mark.parametrize(
    "arguments",
    [
        {"sigma_squared": 0},
        {"sigma_squared": -1},
        {"sigma_squared": True},
        {"sigma_squared": math.inf},
        {"sigma_squared": "4"},
        {"shares": 0},
        {"dimension": 0},
        {"dimension": 1.0},
        {"failure_probability": 0.0},
        {"failure_probability": 1.0},
        {"failure_probability": 1},
        {"failure_probability": math.nan},
    ],
)
def test_noise_headroom_rejects_invalid_arguments(arguments: dict[str, object]) -> None:
    values: dict[str, object] = {
        "sigma_squared": Fraction(4),
        "shares": 3,
        "dimension": 4,
        "failure_probability": 0.1,
    }
    values.update(arguments)
    variance = values.pop("sigma_squared")
    with pytest.raises(FixedPointCodecError) as error:
        discrete_gaussian_noise_headroom(variance, **values)  # type: ignore[arg-type]
    assert _code(error) == "invalid_codec"


# Secure aggregation -----------------------------------------------------


def _seed(label: str) -> bytes:
    return hashlib.sha256(f"synthetic-fixed-point-seed/{label}".encode()).digest()


@requires_cryptography
def test_codec_decodes_a_masked_secure_aggregate() -> None:
    parameters = _parameters(modulus_bits=32, max_participants=5, threshold=3)
    codec = _codec(parameters=parameters, fractional_bits=16)
    participants = tuple(f"rp-{index:032x}" for index in range(1, 6))
    rng = random.Random(42)
    updates = {
        name: [rng.uniform(-1.0, 1.0) for _ in range(10)] for name in participants
    }
    coordinator = SecureAggregationCoordinator(parameters)
    clients = {}
    for name in participants:
        clients[name] = SecureAggregationClient(
            parameters,
            name,
            masking_seed=_seed(f"{name}/masking"),
            self_mask_seed=_seed(f"{name}/self"),
        )
        coordinator.add_advertisement(clients[name].advertisement, sender=name)
    roster = coordinator.close_roster()
    for name in participants:
        masked = clients[name].mask(codec.encode(updates[name]), roster)
        coordinator.add_masked_update(masked, sender=name)
    request = coordinator.unmask_request()
    for name in participants:
        coordinator.add_reveal(clients[name].reveal(request), sender=name)
    aggregate = coordinator.finalize()
    decoded = codec.decode_aggregate(aggregate)
    assert isinstance(decoded, DecodedAggregate)
    assert decoded.contributor_count == 5
    assert decoded.codec_digest == codec.digest
    assert decoded.aggregate_digest == aggregate.digest
    for index, value in enumerate(decoded.values):
        exact = math.fsum(updates[name][index] for name in participants)
        assert abs(value - exact) <= decoded.error_bound
    assert "values" not in repr(decoded)


def test_aggregate_from_other_parameters_is_rejected() -> None:
    codec = _codec()
    other = _parameters(threshold=3)
    aggregate = SecureAggregate(
        parameters_digest=other.digest,
        roster_digest=ROUND,
        survivors=("rp-a", "rp-b"),
        recovered=(),
        modulus_bits=16,
        values=(0,) * 10,
    )
    with pytest.raises(FixedPointCodecError) as error:
        codec.decode_aggregate(aggregate)
    assert _code(error) == "parameters_mismatch"
    with pytest.raises(TypeError):
        codec.decode_aggregate((0,) * 10)  # type: ignore[arg-type]


# Errors -----------------------------------------------------------------


def test_errors_are_rooted_value_free_and_picklable() -> None:
    codec = _codec()
    captured: list[FixedPointCodecError] = []
    for marker in _MARKERS:
        with pytest.raises(FixedPointCodecError) as error:
            _matrix_codec().encode_update(
                {"adapter.a": [0.0] * 4, "adapter.b": [[0.0] * 3] * 2, marker: [1]}
            )
        captured.append(error.value)
    with pytest.raises(FixedPointCodecError) as error:
        codec.encode([123456.789] + [0.0] * 9)
    captured.append(error.value)
    with pytest.raises(FixedPointCodecError) as error:
        codec.decode([32767] + [0] * 9, contributors=127)
    captured.append(error.value)
    for item in captured:
        assert isinstance(item, ValueError)
        assert isinstance(item, OpenMedError)
        text = str(item)
        assert all(marker not in text for marker in _MARKERS)
        assert "123456" not in text and "32767" not in text
        clone = pickle.loads(pickle.dumps(item))
        assert (clone.code, str(clone)) == (item.code, text)


def test_codec_repr_omits_the_layout() -> None:
    assert "adapter.delta" not in repr(_codec())


# Property tests ---------------------------------------------------------


@st.composite
def _configurations(draw: st.DrawFn) -> tuple[int, int, float, int, int]:
    modulus_bits = draw(st.sampled_from(range(16, 129, 8)))
    fractional_bits = draw(st.integers(0, modulus_bits))
    bound = draw(
        st.floats(min_value=2.0**-fractional_bits, max_value=1e6, allow_nan=False)
    )
    participants = draw(st.integers(1, 64))
    headroom = draw(st.integers(0, 1 << 12))
    return modulus_bits, fractional_bits, bound, participants, headroom


def _flat_codec(
    modulus_bits: int,
    fractional_bits: int,
    bound: float,
    participants: int,
    *,
    length: int = 1,
    headroom: int = 0,
    rounding: FixedPointRounding = FixedPointRounding.NEAREST_EVEN,
) -> FixedPointCodec:
    return FixedPointCodec(
        parameters_digest=ROUND,
        modulus_bits=modulus_bits,
        max_participants=participants,
        layout=(FederatedParameterMetadata("adapter.delta", (length,), "float64"),),
        fractional_bits=fractional_bits,
        coordinate_bound=bound,
        rounding=rounding,
        noise_headroom=headroom,
    )


@pytest.mark.contract
@settings(settings.get_profile(CONTRACT_PROFILE))
@given(_configurations())
def test_property_codec_exists_exactly_when_the_aggregate_bound_is_provable(
    configuration: tuple[int, int, float, int, int],
) -> None:
    modulus_bits, fractional_bits, bound, participants, headroom = configuration
    magnitude = math.ceil(Fraction(bound) * (1 << fractional_bits))
    provable = participants * magnitude + headroom < 1 << (modulus_bits - 1)
    try:
        codec = _flat_codec(
            modulus_bits, fractional_bits, bound, participants, headroom=headroom
        )
    except FixedPointCodecError as error:
        assert not provable
        assert error.code == "aggregate_bound_unprovable"
    else:
        assert provable
        assert codec.max_encoded_magnitude == magnitude
        assert codec.aggregate_bound < codec.modulus // 2


@st.composite
def _rounds(draw: st.DrawFn) -> tuple[FixedPointCodec, list[list[float]]]:
    modulus_bits = draw(st.sampled_from(range(16, 129, 8)))
    fractional_bits = draw(st.integers(0, max(0, modulus_bits - 12)))
    participants = draw(st.integers(1, 8))
    largest = Fraction(1 << (modulus_bits - 1), participants * (1 << fractional_bits))
    ceiling = min(1e6, float(largest) * 0.99)
    floor = 2.0**-fractional_bits
    if ceiling <= floor:
        ceiling = floor
    bound = draw(st.floats(min_value=floor, max_value=ceiling, allow_nan=False))
    rounding = draw(st.sampled_from(tuple(FixedPointRounding)))
    try:
        codec = _flat_codec(
            modulus_bits,
            fractional_bits,
            bound,
            participants,
            length=3,
            rounding=rounding,
        )
    except FixedPointCodecError:
        codec = _flat_codec(
            modulus_bits,
            fractional_bits,
            2.0**-fractional_bits,
            participants,
            length=3,
            rounding=rounding,
        )
    values = st.floats(
        min_value=-codec.coordinate_bound,
        max_value=codec.coordinate_bound,
        allow_nan=False,
    )
    contributions = draw(
        st.lists(
            st.lists(values, min_size=3, max_size=3),
            min_size=1,
            max_size=participants,
        )
    )
    return codec, contributions


@pytest.mark.contract
@settings(settings.get_profile(CONTRACT_PROFILE))
@given(_rounds(), st.integers(0, 2**32))
def test_property_round_trip_error_stays_within_the_declared_bound(
    case: tuple[FixedPointCodec, list[list[float]]], seed: int
) -> None:
    codec, contributions = case
    rng = random.Random(seed)
    for values in contributions:
        encoded = codec.encode(
            values,
            rng=rng if codec.rounding is FixedPointRounding.STOCHASTIC else None,
        )
        decoded = codec.decode(encoded, contributors=1)
        exact_conversion = codec.max_encoded_magnitude <= 1 << 53
        for value, original in zip(decoded, values):
            error = abs(Fraction(value) - Fraction(original))
            assert error <= Fraction(codec.aggregate_error_bound(1))
            if exact_conversion:
                quantum = Fraction(1, codec.scale)
                if codec.rounding is FixedPointRounding.STOCHASTIC:
                    assert error < quantum
                else:
                    assert error <= quantum / 2


@pytest.mark.contract
@settings(settings.get_profile(CONTRACT_PROFILE))
@given(_rounds(), st.integers(0, 2**32))
def test_property_summed_encodings_never_overflow_the_ring(
    case: tuple[FixedPointCodec, list[list[float]]], seed: int
) -> None:
    codec, contributions = case
    rng = random.Random(seed)
    stochastic = codec.rounding is FixedPointRounding.STOCHASTIC
    encodings = [
        codec.encode(values, rng=rng if stochastic else None)
        for values in contributions
    ]
    count = len(encodings)
    summed = _add(*encodings, modulus=codec.modulus)
    signed = codec.decode_signed(summed, contributors=count)
    half = codec.modulus // 2
    for index in range(3):
        exact = sum(
            item[index] - codec.modulus if item[index] >= half else item[index]
            for item in encodings
        )
        assert signed[index] == exact
        assert abs(exact) <= count * codec.max_encoded_magnitude
    decoded = codec.decode(summed, contributors=count)
    bound = Fraction(codec.aggregate_error_bound(count))
    for index in range(3):
        exact = sum(Fraction(values[index]) for values in contributions)
        assert abs(Fraction(decoded[index]) - exact) <= bound


@pytest.mark.contract
@settings(settings.get_profile(CONTRACT_PROFILE))
@given(_configurations(), st.integers(1, 64), st.integers(0, (1 << 128) - 1))
def test_property_out_of_range_residues_are_always_rejected(
    configuration: tuple[int, int, float, int, int],
    contributors: int,
    residue: int,
) -> None:
    modulus_bits, fractional_bits, bound, participants, headroom = configuration
    try:
        codec = _flat_codec(
            modulus_bits, fractional_bits, bound, participants, headroom=headroom
        )
    except FixedPointCodecError:
        return
    residue %= codec.modulus
    contributors = min(contributors, participants)
    signed = residue - codec.modulus if residue >= codec.modulus // 2 else residue
    limit = contributors * codec.max_encoded_magnitude + headroom
    try:
        decoded = codec.decode_signed([residue], contributors=contributors)
    except FixedPointCodecError as error:
        assert error.code == "aggregate_out_of_range"
        assert abs(signed) > limit
    else:
        assert decoded == (signed,)
        assert abs(signed) <= limit
