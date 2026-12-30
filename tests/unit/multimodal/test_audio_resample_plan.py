"""Synthetic unit tests for deterministic audio resampling plans."""

from __future__ import annotations

import json
import math
import random

import pytest

from openmed.multimodal import audio_resample_plan as planner_module
from openmed.multimodal.asset_manifest import MAX_MANIFEST_BYTE_SIZE
from openmed.multimodal.audio_resample_plan import (
    AUDIO_RESAMPLE_PLAN_SCHEMA_VERSION,
    MAX_AUDIO_FRAMES,
    MAX_AUDIO_RATE_HZ,
    AudioResamplePlanError,
    ResampleStatus,
    RoundingPolicy,
    plan_audio_resampling,
)

_UINT32_MAX = (1 << 32) - 1


def test_identity_plan_is_exact() -> None:
    plan = plan_audio_resampling(16000, 16000, 48000)
    assert plan.target_frames == 48000
    assert (plan.rate_ratio_numerator, plan.rate_ratio_denominator) == (1, 1)
    assert plan.status is ResampleStatus.EXACT
    assert plan.duration_error_seconds == 0.0


def test_integer_ratio_matches_hand_calculation() -> None:
    plan = plan_audio_resampling(48000, 16000, 9000)
    assert plan.target_frames == 3000
    assert (plan.rate_ratio_numerator, plan.rate_ratio_denominator) == (3, 1)
    assert plan.status is ResampleStatus.EXACT
    assert plan.duration_error_seconds == 0.0


def test_non_integer_ratio_exact_conversion() -> None:
    plan = plan_audio_resampling(44100, 16000, 44100)
    assert plan.target_frames == 16000
    assert (plan.rate_ratio_numerator, plan.rate_ratio_denominator) == (441, 160)
    assert plan.status is ResampleStatus.EXACT
    assert plan.duration_error_seconds == 0.0


def test_rounded_policies_match_hand_calculations(subtests) -> None:
    for policy, frames_count, error in [
        (RoundingPolicy.FLOOR, 3, -0.0000625),
        (RoundingPolicy.CEILING, 4, 4000 / 192_000_000),
        (RoundingPolicy.NEAREST_EVEN, 4, 4000 / 192_000_000),
    ]:
        with subtests.test(policy=policy, frames_count=frames_count, error=error):
            plan = plan_audio_resampling(16000, 12000, 5, rounding=policy)
            assert plan.target_frames == frames_count
            assert plan.status is ResampleStatus.ROUNDED
            assert (plan.rate_ratio_numerator, plan.rate_ratio_denominator) == (4, 3)
            assert plan.duration_error_seconds == pytest.approx(error)
            assert plan.rounding is policy


def test_nearest_even_resolves_ties_to_even(subtests) -> None:
    for frames_count, expected in [(5, 2), (7, 4), (6, 3)]:
        with subtests.test(frames_count=frames_count, expected=expected):
            plan = plan_audio_resampling(
                2, 1, frames_count, rounding=RoundingPolicy.NEAREST_EVEN
            )
            assert plan.target_frames == expected


def test_one_frame_plans_match_hand_calculations() -> None:
    floor_plan = plan_audio_resampling(16000, 8000, 1, rounding=RoundingPolicy.FLOOR)
    assert floor_plan.target_frames == 0
    assert floor_plan.duration_error_seconds == pytest.approx(-1 / 16000)
    ceiling_plan = plan_audio_resampling(
        16000, 8000, 1, rounding=RoundingPolicy.CEILING
    )
    assert ceiling_plan.target_frames == 1
    assert ceiling_plan.duration_error_seconds == pytest.approx(1 / 16000)
    even_plan = plan_audio_resampling(16000, 8000, 1)
    assert even_plan.target_frames == 0


def test_zero_frames_is_a_valid_exact_plan() -> None:
    plan = plan_audio_resampling(16000, 8000, 0)
    assert plan.source_frames == 0
    assert plan.target_frames == 0
    assert plan.status is ResampleStatus.EXACT
    assert plan.duration_error_seconds == 0.0


def test_long_duration_matches_hand_calculation() -> None:
    plan = plan_audio_resampling(16000, 48000, _UINT32_MAX)
    assert plan.target_frames == 3 * _UINT32_MAX
    assert plan.status is ResampleStatus.EXACT
    assert plan.duration_error_seconds == 0.0


def test_product_overflow_fails_categorically() -> None:
    with pytest.raises(
        AudioResamplePlanError, match="^audio_resample_product_overflow$"
    ):
        plan_audio_resampling(1, _UINT32_MAX, _UINT32_MAX)


def test_rate_bound_is_inclusive() -> None:
    plan = plan_audio_resampling(_UINT32_MAX, _UINT32_MAX, 10)
    assert plan.source_rate_hz == MAX_AUDIO_RATE_HZ
    assert plan.target_frames == 10


def test_invalid_counts_fail_closed(subtests) -> None:
    for field in ["source_rate", "target_rate", "frames"]:
        for value, category_name in [
            (None, "missing"),
            (True, "boolean"),
            (False, "boolean"),
            (float("nan"), "not_finite"),
            (float("inf"), "not_finite"),
            (16000.0, "not_integer"),
            ("16000", "not_integer"),
            ([], "not_integer"),
            (-1, "not_positive"),
            (_UINT32_MAX + 1, "overflow"),
        ]:
            with subtests.test(field=field, value=value, category_name=category_name):
                kwargs = {
                    "source_rate_hz": 16000,
                    "target_rate_hz": 8000,
                    "source_frames": 10,
                }
                kwargs[
                    {
                        "source_rate": "source_rate_hz",
                        "target_rate": "target_rate_hz",
                        "frames": "source_frames",
                    }[field]
                ] = value
                with pytest.raises(
                    AudioResamplePlanError,
                    match=f"^audio_resample_{field}_{category_name}$",
                ):
                    plan_audio_resampling(**kwargs)


def test_zero_rates_fail_closed() -> None:
    with pytest.raises(
        AudioResamplePlanError, match="^audio_resample_source_rate_not_positive$"
    ):
        plan_audio_resampling(0, 8000, 10)
    with pytest.raises(
        AudioResamplePlanError, match="^audio_resample_target_rate_not_positive$"
    ):
        plan_audio_resampling(16000, 0, 10)


def test_frames_overflow_fails_closed() -> None:
    with pytest.raises(
        AudioResamplePlanError, match="^audio_resample_frames_overflow$"
    ):
        plan_audio_resampling(16000, 8000, MAX_AUDIO_FRAMES + 1)


def test_invalid_rounding_policy_fails_with_constant_message(subtests) -> None:
    for rounding in [None, "floor", 3, RoundingPolicy]:
        with subtests.test(rounding=rounding):
            with pytest.raises(ValueError, match="^rounding must be a RoundingPolicy$"):
                plan_audio_resampling(16000, 8000, 10, rounding=rounding)


def test_tolerance_rejects_excessive_error() -> None:
    with pytest.raises(AudioResamplePlanError, match="^audio_resample_error_exceeded$"):
        plan_audio_resampling(16000, 12000, 5, max_duration_error_seconds=0.0)
    plan = plan_audio_resampling(16000, 12000, 5, max_duration_error_seconds=1 / 12000)
    assert plan.target_frames == 4


def test_tolerance_accepts_exact_plans() -> None:
    plan = plan_audio_resampling(48000, 16000, 9000, max_duration_error_seconds=0.0)
    assert plan.status is ResampleStatus.EXACT


def test_invalid_tolerance_fails_with_constant_message(subtests) -> None:
    for tolerance in [-1, float("nan"), "0.5", []]:
        with subtests.test(tolerance=tolerance):
            with pytest.raises(ValueError, match="^max_duration_error_seconds"):
                plan_audio_resampling(
                    16000, 8000, 10, max_duration_error_seconds=tolerance
                )


def test_error_is_a_value_error_without_values() -> None:
    error = AudioResamplePlanError("audio_resample_frames_missing")
    assert isinstance(error, ValueError)
    assert error.category == "audio_resample_frames_missing"
    assert str(error) == "audio_resample_frames_missing"


def test_serialization_is_deterministic() -> None:
    plan = plan_audio_resampling(16000, 12000, 5, rounding=RoundingPolicy.CEILING)
    assert plan.schema_version == AUDIO_RESAMPLE_PLAN_SCHEMA_VERSION
    data = plan.to_dict()
    assert list(data) == [
        "schema_version",
        "source_rate_hz",
        "target_rate_hz",
        "source_frames",
        "target_frames",
        "rate_ratio_numerator",
        "rate_ratio_denominator",
        "rounding",
        "status",
        "duration_error_seconds",
    ]
    assert json.loads(plan.to_json()) == data
    repeat = plan_audio_resampling(16000, 12000, 5, rounding=RoundingPolicy.CEILING)
    assert repeat.to_json() == plan.to_json()


_SWEEP_SEED = 6101
_SWEEP_SIZE = 500
_MAX_RATE = MAX_AUDIO_RATE_HZ
_LIMIT_FRAMES = MAX_MANIFEST_BYTE_SIZE // _MAX_RATE
# Each triple divides to an exact half, so nearest_even must pick the even side.
_TIE_TRIPLES = (
    (2, 1, 5),
    (2, 1, 7),
    (4, 2, 1),
    (4, 6, 1),
    (48000, 24000, 3),
    (32000, 16000, 5),
    (_MAX_RATE - 1, (_MAX_RATE - 1) // 2, 1),
    (_MAX_RATE - 1, (_MAX_RATE - 1) // 2, 3),
)
_EDGE_TRIPLES = _TIE_TRIPLES + (
    (16000, 16000, 48000),
    (1, 1, 1),
    (_MAX_RATE, _MAX_RATE, _LIMIT_FRAMES),
    (16000, 8000, 1),
    (8000, 16000, 1),
    (44100, 16000, 1),
    (_MAX_RATE, 1, 1),
    (1, _MAX_RATE, 1),
    (16000, 8000, 0),
    (_MAX_RATE, 1, 0),
    (1, _MAX_RATE, 0),
    (7, 11, 13),
    (16000, 16001, 999_999),
    (_MAX_RATE, _MAX_RATE - 1, 12_345),
    (1, _MAX_RATE, _LIMIT_FRAMES),
)


def _draw(rng: random.Random, limit: int) -> int:
    """Draw from 1..limit with every bit length equally likely."""
    bits = rng.randint(1, limit.bit_length())
    return rng.randint(1 << (bits - 1), min((1 << bits) - 1, limit))


def _sweep_triples() -> list[tuple[int, int, int]]:
    rng = random.Random(_SWEEP_SEED)
    triples = list(_EDGE_TRIPLES)
    for _ in range(_SWEEP_SIZE):
        source, target = _draw(rng, _MAX_RATE), _draw(rng, _MAX_RATE)
        frame_limit = min(MAX_AUDIO_FRAMES, MAX_MANIFEST_BYTE_SIZE // target)
        frames = 0 if rng.randrange(25) == 0 else _draw(rng, frame_limit)
        triples.append((source, target, frames))
    return triples


def _reference(source: int, target: int, frames: int) -> tuple[int, int, int, int]:
    """Return floor, nearest_even, ceiling and remainder from integers only."""
    numerator = frames * target
    floor, remainder = divmod(numerator, source)
    ceiling = floor + (remainder > 0)
    below, above = numerator - floor * source, ceiling * source - numerator
    if below != above:
        return floor, floor if below < above else ceiling, ceiling, remainder
    return floor, floor if floor % 2 == 0 else ceiling, ceiling, remainder


def _check_triple(source: int, target: int, frames: int) -> None:
    where = f"triple=({source}, {target}, {frames})"
    plans = {
        policy: plan_audio_resampling(source, target, frames, rounding=policy)
        for policy in RoundingPolicy
    }
    floor_plan = plans[RoundingPolicy.FLOOR]
    even_plan = plans[RoundingPolicy.NEAREST_EVEN]
    ceiling_plan = plans[RoundingPolicy.CEILING]
    floor, nearest, ceiling, remainder = _reference(source, target, frames)
    assert floor_plan.target_frames == floor, where
    assert even_plan.target_frames == nearest, where
    assert ceiling_plan.target_frames == ceiling, where
    assert floor <= nearest <= ceiling, where
    assert ceiling - floor in (0, 1), where
    assert floor_plan.duration_error_seconds <= 0, where
    assert ceiling_plan.duration_error_seconds >= 0, where
    expected = ResampleStatus.EXACT if remainder == 0 else ResampleStatus.ROUNDED
    for policy, plan in plans.items():
        at = f"{where} rounding={policy.value}"
        error_numerator = plan.target_frames * source - frames * target
        assert plan.status is expected, at
        assert plan.duration_error_seconds == error_numerator / (source * target), at
        assert abs(error_numerator) < source, at
        assert abs(plan.duration_error_seconds) < 1 / target, at
        if policy is RoundingPolicy.NEAREST_EVEN:
            assert 2 * abs(error_numerator) <= source, at
        ratio = (plan.rate_ratio_numerator, plan.rate_ratio_denominator)
        assert math.gcd(*ratio) == 1, at
        assert ratio[0] * target == ratio[1] * source, at


def test_sweep_triples_are_seeded_and_in_bounds() -> None:
    triples = _sweep_triples()
    assert triples == _sweep_triples()
    assert len(triples) == len(_EDGE_TRIPLES) + _SWEEP_SIZE
    for source, target, frames in triples:
        assert 1 <= source <= MAX_AUDIO_RATE_HZ and 1 <= target <= MAX_AUDIO_RATE_HZ
        assert 0 <= frames <= MAX_AUDIO_FRAMES
        assert frames * target <= MAX_MANIFEST_BYTE_SIZE
    for source, target, frames in _TIE_TRIPLES:
        assert 2 * (frames * target % source) == source


def test_plans_hold_rounding_and_duration_invariants(subtests) -> None:
    for triple in _sweep_triples():
        with subtests.test(triple=triple):
            _check_triple(*triple)


def test_sweep_catches_round_half_up(monkeypatch, subtests) -> None:
    monkeypatch.setattr(
        planner_module, "_nearest_even", lambda n, d: (2 * n + d) // (2 * d)
    )
    for triple in [(2, 1, 5), (32000, 16000, 5), (4, 2, 1)]:
        with subtests.test(triple=triple):
            with pytest.raises(AssertionError, match=r"triple=\("):
                _check_triple(*triple)
