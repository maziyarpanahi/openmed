"""Finite-output tests for the Renyi accountant across its accepted domain."""

from __future__ import annotations

import math
import sys

import pytest

from openmed.training.federated.rdp_accountant import (
    MAX_ACCOUNTED_ROUNDS,
    MAX_NOISE_MULTIPLIER,
    MAX_RENYI_ORDER,
    MIN_NOISE_MULTIPLIER,
    FederatedRenyiRound,
    RdpAccountantError,
    RenyiFederationPolicy,
    account_federated_rounds,
    evaluate_federation_round,
    round_renyi_epsilon,
)

SAMPLING_RATES = (5e-324, 1e-300, 1e-17, 1e-9, 0.01, 0.5, 1.0 - 1e-16, 1.0)
NOISE_MULTIPLIERS = (MIN_NOISE_MULTIPLIER, 1e-3, 0.5, 1.0, 1e3, MAX_NOISE_MULTIPLIER)
ORDERS = (2, 3, 64, MAX_RENYI_ORDER)


def _gaussian(order: int, noise_multiplier: float) -> float:
    return order / (2.0 * noise_multiplier * noise_multiplier)


@pytest.mark.parametrize("noise_multiplier", [1e-200, 1e-160, 1e-7, 0.0])
def test_noise_multipliers_below_the_floor_are_refused(
    noise_multiplier: float,
) -> None:
    with pytest.raises(RdpAccountantError) as caught:
        FederatedRenyiRound(0, 0.5, 1.0, noise_multiplier)

    assert caught.value.category == "noise_multiplier_invalid"
    assert repr(noise_multiplier) not in str(caught.value)


def test_the_floor_keeps_every_composed_curve_finite() -> None:
    largest_round = _gaussian(MAX_RENYI_ORDER, MIN_NOISE_MULTIPLIER)

    assert largest_round * MAX_ACCOUNTED_ROUNDS < sys.float_info.max / 1e100


@pytest.mark.parametrize("sampling_rate", SAMPLING_RATES)
@pytest.mark.parametrize("noise_multiplier", NOISE_MULTIPLIERS)
@pytest.mark.parametrize("order", ORDERS)
def test_round_epsilon_is_finite_and_within_the_gaussian_bound(
    sampling_rate: float, noise_multiplier: float, order: int
) -> None:
    round_ = FederatedRenyiRound(0, sampling_rate, 1.0, noise_multiplier)
    value = round_renyi_epsilon(round_, order)
    gaussian = _gaussian(order, noise_multiplier)

    assert math.isfinite(value)
    assert 0.0 <= value <= gaussian

    report = account_federated_rounds(
        [round_], orders=tuple(sorted({2, order})), delta=5e-324
    )
    assert math.isfinite(report.epsilon)
    assert all(math.isfinite(entry) for entry in report.epsilons)


def test_tiny_sampling_rate_at_a_large_order_matches_the_closed_form() -> None:
    # Former math domain error: 1 - q rounded to 1 and log1p(-1) was taken.
    round_ = FederatedRenyiRound(0, 1e-17, 1.0, 1.0)
    value = round_renyi_epsilon(round_, 64)

    assert value == pytest.approx(32.0 + math.log(1e-17) / 63, rel=1e-12)


@pytest.mark.parametrize("sampling_rate", [0.01, 0.1, 0.25, 0.5, 0.9])
@pytest.mark.parametrize("noise_multiplier", [0.5, 0.8, 1.0, 2.0])
@pytest.mark.parametrize("order", [2, 4, 8, 16, 32, 64])
def test_stable_form_agrees_with_the_documented_bound(
    sampling_rate: float, noise_multiplier: float, order: int
) -> None:
    gaussian = _gaussian(order, noise_multiplier)
    exponent = (order - 1) * gaussian
    documented = (
        math.log(1.0 - sampling_rate + sampling_rate * math.exp(exponent)) / (order - 1)
        if exponent < 700
        else gaussian + math.log(sampling_rate) / (order - 1)
    )
    round_ = FederatedRenyiRound(0, sampling_rate, 1.0, noise_multiplier)

    assert round_renyi_epsilon(round_, order) == pytest.approx(documented, rel=1e-9)


def test_long_schedule_at_the_floor_stays_finite() -> None:
    rounds = [
        FederatedRenyiRound(index, 1.0, 1.0, MIN_NOISE_MULTIPLIER)
        for index in range(2_000)
    ]

    report = account_federated_rounds(rounds, orders=(2, MAX_RENYI_ORDER), delta=5e-324)

    assert math.isfinite(report.epsilon)
    assert report.epsilon > 1e12


def test_gate_refuses_instead_of_raising_for_a_huge_epsilon() -> None:
    policy = RenyiFederationPolicy(max_epsilon=10.0, max_delta=1e-5)
    candidate = FederatedRenyiRound(0, 1.0, 1.0, MIN_NOISE_MULTIPLIER)

    decision = evaluate_federation_round(policy, [], candidate)

    assert decision.allowed is False
    assert decision.reason_code == "epsilon_exceeded"
    assert math.isfinite(decision.report.epsilon)
