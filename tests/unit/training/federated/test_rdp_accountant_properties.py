"""Property-based contract tests for the round-aware Renyi accountant.

Each invariant the accountant's privacy claim rests on has its own property:

* adding a round never lowers epsilon;
* composing the same rounds in any order gives the same report, and identical
  rounds compose to a multiple of one round's curve;
* a smaller delta never yields a smaller epsilon;
* a sampling rate of 1 matches the unsampled Gaussian bound, and sampling
  never exceeds it;
* finite inputs never yield NaN or infinity;
* a projected round over the federation budget is always refused.

The strategies draw bounded sampling rates, noise multipliers, clipping norms,
round counts, Renyi orders and delta targets. Every property runs under the
named ``openmed-rdp-accountant-contract`` profile (no deadline, no example
database) once per pinned regression seed, so a run is reproducible and needs
no network. A negative control runs the same properties against an accountant
that drops the last round and requires them to catch it.

One property, finite output across the whole parameter domain the round
constructor accepts, fails against the current accountant and is marked as a
strict expected failure; see its docstring.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, seed, settings
from hypothesis import strategies as st

from openmed.training.federated.rdp_accountant import (
    DEFAULT_RENYI_ORDERS,
    MAX_CLIPPING_NORM,
    MAX_NOISE_MULTIPLIER,
    MAX_RENYI_ORDER,
    FederatedRenyiRound,
    RdpAccountantError,
    RenyiAccountingReport,
    RenyiFederationPolicy,
    RenyiRoundDecision,
    account_federated_rounds,
    evaluate_federation_round,
    fingerprint_accounting_report,
    round_renyi_epsilon,
)

pytestmark = pytest.mark.contract

PROFILE_NAME = "openmed-rdp-accountant-contract"
settings.register_profile(
    PROFILE_NAME,
    deadline=None,
    max_examples=60,
    database=None,
    derandomize=False,
    print_blob=True,
    report_multiple_bugs=False,
    suppress_health_check=[HealthCheck.too_slow],
)
CONTRACT_PROFILE = settings.get_profile(PROFILE_NAME)

# Pinned regression seeds: each property runs once per seed.
REGRESSION_SEEDS = (2826, 3635, 5313)

# Relative slack when comparing against the reference bound, so a float
# disagreement at the exact budget boundary is not reported as a breach.
_REFERENCE_TOLERANCE = 1e-9

# --- Bounded strategies -----------------------------------------------------

SAMPLING_RATES = st.one_of(
    st.just(1.0),
    st.floats(min_value=1e-4, max_value=1.0, allow_nan=False),
)
NOISE_MULTIPLIERS = st.floats(min_value=0.5, max_value=20.0, allow_nan=False)
CLIPPING_NORMS = st.floats(min_value=1e-2, max_value=100.0, allow_nan=False)
DELTAS = st.floats(min_value=1e-12, max_value=0.5, allow_nan=False)
ORDERS = st.one_of(
    st.just(DEFAULT_RENYI_ORDERS),
    st.lists(st.integers(2, 256), min_size=1, max_size=8, unique=True).map(
        lambda values: tuple(sorted(values))
    ),
)
MAX_SCHEDULE_ROUNDS = 24


@st.composite
def _mechanics(draw: Any) -> tuple[float, float, float]:
    return (draw(SAMPLING_RATES), draw(CLIPPING_NORMS), draw(NOISE_MULTIPLIERS))


@st.composite
def schedules(
    draw: Any, *, min_size: int = 0, max_size: int = MAX_SCHEDULE_ROUNDS
) -> list[FederatedRenyiRound]:
    """Draw a schedule of rounds with unique indices and bounded mechanics."""

    mechanics = draw(st.lists(_mechanics(), min_size=min_size, max_size=max_size))
    indices = draw(
        st.lists(
            st.integers(0, 10_000),
            min_size=len(mechanics),
            max_size=len(mechanics),
            unique=True,
        )
    )
    return [
        FederatedRenyiRound(index, rate, norm, noise)
        for index, (rate, norm, noise) in zip(indices, mechanics, strict=True)
    ]


# --- Accountant under test --------------------------------------------------

AccountFn = Callable[..., RenyiAccountingReport]
GateFn = Callable[..., RenyiRoundDecision]


@dataclass(frozen=True)
class Accountant:
    """The accounting entry points a property exercises."""

    account: AccountFn
    gate: GateFn


REAL_ACCOUNTANT = Accountant(
    account=account_federated_rounds, gate=evaluate_federation_round
)


def _drop_last_account(
    rounds: Sequence[FederatedRenyiRound],
    *,
    orders: Sequence[int] = DEFAULT_RENYI_ORDERS,
    delta: float,
) -> RenyiAccountingReport:
    """Deliberately broken: forget the last round the caller listed."""

    return account_federated_rounds(list(rounds)[:-1], orders=orders, delta=delta)


def _drop_last_gate(
    policy: RenyiFederationPolicy,
    schedule: Sequence[FederatedRenyiRound],
    candidate: FederatedRenyiRound,
    *,
    target_delta: float | None = None,
) -> RenyiRoundDecision:
    delta = policy.max_delta if target_delta is None else target_delta
    report = _drop_last_account(
        [*schedule, candidate], orders=policy.orders, delta=delta
    )
    allowed = report.epsilon <= policy.max_epsilon
    return RenyiRoundDecision(
        allowed=allowed,
        reason_code="within_policy" if allowed else "epsilon_exceeded",
        report=report,
    )


DROP_LAST_ACCOUNTANT = Accountant(account=_drop_last_account, gate=_drop_last_gate)


# --- Independent reference bound --------------------------------------------


def _reference_round_epsilon(round_: FederatedRenyiRound, order: int) -> float:
    """Convexity bound for one round, written independently of the module."""

    gaussian = order / (2.0 * round_.noise_multiplier**2)
    if round_.sampling_rate == 1.0:
        return gaussian
    exponent = (order - 1) * gaussian
    q = round_.sampling_rate
    if exponent > 50.0:
        # log(1 - q + q e^x) = x + log(q + (1 - q) e^-x)
        return (exponent + math.log(q + (1.0 - q) * math.exp(-exponent))) / (order - 1)
    return math.log(1.0 - q + q * math.exp(exponent)) / (order - 1)


def _reference_epsilon(
    rounds: Sequence[FederatedRenyiRound], orders: Sequence[int], delta: float
) -> float:
    if not rounds:
        return 0.0
    return min(
        math.fsum(_reference_round_epsilon(r, order) for r in rounds)
        + math.log(1.0 / delta) / (order - 1)
        for order in orders
    )


def _next_index(schedule: Sequence[FederatedRenyiRound]) -> int:
    return max((r.round_index for r in schedule), default=-1) + 1


# --- Property checks (shared by the real run and the negative control) ------


def check_adding_a_round_never_lowers_epsilon(
    accountant: Accountant,
    *,
    schedule: list[FederatedRenyiRound],
    extra: tuple[float, float, float],
    orders: tuple[int, ...],
    delta: float,
) -> None:
    added = FederatedRenyiRound(_next_index(schedule), *extra)
    before = accountant.account(schedule, orders=orders, delta=delta)
    after = accountant.account([*schedule, added], orders=orders, delta=delta)

    assert after.epsilon >= before.epsilon
    assert all(
        later >= earlier
        for earlier, later in zip(before.epsilons, after.epsilons, strict=True)
    )


def check_composition_is_order_independent(
    accountant: Accountant,
    *,
    schedule: list[FederatedRenyiRound],
    permutation: list[int],
    orders: tuple[int, ...],
    delta: float,
) -> None:
    shuffled = [schedule[index] for index in permutation]
    first = accountant.account(schedule, orders=orders, delta=delta)
    second = accountant.account(shuffled, orders=orders, delta=delta)

    assert first == second
    assert fingerprint_accounting_report(first) == fingerprint_accounting_report(second)


def check_identical_rounds_compose_to_a_multiple(
    accountant: Accountant,
    *,
    mechanics: tuple[float, float, float],
    count: int,
    orders: tuple[int, ...],
    delta: float,
) -> None:
    rounds = [FederatedRenyiRound(index, *mechanics) for index in range(count)]
    single = accountant.account(rounds[:1], orders=orders, delta=delta)
    composed = accountant.account(rounds, orders=orders, delta=delta)
    reversed_report = accountant.account(rounds[::-1], orders=orders, delta=delta)

    assert composed == reversed_report
    for one, many in zip(single.epsilons, composed.epsilons, strict=True):
        assert math.isclose(many, count * one, rel_tol=1e-12, abs_tol=1e-300)


def check_smaller_delta_never_yields_smaller_epsilon(
    accountant: Accountant,
    *,
    schedule: list[FederatedRenyiRound],
    orders: tuple[int, ...],
    deltas: tuple[float, float],
) -> None:
    small, large = sorted(deltas)
    strict = accountant.account(schedule, orders=orders, delta=small)
    loose = accountant.account(schedule, orders=orders, delta=large)

    assert strict.epsilon >= loose.epsilon


def check_full_participation_matches_the_unsampled_bound(
    accountant: Accountant,
    *,
    noise_multipliers: list[float],
    sampled_rate: float,
    orders: tuple[int, ...],
    delta: float,
) -> None:
    rounds = [
        FederatedRenyiRound(index, 1.0, 1.0, noise)
        for index, noise in enumerate(noise_multipliers)
    ]
    report = accountant.account(rounds, orders=orders, delta=delta)
    for order, epsilon in zip(orders, report.epsilons, strict=True):
        unsampled = math.fsum(order / (2.0 * noise**2) for noise in noise_multipliers)
        assert math.isclose(epsilon, unsampled, rel_tol=1e-12)
        for round_ in rounds:
            assert math.isclose(
                round_renyi_epsilon(round_, order),
                order / (2.0 * round_.noise_multiplier**2),
                rel_tol=1e-15,
            )
            subsampled = FederatedRenyiRound(
                round_.round_index, sampled_rate, 1.0, round_.noise_multiplier
            )
            assert round_renyi_epsilon(subsampled, order) <= (
                round_renyi_epsilon(round_, order)
            )


def check_finite_inputs_yield_finite_reports(
    accountant: Accountant,
    *,
    schedule: list[FederatedRenyiRound],
    orders: tuple[int, ...],
    delta: float,
) -> None:
    report = accountant.account(schedule, orders=orders, delta=delta)

    assert math.isfinite(report.epsilon)
    assert all(math.isfinite(value) for value in report.epsilons)
    for round_ in schedule:
        for order in orders:
            assert math.isfinite(round_renyi_epsilon(round_, order))


def check_over_budget_round_is_always_refused(
    accountant: Accountant,
    *,
    schedule: list[FederatedRenyiRound],
    candidate_mechanics: tuple[float, float, float],
    orders: tuple[int, ...],
    max_delta: float,
    delta_fraction: float | None,
    budget_factor: float,
    max_rounds: int,
) -> None:
    candidate = FederatedRenyiRound(_next_index(schedule), *candidate_mechanics)
    target_delta = None if delta_fraction is None else max_delta * delta_fraction
    effective_delta = max_delta if target_delta is None else target_delta
    projected = _reference_epsilon([*schedule, candidate], orders, effective_delta)
    max_epsilon = max(projected * budget_factor, 1e-6)
    policy = RenyiFederationPolicy(
        max_epsilon=max_epsilon,
        max_delta=max_delta,
        orders=orders,
        max_rounds=max_rounds,
    )

    decision = accountant.gate(policy, schedule, candidate, target_delta=target_delta)

    if projected > max_epsilon * (1.0 + _REFERENCE_TOLERANCE):
        assert not decision.allowed
    if len(schedule) + 1 > max_rounds:
        assert not decision.allowed
    if decision.allowed:
        assert decision.report.epsilon <= policy.max_epsilon
        assert decision.report.round_count == len(schedule) + 1


# --- Strategy sets per property ---------------------------------------------


PROPERTIES: Mapping[str, tuple[Callable[..., None], dict[str, Any]]] = {
    "adding_a_round": (
        check_adding_a_round_never_lowers_epsilon,
        {
            "schedule": schedules(),
            "extra": _mechanics(),
            "orders": ORDERS,
            "delta": DELTAS,
        },
    ),
    "order_independence": (
        check_composition_is_order_independent,
        {
            "schedule": schedules(min_size=2),
            "permutation": st.permutations(list(range(MAX_SCHEDULE_ROUNDS))),
            "orders": ORDERS,
            "delta": DELTAS,
        },
    ),
    "identical_rounds": (
        check_identical_rounds_compose_to_a_multiple,
        {
            "mechanics": _mechanics(),
            "count": st.integers(1, MAX_SCHEDULE_ROUNDS),
            "orders": ORDERS,
            "delta": DELTAS,
        },
    ),
    "delta_monotonicity": (
        check_smaller_delta_never_yields_smaller_epsilon,
        {
            "schedule": schedules(),
            "orders": ORDERS,
            "deltas": st.tuples(DELTAS, DELTAS),
        },
    ),
    "full_participation": (
        check_full_participation_matches_the_unsampled_bound,
        {
            "noise_multipliers": st.lists(NOISE_MULTIPLIERS, min_size=1, max_size=8),
            "sampled_rate": st.floats(min_value=1e-4, max_value=1.0),
            "orders": ORDERS,
            "delta": DELTAS,
        },
    ),
    "finite_outputs": (
        check_finite_inputs_yield_finite_reports,
        {"schedule": schedules(), "orders": ORDERS, "delta": DELTAS},
    ),
    "over_budget_refused": (
        check_over_budget_round_is_always_refused,
        {
            "schedule": schedules(),
            "candidate_mechanics": _mechanics(),
            "orders": ORDERS,
            "max_delta": DELTAS,
            "delta_fraction": st.one_of(
                st.none(), st.floats(min_value=1e-3, max_value=1.0)
            ),
            "budget_factor": st.floats(min_value=0.5, max_value=1.5),
            "max_rounds": st.integers(1, MAX_SCHEDULE_ROUNDS + 2),
        },
    ),
}


def _permuted(check: Callable[..., None]) -> Callable[..., None]:
    """Trim a full-length permutation to the drawn schedule's length."""

    def run(accountant: Accountant, **kwargs: Any) -> None:
        size = len(kwargs["schedule"])
        kwargs["permutation"] = [i for i in kwargs["permutation"] if i < size]
        check(accountant, **kwargs)

    return run


def run_property(
    name: str, accountant: Accountant, seed_value: int, *, shrink: bool = True
) -> None:
    """Run one named property under the fixed profile and a pinned seed."""

    check, strategies = PROPERTIES[name]
    if name == "order_independence":
        check = _permuted(check)
    profile = (
        CONTRACT_PROFILE
        if shrink
        else settings(
            CONTRACT_PROFILE, phases=(Phase.explicit, Phase.reuse, Phase.generate)
        )
    )

    @seed(seed_value)
    @profile
    @given(**strategies)
    def run(**kwargs: Any) -> None:
        check(accountant, **kwargs)

    run()


# --- Property tests against the merged accountant ---------------------------


@pytest.mark.parametrize("seed_value", REGRESSION_SEEDS)
def test_adding_a_round_never_lowers_epsilon(seed_value: int) -> None:
    run_property("adding_a_round", REAL_ACCOUNTANT, seed_value)


@pytest.mark.parametrize("seed_value", REGRESSION_SEEDS)
def test_composing_rounds_is_order_independent(seed_value: int) -> None:
    run_property("order_independence", REAL_ACCOUNTANT, seed_value)


@pytest.mark.parametrize("seed_value", REGRESSION_SEEDS)
def test_identical_rounds_compose_to_a_multiple_of_one_round(seed_value: int) -> None:
    run_property("identical_rounds", REAL_ACCOUNTANT, seed_value)


@pytest.mark.parametrize("seed_value", REGRESSION_SEEDS)
def test_smaller_delta_never_yields_smaller_epsilon(seed_value: int) -> None:
    run_property("delta_monotonicity", REAL_ACCOUNTANT, seed_value)


@pytest.mark.parametrize("seed_value", REGRESSION_SEEDS)
def test_sampling_rate_of_one_matches_the_unsampled_bound(seed_value: int) -> None:
    run_property("full_participation", REAL_ACCOUNTANT, seed_value)


@pytest.mark.parametrize("seed_value", REGRESSION_SEEDS)
def test_finite_inputs_never_yield_nan_or_infinity(seed_value: int) -> None:
    run_property("finite_outputs", REAL_ACCOUNTANT, seed_value)


@pytest.mark.parametrize("seed_value", REGRESSION_SEEDS)
def test_over_budget_projected_round_is_always_refused(seed_value: int) -> None:
    run_property("over_budget_refused", REAL_ACCOUNTANT, seed_value)


# --- Pinned regression cases -------------------------------------------------


def test_regression_cases_hold_for_boundary_inputs() -> None:
    full = FederatedRenyiRound(0, 1.0, 1.0, 1.0)
    empty = account_federated_rounds([], delta=1e-5)

    assert empty.epsilon == 0.0
    assert empty.epsilons == (0.0,) * len(DEFAULT_RENYI_ORDERS)
    assert account_federated_rounds([full], delta=1e-5).epsilons == tuple(
        order / 2.0 for order in DEFAULT_RENYI_ORDERS
    )
    policy = RenyiFederationPolicy(max_epsilon=1.0, max_delta=1e-5)
    assert not evaluate_federation_round(policy, [], full).allowed
    assert not evaluate_federation_round(
        RenyiFederationPolicy(max_epsilon=1e6, max_delta=1e-5, max_rounds=1),
        [full],
        FederatedRenyiRound(1, 1.0, 1.0, 1.0),
    ).allowed


# --- Negative control ---------------------------------------------------------


def _fails(name: str, accountant: Accountant) -> bool:
    # A failing example is enough here; skip shrinking it.
    try:
        run_property(name, accountant, REGRESSION_SEEDS[0], shrink=False)
    except AssertionError:
        return True
    return False


def test_negative_control_catches_an_accountant_that_drops_the_last_round() -> None:
    caught = {name for name in PROPERTIES if _fails(name, DROP_LAST_ACCOUNTANT)}

    assert caught, "no property detected the broken accountant"
    assert {"order_independence", "full_participation", "over_budget_refused"} <= (
        caught
    )


# --- Known gap: the accepted parameter domain --------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=(AssertionError, ArithmeticError, ValueError),
    reason=(
        "finite inputs never yield NaN or infinity does not hold across the "
        "domain FederatedRenyiRound accepts: tiny noise multipliers make "
        "round_renyi_epsilon divide by zero or return inf, tiny sampling "
        "rates with large exponents raise a math domain error, and tiny "
        "sampling rates can give a negative round epsilon; owner decision"
    ),
)
@seed(REGRESSION_SEEDS[0])
@CONTRACT_PROFILE
@given(
    sampling_rate=st.floats(min_value=0.0, max_value=1.0, exclude_min=True),
    clipping_norm=st.floats(
        min_value=0.0, max_value=MAX_CLIPPING_NORM, exclude_min=True
    ),
    noise_multiplier=st.floats(
        min_value=0.0, max_value=MAX_NOISE_MULTIPLIER, exclude_min=True
    ),
    order=st.integers(2, MAX_RENYI_ORDER),
    delta=st.floats(min_value=0.0, max_value=1.0, exclude_min=True, exclude_max=True),
)
@example(
    sampling_rate=0.5, clipping_norm=1.0, noise_multiplier=1e-200, order=2, delta=1e-5
)
@example(
    sampling_rate=0.5, clipping_norm=1.0, noise_multiplier=1e-160, order=2, delta=1e-5
)
@example(
    sampling_rate=1e-17, clipping_norm=1.0, noise_multiplier=1.0, order=64, delta=1e-5
)
@example(
    sampling_rate=4.3e-17,
    clipping_norm=1.0,
    noise_multiplier=0.289,
    order=3,
    delta=1e-5,
)
def test_accepted_inputs_never_yield_nan_infinity_or_untyped_errors(
    sampling_rate: float,
    clipping_norm: float,
    noise_multiplier: float,
    order: int,
    delta: float,
) -> None:
    """Every accepted round must give a finite value or a typed refusal.

    The bounded property above holds for realistic mechanics. Across the full
    domain the round constructor accepts, ``round_renyi_epsilon`` raises
    ``ZeroDivisionError`` for a noise multiplier of ``1e-200``, returns
    ``inf`` for ``1e-160``, and raises a ``math domain error`` for a sampling
    rate of ``1e-17`` at order 64. For sampling rates below about ``1e-15``
    the cancellation in its large-exponent branch can also under-report, down
    to a negative round epsilon (``4.3e-17`` at order 3 gives about
    ``-0.066``), so the round value must also stay between zero and the
    unsampled Gaussian bound. Fixing that (tighter validation bounds or a
    typed ``RdpAccountantError``) belongs to the accountant, in its own PR.
    """

    round_ = FederatedRenyiRound(0, sampling_rate, clipping_norm, noise_multiplier)
    epsilon = round_renyi_epsilon(round_, order)
    assert math.isfinite(epsilon)
    assert 0.0 <= epsilon <= order / (2.0 * noise_multiplier**2)
    orders = tuple(sorted({2, order}))
    try:
        report = account_federated_rounds([round_], orders=orders, delta=delta)
    except RdpAccountantError:
        return
    assert math.isfinite(report.epsilon)
