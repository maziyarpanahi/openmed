"""The Renyi accountant drives the site budget, disclosure and checkpoint ports."""

from __future__ import annotations

import hashlib
import math
import pickle
import random

import pytest

from openmed.risk.differential_privacy import gaussian_scale
from openmed.training.federated import metric_disclosure as md
from openmed.training.federated.rdp_accountant import (
    DEFAULT_RENYI_ORDERS,
    FederatedRenyiRound,
    account_federated_rounds,
)
from openmed.training.federated.rdp_adapters import (
    RENYI_CHECKPOINT_MECHANISM,
    RenyiAdapterError,
    RenyiCheckpointAccountant,
    RenyiDisclosureAccountant,
    RenyiSiteAccountant,
)
from openmed.training.federated.site_budget import (
    SiteBudgetAllocator,
    SiteBudgetCeiling,
    SiteBudgetReason,
    SiteBudgetRefused,
    SiteRoundAccountant,
    derive_site_ref,
)
from openmed.training.federated_accountant_checkpoint import (
    AccountantCheckpointError,
    AccountantCompositionParameters,
    AccountantStatePort,
    CheckpointedAccountant,
    CheckpointIntegrityKey,
    InMemoryAccountantCheckpointStore,
)
from openmed.training.federated_metrics import (
    FederatedMetricKind,
    FederatedPrivacyMechanism,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

DELTA = 1e-5
SITE = derive_site_ref(b"synthetic-federation-key-0001", "synthetic-site-a")
ROUNDS = {
    index: FederatedRenyiRound(
        round_index=index,
        sampling_rate=0.1,
        clipping_norm=1.0,
        noise_multiplier=1.1,
    )
    for index in range(1, 6)
}


def _ref(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode()).hexdigest()


def _expected(indices) -> float:
    rounds = [ROUNDS[index] for index in indices]
    return account_federated_rounds(
        rounds, orders=DEFAULT_RENYI_ORDERS, delta=DELTA
    ).epsilon


# --- Site budget allocation ---------------------------------------------------


def test_site_accountant_satisfies_the_allocator_protocol() -> None:
    accountant = RenyiSiteAccountant(delta=DELTA, round_parameters=ROUNDS)

    assert isinstance(accountant, SiteRoundAccountant)
    assert accountant.epsilon_spent() == 0.0
    assert accountant.epsilon_projected([1, 2]) == _expected([1, 2])
    accountant.record_round(1)
    assert accountant.epsilon_spent() == _expected([1])
    assert accountant.epsilon_projected([2]) == _expected([1, 2])
    assert accountant.completed_rounds == (1,)


def test_allocator_reserves_the_renyi_increment_per_round() -> None:
    accountant = RenyiSiteAccountant(delta=DELTA, round_parameters=ROUNDS)
    allocator = SiteBudgetAllocator([SiteBudgetCeiling(SITE, 10.0, 1e-4)])

    first = allocator.reserve(
        round_ref=_ref("round-1"), round_index=1, participants={SITE: accountant}
    )
    second = allocator.reserve(
        round_ref=_ref("round-2"), round_index=2, participants={SITE: accountant}
    )

    # Concurrent reservations telescope to the joint Renyi projection.
    assert math.isclose(first.total_epsilon, _expected([1]))
    assert math.isclose(
        first.total_epsilon + second.total_epsilon, _expected([1, 2]), rel_tol=1e-12
    )
    allocator.commit(_ref("round-1"))
    accountant.record_round(1)
    allocator.commit(_ref("round-2"))
    accountant.record_round(2)
    assert math.isclose(
        allocator.consumed_epsilon(SITE), _expected([1, 2]), rel_tol=1e-12
    )


def test_allocator_refuses_rounds_over_the_ceiling_or_unknown() -> None:
    accountant = RenyiSiteAccountant(delta=DELTA, round_parameters=ROUNDS)
    tight = SiteBudgetAllocator([SiteBudgetCeiling(SITE, _expected([1]), 1e-4)])
    tight.reserve(
        round_ref=_ref("round-1"), round_index=1, participants={SITE: accountant}
    )

    with pytest.raises(SiteBudgetRefused) as caught:
        tight.reserve(
            round_ref=_ref("round-2"), round_index=2, participants={SITE: accountant}
        )
    assert caught.value.receipt.entries[0].reason is (
        SiteBudgetReason.EPSILON_EXCEEDS_CEILING
    )
    with pytest.raises(SiteBudgetRefused) as caught:
        tight.reserve(
            round_ref=_ref("round-9"), round_index=9, participants={SITE: accountant}
        )
    assert caught.value.receipt.entries[0].reason is SiteBudgetReason.ACCOUNTANT_FAILED


def test_an_accountant_that_forgot_a_round_is_out_of_sync() -> None:
    # Negative control: the allocator must notice a site accountant that was
    # restarted without its completed rounds.
    accountant = RenyiSiteAccountant(delta=DELTA, round_parameters=ROUNDS)
    allocator = SiteBudgetAllocator([SiteBudgetCeiling(SITE, 10.0, 1e-4)])
    allocator.reserve(
        round_ref=_ref("round-1"), round_index=1, participants={SITE: accountant}
    )
    allocator.commit(_ref("round-1"))
    accountant.record_round(1)
    forgetful = RenyiSiteAccountant(delta=DELTA, round_parameters=ROUNDS)
    restored = RenyiSiteAccountant(
        delta=DELTA, round_parameters=ROUNDS, completed_rounds=(1,)
    )

    with pytest.raises(SiteBudgetRefused) as caught:
        allocator.reserve(
            round_ref=_ref("round-2"), round_index=2, participants={SITE: forgetful}
        )
    assert caught.value.receipt.entries[0].reason is (
        SiteBudgetReason.ACCOUNTANT_OUT_OF_SYNC
    )
    receipt = allocator.reserve(
        round_ref=_ref("round-2b"), round_index=2, participants={SITE: restored}
    )
    assert math.isclose(
        receipt.total_epsilon, _expected([1, 2]) - _expected([1]), rel_tol=1e-9
    )


@pytest.mark.parametrize(
    "kwargs, code",
    [
        ({"delta": 0.0}, "invalid_delta"),
        ({"delta": True}, "invalid_delta"),
        ({"orders": (1, 2)}, "invalid_orders"),
        ({"round_parameters": {2: ROUNDS[1]}}, "invalid_round"),
        ({"round_parameters": [ROUNDS[1]]}, "invalid_round"),
        ({"completed_rounds": (7,)}, "unknown_round"),
        ({"completed_rounds": (1, 1)}, "round_already_recorded"),
    ],
)
def test_site_accountant_rejects_bad_configuration(kwargs, code) -> None:
    values = {"delta": DELTA, "round_parameters": ROUNDS, **kwargs}
    with pytest.raises(RenyiAdapterError) as caught:
        RenyiSiteAccountant(**values)
    assert caught.value.code == code
    assert pickle.loads(pickle.dumps(caught.value)).code == code


def test_projecting_a_completed_round_fails_instead_of_pricing_it_at_zero() -> None:
    accountant = RenyiSiteAccountant(
        delta=DELTA, round_parameters=ROUNDS, completed_rounds=(1,)
    )

    with pytest.raises(RenyiAdapterError) as caught:
        accountant.epsilon_projected([1])
    assert caught.value.code == "accounting_failed"
    with pytest.raises(RenyiAdapterError) as caught:
        accountant.epsilon_projected("12")  # type: ignore[arg-type]
    assert caught.value.code == "unknown_round"


# --- Metric disclosure ---------------------------------------------------------


CONTEXT = "federated_metric_disclosure"
SUBJECT = _ref("synthetic-subject")
SITES = tuple(_ref(f"synthetic-site-{index}") for index in range(4))
EVIDENCE = _ref("synthetic-clipping-evidence")


def _aggregates() -> md.InMemorySiteAggregates:
    return md.InMemorySiteAggregates(
        md.SiteMetricAggregate(
            site_digest=site,
            subject_digest=SUBJECT,
            population_digest=_ref(f"population-{site}"),
            slice_id=slice_id,
            metric_id="direct_identifier_recall",
            metric_kind=FederatedMetricKind.RATE,
            clipping_lower_bound=0.0,
            clipping_upper_bound=1.0,
            privacy_unit=md.DisclosurePrivacyUnit.PATIENT,
            contributor_count=40,
            aggregate_value=0.5,
            clipping_evidence_digest=EVIDENCE,
        )
        for site in SITES
        for slice_id in ("all", "lang.de", "lang.fr")
    )


def _query(
    slice_id: str = "all",
    mechanism: FederatedPrivacyMechanism = FederatedPrivacyMechanism.GAUSSIAN,
    epsilon: float = 0.5,
    delta: float = 1e-6,
) -> md.MetricDisclosureQuery:
    return md.MetricDisclosureQuery(
        subject_digest=SUBJECT,
        metric_id="direct_identifier_recall",
        metric_kind=FederatedMetricKind.RATE,
        clipping_lower_bound=0.0,
        clipping_upper_bound=1.0,
        slice_id=slice_id,
        site_digests=SITES[:3],
        privacy_mechanism=mechanism,
        epsilon=epsilon,
        delta=delta,
    )


def _service(accountant, store, **kwargs) -> md.FederatedMetricDisclosureService:
    return md.FederatedMetricDisclosureService(
        policy=md.MetricDisclosurePolicy(
            privacy_unit=md.DisclosurePrivacyUnit.PATIENT,
            allowed_mechanisms=frozenset(
                {FederatedPrivacyMechanism.GAUSSIAN, FederatedPrivacyMechanism.LAPLACE}
            ),
        ),
        aggregates=_aggregates(),
        store=store,
        accountant=accountant,
        noise_source=random.Random(3),
        **kwargs,
    )


def _gaussian_epsilon(charges, delta: float = DELTA) -> float:
    rounds = [
        FederatedRenyiRound(
            round_index=index,
            sampling_rate=1.0,
            clipping_norm=1.0,
            noise_multiplier=gaussian_scale(1.0, epsilon, release_delta),
        )
        for index, (epsilon, release_delta) in enumerate(charges)
    ]
    return account_federated_rounds(rounds, delta=delta).epsilon


def test_release_multiplier_does_not_depend_on_the_sensitivity() -> None:
    unit = gaussian_scale(1.0, 0.5, 1e-6)
    for sensitivity in (0.025, 1.0, 37.5):
        assert math.isclose(
            gaussian_scale(sensitivity, 0.5, 1e-6) / sensitivity, unit, rel_tol=1e-14
        )


def test_disclosure_spend_is_the_renyi_composition_of_the_releases() -> None:
    accountant = RenyiDisclosureAccountant(
        context=CONTEXT, max_epsilon=50.0, delta=DELTA
    )
    charges = [(0.5, 1e-6)] * 20
    for epsilon, delta in charges:
        accountant.record_release(CONTEXT, epsilon, delta)

    entry = accountant.render_counts_only()["contexts"][CONTEXT]
    assert entry["release_count"] == 20
    assert math.isclose(
        entry["spent_epsilon"], _gaussian_epsilon(charges), rel_tol=1e-6
    )
    assert entry["spent_epsilon"] >= _gaussian_epsilon(charges)
    # Composition is far below the basic sum of 10 at a delta of 2e-5.
    assert entry["spent_epsilon"] < 0.5 * 20
    assert entry["spent_delta"] == DELTA
    assert entry["charges_digest"] == md.disclosure_charges_digest(charges)


def test_disclosure_adapter_refuses_laplace_and_exhaustion() -> None:
    accountant = RenyiDisclosureAccountant(
        context=CONTEXT, max_epsilon=1.0, delta=DELTA
    )

    laplace = accountant.check(CONTEXT, 0.5, 0.0)
    assert not laplace.allowed and laplace.reason == "mechanism_unsupported"
    with pytest.raises(RenyiAdapterError) as caught:
        accountant.record_release(CONTEXT, 0.5, 0.0)
    assert caught.value.code == "mechanism_unsupported"
    big = accountant.check(CONTEXT, 50.0, 0.5)
    assert big.allowed is False and big.reason == "budget_exceeded"
    with pytest.raises(RenyiAdapterError) as caught:
        accountant.check("another-context", 0.5, 1e-6)
    assert caught.value.code == "unknown_context"
    entry = accountant.render_counts_only()["contexts"][CONTEXT]
    assert entry["release_count"] == 0
    assert entry["rejected_count"] == 1


def test_disclosure_service_releases_and_restarts_with_the_renyi_adapter() -> None:
    store = md.InMemoryMetricDisclosureStore()
    accountant = RenyiDisclosureAccountant(
        context=CONTEXT, max_epsilon=5.0, delta=DELTA
    )
    service = _service(accountant, store)
    assert service.failure_code is None
    assert service.disclose(_query("all")).approved
    assert service.disclose(_query("lang.de", epsilon=0.25)).approved
    laplace = service.disclose(
        _query("lang.fr", mechanism=FederatedPrivacyMechanism.LAPLACE, delta=0.0)
    )
    assert laplace.reason_code is md.MetricDisclosureReason.PRIVACY_BUDGET_EXHAUSTED
    head = service.head_digest

    restored = RenyiDisclosureAccountant(
        context=CONTEXT,
        max_epsilon=5.0,
        delta=DELTA,
        charges=[(0.5, 1e-6), (0.25, 1e-6)],
    )
    restarted = _service(restored, store, expected_head_digest=head)
    assert restarted.failure_code is None
    assert restarted.disclose(_query("lang.fr")).approved

    fresh = RenyiDisclosureAccountant(context=CONTEXT, max_epsilon=5.0, delta=DELTA)
    assert _service(fresh, store).failure_code == "accountant_state_mismatch"


def test_disclosure_adapter_rejects_bad_configuration() -> None:
    for kwargs, code in (
        ({"max_epsilon": 0.0}, "invalid_budget"),
        ({"max_epsilon": math.inf}, "invalid_budget"),
        ({"delta": 1.0}, "invalid_delta"),
        ({"context": ""}, "unknown_context"),
        ({"charges": [(0.5, 0.0)]}, "mechanism_unsupported"),
        ({"charges": [[0.5, 1e-6]]}, "invalid_release"),
        ({"charges": [(math.nan, 1e-6)]}, "invalid_release"),
    ):
        values = {"context": CONTEXT, "max_epsilon": 1.0, "delta": DELTA, **kwargs}
        with pytest.raises(RenyiAdapterError) as caught:
            RenyiDisclosureAccountant(**values)
        assert caught.value.code == code


# --- Durable accountant checkpoints --------------------------------------------


KEY = CheckpointIntegrityKey(key_id="synthetic-key-1", secret=b"k" * 32)
MECHANISM_PARAMETERS = {
    "sampling_rate": 0.05,
    "clipping_norm": 1.0,
    "noise_multiplier": 1.2,
}


def _parameters(composition: str = "rdp") -> AccountantCompositionParameters:
    return AccountantCompositionParameters(
        composition=composition, delta=DELTA, max_epsilon=8.0, orders=(2, 4, 8, 16, 32)
    )


def test_checkpoint_accountant_composes_reserved_rounds() -> None:
    accountant = RenyiCheckpointAccountant()
    assert isinstance(accountant, AccountantStatePort)
    store = InMemoryAccountantCheckpointStore()
    session = CheckpointedAccountant.genesis(
        store=store,
        accountant=accountant,
        parameters=_parameters(),
        integrity_key=KEY,
        genesis_id="synthetic-genesis",
    )
    for index in range(3):
        session.begin_round(
            _ref(f"round-{index}"),
            mechanism=RENYI_CHECKPOINT_MECHANISM,
            parameters=MECHANISM_PARAMETERS,
        )
        session.commit_round(_ref(f"round-{index}"))

    expected = account_federated_rounds(
        [
            FederatedRenyiRound(round_index=index, **MECHANISM_PARAMETERS)
            for index in range(3)
        ],
        orders=(2, 4, 8, 16, 32),
        delta=DELTA,
    ).epsilon
    assert session.charged_epsilon == expected
    assert session.committed_epsilon == expected
    restored = CheckpointedAccountant.restore(
        store=store,
        accountant=RenyiCheckpointAccountant(),
        parameters=_parameters(),
        integrity_key=KEY,
        witness=session.receipt,
    )
    assert restored.charged_epsilon == expected


def test_checkpoint_accountant_refuses_other_compositions_and_mechanisms() -> None:
    accountant = RenyiCheckpointAccountant()
    basic = CheckpointedAccountant.genesis(
        store=InMemoryAccountantCheckpointStore(),
        accountant=accountant,
        parameters=_parameters("basic"),
        integrity_key=KEY,
        genesis_id="synthetic-genesis",
    )
    with pytest.raises(AccountantCheckpointError) as caught:
        basic.begin_round(
            _ref("round-0"),
            mechanism=RENYI_CHECKPOINT_MECHANISM,
            parameters=MECHANISM_PARAMETERS,
        )
    assert caught.value.code == "accountant_failure"
    assert basic.uncertain_rounds == 0

    session = CheckpointedAccountant.genesis(
        store=InMemoryAccountantCheckpointStore(),
        accountant=accountant,
        parameters=_parameters(),
        integrity_key=KEY,
        genesis_id="synthetic-genesis",
    )
    for mechanism, parameters in (
        ("laplace", MECHANISM_PARAMETERS),
        (RENYI_CHECKPOINT_MECHANISM, {"sampling_rate": 0.05, "noise_multiplier": 1.2}),
        (RENYI_CHECKPOINT_MECHANISM, {**MECHANISM_PARAMETERS, "sampling_rate": 2.0}),
    ):
        with pytest.raises(AccountantCheckpointError) as caught:
            session.begin_round(
                _ref("round-0"), mechanism=mechanism, parameters=parameters
            )
        assert caught.value.code == "accountant_failure"
    assert session.uncertain_rounds == 0
