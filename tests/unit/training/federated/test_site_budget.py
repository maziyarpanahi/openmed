"""Tests for site-scoped privacy-budget allocation."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import socket
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from openmed.risk.budget_migration import verify_budget_migration
from openmed.training.federated.site_budget import (
    SITE_BUDGET_COMPOSITION,
    SiteBudgetAllocator,
    SiteBudgetCeiling,
    SiteBudgetError,
    SiteBudgetEvent,
    SiteBudgetReason,
    SiteBudgetReceipt,
    SiteBudgetRefusalCode,
    SiteBudgetRefused,
    SiteRoundAccountant,
    derive_site_ref,
    verify_receipt_chain,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

_MARKERS = tuple(case.marker for case in FORBIDDEN_FIELD_CASES if case.marker)
_KEY = b"synthetic-federation-key-0001"
SITE_A = derive_site_ref(_KEY, "synthetic-site-a")
SITE_B = derive_site_ref(_KEY, "synthetic-site-b")
SITE_C = derive_site_ref(_KEY, "synthetic-site-c")


def _round_ref(index: int, label: str = "round") -> str:
    return "sha256:" + hashlib.sha256(f"{label}-{index}".encode()).hexdigest()


@dataclass
class _SqrtAccountant:
    """Concave composition double: epsilon grows with the root of rounds."""

    scale: float = 1.0
    delta: float = 1e-6
    completed: set[int] = field(default_factory=set)

    def epsilon_spent(self) -> float:
        return self.scale * math.sqrt(len(self.completed))

    def epsilon_projected(self, round_indices: Sequence[int]) -> float:
        return self.scale * math.sqrt(len(self.completed | set(round_indices)))


@dataclass
class _AdditiveAccountant:
    """Basic-composition double: every round adds the same epsilon."""

    per_round: float = 1.0
    delta: float = 1e-6
    completed: set[int] = field(default_factory=set)

    def epsilon_spent(self) -> float:
        return self.per_round * len(self.completed)

    def epsilon_projected(self, round_indices: Sequence[int]) -> float:
        return self.per_round * len(self.completed | set(round_indices))


@dataclass
class _ScriptedAccountant:
    spent: float = 0.0
    projected: float = 1.0
    delta: float = 1e-6

    def epsilon_spent(self) -> float:
        return self.spent

    def epsilon_projected(self, round_indices: Sequence[int]) -> float:
        return self.projected


class _FailingAccountant:
    delta = 1e-6

    def epsilon_spent(self) -> float:
        raise RuntimeError("placeholder free-form message")

    def epsilon_projected(self, round_indices: Sequence[int]) -> float:
        raise RuntimeError("placeholder free-form message")


def _allocator(epsilon: float = 2.0, **kwargs) -> SiteBudgetAllocator:
    return SiteBudgetAllocator(
        [
            SiteBudgetCeiling(SITE_A, epsilon=epsilon, delta=1e-5, **kwargs),
            SiteBudgetCeiling(SITE_B, epsilon=epsilon, delta=1e-5, **kwargs),
        ]
    )


def _refusal(allocator: SiteBudgetAllocator, **kwargs) -> SiteBudgetReceipt:
    with pytest.raises(SiteBudgetRefused) as caught:
        allocator.reserve(**kwargs)
    return caught.value.receipt


def test_accountant_doubles_satisfy_the_protocol() -> None:
    for accountant in (_SqrtAccountant(), _AdditiveAccountant(), _ScriptedAccountant()):
        assert isinstance(accountant, SiteRoundAccountant)


def test_reservation_holds_budget_until_commit() -> None:
    allocator = _allocator()
    a, b = _SqrtAccountant(), _SqrtAccountant(scale=0.5)

    receipt = allocator.reserve(
        round_ref=_round_ref(1), round_index=1, participants={SITE_A: a, SITE_B: b}
    )

    assert receipt.event is SiteBudgetEvent.RESERVED
    assert [entry.site_ref for entry in receipt.entries] == sorted((SITE_A, SITE_B))
    amounts = {entry.site_ref: entry.epsilon for entry in receipt.entries}
    assert amounts == {SITE_A: 1.0, SITE_B: 0.5}
    assert allocator.reserved_epsilon(SITE_A) == 1.0
    assert allocator.consumed_epsilon(SITE_A) == 0.0
    assert allocator.remaining_epsilon(SITE_A) == 1.0
    assert allocator.pending_rounds() == (_round_ref(1),)

    committed = allocator.commit(_round_ref(1))
    assert committed.event is SiteBudgetEvent.COMMITTED
    assert {entry.reason for entry in committed.entries} == {SiteBudgetReason.CONSUMED}
    assert allocator.consumed_epsilon(SITE_A) == 1.0
    assert allocator.reserved_epsilon(SITE_A) == 0.0
    assert allocator.pending_rounds() == ()


def test_sequential_reservations_follow_the_accountant_composition() -> None:
    allocator = _allocator(epsilon=1.9)
    accountant = _SqrtAccountant()

    for index in (1, 2, 3):
        allocator.reserve(
            round_ref=_round_ref(index),
            round_index=index,
            participants={SITE_A: accountant},
        )
        allocator.commit(_round_ref(index))
        accountant.completed.add(index)

    assert allocator.consumed_epsilon(SITE_A) == pytest.approx(math.sqrt(3))
    receipt = _refusal(
        allocator,
        round_ref=_round_ref(5),
        round_index=5,
        participants={SITE_A: accountant},
    )
    assert receipt.entries[0].reason is SiteBudgetReason.EPSILON_EXCEEDS_CEILING


def test_concurrent_rounds_are_projected_jointly_and_cannot_double_spend() -> None:
    allocator = _allocator(epsilon=1.3)
    accountant = _SqrtAccountant()

    allocator.reserve(
        round_ref=_round_ref(1), round_index=1, participants={SITE_A: accountant}
    )
    receipt = _refusal(
        allocator,
        round_ref=_round_ref(2),
        round_index=2,
        participants={SITE_A: accountant},
    )

    assert receipt.event is SiteBudgetEvent.REFUSED
    assert receipt.entries[0].reason is SiteBudgetReason.EPSILON_EXCEEDS_CEILING
    assert allocator.reserved_epsilon(SITE_A) == 1.0

    roomy = _allocator(epsilon=1.5)
    roomy.reserve(
        round_ref=_round_ref(1), round_index=1, participants={SITE_A: accountant}
    )
    second = roomy.reserve(
        round_ref=_round_ref(2), round_index=2, participants={SITE_A: accountant}
    )
    assert second.entries[0].epsilon == pytest.approx(math.sqrt(2) - 1.0)
    assert roomy.reserved_epsilon(SITE_A) == pytest.approx(math.sqrt(2))


def test_threads_reserving_one_site_never_exceed_its_ceiling() -> None:
    allocator = _allocator(epsilon=3.0)
    accountant = _AdditiveAccountant()
    outcomes: list[str] = []
    lock = threading.Lock()
    start = threading.Barrier(8)

    def worker(index: int) -> None:
        start.wait()
        try:
            allocator.reserve(
                round_ref=_round_ref(index),
                round_index=index,
                participants={SITE_A: accountant},
            )
            result = "reserved"
        except SiteBudgetRefused:
            result = "refused"
        with lock:
            outcomes.append(result)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["refused"] * 5 + ["reserved"] * 3
    assert allocator.reserved_epsilon(SITE_A) == 3.0
    assert allocator.remaining_epsilon(SITE_A) == 0.0


def test_refusal_is_all_or_nothing_across_sites() -> None:
    allocator = _allocator(epsilon=2.0)
    a = _AdditiveAccountant(per_round=1.0)
    b = _AdditiveAccountant(per_round=5.0)

    receipt = _refusal(
        allocator,
        round_ref=_round_ref(1),
        round_index=1,
        participants={SITE_A: a, SITE_B: b},
    )

    assert receipt.refusal_code is SiteBudgetRefusalCode.SITE_REFUSED
    reasons = {entry.site_ref: entry.reason for entry in receipt.entries}
    assert reasons == {
        SITE_A: SiteBudgetReason.NOT_CHARGED,
        SITE_B: SiteBudgetReason.EPSILON_EXCEEDS_CEILING,
    }
    assert all(entry.epsilon == 0.0 for entry in receipt.entries)
    assert allocator.reserved_epsilon(SITE_A) == 0.0
    assert allocator.pending_rounds() == ()
    assert allocator.receipts[-1] == receipt
    retry = allocator.reserve(
        round_ref=_round_ref(1), round_index=1, participants={SITE_A: a}
    )
    assert retry.event is SiteBudgetEvent.RESERVED


def test_duplicate_round_and_round_index_reuse_are_refused() -> None:
    allocator = _allocator()
    accountant = _AdditiveAccountant(per_round=0.5)
    allocator.reserve(
        round_ref=_round_ref(1), round_index=1, participants={SITE_A: accountant}
    )

    pending = _refusal(
        allocator,
        round_ref=_round_ref(1),
        round_index=1,
        participants={SITE_B: accountant},
    )
    reused = _refusal(
        allocator,
        round_ref=_round_ref(1, "other"),
        round_index=1,
        participants={SITE_A: accountant},
    )
    allocator.commit(_round_ref(1))
    settled = _refusal(
        allocator,
        round_ref=_round_ref(1),
        round_index=1,
        participants={SITE_A: accountant},
    )

    assert pending.refusal_code is SiteBudgetRefusalCode.DUPLICATE_ROUND
    assert reused.entries[0].reason is SiteBudgetReason.ROUND_INDEX_REUSED
    assert settled.refusal_code is SiteBudgetRefusalCode.DUPLICATE_ROUND


def test_charged_round_index_cannot_be_reserved_again() -> None:
    allocator = _allocator()
    accountant = _AdditiveAccountant(per_round=0.5)

    allocator.reserve(
        round_ref=_round_ref(1), round_index=1, participants={SITE_A: accountant}
    )
    allocator.commit(_round_ref(1))
    accountant.completed.add(1)
    # The accountant composes rounds by index, so it would price a re-run of
    # round 1 at zero; the allocator refuses the index instead.
    rerun = _refusal(
        allocator,
        round_ref=_round_ref(1, "rerun"),
        round_index=1,
        participants={SITE_A: accountant},
    )
    assert rerun.entries[0].reason is SiteBudgetReason.ROUND_INDEX_REUSED

    allocator.reserve(
        round_ref=_round_ref(2), round_index=2, participants={SITE_A: accountant}
    )
    allocator.release(_round_ref(2))
    retried = allocator.reserve(
        round_ref=_round_ref(2, "retry"),
        round_index=2,
        participants={SITE_A: accountant},
    )
    assert retried.entries[0].epsilon == pytest.approx(0.5)


def test_unknown_sites_expired_ceilings_and_empty_rounds_are_refused() -> None:
    allocator = _allocator(valid_until_round=10)
    accountant = _AdditiveAccountant(per_round=0.1)

    unknown = _refusal(
        allocator,
        round_ref=_round_ref(1),
        round_index=1,
        participants={SITE_C: accountant},
    )
    expired = _refusal(
        allocator,
        round_ref=_round_ref(11),
        round_index=11,
        participants={SITE_A: accountant},
    )
    empty = _refusal(allocator, round_ref=_round_ref(2), round_index=2, participants={})

    assert unknown.entries[0].reason is SiteBudgetReason.UNKNOWN_SITE
    assert expired.entries[0].reason is SiteBudgetReason.CEILING_EXPIRED
    assert empty.refusal_code is SiteBudgetRefusalCode.NO_PARTICIPANTS
    assert (
        allocator.reserve(
            round_ref=_round_ref(10), round_index=10, participants={SITE_A: accountant}
        ).event
        is SiteBudgetEvent.RESERVED
    )


@pytest.mark.parametrize(
    ("accountant", "reason"),
    [
        (_FailingAccountant(), SiteBudgetReason.ACCOUNTANT_FAILED),
        (_ScriptedAccountant(projected=math.nan), SiteBudgetReason.ACCOUNTANT_INVALID),
        (_ScriptedAccountant(projected=math.inf), SiteBudgetReason.ACCOUNTANT_INVALID),
        (_ScriptedAccountant(spent=-1.0), SiteBudgetReason.ACCOUNTANT_INVALID),
        (_ScriptedAccountant(delta=math.nan), SiteBudgetReason.ACCOUNTANT_INVALID),
        (
            _ScriptedAccountant(spent=1.0, projected=0.5),
            SiteBudgetReason.ACCOUNTANT_NON_MONOTONIC,
        ),
        (_ScriptedAccountant(delta=1e-3), SiteBudgetReason.DELTA_EXCEEDS_CEILING),
    ],
)
def test_misbehaving_accountants_fail_closed(
    accountant: object, reason: SiteBudgetReason
) -> None:
    allocator = _allocator()

    receipt = _refusal(
        allocator,
        round_ref=_round_ref(1),
        round_index=1,
        participants={SITE_A: accountant},
    )

    assert receipt.entries[0].reason is reason
    assert "placeholder" not in receipt.to_json()


def test_accountant_that_forgot_a_charged_round_is_out_of_sync() -> None:
    allocator = _allocator(epsilon=5.0)
    accountant = _AdditiveAccountant()
    allocator.reserve(
        round_ref=_round_ref(1), round_index=1, participants={SITE_A: accountant}
    )
    allocator.commit(_round_ref(1))

    receipt = _refusal(
        allocator,
        round_ref=_round_ref(2),
        round_index=2,
        participants={SITE_A: accountant},
    )

    assert receipt.entries[0].reason is SiteBudgetReason.ACCOUNTANT_OUT_OF_SYNC
    accountant.completed.add(1)
    assert allocator.reserve(
        round_ref=_round_ref(2), round_index=2, participants={SITE_A: accountant}
    ).entries[0].epsilon == pytest.approx(1.0)


def test_spend_outside_the_ledger_raises_the_baseline() -> None:
    allocator = _allocator(epsilon=3.0)
    accountant = _AdditiveAccountant(completed={1, 2})

    receipt = allocator.reserve(
        round_ref=_round_ref(3), round_index=3, participants={SITE_A: accountant}
    )

    assert receipt.entries[0].epsilon == pytest.approx(1.0)
    assert allocator.consumed_epsilon(SITE_A) == pytest.approx(2.0)
    assert allocator.remaining_epsilon(SITE_A) == pytest.approx(0.0)


def test_release_returns_and_expiry_charges_in_full() -> None:
    allocator = _allocator(epsilon=3.0)
    accountant = _AdditiveAccountant()
    allocator.reserve(
        round_ref=_round_ref(1), round_index=1, participants={SITE_A: accountant}
    )
    allocator.reserve(
        round_ref=_round_ref(2),
        round_index=2,
        participants={SITE_A: accountant},
        expires_after_round=4,
    )

    released = allocator.release(_round_ref(1))
    assert released.event is SiteBudgetEvent.RELEASED
    assert released.entries[0].reason is SiteBudgetReason.RETURNED
    assert allocator.reserved_epsilon(SITE_A) == pytest.approx(1.0)

    assert allocator.expire(4) == ()
    lapsed = allocator.expire(5)
    assert [receipt.event for receipt in lapsed] == [SiteBudgetEvent.EXPIRED]
    assert lapsed[0].entries[0].reason is SiteBudgetReason.CHARGED_ON_EXPIRY
    assert allocator.consumed_epsilon(SITE_A) == pytest.approx(1.0)
    assert allocator.reserved_epsilon(SITE_A) == 0.0

    with pytest.raises(SiteBudgetError) as caught:
        allocator.commit(_round_ref(2))
    assert caught.value.code == "round_not_pending"
    with pytest.raises(SiteBudgetError):
        allocator.reserve(
            round_ref=_round_ref(9),
            round_index=9,
            participants={SITE_A: accountant},
            expires_after_round=8,
        )


def test_receipts_form_a_verifiable_hash_chain() -> None:
    allocator = _allocator()
    accountant = _AdditiveAccountant(per_round=0.5)
    allocator.reserve(
        round_ref=_round_ref(1), round_index=1, participants={SITE_A: accountant}
    )
    allocator.commit(_round_ref(1))
    _refusal(
        allocator,
        round_ref=_round_ref(1),
        round_index=1,
        participants={SITE_A: accountant},
    )
    receipts = allocator.receipts

    assert verify_receipt_chain(receipts) == receipts[-1].digest
    stored = [json.loads(receipt.to_json()) for receipt in receipts]
    restored = [SiteBudgetReceipt.from_dict(item) for item in stored]
    assert tuple(restored) == receipts

    edited = copy.deepcopy(stored[0])
    edited["entries"][0]["epsilon"] = 0.0
    with pytest.raises(SiteBudgetError) as caught:
        SiteBudgetReceipt.from_dict(edited)
    assert caught.value.code == "receipt_digest_mismatch"
    with pytest.raises(SiteBudgetError) as caught:
        verify_receipt_chain(list(reversed(receipts)))
    assert caught.value.code == "invalid_chain"
    with pytest.raises(SiteBudgetError):
        verify_receipt_chain(receipts[1:])


def test_operations_are_deterministic() -> None:
    def run() -> list[str]:
        allocator = _allocator()
        a, b = _SqrtAccountant(), _AdditiveAccountant(per_round=0.25)
        allocator.reserve(
            round_ref=_round_ref(1), round_index=1, participants={SITE_B: b, SITE_A: a}
        )
        allocator.commit(_round_ref(1))
        return [receipt.to_json() for receipt in allocator.receipts]

    assert run() == run()


def test_snapshots_reuse_the_budget_migration_verifier() -> None:
    allocator = _allocator(epsilon=3.0)
    accountant = _AdditiveAccountant()
    before = allocator.to_budget_snapshot()
    allocator.reserve(
        round_ref=_round_ref(1), round_index=1, participants={SITE_A: accountant}
    )
    pending = allocator.to_budget_snapshot()
    allocator.commit(_round_ref(1))
    after = allocator.to_budget_snapshot()

    assert pending == before
    entry = {item.release_id: item for item in after.entries}[SITE_A]
    assert entry.spent_epsilon == 1.0
    assert entry.max_epsilon == 3.0
    assert entry.spent_delta == 1e-6
    assert entry.composition == SITE_BUDGET_COMPOSITION
    assert verify_budget_migration(before, after).passed
    assert not verify_budget_migration(after, before).passed

    widened = SiteBudgetAllocator(
        [
            SiteBudgetCeiling(SITE_A, epsilon=9.0, delta=1e-5),
            SiteBudgetCeiling(SITE_B, epsilon=3.0, delta=1e-5),
        ]
    ).to_budget_snapshot()
    assert not verify_budget_migration(after, widened).passed


def test_site_refs_are_keyed_and_opaque() -> None:
    assert SITE_A.startswith("sha256:")
    assert SITE_A == derive_site_ref(_KEY, "synthetic-site-a")
    assert SITE_A != derive_site_ref(b"another-federation-key", "synthetic-site-a")
    for key, label in ((b"short", "x"), (_KEY, ""), ("text-key-0123456789", "x")):
        with pytest.raises(SiteBudgetError):
            derive_site_ref(key, label)  # type: ignore[arg-type]


def test_receipts_and_errors_stay_value_free() -> None:
    allocator = _allocator()
    allocator.reserve(
        round_ref=_round_ref(1),
        round_index=1,
        participants={SITE_A: _AdditiveAccountant(per_round=0.5)},
    )
    payload = json.dumps([receipt.to_dict() for receipt in allocator.receipts])

    assert "synthetic-site-a" not in payload
    for case in FORBIDDEN_FIELD_CASES:
        assert f'"{case.field}"' not in payload

    for marker in _MARKERS:
        attempts = [
            lambda: SiteBudgetCeiling(marker, epsilon=1.0, delta=1e-5),
            lambda: SiteBudgetCeiling(SITE_A, epsilon=marker, delta=1e-5),
            lambda: allocator.reserve(round_ref=marker, round_index=1, participants={}),
            lambda: allocator.reserve(
                round_ref=_round_ref(3),
                round_index=3,
                participants={marker: _AdditiveAccountant()},
            ),
            lambda: allocator.commit(marker),
            lambda: allocator.remaining_epsilon(marker),
        ]
        for attempt in attempts:
            with pytest.raises(SiteBudgetError) as caught:
                attempt()
            assert marker not in str(caught.value)


def test_invalid_ceilings_and_allocators_are_refused() -> None:
    with pytest.raises(SiteBudgetError) as caught:
        SiteBudgetCeiling(SITE_A, epsilon=-1.0, delta=1e-5)
    assert caught.value.code == "invalid_ceiling"
    with pytest.raises(SiteBudgetError):
        SiteBudgetCeiling(SITE_A, epsilon=1.0, delta=1.0)
    with pytest.raises(SiteBudgetError) as caught:
        SiteBudgetAllocator([])
    assert caught.value.code == "no_ceilings"
    with pytest.raises(SiteBudgetError) as caught:
        SiteBudgetAllocator(
            [
                SiteBudgetCeiling(SITE_A, epsilon=1.0, delta=1e-5),
                SiteBudgetCeiling(SITE_A, epsilon=2.0, delta=1e-5),
            ]
        )
    assert caught.value.code == "duplicate_site"
    ceiling = SiteBudgetCeiling(SITE_A, epsilon=1.0, delta=1e-5)
    assert ceiling.budget.max_epsilon == 1.0


def test_allocation_makes_no_network_call(monkeypatch) -> None:
    def _refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)

    allocator = _allocator()
    allocator.reserve(
        round_ref=_round_ref(1),
        round_index=1,
        participants={SITE_A: _AdditiveAccountant()},
    )
    allocator.commit(_round_ref(1))
    allocator.to_budget_snapshot()


def test_allocator_is_marked_experimental() -> None:
    metadata = SiteBudgetAllocator.__openmed_stability__

    assert metadata["feature"] == "private_learning"
    assert metadata["ga_target"] == "7.0"


def test_site_budget_errors_are_rooted_under_openmed_error() -> None:
    from openmed.core.errors import OpenMedError

    for error_type, builtin in (
        (SiteBudgetError, ValueError),
        (SiteBudgetRefused, PermissionError),
    ):
        assert issubclass(error_type, OpenMedError)
        assert error_type.__mro__[1] is builtin
    error = SiteBudgetError("unknown_site", "site_ref")
    assert error.code == "unknown_site"
    assert error.to_dict()["message"] == str(error)
