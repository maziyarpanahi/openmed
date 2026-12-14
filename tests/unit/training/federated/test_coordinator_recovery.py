"""Offline tests for coordinator durability: restart, fencing and the journal."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from openmed.training.federated import coordinator as coordinator_module
from openmed.training.federated.coordinator import (
    FEDERATED_COORDINATOR_ERROR_CODES,
    JOURNAL_FILE_NAME,
    LIFECYCLE_FILE_NAME,
    FederatedCoordinatorError,
    FederatedEvaluationOutcome,
    FederatedPortResult,
    FederatedRoundCoordinator,
)
from openmed.training.federated.protocol import DEFAULT_FEDERATED_PROTOCOL_PROFILE
from openmed.training.federated_round import FederatedRoundState
from openmed.training.federated_status import FederatedRoundReasonCode
from openmed.utils import stability
from tests.fixtures.federated_round_manifests import synthetic_round_manifest
from tests.fixtures.training.federated_coordinator import (
    PROMOTION_DECISION_REF,
    FakePort,
    ManualClock,
    SimulatedCrash,
    SyntheticFederation,
    synthetic_contribution,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

State = FederatedRoundState


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _open(
    directory: Path, federation: SyntheticFederation, clock: ManualClock, **changes
):
    return FederatedRoundCoordinator.open(
        directory,
        manifest=federation.manifest,
        profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        ports=federation.ports(**changes),
        clock=clock,
    )


def _error(call, *args, **kwargs) -> FederatedCoordinatorError:
    with pytest.raises(FederatedCoordinatorError) as caught:
        call(*args, **kwargs)
    assert caught.value.code in FEDERATED_COORDINATOR_ERROR_CODES
    return caught.value


def _journal(directory: Path) -> list[dict[str, Any]]:
    text = (directory / JOURNAL_FILE_NAME).read_text(encoding="ascii")
    return [json.loads(line) for line in text.splitlines()]


def _to_aggregation(directory: Path, federation, clock, **changes):
    coordinator = _open(directory, federation, clock, **changes)
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    coordinator.collect()
    clock.at(2.5)
    return coordinator


def _rewrite(directory: Path, entries: list[dict[str, Any]]) -> None:
    lines = []
    prev = None
    for seq, entry in enumerate(entries):
        body = {key: value for key, value in entry.items() if key != "digest"}
        body["seq"] = seq
        body["prev"] = prev
        body["digest"] = coordinator_module._entry_digest(body)
        prev = body["digest"]
        lines.append(coordinator_module._canonical(body))
    (directory / JOURNAL_FILE_NAME).write_text(
        "\n".join(lines) + "\n", encoding="ascii"
    )


# Restart --------------------------------------------------------------------


def test_restart_mid_collection_keeps_contributions_exactly_once(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    first = _open(tmp_path, federation, clock)
    first.advance()
    clock.at(1.5)
    first.advance()
    held_back = federation.transport.queue[5:]
    del federation.transport.queue[5:]
    assert first.collect().accepted == 5
    del first

    second = _open(tmp_path, federation, clock)
    status = second.status()
    assert (status.state, status.epoch, status.accepted_count) == (
        State.COLLECTING,
        2,
        5,
    )
    resent_before_restart = synthetic_contribution(federation.manifest, 0)
    federation.transport.queue.extend(
        [resent_before_restart, *held_back, *held_back[:2]]
    )
    report = second.collect()
    assert (report.accepted, report.accepted_total) == (7, 12)
    assert dict(report.rejected) == {"duplicate_contribution": 3}
    clock.at(2.5)
    assert second.advance().state is State.EVALUATING
    assert federation.accounting.effects == 1


def test_crash_after_a_charge_replays_it_without_double_counting(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    federation.accounting.crash_after_effect = 1
    clock = ManualClock()
    first = _to_aggregation(tmp_path, federation, clock)
    with pytest.raises(SimulatedCrash):
        first.advance()
    kinds = [
        (entry["kind"], entry["data"].get("operation")) for entry in _journal(tmp_path)
    ]
    assert kinds[-1] == ("operation_started", "accounting")
    del first

    second = _open(tmp_path, federation, clock)
    status = second.status()
    assert status.pending_operations == ()
    assert status.privacy_charged
    assert federation.accounting.effects == 1
    assert len(federation.accounting.calls) == 2
    assert federation.accounting.calls[0].operation_id == (
        federation.accounting.calls[1].operation_id
    )
    assert federation.accounting.calls[1].epoch == 2
    assert second.advance().state is State.EVALUATING
    assert federation.aggregation.effects == 1


def test_crash_before_any_effect_runs_the_operation_once(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())

    class CrashFirst(FakePort):
        def aggregate(self, request):
            if not self.calls:
                self.calls.append(request)
                raise SimulatedCrash()
            return self(request)

    federation.aggregation = CrashFirst("aggregation")
    clock = ManualClock()
    first = _to_aggregation(tmp_path, federation, clock)
    with pytest.raises(SimulatedCrash):
        first.advance()
    second = _open(tmp_path, federation, clock)
    assert second.status().aggregate_digest is not None
    assert federation.aggregation.effects == 1
    assert second.advance().state is State.EVALUATING


def test_unknown_outcome_suspends_and_release_reconciles(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    federation.aggregation.failures = 2
    clock = ManualClock()
    coordinator = _to_aggregation(tmp_path, federation, clock)
    status = coordinator.advance()
    assert status.suspended
    assert (status.reason_code, status.detail) == (
        FederatedRoundReasonCode.PRIVACY_REVIEW_REQUIRED,
        "unknown_committed_state",
    )
    assert status.pending_operations == ("aggregation",)
    assert status.privacy_charged
    assert _error(coordinator.promote, PROMOTION_DECISION_REF).code == "round_suspended"

    reopened = _open(tmp_path, federation, clock)
    assert reopened.status().suspended
    assert len(federation.aggregation.calls) == 1

    assert reopened.release().suspended
    assert len(federation.aggregation.calls) == 2
    status = reopened.release()
    assert not status.suspended
    assert status.aggregate_digest is not None
    assert federation.accounting.effects == 1
    assert reopened.advance().state is State.EVALUATING


def test_missing_port_for_a_pending_operation_keeps_the_round_suspended(
    tmp_path,
) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    federation.commitment.crash_after_effect = 1
    clock = ManualClock()
    first = _to_aggregation(tmp_path, federation, clock)
    with pytest.raises(SimulatedCrash):
        first.advance()
    second = _open(tmp_path, federation, clock, commitment=None)
    status = second.status()
    assert status.suspended
    assert status.pending_operations == ("commitment",)
    assert status.state is State.AGGREGATING


def test_promotion_is_replayed_with_its_journaled_decision(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    federation.promotion.crash_after_effect = 1
    clock = ManualClock()
    first = _to_aggregation(tmp_path, federation, clock)
    first.advance()
    clock.at(3.5)
    first.advance()
    with pytest.raises(SimulatedCrash):
        first.promote(PROMOTION_DECISION_REF)
    assert first.status().state is State.EVALUATING

    second = _open(tmp_path, federation, clock)
    assert second.status().state is State.PROMOTED
    assert {call.decision_ref for call in federation.promotion.calls} == {
        PROMOTION_DECISION_REF
    }
    assert federation.promotion.effects == 1


def test_unreconciled_promotion_never_promotes(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    federation.promotion.crash_after_effect = 1
    clock = ManualClock()
    first = _to_aggregation(tmp_path, federation, clock)
    first.advance()
    clock.at(3.5)
    first.advance()
    with pytest.raises(SimulatedCrash):
        first.promote(PROMOTION_DECISION_REF)
    broken = FakePort("promotion", failures=5)
    second = _open(tmp_path, federation, clock, promotion=broken)
    status = second.status()
    assert (status.state, status.suspended) == (State.EVALUATING, True)
    assert status.detail == "unknown_committed_state"


def test_reopening_is_idempotent_and_adds_only_an_epoch(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    first = _to_aggregation(tmp_path, federation, clock)
    first.advance()
    before = first.status()
    lifecycle = (tmp_path / LIFECYCLE_FILE_NAME).read_bytes()
    for expected_epoch in (2, 3):
        reopened = _open(tmp_path, federation, clock)
        status = reopened.status()
        assert status.epoch == expected_epoch
        assert status.journal_entries == before.journal_entries + expected_epoch - 1
        assert status.to_dict() | {
            "epoch": 0,
            "journal_entries": 0,
            "journal_head": None,
        } == (
            before.to_dict() | {"epoch": 0, "journal_entries": 0, "journal_head": None}
        )
        assert (tmp_path / LIFECYCLE_FILE_NAME).read_bytes() == lifecycle
    assert len(federation.aggregation.calls) == 1


def test_terminal_journal_reopens_read_only(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    clock.at(1.5)
    _open(tmp_path, federation, clock).advance()
    reopened = _open(tmp_path, federation, clock)
    assert reopened.status().state is State.ABORTED
    for call in (reopened.advance, reopened.release, reopened.abort, reopened.hold):
        assert _error(call).code == "round_terminal"


# Fencing --------------------------------------------------------------------


def test_stale_writer_is_fenced_before_it_writes(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    stale = _open(tmp_path, federation, clock)
    fresh = _open(tmp_path, federation, clock)
    size = (tmp_path / JOURNAL_FILE_NAME).stat().st_size
    assert _error(stale.advance).code == "stale_writer"
    assert (tmp_path / JOURNAL_FILE_NAME).stat().st_size == size
    assert _error(stale.abort).code == "stale_writer"
    assert federation.enrollment.calls == []
    assert fresh.advance().state is State.PREFLIGHT
    assert fresh.status().epoch == 2
    assert {call.epoch for call in federation.enrollment.calls} == {2}


def test_stale_writer_is_fenced_before_it_polls_the_transport(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    stale = _open(tmp_path, federation, clock)
    stale.advance()
    clock.at(1.5)
    assert stale.advance().state is State.COLLECTING
    queued = len(federation.transport.queue)
    fresh = _open(tmp_path, federation, clock)
    assert _error(stale.collect).code == "stale_writer"
    assert federation.transport.polls == []
    assert len(federation.transport.queue) == queued
    report = fresh.collect()
    assert report.accepted == queued
    assert {poll.epoch for poll in federation.transport.polls} == {2}


# Journal integrity ----------------------------------------------------------


def test_torn_final_line_is_discarded(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    first = _open(tmp_path, federation, clock)
    first.advance()
    entries = first.status().journal_entries
    with open(tmp_path / JOURNAL_FILE_NAME, "ab") as handle:
        handle.write(b'{"schema_version": "openmed.training')
    second = _open(tmp_path, federation, clock)
    status = second.status()
    assert not status.quarantined
    assert status.journal_entries == entries + 1
    assert (tmp_path / JOURNAL_FILE_NAME).read_bytes().endswith(b"\n")


@pytest.mark.parametrize(
    ("mutate", "detail"),
    [
        (lambda entries: entries[3]["data"].update(to="promoted"), "journal_corrupt"),
        (lambda entries: entries.insert(2, entries[2]), "journal_corrupt"),
        (
            lambda entries: entries.append({**entries[-1], "kind": "future"}),
            "unknown_committed_state",
        ),
    ],
)
def test_untrusted_journal_quarantines_the_round(tmp_path, mutate, detail) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    _to_aggregation(tmp_path, federation, clock).advance()
    entries = _journal(tmp_path)
    mutate(entries)
    _rewrite(tmp_path, entries)
    snapshot = (tmp_path / JOURNAL_FILE_NAME).read_bytes()
    coordinator = _open(tmp_path, federation, clock)
    status = coordinator.status()
    assert status.quarantined and status.suspended
    assert (status.reason_code, status.detail) == (
        FederatedRoundReasonCode.PRIVACY_REVIEW_REQUIRED,
        detail,
    )
    for call in (coordinator.advance, coordinator.abort, coordinator.release):
        assert _error(call).code == "round_quarantined"
    assert (tmp_path / JOURNAL_FILE_NAME).read_bytes() == snapshot


def test_tampered_digest_or_newer_schema_quarantines(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    _open(tmp_path, federation, clock).advance()
    path = tmp_path / JOURNAL_FILE_NAME
    original = path.read_text(encoding="ascii")
    path.write_text(
        original.replace('"preflight"', '"collecting"', 1), encoding="ascii"
    )
    assert _open(tmp_path, federation, clock).status().detail == "journal_corrupt"
    entries = [json.loads(line) for line in original.splitlines()]
    entries[-1]["schema_version"] = "openmed.training.federated.coordinator_journal.v2"
    _rewrite(tmp_path, entries)
    assert (
        _open(tmp_path, federation, clock).status().detail == "unknown_committed_state"
    )


def test_journal_from_another_round_is_refused(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    _open(tmp_path, federation, ManualClock())
    other = SyntheticFederation(
        synthetic_round_manifest(expected_metrics=("direct_id_recall",))
    )
    assert _error(_open, tmp_path, other, ManualClock()).code == "journal_mismatch"


def test_failed_journal_write_stops_the_instance(tmp_path, monkeypatch) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock)

    def broken_fsync(fd: int) -> None:
        raise OSError("disk unavailable")

    monkeypatch.setattr(coordinator_module.os, "fsync", broken_fsync)
    error = _error(coordinator.advance)
    assert error.code == "journal_write_failed"
    assert error.__cause__ is None
    assert error.__context__ is None
    monkeypatch.undo()
    assert _error(coordinator.advance).code == "journal_write_failed"
    reopened = _open(tmp_path, federation, clock)
    assert reopened.advance().state is State.PREFLIGHT


def test_journal_files_are_private(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    _open(tmp_path, federation, ManualClock())
    if os.name == "posix":
        for name in (JOURNAL_FILE_NAME, LIFECYCLE_FILE_NAME):
            assert (tmp_path / name).stat().st_mode & 0o077 == 0


def test_evaluation_result_survives_restart(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    coordinator = _to_aggregation(tmp_path, federation, clock)
    coordinator.advance()
    clock.at(3.5)
    coordinator.advance()
    reopened = _open(tmp_path, federation, clock)
    assert reopened.status().evaluation is FederatedEvaluationOutcome.PASSED
    assert reopened.promote(PROMOTION_DECISION_REF).state is State.PROMOTED
    assert isinstance(federation.promotion.results.popitem()[1], FederatedPortResult)
