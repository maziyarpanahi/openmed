"""Offline tests for the durable federated round coordinator: round flow."""

from __future__ import annotations

import json
import pickle
import socket
from pathlib import Path
from typing import Any

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.federated.coordinator import (
    FEDERATED_CONTRIBUTION_REJECTION_CODES,
    FEDERATED_COORDINATOR_ERROR_CODES,
    JOURNAL_FILE_NAME,
    LIFECYCLE_FILE_NAME,
    FederatedContribution,
    FederatedCoordinatorError,
    FederatedCoordinatorOperation,
    FederatedEvaluationOutcome,
    FederatedPortStatus,
    FederatedRoundCoordinator,
)
from openmed.training.federated.protocol import DEFAULT_FEDERATED_PROTOCOL_PROFILE
from openmed.training.federated.round_manifest import (
    FederatedCohortPolicy,
    FederatedRoundPrivacy,
)
from openmed.training.federated_round import (
    FederatedRoundLifecycle,
    FederatedRoundState,
)
from openmed.training.federated_status import FederatedRoundReasonCode
from openmed.training.federated_update_metadata import FederatedUpdateMetadata
from openmed.utils import stability
from tests.fixtures.federated_round_manifests import (
    synthetic_round_manifest,
    synthetic_update_policy,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES
from tests.fixtures.training.federated_coordinator import (
    PROMOTION_DECISION_REF,
    FakeEvaluation,
    FakePort,
    ManualClock,
    SyntheticFederation,
    participant_ref,
    synthetic_contribution,
    update_digest,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

State = FederatedRoundState
Reason = FederatedRoundReasonCode


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _open(
    directory: Path,
    federation: SyntheticFederation,
    clock: ManualClock,
    **port_changes: Any,
) -> FederatedRoundCoordinator:
    return FederatedRoundCoordinator.open(
        directory,
        manifest=federation.manifest,
        profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        ports=federation.ports(**port_changes),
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


def _transitions(directory: Path) -> list[tuple[str, str]]:
    return [
        (entry["data"]["from"], entry["data"]["to"])
        for entry in _journal(directory)
        if entry["kind"] == "transition"
    ]


def _run_to_evaluation(
    directory: Path, federation: SyntheticFederation, clock: ManualClock, **changes
) -> FederatedRoundCoordinator:
    """Drive a round through every window, stopping when it stops."""

    coordinator = _open(directory, federation, clock, **changes)
    for hours in (0.0, 1.5, 2.5, 3.5):
        clock.at(hours)
        status = coordinator.status()
        if status.suspended or coordinator.lifecycle.is_terminal:
            break
        coordinator.advance()
        if coordinator.status().state is State.COLLECTING and hours == 1.5:
            coordinator.collect()
    return coordinator


# Complete round -------------------------------------------------------------


def test_synthetic_clients_complete_a_round_deterministically(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock)

    assert coordinator.advance().state is State.PREFLIGHT
    assert coordinator.status().enrolled_count == 12
    clock.at(1.5)
    assert coordinator.advance().state is State.COLLECTING
    report = coordinator.collect()
    assert (report.accepted, report.rejected, report.accepted_total) == (12, (), 12)
    clock.at(2.5)
    status = coordinator.advance()
    assert status.state is State.EVALUATING
    assert status.evaluation is None
    assert status.privacy_charged
    clock.at(3.5)
    status = coordinator.advance()
    assert status.evaluation is FederatedEvaluationOutcome.PASSED
    assert status.state is State.EVALUATING
    assert coordinator.advance().state is State.EVALUATING
    assert coordinator.promote(PROMOTION_DECISION_REF).state is State.PROMOTED

    assert _transitions(tmp_path) == [
        ("planned", "preflight"),
        ("preflight", "collecting"),
        ("collecting", "aggregating"),
        ("aggregating", "evaluating"),
        ("evaluating", "promoted"),
    ]
    lifecycle = FederatedRoundLifecycle.from_json(
        (tmp_path / LIFECYCLE_FILE_NAME).read_text(encoding="ascii")
    )
    assert lifecycle.state is State.PROMOTED
    for port in (
        federation.training,
        federation.site_budget,
        federation.accounting,
        federation.aggregation,
        federation.commitment,
        federation.evidence,
        federation.promotion,
    ):
        assert port.effects == 1
        assert len(port.calls) == 1
    assert federation.dropout_recovery.calls == []
    aggregation = federation.aggregation.calls[0]
    assert aggregation.participant_refs == tuple(
        sorted(participant_ref(index) for index in range(12))
    )
    assert aggregation.contribution_digests == tuple(
        sorted(update_digest(index) for index in range(12))
    )
    assert federation.promotion.calls[0].decision_ref == PROMOTION_DECISION_REF
    summary = coordinator.round_status()
    assert summary.state is State.PROMOTED
    assert summary.aggregate_digest_refs == (status.aggregate_digest,)


def test_identical_inputs_produce_identical_journals(tmp_path) -> None:
    heads = []
    for name in ("first", "second"):
        directory = tmp_path / name
        directory.mkdir()
        federation = SyntheticFederation(synthetic_round_manifest())
        coordinator = _run_to_evaluation(directory, federation, ManualClock())
        heads.append(coordinator.status().journal_head)
    assert heads[0] == heads[1]
    assert (tmp_path / "first" / JOURNAL_FILE_NAME).read_bytes() == (
        tmp_path / "second" / JOURNAL_FILE_NAME
    ).read_bytes()


def test_operation_ids_are_stable_and_carry_the_epoch(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    _run_to_evaluation(tmp_path, federation, ManualClock())
    request = federation.accounting.calls[0]
    assert request.operation is FederatedCoordinatorOperation.ACCOUNTING
    assert request.epoch == 1
    assert request.manifest_digest == federation.manifest.digest
    assert request.operation_id.startswith("sha256:")
    assert request.operation_id != federation.aggregation.calls[0].operation_id


def test_threshold_only_round_runs_without_accounting(tmp_path) -> None:
    manifest = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(minimum_group_size=10, clipping_norm=1.0)
    )
    federation = SyntheticFederation(manifest)
    coordinator = _run_to_evaluation(
        tmp_path, federation, ManualClock(), accounting=None
    )
    status = coordinator.status()
    assert status.evaluation is FederatedEvaluationOutcome.PASSED
    assert not status.privacy_charged


def test_noised_round_requires_an_accounting_port(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    error = _error(_open, tmp_path, federation, ManualClock(), accounting=None)
    assert error.code == "invalid_argument"


# Collection -----------------------------------------------------------------


def test_duplicates_are_never_accepted_twice(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock)
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    manifest = federation.manifest
    federation.transport.queue.extend(
        [
            synthetic_contribution(manifest, 0),
            synthetic_contribution(manifest, 0, salt="-other"),
        ]
    )
    report = coordinator.collect()
    assert report.accepted == 12
    assert dict(report.rejected) == {
        "conflicting_contribution": 1,
        "duplicate_contribution": 1,
    }
    accepted = [
        entry["data"]["participant_ref"]
        for entry in _journal(tmp_path)
        if entry["kind"] == "contribution_accepted"
    ]
    assert len(accepted) == len(set(accepted)) == 12


def test_invalid_contributions_get_stable_codes(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest(), size=10)
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock, training=None)
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    manifest = federation.manifest
    other_policy = synthetic_update_policy(model_digest="sha256:" + "b" * 64)
    foreign = FederatedContribution(
        participant_ref=participant_ref(1),
        manifest_digest=manifest.digest,
        update=FederatedUpdateMetadata(
            model_digest=other_policy.model_digest,
            adapter_format="dense",
            parameters=other_policy.parameters,
            total_elements=128,
            update_digest=update_digest(1),
            clipped=True,
            policy=other_policy,
        ),
    )
    wrong_round = FederatedContribution(
        participant_ref=participant_ref(2),
        manifest_digest="sha256:" + "0" * 64,
        update=synthetic_contribution(manifest, 2).update,
    )
    federation.transport.queue.extend(
        [
            "not a contribution",
            wrong_round,
            synthetic_contribution(manifest, 99),
            foreign,
            synthetic_contribution(manifest, 3),
        ]
    )
    report = coordinator.collect()
    assert report.accepted == 1
    assert dict(report.rejected) == {
        "invalid_contribution": 1,
        "invalid_metadata": 1,
        "not_enrolled": 1,
        "wrong_round": 1,
    }
    assert set(dict(report.rejected)) <= FEDERATED_CONTRIBUTION_REJECTION_CODES


def test_collection_is_bounded_by_the_cohort(tmp_path) -> None:
    manifest = synthetic_round_manifest(
        cohort=FederatedCohortPolicy(
            minimum_participants=10,
            maximum_participants=10,
            minimum_example_count_band=(
                synthetic_round_manifest().cohort.minimum_example_count_band
            ),
        )
    )
    federation = SyntheticFederation(manifest, size=10)

    class GreedyTransport:
        """Ignores the poll limit, as a misbehaving transport might."""

        def __init__(self) -> None:
            self.limits: list[int] = []

        def poll(self, request):
            self.limits.append(request.limit)
            return tuple(synthetic_contribution(manifest, index) for index in range(12))

    transport = GreedyTransport()
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock, transport=transport, training=None)
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    first = coordinator.collect()
    assert (first.accepted, dict(first.rejected)) == (10, {"collection_full": 2})
    second = coordinator.collect()
    assert (second.accepted, dict(second.rejected)) == (
        0,
        {"collection_full": 11, "duplicate_contribution": 1},
    )
    assert transport.limits == [10, 1]
    assert coordinator.status().accepted_count == 10


def test_late_updates_are_rejected_and_close_nothing(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock)
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    clock.at(2.2)
    report = coordinator.collect()
    assert (report.accepted, dict(report.rejected)) == (0, {"late_contribution": 12})
    status = coordinator.advance()
    assert status.state is State.ABORTED
    assert (status.reason_code, status.detail) == (
        Reason.QUORUM_NOT_MET,
        "quorum_not_met",
    )


def test_collect_outside_collecting_is_refused(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    coordinator = _open(tmp_path, federation, ManualClock())
    assert _error(coordinator.collect).code == "invalid_operator_action"


def test_transport_failure_is_value_free(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()

    class BrokenTransport:
        def poll(self, request):
            raise RuntimeError("placeholder-site-id")

    coordinator = _open(tmp_path, federation, clock, transport=BrokenTransport())
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    error = _error(coordinator.collect)
    assert error.code == "transport_failed"
    assert "placeholder" not in str(error)
    assert error.__cause__ is None
    assert error.__context__ is None


# Deadlines and gates --------------------------------------------------------


def test_missed_enrollment_aborts_without_contacting_ports(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    clock.at(1.5)
    status = _open(tmp_path, federation, clock).advance()
    assert status.state is State.ABORTED
    assert (status.reason_code, status.detail) == (
        Reason.QUORUM_NOT_MET,
        "enrollment_missed",
    )
    assert federation.enrollment.calls == []


def test_too_few_enrolled_clients_abort_before_collection(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest(), size=4)
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock)
    coordinator.advance()
    clock.at(1.5)
    status = coordinator.advance()
    assert (status.state, status.detail) == (State.ABORTED, "quorum_not_met")
    assert federation.training.calls == []


def test_aggregation_deadline_expiry_aborts_without_a_refund(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock)
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    coordinator.collect()
    clock.at(3.2)
    status = coordinator.advance()
    assert status.state is State.ABORTED
    assert (status.reason_code, status.detail) == (
        Reason.ROUND_ERROR,
        "aggregation_deadline_expired",
    )
    assert federation.accounting.calls == []
    assert federation.aggregation.calls == []


def test_evaluation_deadline_expiry_keeps_the_charge(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock)
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    coordinator.collect()
    clock.at(2.5)
    coordinator.advance()
    clock.at(4.5)
    status = coordinator.advance()
    assert (status.state, status.detail) == (
        State.ABORTED,
        "evaluation_deadline_expired",
    )
    assert status.privacy_charged
    assert federation.accounting.effects == 1
    assert federation.evaluation.results == {}


@pytest.mark.parametrize(
    ("port", "reason", "detail", "skipped"),
    [
        (
            "site_budget",
            Reason.PRIVACY_GATE_FAILED,
            "site_budget_exhausted",
            "accounting",
        ),
        (
            "accounting",
            Reason.PRIVACY_GATE_FAILED,
            "privacy_budget_exhausted",
            "aggregation",
        ),
        ("aggregation", Reason.ROUND_ERROR, "aggregation_refused", "commitment"),
        ("commitment", Reason.ROUND_ERROR, "commitment_failed", "evidence"),
    ],
)
def test_refusing_gate_aborts_and_skips_later_steps(
    tmp_path, port: str, reason, detail: str, skipped: str
) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    getattr(federation, port).status = FederatedPortStatus.REFUSED
    getattr(federation, port).reason = "budget_exhausted"
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock)
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    coordinator.collect()
    clock.at(2.5)
    status = coordinator.advance()
    assert status.state is State.ABORTED
    assert (status.reason_code, status.detail) == (reason, detail)
    assert getattr(federation, skipped).calls == []
    assert status.aggregate_digest is None or port == "commitment"


def test_dropouts_go_through_recovery(tmp_path) -> None:
    federation = SyntheticFederation(
        synthetic_round_manifest(), dropouts=frozenset({3})
    )
    coordinator = _run_to_evaluation(tmp_path, federation, ManualClock())
    assert coordinator.status().accepted_count == 11
    (request,) = federation.dropout_recovery.calls
    assert request.dropped_refs == (participant_ref(3),)
    assert len(request.participant_refs) == 12


def test_failed_recovery_aborts_for_quorum(tmp_path) -> None:
    federation = SyntheticFederation(
        synthetic_round_manifest(), dropouts=frozenset({3})
    )
    federation.dropout_recovery.status = FederatedPortStatus.REFUSED
    coordinator = _run_to_evaluation(tmp_path, federation, ManualClock())
    status = coordinator.status()
    assert (status.state, status.detail) == (State.ABORTED, "dropout_recovery_failed")
    assert federation.accounting.calls == []


def test_review_verdict_holds_and_release_awaits_explicit_promotion(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    federation.evaluation = FakeEvaluation(FederatedEvaluationOutcome.REVIEW_REQUIRED)
    coordinator = _run_to_evaluation(tmp_path, federation, ManualClock())
    status = coordinator.status()
    assert status.state is State.HELD
    assert (status.reason_code, status.detail) == (
        Reason.QUALITY_REVIEW_REQUIRED,
        "evaluation_review_required",
    )
    assert _error(coordinator.promote, PROMOTION_DECISION_REF).code == (
        "promotion_not_ready"
    )
    assert coordinator.release().state is State.EVALUATING
    assert coordinator.advance().state is State.EVALUATING
    assert coordinator.promote(PROMOTION_DECISION_REF).state is State.PROMOTED


def test_failed_evaluation_aborts(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    federation.evaluation = FakeEvaluation(FederatedEvaluationOutcome.FAILED)
    status = _run_to_evaluation(tmp_path, federation, ManualClock()).status()
    assert (status.state, status.reason_code) == (
        State.ABORTED,
        Reason.QUALITY_GATE_FAILED,
    )
    assert federation.evidence.effects == 1


# Promotion is explicit ------------------------------------------------------


def test_promotion_needs_a_port_a_decision_and_its_approval(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    coordinator = _run_to_evaluation(
        tmp_path, federation, ManualClock(), promotion=None
    )
    assert _error(coordinator.promote, PROMOTION_DECISION_REF).code == (
        "promotion_unavailable"
    )
    assert _error(coordinator.promote, "not-a-digest").code == "invalid_argument"
    assert coordinator.status().state is State.EVALUATING

    refused_dir = tmp_path / "refused"
    refused_dir.mkdir()
    refused = SyntheticFederation(synthetic_round_manifest())
    refused.promotion.status = FederatedPortStatus.REFUSED
    other = _run_to_evaluation(refused_dir, refused, ManualClock())
    assert other.promote(PROMOTION_DECISION_REF).state is State.EVALUATING


def test_promotion_before_evaluation_is_refused(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    coordinator = _open(tmp_path, federation, ManualClock())
    coordinator.advance()
    assert _error(coordinator.promote, PROMOTION_DECISION_REF).code == (
        "promotion_not_ready"
    )
    assert federation.promotion.calls == []


# Operator controls ----------------------------------------------------------


def test_operator_hold_suspends_and_release_resumes(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock)
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    status = coordinator.hold(Reason.POLICY_REVIEW_REQUIRED)
    assert (status.state, status.suspended) == (State.COLLECTING, True)
    assert (status.reason_code, status.detail) == (
        Reason.POLICY_REVIEW_REQUIRED,
        "operator",
    )
    assert _error(coordinator.collect).code == "round_suspended"
    assert _error(coordinator.advance).code == "round_suspended"
    assert coordinator.release().suspended is False
    assert coordinator.collect().accepted == 12


def test_hold_in_evaluation_uses_the_released_held_state(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    coordinator = _run_to_evaluation(tmp_path, federation, ManualClock())
    status = coordinator.hold(Reason.QUALITY_REVIEW_REQUIRED)
    assert (status.state, status.suspended) == (State.HELD, False)
    assert coordinator.release().state is State.EVALUATING


def test_operator_controls_validate_reason_codes(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    coordinator = _open(tmp_path, federation, ManualClock())
    assert (
        _error(coordinator.hold, Reason.ROUND_ERROR).code == "invalid_operator_action"
    )
    assert _error(coordinator.abort, Reason.POLICY_REVIEW_REQUIRED).code == (
        "invalid_operator_action"
    )
    assert _error(coordinator.release).code == "invalid_operator_action"


def test_abort_from_a_suspension_refunds_nothing(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    federation.aggregation.failures = 1
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock)
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    coordinator.collect()
    clock.at(2.5)
    status = coordinator.advance()
    assert status.suspended and status.privacy_charged
    assert status.detail == "unknown_committed_state"
    status = coordinator.abort()
    assert (status.state, status.reason_code) == (
        State.ABORTED,
        Reason.OPERATOR_CANCELLED,
    )
    assert status.privacy_charged
    assert federation.accounting.effects == 1
    assert _error(coordinator.advance).code == "round_terminal"
    assert _error(coordinator.abort).code == "round_terminal"


# Inputs and boundaries ------------------------------------------------------


def test_open_validates_its_inputs(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    with pytest.raises(TypeError):
        FederatedRoundCoordinator.open(
            tmp_path,
            manifest=federation.manifest.to_dict(),
            profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
            ports=federation.ports(),
            clock=clock,
        )
    other = synthetic_round_manifest(protocol_profile_digest="sha256:" + "9" * 64)
    error = _error(
        FederatedRoundCoordinator.open,
        tmp_path,
        manifest=other,
        profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        ports=SyntheticFederation(other).ports(),
        clock=clock,
    )
    assert error.code == "invalid_argument"
    assert _error(_open, tmp_path / "missing", federation, clock).code == (
        "invalid_directory"
    )
    with pytest.raises(FederatedCoordinatorError):
        FederatedRoundCoordinator(
            directory=tmp_path,
            manifest=federation.manifest,
            profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
            ports=federation.ports(),
            clock=clock,
            _token=None,
        )


def test_clock_must_be_timezone_aware_utc(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    coordinator = FederatedRoundCoordinator.open(
        tmp_path,
        manifest=federation.manifest,
        profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        ports=federation.ports(),
        clock=lambda: ManualClock().now.replace(tzinfo=None),
    )
    assert _error(coordinator.advance).code == "invalid_clock"


def test_full_round_opens_no_network_connection(tmp_path, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    federation = SyntheticFederation(synthetic_round_manifest())
    coordinator = _run_to_evaluation(tmp_path, federation, ManualClock())
    assert coordinator.promote(PROMOTION_DECISION_REF).state is State.PROMOTED


@pytest.mark.parametrize(
    "answer",
    [
        "not a result",
        "missing digest",
        "bad reason",
    ],
)
def test_invalid_port_results_suspend_instead_of_guessing(tmp_path, answer) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    port = federation.aggregation
    if answer == "missing digest":
        port.omit_digest = True
    elif answer == "bad reason":
        port.status = FederatedPortStatus.REFUSED
        port.reason = "placeholder-site-id"
    else:

        class Junk(FakePort):
            def aggregate(self, request):
                return {"status": "completed"}

        federation.aggregation = Junk("aggregation")
    coordinator = _run_to_evaluation(tmp_path, federation, ManualClock())
    status = coordinator.status()
    assert status.suspended
    assert status.detail == "unknown_committed_state"
    assert status.pending_operations == ("aggregation",)
    journal = (tmp_path / JOURNAL_FILE_NAME).read_text(encoding="ascii")
    assert "placeholder" not in journal


def test_journal_and_status_are_value_free(tmp_path) -> None:
    federation = SyntheticFederation(synthetic_round_manifest())
    coordinator = _run_to_evaluation(tmp_path, federation, ManualClock())
    rendered = (tmp_path / JOURNAL_FILE_NAME).read_text(encoding="ascii")
    rendered += coordinator.status().to_json()
    for case in FORBIDDEN_FIELD_CASES:
        assert f'"{case.field}"' not in rendered
        if case.marker is not None:
            assert case.marker not in rendered
    kinds = {entry["kind"] for entry in _journal(tmp_path)}
    assert kinds <= {
        "opened",
        "epoch",
        "transition",
        "operation_started",
        "operation_committed",
        "contribution_accepted",
    }


def test_error_is_rooted_and_pickles_with_its_code() -> None:
    error = FederatedCoordinatorError("stale_writer", "a newer coordinator owns it")
    assert isinstance(error, RuntimeError)
    assert isinstance(error, OpenMedError)
    assert error.to_dict()["code"] == "stale_writer"
    restored = pickle.loads(pickle.dumps(error))
    assert (restored.code, str(restored)) == (error.code, str(error))
