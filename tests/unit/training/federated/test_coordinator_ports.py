"""Coordinator accounting and promotion ports backed by real components."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from openmed.risk.deletion_plan import DeletionArtifact
from openmed.training.federated.coordinator import (
    FederatedCoordinatorOperation,
    FederatedPortRequest,
    FederatedPortStatus,
    FederatedRoundCoordinator,
)
from openmed.training.federated.coordinator_ports import (
    ACCOUNTING_REFUSAL_REASONS,
    CheckpointedAccountingPort,
    FederatedCoordinatorPortError,
    PurgeGatedPromotionPort,
    accounting_round_digest,
    promote_after_purge,
)
from openmed.training.federated.protocol import DEFAULT_FEDERATED_PROTOCOL_PROFILE
from openmed.training.federated.rdp_accountant import (
    FederatedRenyiRound,
    account_federated_rounds,
)
from openmed.training.federated.rdp_adapters import RenyiCheckpointAccountant
from openmed.training.federated.round_manifest import FederatedRoundPrivacy
from openmed.training.federated_accountant_checkpoint import (
    AccountantCheckpointError,
    AccountantCompositionParameters,
    CheckpointedAccountant,
    CheckpointIntegrityKey,
    InMemoryAccountantCheckpointStore,
    StoredAccountantCheckpoint,
)
from openmed.training.federated_artifact_purge import (
    FederatedArtifactPurge,
    FederatedPurgeBlockedError,
    FederatedPurgeError,
    FederatedPurgeSide,
    FederatedPurgeTrigger,
    FederatedRetentionPolicy,
    PrivateLearningArtifactClass,
)
from openmed.training.federated_round import FederatedRoundState
from openmed.training.federated_status import FederatedRoundReasonCode
from tests.fixtures.federated_round_manifests import synthetic_round_manifest
from tests.fixtures.training.federated_coordinator import (
    PROMOTION_DECISION_REF,
    FakePort,
    ManualClock,
    SimulatedCrash,
    SyntheticFederation,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

State = FederatedRoundState
KEY = CheckpointIntegrityKey(key_id="synthetic-key-1", secret=b"k" * 32)
SAMPLING_RATE = 0.2
COMMITMENT = "sha256:" + "c" * 64


def _parameters(max_epsilon: float = 20.0) -> AccountantCompositionParameters:
    return AccountantCompositionParameters(
        composition="rdp", delta=1e-6, max_epsilon=max_epsilon, orders=(2, 4, 8, 16)
    )


def _session(store=None, *, max_epsilon: float = 20.0):
    store = InMemoryAccountantCheckpointStore() if store is None else store
    session = CheckpointedAccountant.genesis(
        store=store,
        accountant=RenyiCheckpointAccountant(),
        parameters=_parameters(max_epsilon),
        integrity_key=KEY,
        genesis_id="synthetic-genesis",
    )
    return store, session


def _restore(store, *, max_epsilon: float = 20.0) -> CheckpointedAccountant:
    return CheckpointedAccountant.restore(
        store=store,
        accountant=RenyiCheckpointAccountant(),
        parameters=_parameters(max_epsilon),
        integrity_key=KEY,
    )


def _one_round_epsilon(manifest) -> float:
    return account_federated_rounds(
        [
            FederatedRenyiRound(
                round_index=0,
                sampling_rate=SAMPLING_RATE,
                clipping_norm=manifest.privacy.clipping_norm,
                noise_multiplier=manifest.privacy.noise_multiplier,
            )
        ],
        orders=(2, 4, 8, 16),
        delta=1e-6,
    ).epsilon


def _open(directory: Path, federation, clock, **ports) -> FederatedRoundCoordinator:
    return FederatedRoundCoordinator.open(
        directory,
        manifest=federation.manifest,
        profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        ports=federation.ports(**ports),
        clock=clock,
    )


def _run(coordinator: FederatedRoundCoordinator, clock: ManualClock) -> None:
    for hours in (0.0, 1.5, 2.5, 3.5):
        clock.at(hours)
        if coordinator.status().suspended or coordinator.lifecycle.is_terminal:
            return
        coordinator.advance()
        if hours == 1.5 and coordinator.status().state is State.COLLECTING:
            coordinator.collect()


def _request(manifest, operation=FederatedCoordinatorOperation.ACCOUNTING):
    return FederatedPortRequest(
        operation=operation,
        operation_id="sha256:" + hashlib.sha256(b"synthetic-op").hexdigest(),
        epoch=1,
        manifest_digest=manifest.digest,
        round_index=manifest.round_index,
    )


# --- Accounting ----------------------------------------------------------------


def test_round_is_charged_once_and_settled_after_promotion(tmp_path) -> None:
    manifest = synthetic_round_manifest()
    federation = SyntheticFederation(manifest)
    _, session = _session()
    port = CheckpointedAccountingPort.for_manifest(
        session, manifest, sampling_rate=SAMPLING_RATE
    )
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock, accounting=port)

    _run(coordinator, clock)
    status = coordinator.status()
    assert status.state is State.EVALUATING and status.privacy_charged
    assert session.uncertain_rounds == 1
    assert session.charged_epsilon == _one_round_epsilon(manifest)
    reservation = session.reservation(port.round_digest)
    assert reservation is not None
    assert reservation.round_digest == accounting_round_digest(manifest.digest)

    promoted = coordinator.promote(PROMOTION_DECISION_REF)
    assert promoted.state is State.PROMOTED
    receipt = port.settle_finished_round(promoted)
    assert receipt is not None and receipt.committed_rounds == 1
    assert session.committed_epsilon == session.charged_epsilon
    assert port.settle(outcome="committed") is None
    with pytest.raises(FederatedCoordinatorPortError) as caught:
        port.settle(outcome="abandoned")
    assert caught.value.code == "settlement_conflict"


@dataclass
class _CrashAfterCharge:
    """Charges through the real port, then dies before the coordinator journals."""

    inner: CheckpointedAccountingPort
    answers: list[Any] = field(default_factory=list)

    def charge(self, request: FederatedPortRequest):
        self.answers.append(self.inner.charge(request))
        raise SimulatedCrash()


def test_replay_after_a_crash_returns_the_stored_reservation(tmp_path) -> None:
    manifest = synthetic_round_manifest()
    federation = SyntheticFederation(manifest)
    store, session = _session()
    crashing = _CrashAfterCharge(
        CheckpointedAccountingPort.for_manifest(
            session, manifest, sampling_rate=SAMPLING_RATE
        )
    )
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock, accounting=crashing)
    with pytest.raises(SimulatedCrash):
        _run(coordinator, clock)
    first = crashing.answers[0]
    assert first.status is FederatedPortStatus.COMPLETED

    restored = _restore(store)
    port = CheckpointedAccountingPort.for_manifest(
        restored, manifest, sampling_rate=SAMPLING_RATE
    )
    reopened = _open(tmp_path, federation, clock, accounting=port)

    status = reopened.status()
    assert status.privacy_charged and not status.suspended
    assert "accounting" not in status.pending_operations
    assert restored.charged_epsilon == _one_round_epsilon(manifest)
    assert restored.uncertain_rounds == 1
    replay = port.charge(_request(manifest))
    assert replay == first
    assert restored.generation == 2  # genesis plus exactly one reservation


def test_exhausted_budget_aborts_the_round_without_a_charge(tmp_path) -> None:
    manifest = synthetic_round_manifest()
    federation = SyntheticFederation(manifest)
    _, session = _session(max_epsilon=_one_round_epsilon(manifest) / 2)
    port = CheckpointedAccountingPort.for_manifest(
        session, manifest, sampling_rate=SAMPLING_RATE
    )
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock, accounting=port)

    _run(coordinator, clock)
    status = coordinator.status()
    assert status.state is State.ABORTED
    assert status.reason_code is FederatedRoundReasonCode.PRIVACY_GATE_FAILED
    assert status.detail == "privacy_budget_exhausted"
    assert session.charged_epsilon == 0.0
    assert federation.aggregation.effects == 0
    assert port.settle_finished_round(status) is None


def test_next_round_waits_until_the_previous_one_is_settled() -> None:
    first = synthetic_round_manifest()
    second = synthetic_round_manifest(
        round_index=1, previous_manifest_digest=first.digest
    )
    _, session = _session()
    port_one = CheckpointedAccountingPort.for_manifest(
        session, first, sampling_rate=SAMPLING_RATE
    )
    port_two = CheckpointedAccountingPort.for_manifest(
        session, second, sampling_rate=SAMPLING_RATE
    )

    assert port_one.charge(_request(first)).status is FederatedPortStatus.COMPLETED
    blocked = port_two.charge(_request(second))
    assert blocked.status is FederatedPortStatus.REFUSED
    assert blocked.reason == "uncertain_spend_unreconciled"
    port_one.settle(outcome="abandoned")
    assert port_two.charge(_request(second)).status is FederatedPortStatus.COMPLETED
    # The abandoned round keeps its charge and must not be released later.
    again = port_one.charge(_request(first))
    assert again.reason == "reservation_abandoned"
    assert set(ACCOUNTING_REFUSAL_REASONS) >= {blocked.reason, again.reason}


def test_conflicting_or_foreign_requests_are_refused() -> None:
    manifest = synthetic_round_manifest()
    _, session = _session()
    port = CheckpointedAccountingPort.for_manifest(
        session, manifest, sampling_rate=SAMPLING_RATE
    )
    port.charge(_request(manifest))
    other_rate = CheckpointedAccountingPort.for_manifest(
        session, manifest, sampling_rate=0.5
    )

    assert other_rate.charge(_request(manifest)).reason == "reservation_conflict"
    other = synthetic_round_manifest(
        round_index=3, previous_manifest_digest=manifest.digest
    )
    assert port.charge(_request(other)).reason == "manifest_mismatch"
    wrong = _request(manifest, operation=FederatedCoordinatorOperation.SITE_BUDGET)
    assert port.charge(wrong).reason == "request_invalid"
    assert port.charge(object()).reason == "request_invalid"  # type: ignore[arg-type]
    assert session.generation == 2


class _FailingStore(InMemoryAccountantCheckpointStore):
    fail = False

    def compare_and_swap(
        self, *, expected_generation: int, record: StoredAccountantCheckpoint
    ) -> bool:
        if self.fail:
            raise OSError("placeholder-store-path")
        return super().compare_and_swap(
            expected_generation=expected_generation, record=record
        )


def test_unknown_store_outcome_suspends_the_round(tmp_path) -> None:
    manifest = synthetic_round_manifest()
    federation = SyntheticFederation(manifest)
    store = _FailingStore()
    _, session = _session(store)
    store.fail = True
    port = CheckpointedAccountingPort.for_manifest(
        session, manifest, sampling_rate=SAMPLING_RATE
    )
    clock = ManualClock()
    coordinator = _open(tmp_path, federation, clock, accounting=port)

    _run(coordinator, clock)

    status = coordinator.status()
    assert status.suspended
    assert status.detail == "unknown_committed_state"
    assert federation.aggregation.effects == 0
    # The failed write poisoned the session, so nothing is retried silently.
    with pytest.raises(AccountantCheckpointError) as caught:
        port.charge(_request(manifest))
    assert caught.value.code == "restore_required"


def test_port_configuration_is_validated() -> None:
    _, session = _session()
    quiet = synthetic_round_manifest(
        privacy=FederatedRoundPrivacy(minimum_group_size=10, clipping_norm=1.0)
    )
    with pytest.raises(FederatedCoordinatorPortError) as caught:
        CheckpointedAccountingPort.for_manifest(session, quiet, sampling_rate=0.2)
    assert caught.value.code == "manifest_without_noise"
    with pytest.raises(FederatedCoordinatorPortError):
        CheckpointedAccountingPort(
            object(),  # type: ignore[arg-type]
            manifest_digest="sha256:" + "0" * 64,
            mechanism="subsampled_gaussian",
            parameters={"sampling_rate": 0.2},
        )
    with pytest.raises(AccountantCheckpointError) as caught:
        CheckpointedAccountingPort(
            session,
            manifest_digest="sha256:" + "0" * 64,
            mechanism="subsampled_gaussian",
            parameters={"site_rate": 0.2},
        )
    assert caught.value.code == "mechanism_invalid"
    with pytest.raises(FederatedCoordinatorPortError):
        accounting_round_digest("not-a-digest")
    port = CheckpointedAccountingPort.for_manifest(
        session, synthetic_round_manifest(), sampling_rate=0.2
    )
    with pytest.raises(FederatedCoordinatorPortError) as caught:
        port.settle(outcome="released")
    assert caught.value.code == "invalid_argument"


# --- Promotion behind the purge gate -------------------------------------------


@dataclass
class _Deleter:
    deleted: list[str] = field(default_factory=list)

    def __call__(self, artifact: DeletionArtifact) -> None:
        self.deleted.append(artifact.artifact_hash)


def _purge(manifest) -> FederatedArtifactPurge:
    purge = FederatedArtifactPurge(
        FederatedRetentionPolicy(side=FederatedPurgeSide.COORDINATOR),
        round_reference=manifest.digest,
    )
    purge.register(
        "synthetic-update-payload-1", PrivateLearningArtifactClass.CLIENT_UPDATE_PAYLOAD
    )
    purge.register(
        "synthetic-share-material-1", PrivateLearningArtifactClass.SHARE_MATERIAL
    )
    return purge


def _evaluating(tmp_path, purge, promotion=None):
    manifest = synthetic_round_manifest()
    federation = SyntheticFederation(manifest)
    inner = federation.promotion if promotion is None else promotion
    clock = ManualClock()
    coordinator = _open(
        tmp_path,
        federation,
        clock,
        promotion=PurgeGatedPromotionPort(inner, purge),
    )
    _run(coordinator, clock)
    assert coordinator.status().state is State.EVALUATING
    return coordinator, federation


def test_promotion_waits_for_the_purge_and_then_succeeds(tmp_path) -> None:
    purge = _purge(synthetic_round_manifest())
    coordinator, federation = _evaluating(tmp_path, purge)

    with pytest.raises(FederatedPurgeBlockedError) as caught:
        promote_after_purge(coordinator, purge, PROMOTION_DECISION_REF)
    assert caught.value.code == "purge_awaiting_trigger"
    purge.record_trigger(
        FederatedPurgeTrigger.COMMITMENT_RECORDED, commitment_digest=COMMITMENT
    )
    with pytest.raises(FederatedPurgeBlockedError) as caught:
        promote_after_purge(coordinator, purge, PROMOTION_DECISION_REF)
    assert caught.value.code == "purge_pending"
    status = coordinator.status()
    assert status.state is State.EVALUATING
    assert "promotion" not in status.pending_operations
    assert federation.promotion.calls == []

    deleter = _Deleter()
    purge.run(deleter)
    assert len(deleter.deleted) == 2
    promoted = promote_after_purge(coordinator, purge, PROMOTION_DECISION_REF)
    assert promoted.state is State.PROMOTED
    assert len(federation.promotion.calls) == 1


def test_direct_promotion_cannot_bypass_the_purge_gate(tmp_path) -> None:
    purge = _purge(synthetic_round_manifest())
    purge.record_trigger(
        FederatedPurgeTrigger.COMMITMENT_RECORDED, commitment_digest=COMMITMENT
    )
    coordinator, federation = _evaluating(tmp_path, purge)

    status = coordinator.promote(PROMOTION_DECISION_REF)

    assert status.state is State.EVALUATING
    assert federation.promotion.calls == []
    purge.run(_Deleter())
    # The coordinator makes one attempt per round: the refusal stands.
    assert coordinator.promote(PROMOTION_DECISION_REF).state is State.EVALUATING


def test_an_aborted_purge_never_finalizes_a_promotion(tmp_path) -> None:
    manifest = synthetic_round_manifest()
    purge = _purge(manifest)
    purge.record_trigger(FederatedPurgeTrigger.ROUND_ABORTED)
    purge.run(_Deleter())
    gate = PurgeGatedPromotionPort(FakePort("promotion"), purge)

    refused = gate.authorize(
        _request(manifest, operation=FederatedCoordinatorOperation.PROMOTION)
    )
    assert refused.status is FederatedPortStatus.REFUSED
    assert refused.reason == "round_finalization_invalid"
    coordinator, _ = _evaluating(tmp_path, purge)
    with pytest.raises(FederatedPurgeError) as caught:
        promote_after_purge(coordinator, purge, PROMOTION_DECISION_REF)
    assert caught.value.code == "round_finalization_invalid"
    assert gate.authorize(_request(manifest)).reason == "request_invalid"


def test_the_gate_needs_a_coordinator_purge() -> None:
    client = FederatedArtifactPurge(
        FederatedRetentionPolicy(side=FederatedPurgeSide.CLIENT),
        round_reference="synthetic-round",
    )
    with pytest.raises(FederatedCoordinatorPortError):
        PurgeGatedPromotionPort(FakePort("promotion"), client)
    with pytest.raises(FederatedCoordinatorPortError):
        PurgeGatedPromotionPort(object(), _purge(synthetic_round_manifest()))  # type: ignore[arg-type]
