"""In-memory fake ports and synthetic clients for the federated coordinator.

Every fake is deterministic and offline. Participants are opaque digests of a
synthetic index, updates carry placeholder digests, and no fake ever sees a
tensor, example or site name. Each side-effecting fake treats a repeated
operation id as the same operation, the contract real ports must keep, and
counts how many distinct effects it applied, so tests can prove that recovery
never double-counts a contribution or a privacy charge.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from openmed.training.federated.coordinator import (
    FederatedCollectionRequest,
    FederatedContribution,
    FederatedCoordinatorPorts,
    FederatedEnrollmentResult,
    FederatedEvaluationOutcome,
    FederatedEvaluationResult,
    FederatedPortRequest,
    FederatedPortResult,
    FederatedPortStatus,
)
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated_update_metadata import FederatedUpdateMetadata
from tests.fixtures.federated_round_manifests import SYNTHETIC_ROUND_START


class SimulatedCrash(BaseException):
    """Stands in for the coordinator process dying inside a port call."""


def participant_ref(index: int) -> str:
    """Return the opaque reference of synthetic participant ``index``."""

    material = f"synthetic-participant-{index}".encode("ascii")
    return "sha256:" + hashlib.sha256(material).hexdigest()


def update_digest(index: int, salt: str = "") -> str:
    """Return a placeholder update digest for synthetic participant ``index``."""

    material = f"synthetic-update-{index}{salt}".encode("ascii")
    return "sha256:" + hashlib.sha256(material).hexdigest()


def effect_digest(label: str, operation_id: str) -> str:
    """Return a deterministic evidence digest for a fake effect."""

    material = f"{label}\0{operation_id}".encode("ascii")
    return "sha256:" + hashlib.sha256(material).hexdigest()


@dataclass
class ManualClock:
    """A UTC clock that moves only when a test moves it."""

    now: datetime = SYNTHETIC_ROUND_START

    def __call__(self) -> datetime:
        return self.now

    def at(self, hours: float) -> None:
        """Set the time to ``hours`` after the synthetic round start."""

        self.now = SYNTHETIC_ROUND_START + timedelta(hours=hours)


@dataclass
class FakePort:
    """An idempotent fake for any single-call port.

    Attributes:
        label: Name used in evidence digests.
        status: Status returned for new operations.
        reason: Refusal reason returned with ``refused``.
        failures: Calls that raise ``RuntimeError`` before any effect.
        crash_after_effect: Calls that apply the effect, then crash.
        omit_digest: Return no evidence digest.
        results: Committed result per operation id.
        calls: Every request received.
    """

    label: str
    status: FederatedPortStatus = FederatedPortStatus.COMPLETED
    reason: str | None = None
    failures: int = 0
    crash_after_effect: int = 0
    omit_digest: bool = False
    results: dict[str, FederatedPortResult] = field(default_factory=dict)
    calls: list[FederatedPortRequest] = field(default_factory=list)

    @property
    def effects(self) -> int:
        """Return how many distinct operations were applied."""

        return len(self.results)

    def __call__(self, request: FederatedPortRequest) -> FederatedPortResult:
        self.calls.append(request)
        if request.operation_id in self.results:
            return self.results[request.operation_id]
        if self.failures:
            self.failures -= 1
            raise RuntimeError("placeholder-site-id")
        result = FederatedPortResult(
            status=self.status,
            evidence_digest=(
                None
                if self.omit_digest
                else effect_digest(self.label, request.operation_id)
            ),
            reason=self.reason if self.status is FederatedPortStatus.REFUSED else None,
        )
        self.results[request.operation_id] = result
        if self.crash_after_effect:
            self.crash_after_effect -= 1
            raise SimulatedCrash()
        return result

    # Port method names; each delegates to ``__call__``.
    def dispatch(self, request: FederatedPortRequest) -> FederatedPortResult:
        return self(request)

    def recover(self, request: FederatedPortRequest) -> FederatedPortResult:
        return self(request)

    def reserve(self, request: FederatedPortRequest) -> FederatedPortResult:
        return self(request)

    def charge(self, request: FederatedPortRequest) -> FederatedPortResult:
        return self(request)

    def aggregate(self, request: FederatedPortRequest) -> FederatedPortResult:
        return self(request)

    def verify(self, request: FederatedPortRequest) -> FederatedPortResult:
        return self(request)

    def record(self, request: FederatedPortRequest) -> FederatedPortResult:
        return self(request)

    def authorize(self, request: FederatedPortRequest) -> FederatedPortResult:
        return self(request)


@dataclass
class FakeEnrollment:
    """Enrolls a fixed list of synthetic participants."""

    participants: tuple[str, ...]
    status: FederatedPortStatus = FederatedPortStatus.COMPLETED
    calls: list[FederatedPortRequest] = field(default_factory=list)

    def enroll(self, request: FederatedPortRequest) -> FederatedEnrollmentResult:
        self.calls.append(request)
        return FederatedEnrollmentResult(
            status=self.status,
            participant_refs=self.participants,
            evidence_digest=effect_digest("enrollment", request.operation_id),
        )


@dataclass
class FakeEvaluation:
    """Returns a fixed verdict, once per operation id."""

    outcome: FederatedEvaluationOutcome = FederatedEvaluationOutcome.PASSED
    results: dict[str, FederatedEvaluationResult] = field(default_factory=dict)

    def evaluate(self, request: FederatedPortRequest) -> FederatedEvaluationResult:
        if request.operation_id not in self.results:
            self.results[request.operation_id] = FederatedEvaluationResult(
                outcome=self.outcome,
                evidence_digest=effect_digest("evaluation", request.operation_id),
            )
        return self.results[request.operation_id]


@dataclass
class InMemoryTransport:
    """A queue of contributions; nothing leaves the process."""

    queue: list[Any] = field(default_factory=list)
    polls: list[FederatedCollectionRequest] = field(default_factory=list)

    def poll(self, request: FederatedCollectionRequest) -> tuple[Any, ...]:
        self.polls.append(request)
        batch = tuple(self.queue[: request.limit])
        del self.queue[: request.limit]
        return batch


def synthetic_contribution(
    manifest: FederatedRoundManifest, index: int, *, salt: str = ""
) -> FederatedContribution:
    """Return the contribution synthetic participant ``index`` would submit."""

    policy = manifest.update_policy
    return FederatedContribution(
        participant_ref=participant_ref(index),
        manifest_digest=manifest.digest,
        update=FederatedUpdateMetadata(
            model_digest=policy.model_digest,
            adapter_format=policy.adapter_format,
            parameters=policy.parameters,
            total_elements=sum(item.element_count for item in policy.parameters),
            update_digest=update_digest(index, salt),
            clipped=True,
            policy=policy,
        ),
    )


@dataclass
class SyntheticTrainingPort(FakePort):
    """Dispatch makes every enrolled synthetic client submit one update.

    Attributes:
        manifest: The round's manifest.
        transport: Queue the clients submit to.
        dropouts: Participant indexes that never submit.
    """

    manifest: FederatedRoundManifest | None = None
    transport: InMemoryTransport | None = None
    dropouts: frozenset[int] = frozenset()
    size: int = 0

    def dispatch(self, request: FederatedPortRequest) -> FederatedPortResult:
        first = request.operation_id not in self.results
        result = self(request)
        if first and self.manifest is not None and self.transport is not None:
            for index in range(self.size):
                if index not in self.dropouts:
                    self.transport.queue.append(
                        synthetic_contribution(self.manifest, index)
                    )
        return result


@dataclass
class SyntheticFederation:
    """A coordinator's fake ports wired to ``size`` synthetic clients."""

    manifest: FederatedRoundManifest
    size: int = 12
    dropouts: frozenset[int] = frozenset()
    transport: InMemoryTransport = field(default_factory=InMemoryTransport)
    enrollment: FakeEnrollment = field(init=False)
    training: SyntheticTrainingPort = field(init=False)
    dropout_recovery: FakePort = field(
        default_factory=lambda: FakePort("dropout_recovery")
    )
    site_budget: FakePort = field(default_factory=lambda: FakePort("site_budget"))
    accounting: FakePort = field(default_factory=lambda: FakePort("accounting"))
    aggregation: FakePort = field(default_factory=lambda: FakePort("aggregation"))
    commitment: FakePort = field(default_factory=lambda: FakePort("commitment"))
    evaluation: FakeEvaluation = field(default_factory=FakeEvaluation)
    evidence: FakePort = field(default_factory=lambda: FakePort("evidence"))
    promotion: FakePort = field(default_factory=lambda: FakePort("promotion"))

    def __post_init__(self) -> None:
        self.enrollment = FakeEnrollment(
            tuple(participant_ref(index) for index in range(self.size))
        )
        self.training = SyntheticTrainingPort(
            "dispatch",
            manifest=self.manifest,
            transport=self.transport,
            dropouts=self.dropouts,
            size=self.size,
        )

    def ports(self, **changes: Any) -> FederatedCoordinatorPorts:
        """Return the coordinator ports, with optional replacements."""

        values: dict[str, Any] = {
            "enrollment": self.enrollment,
            "transport": self.transport,
            "aggregation": self.aggregation,
            "evaluation": self.evaluation,
            "accounting": self.accounting,
            "training": self.training,
            "dropout_recovery": self.dropout_recovery,
            "site_budget": self.site_budget,
            "commitment": self.commitment,
            "evidence": self.evidence,
            "promotion": self.promotion,
        }
        values.update(changes)
        return FederatedCoordinatorPorts(**values)


PROMOTION_DECISION_REF = "sha256:" + "d" * 64
"""Placeholder reference of an approved promotion decision."""


@dataclass
class FileLedgerPort:
    """An accounting fake whose ledger survives the process, as a real one would.

    Attributes:
        path: JSON file holding one committed result per operation id.
        exit_after_effect: Kill the process right after the first new charge.
    """

    path: Path
    exit_after_effect: bool = False

    def _load(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="ascii"))

    def charge(self, request: FederatedPortRequest) -> FederatedPortResult:
        ledger = self._load()
        if request.operation_id not in ledger:
            ledger[request.operation_id] = effect_digest("ledger", request.operation_id)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(ledger, sort_keys=True), encoding="ascii")
            os.replace(temporary, self.path)
            if self.exit_after_effect:
                os._exit(17)
        return FederatedPortResult(
            status=FederatedPortStatus.COMPLETED,
            evidence_digest=ledger[request.operation_id],
        )

    @property
    def effects(self) -> int:
        """Return how many distinct charges the ledger holds."""

        return len(self._load())
