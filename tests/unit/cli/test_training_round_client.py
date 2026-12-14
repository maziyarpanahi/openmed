"""``openmed training round run-client`` driven by the real client runner."""

from __future__ import annotations

import hashlib
import io
import json
import socket
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from openmed.cli import training_rounds
from openmed.cli.training_round_client import (
    FederatedClientPortError,
    FederatedClientRunnerPort,
    schedule_digest,
)
from openmed.cli.training_rounds import (
    FederatedRoundServices,
    RoundAction,
    RoundOperationRequest,
    run_training_round_cli,
)
from openmed.training.federated_client_runner import (
    FederatedClientReasonCode,
    FederatedClientResourceLimits,
    FederatedClientRoundOffer,
    FederatedClientRoundState,
    FederatedEncodedUpdate,
    FederatedMemoryClass,
)
from openmed.training.federated_round import (
    FederatedRoundLifecycle,
    FederatedRoundState,
)
from openmed.training.federated_schedule import FederatedRoundSchedule
from openmed.training.federated_update_metadata import (
    FederatedParameterMetadata,
    FederatedUpdateMetadata,
    FederatedUpdatePolicy,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

S = FederatedRoundState
C = FederatedClientRoundState
UTC = timezone.utc
BASE = datetime(2026, 9, 1, 8, 0, tzinfo=UTC)
DAY = timedelta(days=1)
IN_SUBMISSION = "2026-09-02T12:00:00Z"
MODEL = "sha256:" + "a" * 64
CANARY = "SYNTHETIC-PRIVATE-CANARY"
PARAMETER = FederatedParameterMetadata(
    name="encoder.weight", shape=(2, 3), dtype="float32"
)
POLICY = FederatedUpdatePolicy(
    model_digest=MODEL, parameters=(PARAMETER,), require_clipped=True
)
SCHEDULE = FederatedRoundSchedule(
    enrollment_starts_at=BASE,
    update_submission_starts_at=BASE + DAY,
    aggregation_starts_at=BASE + 2 * DAY,
    evaluation_starts_at=BASE + 3 * DAY,
    finishes_at=BASE + 4 * DAY,
)
MANIFEST = b'{"round": "synthetic-round-1"}'


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _offer(**changes: Any) -> FederatedClientRoundOffer:
    values: dict[str, Any] = {
        "round_ref": "synthetic-round-1",
        "manifest": MANIFEST,
        "manifest_digest": "sha256:" + hashlib.sha256(MANIFEST).hexdigest(),
        "schedule": SCHEDULE,
        "update_policy": POLICY,
        "local_steps": 2,
        "required_memory_class": FederatedMemoryClass.SMALL,
    }
    values.update(changes)
    return FederatedClientRoundOffer(**values)


@dataclass
class Site:
    """Synthetic site ports; the payload never leaves this object."""

    permitted: bool = True
    budget: bool = True
    submitted: list[bytes] = field(default_factory=list)
    trained: int = 0
    store: dict[str, bytes] = field(default_factory=dict)
    offer: Any = field(default_factory=_offer)

    def verify(self, offer: FederatedClientRoundOffer) -> bool:
        return True

    def is_compatible(self, offer: FederatedClientRoundOffer) -> bool:
        return True

    def permits(self, offer: FederatedClientRoundOffer) -> bool:
        return self.permitted

    def has_budget(self, offer: FederatedClientRoundOffer) -> bool:
        return self.budget

    def train(self, offer: FederatedClientRoundOffer, control: Any) -> object:
        self.trained += 1
        for _ in range(offer.local_steps):
            control.step()
        return (0.25,) * 6

    def clip(self, update: object, offer: FederatedClientRoundOffer) -> object:
        return update

    def privatize(self, update: object, offer: FederatedClientRoundOffer) -> object:
        return update

    def encode(
        self, update: object, offer: FederatedClientRoundOffer
    ) -> FederatedEncodedUpdate:
        payload = json.dumps({"encoder.weight": list(update)}).encode()
        return FederatedEncodedUpdate(
            payload=payload,
            metadata=FederatedUpdateMetadata(
                model_digest=MODEL,
                adapter_format="dense",
                parameters=(PARAMETER,),
                total_elements=6,
                update_digest="sha256:" + hashlib.sha256(payload).hexdigest(),
                clipped=True,
                policy=offer.update_policy,
            ),
        )

    def round_state(self, offer: FederatedClientRoundOffer) -> FederatedRoundState:
        return S.COLLECTING

    def submit(
        self, offer: FederatedClientRoundOffer, payload: bytes, update_digest: str
    ) -> None:
        self.submitted.append(payload)

    def now(self) -> datetime:
        return BASE + DAY + timedelta(hours=4)

    def load(self, key: str) -> bytes | None:
        return self.store.get(key)

    def save(self, key: str, data: bytes) -> None:
        self.store[key] = data

    def offer_for(self, request: RoundOperationRequest) -> FederatedClientRoundOffer:
        if isinstance(self.offer, BaseException):
            raise self.offer
        return self.offer


def _port(site: Site) -> FederatedClientRunnerPort:
    return FederatedClientRunnerPort(
        offer_for=site.offer_for,
        submitter=site,
        manifest_verifier=site,
        capability=site,
        data_use_policy=site,
        trainer=site,
        clipper=site,
        privacy_mechanism=site,
        encoder=site,
        clock=site,
        store=site,
        limits=FederatedClientResourceLimits(
            max_wall_clock_seconds=3600,
            max_steps=10,
            memory_class=FederatedMemoryClass.MEDIUM,
        ),
    )


def _files(root: Path) -> list[str]:
    lifecycle = root / "round.json"
    lifecycle.write_text(
        FederatedRoundLifecycle(state=S.COLLECTING).to_json(), encoding="utf-8"
    )
    schedule = root / "schedule.json"
    schedule.write_text(SCHEDULE.to_json(), encoding="utf-8")
    policy = root / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "model_digest": MODEL,
                "parameters": [
                    {"name": "encoder.weight", "shape": [2, 3], "dtype": "float32"}
                ],
                "require_clipped": True,
            }
        ),
        encoding="utf-8",
    )
    update = root / "update.json"
    update.write_text(
        json.dumps(
            {
                "schema_version": "openmed.training.federated_update_metadata.v1",
                "model_digest": MODEL,
                "adapter_format": "dense",
                "parameters": [
                    {"name": "encoder.weight", "shape": [2, 3], "dtype": "float32"}
                ],
                "total_elements": 6,
                "update_digest": "sha256:" + "b" * 64,
                "clipped": True,
            }
        ),
        encoding="utf-8",
    )
    approval = training_rounds._lifecycle_digest(
        FederatedRoundLifecycle(state=S.COLLECTING)
    )
    return [
        "run-client",
        "--lifecycle",
        str(lifecycle),
        "--schedule",
        str(schedule),
        "--update-policy",
        str(policy),
        "--update-metadata",
        str(update),
        "--approve-lifecycle",
        approval,
        "--at",
        IN_SUBMISSION,
    ]


@pytest.fixture()
def workdir(tmp_path: Path) -> Path:
    root = tmp_path / CANARY
    root.mkdir()
    return root


def _run(argv: list[str], port: FederatedClientRunnerPort) -> tuple[int, dict, str]:
    out = io.StringIO()
    err = io.StringIO()
    code = run_training_round_cli(
        [*argv, "--json"],
        services=FederatedRoundServices(client=port),
        stdout=out,
        stderr=err,
    )
    assert err.getvalue() == ""
    return code, json.loads(out.getvalue()), out.getvalue()


def _request(port_site: Site, *, allow_egress: bool) -> RoundOperationRequest:
    lifecycle = FederatedRoundLifecycle(state=S.COLLECTING)
    return RoundOperationRequest(
        action=RoundAction.RUN_CLIENT,
        lifecycle=lifecycle,
        lifecycle_digest=training_rounds._lifecycle_digest(lifecycle),
        schedule_digest=schedule_digest(port_site.offer),
        at=BASE + DAY,
        allow_egress=allow_egress,
    )


def test_without_egress_the_update_is_sealed_but_never_submitted(workdir) -> None:
    site = Site()
    port = _port(site)
    argv = _files(workdir)

    code, payload, text = _run(argv, port)

    assert code == 1
    data = payload["data"]
    assert data["round_outcome"] == "interrupted"
    assert data["resumable"] is True
    assert data["egress_allowed"] is False and data["egress_count"] == 0
    assert data["state"] == "collecting"
    assert site.submitted == []
    stored = port.status(_request(site, allow_egress=False))
    assert stored.state is C.SEALED
    assert stored.reason_code is FederatedClientReasonCode.SUBMISSION_FAILED
    assert CANARY not in text and "encoder.weight" not in text

    code, payload, _ = _run([*argv, "--allow-egress"], port)

    assert code == 0
    assert payload["data"]["round_outcome"] == "completed"
    assert payload["data"]["egress_count"] == 1
    assert site.trained == 1  # the sealed bytes are resent, not retrained
    assert len(site.submitted) == 1

    code, payload, _ = _run([*argv, "--allow-egress"], port)
    assert code == 0 and payload["data"]["egress_count"] == 0
    assert len(site.submitted) == 1


def test_a_declined_round_is_aborted_without_moving_the_lifecycle(workdir) -> None:
    site = Site(permitted=False)

    code, payload, _ = _run([*_files(workdir), "--allow-egress"], _port(site))

    assert code == 1
    assert payload["data"]["round_outcome"] == "aborted"
    assert payload["data"]["state"] == "collecting"
    assert payload["data"]["resumable"] is False
    assert site.trained == 0 and site.submitted == []


def test_preflight_refuses_stale_inputs_and_exhausted_budgets(workdir) -> None:
    argv = _files(workdir)
    shifted = FederatedRoundSchedule(
        enrollment_starts_at=BASE,
        update_submission_starts_at=BASE + DAY,
        aggregation_starts_at=BASE + 2 * DAY,
        evaluation_starts_at=BASE + 3 * DAY,
        finishes_at=BASE + 5 * DAY,
    )
    stale = Site(offer=_offer(schedule=shifted))
    code, payload, _ = _run(argv, _port(stale))
    assert payload["error"]["code"] == "federated_manifest_stale"
    assert stale.trained == 0

    other_policy = FederatedUpdatePolicy(
        model_digest="sha256:" + "e" * 64, parameters=(PARAMETER,)
    )
    foreign = Site(offer=_offer(update_policy=other_policy))
    code, payload, _ = _run(argv, _port(foreign))
    assert payload["error"]["code"] == "federated_manifest_stale"

    broke = Site(budget=False)
    port = _port(broke)
    code, payload, _ = _run(argv, port)
    assert payload["data"]["round_outcome"] == "aborted"
    code, payload, _ = _run(argv, port)
    assert payload["error"]["code"] == "federated_budget_exhausted"

    missing = Site(offer=LookupError("placeholder-site-id"))
    code, payload, text = _run(argv, _port(missing))
    assert payload["error"]["code"] == "federated_adapter_unavailable"
    assert "placeholder-site-id" not in text


def test_the_port_is_built_around_its_own_gate() -> None:
    site = Site()
    port = _port(site)

    for request in (object(), None):
        with pytest.raises(FederatedClientPortError):
            port.preflight(request)  # type: ignore[arg-type]
    hold = RoundOperationRequest(
        action=RoundAction.HOLD,
        lifecycle=FederatedRoundLifecycle(state=S.COLLECTING),
        lifecycle_digest="sha256:" + "0" * 64,
        schedule_digest=None,
        at=BASE,
    )
    with pytest.raises(FederatedClientPortError) as caught:
        port.run(hold)
    assert caught.value.code == "invalid_request"
    with pytest.raises(FederatedClientPortError) as caught:
        FederatedClientRunnerPort(
            offer_for=None,  # type: ignore[arg-type]
            submitter=site,
            manifest_verifier=site,
            capability=site,
            data_use_policy=site,
            trainer=site,
            clipper=site,
            privacy_mechanism=site,
            encoder=site,
            clock=site,
            store=site,
            limits=FederatedClientResourceLimits(
                max_wall_clock_seconds=60,
                max_steps=10,
                memory_class=FederatedMemoryClass.SMALL,
            ),
        )
    assert caught.value.code == "invalid_configuration"


def test_schedule_digest_matches_the_command_digest() -> None:
    view = training_rounds._phase_view(SCHEDULE, BASE + DAY)
    assert schedule_digest(_offer()) == view["schedule_digest"]
