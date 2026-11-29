"""Offline tests for the ``openmed training round`` operator commands."""

from __future__ import annotations

import argparse
import io
import json
import socket
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from openmed.cli import training_rounds
from openmed.cli._output import add_json_flag
from openmed.cli.main import build_parser
from openmed.cli.main import main as cli_main
from openmed.cli.training_rounds import (
    ROUND_COMMANDS,
    ROUND_ERRORS,
    TRAINING_ROUND_CLI_SCHEMA_VERSION,
    FederatedRoundServices,
    RoundAction,
    RoundEvidenceRequest,
    RoundEvidenceResult,
    RoundOperationRequest,
    RoundOperationResult,
    RoundOutcome,
    RoundPreflight,
    add_training_round_commands,
    run_training_round_cli,
)
from openmed.training.federated_round import (
    FEDERATED_ROUND_STATES,
    FEDERATED_ROUND_TERMINAL_STATES,
    FederatedRoundLifecycle,
    FederatedRoundState,
)
from openmed.training.federated_schedule import FederatedRoundSchedule
from openmed.utils.stability import read_module_stability
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

S = FederatedRoundState
BASE = datetime(2026, 9, 1, 8, 0, tzinfo=timezone.utc)
DAY = timedelta(days=1)
IN_SUBMISSION = "2026-09-02T12:00:00Z"
IN_ENROLLMENT = "2026-09-01T12:00:00Z"
AFTER_FINISH = "2026-09-06T08:00:00Z"
MODEL = "sha256:" + "a" * 64
UPDATE = "sha256:" + "b" * 64
EVIDENCE = "sha256:" + "c" * 64
CANARY = "SYNTHETIC-PRIVATE-CANARY"
EFFECT_COMMANDS = ("run-client", "advance-coordinator", "hold", "abort")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture()
def workdir(tmp_path: Path) -> Path:
    # The canary in the directory name proves no command echoes a path.
    root = tmp_path / CANARY
    root.mkdir()
    return root


def _schedule(root: Path) -> Path:
    path = root / "schedule.json"
    path.write_text(
        FederatedRoundSchedule(
            enrollment_starts_at=BASE,
            update_submission_starts_at=BASE + DAY,
            aggregation_starts_at=BASE + 2 * DAY,
            evaluation_starts_at=BASE + 3 * DAY,
            finishes_at=BASE + 4 * DAY,
        ).to_json(),
        encoding="utf-8",
    )
    return path


def _lifecycle(root: Path, state: FederatedRoundState, name: str = "round") -> Path:
    path = root / f"{name}.json"
    path.write_text(FederatedRoundLifecycle(state=state).to_json(), encoding="utf-8")
    return path


def _digest(state: FederatedRoundState) -> str:
    return training_rounds._lifecycle_digest(FederatedRoundLifecycle(state=state))


def _policy(root: Path, **overrides: Any) -> Path:
    payload = {
        "model_digest": MODEL,
        "parameters": [{"name": "encoder.weight", "shape": [2, 3], "dtype": "float32"}],
        "require_clipped": True,
    }
    payload.update(overrides)
    path = root / "policy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _update(root: Path, **overrides: Any) -> Path:
    payload = {
        "schema_version": "openmed.training.federated_update_metadata.v1",
        "model_digest": MODEL,
        "adapter_format": "dense",
        "parameters": [{"name": "encoder.weight", "shape": [2, 3], "dtype": "float32"}],
        "total_elements": 6,
        "update_digest": UPDATE,
        "clipped": True,
    }
    payload.update(overrides)
    path = root / "update.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@dataclass
class FakePort:
    """Records calls and answers with configured results."""

    preflight_reason: str = "ready"
    result: Any = None
    raise_on_execute: BaseException | None = None
    calls: list[tuple[str, Any]] = field(default_factory=list)
    on_execute: Any = None

    def preflight(self, request: RoundOperationRequest) -> RoundPreflight:
        self.calls.append(("preflight", request))
        return RoundPreflight(self.preflight_reason)

    def _execute(self, name: str, request: RoundOperationRequest) -> Any:
        self.calls.append((name, request))
        if self.on_execute is not None:
            self.on_execute(request)
        if self.raise_on_execute is not None:
            raise self.raise_on_execute
        return self.result

    def run(self, request: RoundOperationRequest) -> Any:
        return self._execute("run", request)

    def transition(self, request: RoundOperationRequest) -> Any:
        return self._execute("transition", request)

    def export(self, request: RoundEvidenceRequest) -> Any:
        self.calls.append(("export", request))
        if self.raise_on_execute is not None:
            raise self.raise_on_execute
        request.output.write_text("{}", encoding="utf-8")
        return self.result


def _run(
    argv: list[str], services: FederatedRoundServices | None = None
) -> tuple[int, dict[str, Any], str]:
    out = io.StringIO()
    err = io.StringIO()
    code = run_training_round_cli(
        [*argv, "--json"], services=services, stdout=out, stderr=err
    )
    text = out.getvalue()
    assert err.getvalue() == ""
    return code, json.loads(text), text


def _client_args(root: Path, *, state: FederatedRoundState = S.COLLECTING) -> list[str]:
    return [
        "run-client",
        "--lifecycle",
        str(_lifecycle(root, state)),
        "--schedule",
        str(_schedule(root)),
        "--update-policy",
        str(_policy(root)),
        "--update-metadata",
        str(_update(root)),
        "--approve-lifecycle",
        _digest(state),
        "--at",
        IN_SUBMISSION,
    ]


def _effect_args(root: Path, command: str, state: FederatedRoundState) -> list[str]:
    if command == "run-client":
        return _client_args(root, state=state)
    lifecycle = _lifecycle(root, state)
    common = [
        "--lifecycle",
        str(lifecycle),
        "--output",
        str(lifecycle),
        "--approve-lifecycle",
        _digest(state),
    ]
    if command == "advance-coordinator":
        return [
            command,
            *common,
            "--schedule",
            str(_schedule(root)),
            "--to",
            "evaluating",
            "--at",
            IN_SUBMISSION,
        ]
    reason = "quality_review_required" if command == "hold" else "operator_cancelled"
    return [command, *common, "--reason", reason]


def _error(payload: dict[str, Any]) -> str:
    assert payload["ok"] is False
    assert set(payload["error"]) == {"code", "message"}
    assert payload["error"]["message"] == ROUND_ERRORS[payload["error"]["code"]][0]
    return payload["error"]["code"]


def _assert_value_free(text: str) -> None:
    assert CANARY not in text
    assert "/" not in json.dumps(json.loads(text).get("data", {})).replace(
        "openmed.cli.training_round.v1", ""
    ).replace("sha256:", "")
    for case in FORBIDDEN_FIELD_CASES:
        assert case.field not in json.loads(text).get("data", {})
        if case.marker is not None:
            assert case.marker not in text


# Registration --------------------------------------------------------------


def _round_leaves(
    parser: argparse.ArgumentParser,
) -> dict[str, argparse.ArgumentParser]:
    def child(node: argparse.ArgumentParser, name: str) -> argparse.ArgumentParser:
        for action in node._actions:
            if isinstance(action, argparse._SubParsersAction):
                return action.choices[name]
        raise KeyError(name)

    round_parser = child(child(parser, "training"), "round")
    for action in round_parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    raise KeyError("round")


def test_every_leaf_is_registered_with_json_and_command_path() -> None:
    leaves = _round_leaves(build_parser())

    assert tuple(leaves) == ROUND_COMMANDS
    for name, leaf in leaves.items():
        flags = [
            action for action in leaf._actions if "--json" in action.option_strings
        ]
        assert len(flags) == 1
        assert leaf.get_default("command_path") == f"training round {name}"
        assert callable(leaf.get_default("handler"))


def test_an_existing_training_group_is_reused() -> None:
    parser = argparse.ArgumentParser(prog="openmed")
    subparsers = parser.add_subparsers(dest="command")
    training = subparsers.add_parser("training", help="Existing training group.")
    existing = training.add_subparsers(dest="training_command")
    add_json_flag(existing.add_parser("self-check", help="Synthetic sibling."))

    add_training_round_commands(subparsers)

    assert set(existing.choices) == {"self-check", "round"}
    assert parser.parse_args(["training", "self-check"]).training_command == (
        "self-check"
    )


# Read-only commands ---------------------------------------------------------


def test_plan_reports_the_forward_path_without_calling_services(
    workdir: Path,
) -> None:
    port = FakePort()
    services = FederatedRoundServices(client=port, coordinator=port, evidence=port)

    code, payload, text = _run(
        ["plan", "--schedule", str(_schedule(workdir)), "--at", IN_ENROLLMENT],
        services,
    )

    assert code == 0
    assert payload["outcome"] == "completed"
    data = payload["data"]
    assert data["schema_version"] == TRAINING_ROUND_CLI_SCHEMA_VERSION
    assert data["state"] == "planned"
    assert data["active_phase"] == "enrollment"
    assert data["next_phase"] == "update_submission"
    assert data["stale"] is False
    assert data["lifecycle_path"] == [
        "planned",
        "preflight",
        "collecting",
        "aggregating",
        "evaluating",
    ]
    assert data["lifecycle_digest"] == _digest(S.PLANNED)
    assert data["lifecycle_written"] is False
    assert port.calls == []
    _assert_value_free(text)


def test_plan_writes_a_new_planned_record_only_once(workdir: Path) -> None:
    output = workdir / "new-round.json"
    argv = [
        "plan",
        "--schedule",
        str(_schedule(workdir)),
        "--at",
        IN_ENROLLMENT,
        "--output",
        str(output),
    ]

    code, payload, _ = _run(argv)
    assert code == 0
    assert payload["data"]["lifecycle_written"] is True
    assert FederatedRoundLifecycle.from_json(output.read_text()).state is S.PLANNED

    code, payload, _ = _run(argv)
    assert code == 1
    assert _error(payload) == "federated_output_exists"


@pytest.mark.parametrize(
    ("state", "at", "failed"),
    [
        (S.PLANNED, AFTER_FINISH, "schedule_current"),
        (S.PROMOTED, IN_ENROLLMENT, "lifecycle_active"),
        (S.ABORTED, IN_ENROLLMENT, "lifecycle_active"),
        (S.HELD, IN_ENROLLMENT, "lifecycle_active"),
    ],
)
def test_plan_check_fails_for_stale_schedules_and_inactive_rounds(
    workdir: Path, state: FederatedRoundState, at: str, failed: str
) -> None:
    output = workdir / "never-written.json"
    code, payload, _ = _run(
        [
            "plan",
            "--schedule",
            str(_schedule(workdir)),
            "--lifecycle",
            str(_lifecycle(workdir, state)),
            "--at",
            at,
            "--output",
            str(output),
        ]
    )

    assert code == 1
    assert payload["outcome"] == "check_failed"
    checks = {item["name"]: item["passed"] for item in payload["data"]["checks"]}
    assert checks[failed] is False
    assert not output.exists()


@pytest.mark.parametrize("state", FEDERATED_ROUND_STATES, ids=str)
def test_inspect_covers_every_state_without_effects(
    workdir: Path, state: FederatedRoundState
) -> None:
    port = FakePort()
    services = FederatedRoundServices(client=port, coordinator=port, evidence=port)
    lifecycle = _lifecycle(workdir, state)
    before = lifecycle.read_bytes()

    code, payload, text = _run(
        [
            "inspect",
            "--lifecycle",
            str(lifecycle),
            "--schedule",
            str(_schedule(workdir)),
            "--at",
            IN_SUBMISSION,
        ],
        services,
    )

    terminal = state in FEDERATED_ROUND_TERMINAL_STATES
    assert code == 0
    data = payload["data"]
    assert data["state"] == state.value
    assert data["terminal"] is terminal
    assert data["resumable"] is not terminal
    assert (data["allowed_transitions"] == []) is terminal
    assert data["active_phase"] == "update_submission"
    assert data["status"] is None
    assert port.calls == []
    assert lifecycle.read_bytes() == before
    _assert_value_free(text)


def test_inspect_emits_a_bounded_status_record(workdir: Path) -> None:
    code, payload, text = _run(
        [
            "inspect",
            "--lifecycle",
            str(_lifecycle(workdir, S.HELD)),
            "--participants",
            "8",
            "--completed",
            "3",
            "--quorum",
            "6",
            "--aggregate-digest",
            UPDATE,
            "--aggregate-digest",
            MODEL,
            "--reason",
            "privacy_review_required",
        ]
    )

    assert code == 0
    status = payload["data"]["status"]
    assert status["participant_count"] == 8
    assert status["completed_participant_count"] is None
    assert status["completion_band"] == "under_half"
    assert status["quorum_status"] == "met"
    assert status["aggregate_digest_refs"] == [MODEL, UPDATE]
    assert status["reason_code"] == "privacy_review_required"
    assert payload["data"]["schedule_digest"] is None
    assert "3" not in json.dumps(status).replace(MODEL, "").replace(UPDATE, "")
    _assert_value_free(text)


@pytest.mark.parametrize(
    "extra",
    [
        ["--participants", "8"],
        ["--participants", "8", "--completed", "9", "--quorum", "2"],
        [
            "--participants",
            "8",
            "--completed",
            "2",
            "--quorum",
            "2",
            "--reason",
            "operator_cancelled",
        ],
        ["--aggregate-digest", "sha256:short"],
    ],
)
def test_inspect_refuses_invalid_status_inputs(workdir: Path, extra: list[str]) -> None:
    code, payload, _ = _run(
        ["inspect", "--lifecycle", str(_lifecycle(workdir, S.COLLECTING)), *extra]
    )

    assert code == 2
    assert _error(payload) == "federated_status_invalid"


# Input validation -----------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (None, "federated_input_unreadable"),
        (
            '{"schema_version": "openmed.training.federated_round.v1"}',
            "federated_lifecycle_invalid",
        ),
        (
            '{"schema_version": "openmed.training.federated_round.v2", "state": "x"}',
            "federated_lifecycle_invalid",
        ),
        (
            "x" * (training_rounds.MAX_ROUND_INPUT_BYTES + 1),
            "federated_input_unreadable",
        ),
    ],
)
def test_invalid_lifecycle_records_fail_before_any_service(
    workdir: Path, content: str | None, code: str
) -> None:
    lifecycle = workdir / "round.json"
    if content is not None:
        lifecycle.write_text(content, encoding="utf-8")
    port = FakePort()

    status, payload, text = _run(
        ["inspect", "--lifecycle", str(lifecycle)],
        FederatedRoundServices(coordinator=port),
    )

    assert status == 2
    assert _error(payload) == code
    assert port.calls == []
    assert CANARY not in text


def test_invalid_schedule_and_timestamp_fail(workdir: Path) -> None:
    broken = workdir / "schedule.json"
    broken.write_text('{"schema_version": "unknown"}', encoding="utf-8")
    code, payload, _ = _run(["plan", "--schedule", str(broken)])
    assert (code, _error(payload)) == (2, "federated_schedule_invalid")

    for value in ("2026-09-01 08:00:00", "2026-09-01T08:00:00+00:00", CANARY):
        code, payload, text = _run(
            ["plan", "--schedule", str(_schedule(workdir)), "--at", value]
        )
        assert (code, _error(payload)) == (2, "federated_timestamp_invalid")
        assert CANARY not in text


def test_injected_clock_is_used_when_at_is_omitted(workdir: Path) -> None:
    services = FederatedRoundServices(clock=lambda: BASE + 5 * DAY)

    code, payload, _ = _run(["plan", "--schedule", str(_schedule(workdir))], services)

    assert code == 1
    assert payload["data"]["stale"] is True


# Operator authority ---------------------------------------------------------


@pytest.mark.parametrize("command", EFFECT_COMMANDS)
def test_effects_require_the_inspected_lifecycle_digest(
    workdir: Path, command: str
) -> None:
    argv = _effect_args(workdir, command, S.EVALUATING)
    index = argv.index("--approve-lifecycle")
    missing = argv[:index] + argv[index + 2 :]
    mismatch = [*argv]
    mismatch[index + 1] = _digest(S.COLLECTING)
    port = FakePort()
    services = FederatedRoundServices(client=port, coordinator=port)

    code, payload, _ = _run(missing, services)
    assert (code, _error(payload)) == (2, "federated_approval_required")
    code, payload, _ = _run(mismatch, services)
    assert (code, _error(payload)) == (1, "federated_approval_mismatch")
    assert port.calls == []


@pytest.mark.parametrize("state", sorted(FEDERATED_ROUND_TERMINAL_STATES), ids=str)
@pytest.mark.parametrize("command", EFFECT_COMMANDS)
def test_effects_refuse_terminal_rounds(
    workdir: Path, command: str, state: FederatedRoundState
) -> None:
    port = FakePort()
    services = FederatedRoundServices(client=port, coordinator=port)

    code, payload, _ = _run(_effect_args(workdir, command, state), services)

    assert (code, _error(payload)) == (1, "federated_round_terminal")
    assert port.calls == []


# run-client -----------------------------------------------------------------


def test_run_client_is_unavailable_without_a_runner(workdir: Path) -> None:
    out = io.StringIO()
    argv = ["training", "round", *_client_args(workdir), "--json"]

    code = _main_json(argv, out)

    assert code == 1
    assert _error(json.loads(out.getvalue())) == "federated_client_unavailable"


def _main_json(argv: list[str], stream: io.StringIO) -> int:
    import contextlib

    with contextlib.redirect_stdout(stream):
        return cli_main(argv)


@pytest.mark.parametrize(
    ("mutate", "code", "status"),
    [
        (
            lambda root, argv: argv.__setitem__(argv.index("--at") + 1, IN_ENROLLMENT),
            "federated_phase_mismatch",
            1,
        ),
        (
            lambda root, argv: argv.__setitem__(argv.index("--at") + 1, AFTER_FINISH),
            "federated_manifest_stale",
            1,
        ),
        (
            lambda root, argv: _policy(root, model_digest="sha256:" + "d" * 64),
            "federated_update_invalid",
            2,
        ),
        (
            lambda root, argv: _policy(root, parameters="not-a-list"),
            "federated_update_policy_invalid",
            2,
        ),
        (
            lambda root, argv: _policy(root, endpoint="https://placeholder.invalid/x"),
            "federated_update_policy_invalid",
            2,
        ),
        (
            lambda root, argv: _update(root, clipped=False),
            "federated_update_invalid",
            2,
        ),
        (
            lambda root, argv: _update(root, total_elements=7),
            "federated_update_invalid",
            2,
        ),
        (
            lambda root, argv: (root / "schedule.json").write_text("[]"),
            "federated_schedule_invalid",
            2,
        ),
    ],
)
def test_run_client_inputs_fail_before_execution(
    workdir: Path, mutate: Any, code: str, status: int
) -> None:
    argv = _client_args(workdir)
    mutate(workdir, argv)
    port = FakePort(result=RoundOperationResult(RoundOutcome.COMPLETED, S.COLLECTING))

    exit_code, payload, text = _run(argv, FederatedRoundServices(client=port))

    assert (exit_code, _error(payload)) == (status, code)
    assert port.calls == []
    assert CANARY not in text and "placeholder.invalid" not in text


@pytest.mark.parametrize("state", [S.PREFLIGHT, S.AGGREGATING, S.HELD])
def test_run_client_requires_a_collecting_round(
    workdir: Path, state: FederatedRoundState
) -> None:
    port = FakePort()

    code, payload, _ = _run(
        _client_args(workdir, state=state), FederatedRoundServices(client=port)
    )

    assert (code, _error(payload)) == (1, "federated_phase_mismatch")
    assert port.calls == []


@pytest.mark.parametrize(
    ("reason", "code"),
    [
        ("adapter_unavailable", "federated_adapter_unavailable"),
        ("budget_exhausted", "federated_budget_exhausted"),
        ("manifest_stale", "federated_manifest_stale"),
        ("synthetic_unknown", "federated_service_result_invalid"),
    ],
)
def test_preflight_refusals_stop_before_execution(
    workdir: Path, reason: str, code: str
) -> None:
    port = FakePort(preflight_reason=reason)

    status, payload, _ = _run(
        _client_args(workdir), FederatedRoundServices(client=port)
    )

    assert (status, _error(payload)) == (1, code)
    assert [name for name, _ in port.calls] == ["preflight"]


def test_run_client_completed_passes_validated_metadata_only(workdir: Path) -> None:
    port = FakePort(result=RoundOperationResult(RoundOutcome.COMPLETED, S.COLLECTING))
    lifecycle = workdir / "round.json"

    code, payload, text = _run(
        _client_args(workdir), FederatedRoundServices(client=port)
    )

    assert code == 0
    assert payload["outcome"] == "completed"
    data = payload["data"]
    assert data["round_outcome"] == "completed"
    assert data["state"] == data["state_before"] == "collecting"
    assert data["applied_by"] == "client"
    assert data["egress_allowed"] is False
    assert data["egress_count"] == 0
    assert data["published"] is False
    assert data["lifecycle_written"] is False
    request = port.calls[-1][1]
    assert request.action is RoundAction.RUN_CLIENT
    assert request.update.update_digest == UPDATE
    assert request.allow_egress is False
    assert request.at == BASE + DAY + timedelta(hours=4)
    assert FederatedRoundLifecycle.from_json(lifecycle.read_text()).state is (
        S.COLLECTING
    )
    _assert_value_free(text)


def test_egress_needs_explicit_permission(workdir: Path) -> None:
    result = RoundOperationResult(RoundOutcome.COMPLETED, S.COLLECTING, egress_count=1)
    port = FakePort(result=result)

    code, payload, _ = _run(_client_args(workdir), FederatedRoundServices(client=port))
    assert (code, _error(payload)) == (1, "federated_service_result_invalid")

    code, payload, _ = _run(
        [*_client_args(workdir), "--allow-egress"], FederatedRoundServices(client=port)
    )
    assert code == 0
    assert payload["data"]["egress_allowed"] is True
    assert payload["data"]["egress_count"] == 1


@pytest.mark.parametrize(
    "result",
    [
        RoundOperationResult(RoundOutcome.COMPLETED, S.COLLECTING, published=True),
        RoundOperationResult(RoundOutcome.COMPLETED, S.AGGREGATING),
        RoundOperationResult(RoundOutcome.INTERRUPTED, S.ABORTED),
        RoundOperationResult(RoundOutcome.ABORTED, S.PROMOTED),
        RoundOperationResult(
            RoundOutcome.COMPLETED, S.COLLECTING, evidence_digests=("sha256:x",)
        ),
        RoundOperationResult(RoundOutcome.COMPLETED, S.COLLECTING, egress_count=-1),
        {"outcome": "completed", "state": "collecting"},
        None,
    ],
)
def test_dishonest_or_malformed_results_are_rejected(
    workdir: Path, result: Any
) -> None:
    port = FakePort(result=result)

    code, payload, _ = _run(_client_args(workdir), FederatedRoundServices(client=port))

    assert (code, _error(payload)) == (1, "federated_service_result_invalid")


@pytest.mark.parametrize(
    ("result", "resumable"),
    [
        (RoundOperationResult(RoundOutcome.INTERRUPTED, S.COLLECTING), True),
        (RoundOperationResult(RoundOutcome.ABORTED, S.COLLECTING), False),
        (RoundOperationResult(RoundOutcome.ABORTED, S.ABORTED), False),
    ],
)
def test_interrupted_and_aborted_runs_are_reported_honestly(
    workdir: Path, result: RoundOperationResult, resumable: bool
) -> None:
    port = FakePort(result=result)

    code, payload, _ = _run(_client_args(workdir), FederatedRoundServices(client=port))

    assert code == 1
    assert payload["outcome"] == "refused"
    data = payload["data"]
    assert data["round_outcome"] == result.outcome.value
    assert data["state"] == result.state.value
    assert data["resumable"] is resumable
    assert data["state_confirmed"] is True


def test_keyboard_interrupt_is_resumable_and_unconfirmed(workdir: Path) -> None:
    port = FakePort(raise_on_execute=KeyboardInterrupt())

    code, payload, _ = _run(_client_args(workdir), FederatedRoundServices(client=port))

    assert code == 1
    data = payload["data"]
    assert data["round_outcome"] == "interrupted"
    assert data["state"] == "collecting"
    assert data["resumable"] is True
    assert data["state_confirmed"] is False


def test_service_failures_do_not_leak_exception_text(workdir: Path) -> None:
    port = FakePort(raise_on_execute=RuntimeError(CANARY))

    code, payload, text = _run(
        _client_args(workdir), FederatedRoundServices(client=port)
    )

    assert (code, _error(payload)) == (1, "federated_service_failed")
    assert CANARY not in text


# advance-coordinator --------------------------------------------------------


def _advance(root: Path, state: FederatedRoundState, target: str) -> list[str]:
    lifecycle = _lifecycle(root, state)
    return [
        "advance-coordinator",
        "--lifecycle",
        str(lifecycle),
        "--schedule",
        str(_schedule(root)),
        "--to",
        target,
        "--output",
        str(lifecycle),
        "--approve-lifecycle",
        _digest(state),
        "--at",
        IN_SUBMISSION,
    ]


def test_advance_is_unavailable_without_a_coordinator(workdir: Path) -> None:
    out = io.StringIO()
    argv = ["training", "round", *_advance(workdir, S.PLANNED, "preflight"), "--json"]

    code = _main_json(argv, out)

    assert code == 1
    assert _error(json.loads(out.getvalue())) == "federated_coordinator_unavailable"
    assert (
        FederatedRoundLifecycle.from_json((workdir / "round.json").read_text()).state
        is S.PLANNED
    )


@pytest.mark.parametrize(
    ("state", "target", "code"),
    [
        (S.EVALUATING, "promoted", "federated_promotion_unavailable"),
        (S.EVALUATING, "held", "federated_transition_invalid"),
        (S.COLLECTING, "aborted", "federated_transition_invalid"),
        (S.PLANNED, "collecting", "federated_transition_invalid"),
        (S.AGGREGATING, "collecting", "federated_transition_invalid"),
        (S.PREFLIGHT, "planned", "federated_transition_invalid"),
    ],
)
def test_advance_refuses_promotion_and_illegal_transitions(
    workdir: Path, state: FederatedRoundState, target: str, code: str
) -> None:
    port = FakePort()

    status, payload, _ = _run(
        _advance(workdir, state, target), FederatedRoundServices(coordinator=port)
    )

    assert (status, _error(payload)) == (1, code)
    assert port.calls == []


def test_advance_writes_the_confirmed_state_in_place(workdir: Path) -> None:
    port = FakePort(result=RoundOperationResult(RoundOutcome.COMPLETED, S.EVALUATING))

    code, payload, text = _run(
        _advance(workdir, S.HELD, "evaluating"),
        FederatedRoundServices(coordinator=port),
    )

    assert code == 0
    data = payload["data"]
    assert data["state_before"] == "held"
    assert data["state"] == "evaluating"
    assert data["lifecycle_digest"] == _digest(S.EVALUATING)
    assert data["lifecycle_digest_before"] == _digest(S.HELD)
    assert data["lifecycle_written"] is True
    assert data["applied_by"] == "coordinator"
    assert port.calls[-1][1].target_state is S.EVALUATING
    stored = FederatedRoundLifecycle.from_json((workdir / "round.json").read_text())
    assert stored.state is S.EVALUATING
    _assert_value_free(text)


def test_interrupted_advance_leaves_the_record_untouched(workdir: Path) -> None:
    port = FakePort(raise_on_execute=KeyboardInterrupt())
    argv = _advance(workdir, S.COLLECTING, "aggregating")
    before = (workdir / "round.json").read_bytes()

    code, payload, _ = _run(argv, FederatedRoundServices(coordinator=port))

    assert code == 1
    assert payload["data"]["round_outcome"] == "interrupted"
    assert payload["data"]["lifecycle_written"] is False
    assert (workdir / "round.json").read_bytes() == before


def test_a_record_changed_during_the_transition_is_not_overwritten(
    workdir: Path,
) -> None:
    def concurrent_writer(request: RoundOperationRequest) -> None:
        _lifecycle(workdir, S.ABORTED)

    port = FakePort(
        result=RoundOperationResult(RoundOutcome.COMPLETED, S.AGGREGATING),
        on_execute=concurrent_writer,
    )

    code, payload, _ = _run(
        _advance(workdir, S.COLLECTING, "aggregating"),
        FederatedRoundServices(coordinator=port),
    )

    assert (code, _error(payload)) == (1, "federated_manifest_stale")
    stored = FederatedRoundLifecycle.from_json((workdir / "round.json").read_text())
    assert stored.state is S.ABORTED


def test_advance_refuses_an_unrelated_existing_output(workdir: Path) -> None:
    argv = _advance(workdir, S.PLANNED, "preflight")
    other = workdir / "other.json"
    other.write_text("{}", encoding="utf-8")
    argv[argv.index("--output") + 1] = str(other)
    port = FakePort()

    code, payload, _ = _run(argv, FederatedRoundServices(coordinator=port))

    assert (code, _error(payload)) == (1, "federated_output_exists")
    assert other.read_text() == "{}"
    assert port.calls == []


def test_advance_refuses_a_finished_schedule(workdir: Path) -> None:
    argv = _advance(workdir, S.PLANNED, "preflight")
    argv[argv.index("--at") + 1] = AFTER_FINISH

    code, payload, _ = _run(argv, FederatedRoundServices(coordinator=FakePort()))

    assert (code, _error(payload)) == (1, "federated_manifest_stale")


# hold and abort -------------------------------------------------------------


def test_local_hold_updates_only_the_record(workdir: Path) -> None:
    code, payload, text = _run(_effect_args(workdir, "hold", S.EVALUATING))

    assert code == 0
    data = payload["data"]
    assert data["state"] == "held"
    assert data["applied_by"] == "local_record"
    assert data["reason_code"] == "quality_review_required"
    assert data["resumable"] is True
    assert data["egress_count"] == 0
    assert data["allowed_transitions"] == ["evaluating", "aborted"]
    stored = FederatedRoundLifecycle.from_json((workdir / "round.json").read_text())
    assert stored.state is S.HELD
    _assert_value_free(text)


@pytest.mark.parametrize(
    "state", [S.PLANNED, S.PREFLIGHT, S.COLLECTING, S.AGGREGATING, S.HELD]
)
def test_hold_needs_an_evaluating_round(
    workdir: Path, state: FederatedRoundState
) -> None:
    code, payload, _ = _run(_effect_args(workdir, "hold", state))

    assert (code, _error(payload)) == (1, "federated_transition_invalid")


@pytest.mark.parametrize(
    "state", [S.PLANNED, S.PREFLIGHT, S.COLLECTING, S.AGGREGATING, S.EVALUATING, S.HELD]
)
def test_local_abort_reaches_the_terminal_state(
    workdir: Path, state: FederatedRoundState
) -> None:
    code, payload, _ = _run(_effect_args(workdir, "abort", state))

    assert code == 0
    data = payload["data"]
    assert data["state"] == "aborted"
    assert data["terminal"] is True
    assert data["resumable"] is False
    assert data["allowed_transitions"] == []
    assert data["reason_code"] == "operator_cancelled"


def test_hold_and_abort_go_through_an_injected_coordinator(workdir: Path) -> None:
    port = FakePort(result=RoundOperationResult(RoundOutcome.COMPLETED, S.ABORTED))

    code, payload, _ = _run(
        _effect_args(workdir, "abort", S.COLLECTING),
        FederatedRoundServices(coordinator=port),
    )

    assert code == 0
    assert payload["data"]["applied_by"] == "coordinator"
    request = port.calls[-1][1]
    assert request.action is RoundAction.ABORT
    assert request.reason_code.value == "operator_cancelled"
    assert request.allow_egress is False


def test_coordinator_budget_refusal_blocks_a_hold(workdir: Path) -> None:
    port = FakePort(preflight_reason="budget_exhausted")
    argv = _effect_args(workdir, "hold", S.EVALUATING)

    code, payload, _ = _run(argv, FederatedRoundServices(coordinator=port))

    assert (code, _error(payload)) == (1, "federated_budget_exhausted")
    stored = FederatedRoundLifecycle.from_json((workdir / "round.json").read_text())
    assert stored.state is S.EVALUATING


# evidence -------------------------------------------------------------------


def test_evidence_is_unavailable_without_an_exporter(workdir: Path) -> None:
    output = workdir / "evidence.json"

    code, payload, _ = _run(
        [
            "evidence",
            "--lifecycle",
            str(_lifecycle(workdir, S.PROMOTED)),
            "--output",
            str(output),
        ]
    )

    assert (code, _error(payload)) == (1, "federated_evidence_unavailable")
    assert not output.exists()


def test_evidence_reports_the_exporter_digest(workdir: Path) -> None:
    port = FakePort(result=RoundEvidenceResult(EVIDENCE, signed=True))
    output = workdir / "evidence.json"

    code, payload, text = _run(
        [
            "evidence",
            "--lifecycle",
            str(_lifecycle(workdir, S.ABORTED)),
            "--output",
            str(output),
        ],
        FederatedRoundServices(evidence=port),
    )

    assert code == 0
    data = payload["data"]
    assert data["evidence_digest"] == EVIDENCE
    assert data["signed"] is True
    assert data["evidence_written"] is True
    _assert_value_free(text)

    port.result = RoundEvidenceResult("sha256:short", signed=True)
    output.unlink()
    code, payload, _ = _run(
        [
            "evidence",
            "--lifecycle",
            str(workdir / "round.json"),
            "--output",
            str(output),
        ],
        FederatedRoundServices(evidence=port),
    )
    assert (code, _error(payload)) == (1, "federated_service_result_invalid")


# Contract -------------------------------------------------------------------


def test_error_table_uses_documented_exit_codes_and_value_free_messages() -> None:
    for code, (message, exit_code) in ROUND_ERRORS.items():
        assert code.startswith("federated_")
        assert exit_code in {1, 2}
        assert message.endswith(".")
        assert "\n" not in message


def test_text_mode_writes_no_paths(workdir: Path) -> None:
    out = io.StringIO()
    code = run_training_round_cli(
        ["inspect", "--lifecycle", str(_lifecycle(workdir, S.COLLECTING))],
        stdout=out,
    )

    assert code == 0
    assert "training round inspect" in out.getvalue()
    assert CANARY not in out.getvalue()


def test_module_declares_the_private_learning_stability_literal() -> None:
    declared = read_module_stability(training_rounds.__file__)

    assert declared == {
        "level": "experimental",
        "feature": "private_learning",
        "ga_target": "7.0",
    }
