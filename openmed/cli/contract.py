"""Deterministic, value-free fixtures for the CLI machine contract.

The fixtures exercise only the shared JSON envelope helpers.  They deliberately
do not call a model, read a user file, or resolve a remote resource.  This keeps
the contract gate useful in release automation even when the local model cache
is empty or the network is unavailable.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from io import StringIO
from typing import Any

from ._output import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    CliError,
    emit,
    emit_error,
)

VALIDATION_ERROR_CODE = "invalid_discovery_config"
VALIDATION_ERROR_MESSAGE = (
    "The structured discovery configuration does not match the input schema."
)
OFFLINE_ERROR_CODE = "offline_unavailable"
OFFLINE_ERROR_MESSAGE = "The requested operation requires a local model cache."
PRIVACY_POLICY_ERROR_CODE = "release_policy_failed"
PRIVACY_POLICY_ERROR_MESSAGE = (
    "Structured release does not meet the configured privacy policy; "
    "the aggregate assessment was written to the requested output."
)


@dataclass(frozen=True)
class CliContractFixture:
    """One synthetic command outcome pinned by the machine contract.

    A fixture contains only command metadata and an aggregate result.  It never
    stores command input, paths, exception details, or record-level values.

    Args:
        name: Stable scenario identifier used by the test gate.
        command: Space-separated command path exposed in the JSON envelope.
        expected_exit_code: Process status expected for this scenario.
        data: Metadata-only success payload, or ``None`` for an error case.
        error_code: Stable error category for an error case.
        error_message: Value-free error message for an error case.
    """

    name: str
    command: str
    expected_exit_code: int
    data: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    outcome: str | None = None

    def __post_init__(self) -> None:
        if not self.name or self.name != self.name.strip():
            raise ValueError("fixture names must be non-empty and trimmed")
        if not self.command or self.command != self.command.strip():
            raise ValueError("command paths must be non-empty and trimmed")
        if self.expected_exit_code not in {EXIT_OK, EXIT_ERROR, EXIT_USAGE}:
            raise ValueError("fixtures must use one of the documented exit codes")

        has_data = self.data is not None
        has_error = self.error_code is not None or self.error_message is not None
        if has_data == has_error:
            raise ValueError("a fixture must describe either success or failure")

        if self.expected_exit_code == EXIT_OK and not has_data:
            raise ValueError("successful fixtures must provide data")
        if self.outcome not in {None, "completed", "refused", "check_failed", "failed"}:
            raise ValueError("fixture outcome is invalid")
        if (
            self.expected_exit_code != EXIT_OK
            and not has_error
            and self.outcome not in {"refused", "check_failed"}
        ):
            raise ValueError("failed fixtures must provide an error")
        if self.outcome in {"refused", "check_failed"} and (
            not has_data or self.expected_exit_code != EXIT_ERROR
        ):
            raise ValueError("negative outcomes require data and exit 1")
        if self.outcome == "completed" and self.expected_exit_code != EXIT_OK:
            raise ValueError("completed outcomes require exit 0")
        if self.outcome == "failed" and not has_error:
            raise ValueError("failed outcomes require an error")

        if self.data is not None:
            object.__setattr__(self, "data", _copy_json_object(self.data))
        else:
            if not self.error_code or not self.error_code.strip():
                raise ValueError("failed fixtures must provide an error code")
            if not self.error_message or not self.error_message.strip():
                raise ValueError("failed fixtures must provide an error message")
            if any(character in self.error_message for character in "\r\n"):
                raise ValueError("fixture error messages must be single-line")

    @property
    def expected_payload(self) -> dict[str, Any]:
        """Return the exact JSON envelope expected for this fixture."""

        if self.data is not None:
            payload = {
                "ok": True,
                "command": self.command,
                "data": _copy_json_object(self.data),
            }
        else:
            payload = {
                "ok": False,
                "command": self.command,
                "error": {
                    "code": self.error_code,
                    "message": self.error_message,
                },
            }
        if self.outcome is not None:
            payload["outcome"] = self.outcome
        return payload


@dataclass(frozen=True)
class CliContractResult:
    """Rendered result returned by :func:`render_contract_fixture`."""

    exit_code: int
    payload: dict[str, Any]
    json_text: str


def render_contract_fixture(fixture: CliContractFixture) -> CliContractResult:
    """Render one fixture through the production JSON envelope helpers.

    This function is intentionally local-only.  Its only side effect is
    writing one JSON document to an in-memory stream.
    """

    if not isinstance(fixture, CliContractFixture):
        raise TypeError("fixture must be a CliContractFixture")

    args = argparse.Namespace(json_output=True, command_path=fixture.command)
    stream = StringIO()
    if fixture.data is not None:
        exit_code = emit(
            args,
            _copy_json_object(fixture.data),
            stream=stream,
            outcome=fixture.outcome,
        )
    else:
        error = CliError(
            fixture.error_message or "Contract fixture failed.",
            code=fixture.error_code or "error",
            exit_code=fixture.expected_exit_code,
        )
        exit_code = emit_error(args, error, json_stream=stream)

    json_text = stream.getvalue()
    payload = json.loads(json_text)
    if not isinstance(payload, dict):  # pragma: no cover - guarded by helpers
        raise ValueError("CLI contract output must be a JSON object")
    return CliContractResult(
        exit_code=exit_code,
        payload=payload,
        json_text=json_text,
    )


def _copy_json_object(value: dict[str, Any]) -> dict[str, Any]:
    try:
        serialized = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
        restored = json.loads(serialized)
    except (TypeError, ValueError):
        raise ValueError("fixture data must be a finite JSON object") from None
    if type(restored) is not dict:
        raise ValueError("fixture data must be a finite JSON object")
    return restored


SUCCESS_FIXTURE = CliContractFixture(
    name="success",
    command="models list",
    expected_exit_code=EXIT_OK,
    data={"count": 0, "models": []},
)

VALIDATION_FAILURE_FIXTURE = CliContractFixture(
    name="validation",
    command="risk discover",
    expected_exit_code=EXIT_USAGE,
    error_code=VALIDATION_ERROR_CODE,
    error_message=VALIDATION_ERROR_MESSAGE,
)

OFFLINE_FAILURE_FIXTURE = CliContractFixture(
    name="offline",
    command="models pull",
    expected_exit_code=EXIT_ERROR,
    error_code=OFFLINE_ERROR_CODE,
    error_message=OFFLINE_ERROR_MESSAGE,
)

PRIVACY_POLICY_FAILURE_FIXTURE = CliContractFixture(
    name="privacy_policy",
    command="risk assess",
    expected_exit_code=EXIT_ERROR,
    error_code=PRIVACY_POLICY_ERROR_CODE,
    error_message=PRIVACY_POLICY_ERROR_MESSAGE,
)

TRAINING_ROUND_SCHEMA_VERSION = "openmed.cli.training_round.v1"
_TRAINING_ROUND_SCHEDULE_DIGEST = (
    "sha256:cf61c581ba0d5da891c0aed31d8a8c082158cfc7bf7a3a81fd18dbeae722b35a"
)
_TRAINING_ROUND_LIFECYCLE_DIGESTS = {
    "planned": (
        "sha256:8cab90c6b789293238a1b36d3c431128c58ac18d1d72a29863857a82621bae56"
    ),
    "collecting": (
        "sha256:78ef4fbe0b64f376a20e3391920029cc018b8e427dbbc5f88792918ab95e0052"
    ),
    "aggregating": (
        "sha256:e4749bf75697321e012d885ae8f906e28637989bf058add38bf8ac7e9802f849"
    ),
    "evaluating": (
        "sha256:f21d23e5aa725e019ca8ad660985e1da771acffbce0fbb6df04160fac9658843"
    ),
    "held": "sha256:bc632781d3421096925b1b7c059b24c49d31cb595359dfb4371766940af05dac",
    "aborted": (
        "sha256:7afad142acfebbabe6359219e1203af85f5e09556d1347596cf3667bea84aed0"
    ),
}
_TRAINING_ROUND_FORWARD_PATH = [
    "planned",
    "preflight",
    "collecting",
    "aggregating",
    "evaluating",
]

PRIVATE_LEARNING_COMMAND_PATHS = (
    "training round plan",
    "training round inspect",
    "training round run-client",
    "training round advance-coordinator",
    "training round hold",
    "training round abort",
    "training round evidence",
)
"""Every private-learning leaf command pinned by the contract."""

PRIVATE_LEARNING_COMMAND_REGISTRARS = (
    "openmed.cli.training_rounds:add_training_round_commands",
)
"""Registrars of private-learning commands; each must add ``--json`` itself."""


def _training_round_state(
    action: str, state: str, allowed: list[str], *, terminal: bool = False
) -> dict[str, Any]:
    return {
        "schema_version": TRAINING_ROUND_SCHEMA_VERSION,
        "action": action,
        "state": state,
        "terminal": terminal,
        "resumable": not terminal,
        "allowed_transitions": allowed,
        "lifecycle_digest": _TRAINING_ROUND_LIFECYCLE_DIGESTS[state],
    }


def _training_round_effect(
    action: str,
    *,
    before: str,
    after: str,
    allowed: list[str],
    applied_by: str,
    round_outcome: str = "completed",
    confirmed: bool = True,
    reason_code: str | None = None,
    written: bool = True,
) -> dict[str, Any]:
    terminal = after == "aborted"
    return {
        **_training_round_state(action, after, allowed, terminal=terminal),
        "state_before": before,
        "lifecycle_digest_before": _TRAINING_ROUND_LIFECYCLE_DIGESTS[before],
        "round_outcome": round_outcome,
        "state_confirmed": confirmed,
        "resumable": not terminal,
        "applied_by": applied_by,
        "reason_code": reason_code,
        "egress_allowed": False,
        "egress_count": 0,
        "published": False,
        "lifecycle_written": written,
        "evidence_digests": [],
    }


def _training_round_plan(*, stale: bool) -> dict[str, Any]:
    return {
        **_training_round_state("plan", "planned", ["preflight", "aborted"]),
        "schedule_digest": _TRAINING_ROUND_SCHEDULE_DIGEST,
        "active_phase": None if stale else "enrollment",
        "next_phase": None if stale else "update_submission",
        "stale": stale,
        "checks": [
            {"name": "schedule_current", "passed": not stale},
            {"name": "lifecycle_active", "passed": True},
        ],
        "lifecycle_path": list(_TRAINING_ROUND_FORWARD_PATH),
        "lifecycle_written": False,
    }


_PRIVATE_LEARNING_ERRORS = (
    (
        "federated_input_unreadable",
        "training round inspect",
        EXIT_USAGE,
        "A required local input could not be read.",
    ),
    (
        "federated_lifecycle_invalid",
        "training round inspect",
        EXIT_USAGE,
        "The round lifecycle record is invalid.",
    ),
    (
        "federated_schedule_invalid",
        "training round plan",
        EXIT_USAGE,
        "The round schedule is invalid.",
    ),
    (
        "federated_update_policy_invalid",
        "training round run-client",
        EXIT_USAGE,
        "The update policy is invalid.",
    ),
    (
        "federated_update_invalid",
        "training round run-client",
        EXIT_USAGE,
        "The update metadata does not satisfy the update policy.",
    ),
    (
        "federated_timestamp_invalid",
        "training round plan",
        EXIT_USAGE,
        "The --at value must be a canonical UTC timestamp.",
    ),
    (
        "federated_status_invalid",
        "training round inspect",
        EXIT_USAGE,
        "The aggregate round status inputs are invalid.",
    ),
    (
        "federated_approval_required",
        "training round hold",
        EXIT_USAGE,
        "Effects require --approve-lifecycle with the inspected lifecycle digest.",
    ),
    (
        "federated_approval_mismatch",
        "training round abort",
        EXIT_ERROR,
        "The approved lifecycle digest does not match the current record.",
    ),
    (
        "federated_round_terminal",
        "training round abort",
        EXIT_ERROR,
        "The round is in a terminal state.",
    ),
    (
        "federated_transition_invalid",
        "training round hold",
        EXIT_ERROR,
        "The requested lifecycle transition is not allowed.",
    ),
    (
        "federated_promotion_unavailable",
        "training round advance-coordinator",
        EXIT_ERROR,
        "Promotion needs a private-model promotion decision and is not available "
        "from this command.",
    ),
    (
        "federated_phase_mismatch",
        "training round run-client",
        EXIT_ERROR,
        "The round is not in a phase that allows this action.",
    ),
    (
        "federated_manifest_stale",
        "training round advance-coordinator",
        EXIT_ERROR,
        "The round schedule has finished or the round record changed.",
    ),
    (
        "federated_adapter_unavailable",
        "training round run-client",
        EXIT_ERROR,
        "The local training adapter is unavailable.",
    ),
    (
        "federated_budget_exhausted",
        "training round run-client",
        EXIT_ERROR,
        "The privacy budget for this round is exhausted.",
    ),
    (
        "federated_client_unavailable",
        "training round run-client",
        EXIT_ERROR,
        "No federated client runner is configured.",
    ),
    (
        "federated_coordinator_unavailable",
        "training round advance-coordinator",
        EXIT_ERROR,
        "No federated round coordinator is configured.",
    ),
    (
        "federated_evidence_unavailable",
        "training round evidence",
        EXIT_ERROR,
        "Signed round evidence export is not configured.",
    ),
    (
        "federated_service_failed",
        "training round run-client",
        EXIT_ERROR,
        "The federated round service failed.",
    ),
    (
        "federated_service_result_invalid",
        "training round run-client",
        EXIT_ERROR,
        "The federated round service returned an invalid result.",
    ),
    (
        "federated_output_exists",
        "training round plan",
        EXIT_ERROR,
        "The output file already exists.",
    ),
    (
        "federated_output_unwritable",
        "training round plan",
        EXIT_ERROR,
        "The output file could not be written.",
    ),
)

PRIVATE_LEARNING_CONTRACT_FIXTURES = (
    CliContractFixture(
        name="training_round_plan_completed",
        command="training round plan",
        expected_exit_code=EXIT_OK,
        outcome="completed",
        data=_training_round_plan(stale=False),
    ),
    CliContractFixture(
        name="training_round_plan_check_failed",
        command="training round plan",
        expected_exit_code=EXIT_ERROR,
        outcome="check_failed",
        data=_training_round_plan(stale=True),
    ),
    CliContractFixture(
        name="training_round_inspect_completed",
        command="training round inspect",
        expected_exit_code=EXIT_OK,
        outcome="completed",
        data={
            **_training_round_state(
                "inspect", "collecting", ["aggregating", "aborted"]
            ),
            "schedule_digest": _TRAINING_ROUND_SCHEDULE_DIGEST,
            "active_phase": "update_submission",
            "next_phase": "aggregation",
            "stale": False,
            "status": None,
        },
    ),
    CliContractFixture(
        name="training_round_run_client_completed",
        command="training round run-client",
        expected_exit_code=EXIT_OK,
        outcome="completed",
        data=_training_round_effect(
            "run-client",
            before="collecting",
            after="collecting",
            allowed=["aggregating", "aborted"],
            applied_by="client",
            written=False,
        ),
    ),
    CliContractFixture(
        name="training_round_run_client_interrupted",
        command="training round run-client",
        expected_exit_code=EXIT_ERROR,
        outcome="refused",
        data=_training_round_effect(
            "run-client",
            before="collecting",
            after="collecting",
            allowed=["aggregating", "aborted"],
            applied_by="client",
            round_outcome="interrupted",
            confirmed=False,
            written=False,
        ),
    ),
    CliContractFixture(
        name="training_round_advance_completed",
        command="training round advance-coordinator",
        expected_exit_code=EXIT_OK,
        outcome="completed",
        data=_training_round_effect(
            "advance-coordinator",
            before="collecting",
            after="aggregating",
            allowed=["evaluating", "aborted"],
            applied_by="coordinator",
        ),
    ),
    CliContractFixture(
        name="training_round_hold_completed",
        command="training round hold",
        expected_exit_code=EXIT_OK,
        outcome="completed",
        data=_training_round_effect(
            "hold",
            before="evaluating",
            after="held",
            allowed=["evaluating", "aborted"],
            applied_by="local_record",
            reason_code="quality_review_required",
        ),
    ),
    CliContractFixture(
        name="training_round_abort_completed",
        command="training round abort",
        expected_exit_code=EXIT_OK,
        outcome="completed",
        data=_training_round_effect(
            "abort",
            before="collecting",
            after="aborted",
            allowed=[],
            applied_by="local_record",
            reason_code="operator_cancelled",
        ),
    ),
    CliContractFixture(
        name="training_round_evidence_completed",
        command="training round evidence",
        expected_exit_code=EXIT_OK,
        outcome="completed",
        data={
            **_training_round_state("evidence", "aborted", [], terminal=True),
            "evidence_digest": "sha256:" + "c" * 64,
            "evidence_written": True,
            "signed": True,
        },
    ),
    *(
        CliContractFixture(
            name=code,
            command=command,
            expected_exit_code=exit_code,
            error_code=code,
            error_message=message,
        )
        for code, command, exit_code, message in _PRIVATE_LEARNING_ERRORS
    ),
)
"""Pinned outcomes of the experimental ``training round`` commands.

Success data comes from fixed synthetic lifecycle and schedule records; the
digests are those records' digests. There is one error fixture per stable
error code.
"""

CONTRACT_FIXTURES = (
    SUCCESS_FIXTURE,
    VALIDATION_FAILURE_FIXTURE,
    OFFLINE_FAILURE_FIXTURE,
    PRIVACY_POLICY_FAILURE_FIXTURE,
    CliContractFixture(
        name="brief_needs_review",
        command="brief",
        expected_exit_code=EXIT_OK,
        outcome="completed",
        data={
            "status": "needs_review",
            "refusal_reason": None,
            "summary_characters": 0,
            "digest": "sha256:" + "0" * 64,
        },
    ),
    CliContractFixture(
        name="brief_refused",
        command="brief",
        expected_exit_code=EXIT_ERROR,
        outcome="refused",
        data={
            "status": "refused",
            "refusal_reason": "review_required",
            "summary_characters": 0,
            "digest": "sha256:" + "0" * 64,
        },
    ),
    CliContractFixture(
        name="brief_failed",
        command="brief",
        expected_exit_code=EXIT_ERROR,
        outcome="failed",
        error_code="brief_failed",
        error_message="Brief request or output failed.",
    ),
    CliContractFixture(
        name="doctor_check_failed",
        command="doctor",
        expected_exit_code=EXIT_ERROR,
        outcome="check_failed",
        data={"checks": [], "has_failure": True},
    ),
    CliContractFixture(
        name="fhir_check_failed",
        command="fhir validate",
        expected_exit_code=EXIT_ERROR,
        outcome="check_failed",
        data={"valid": False},
    ),
    *PRIVATE_LEARNING_CONTRACT_FIXTURES,
)


__all__ = [
    "CONTRACT_FIXTURES",
    "OFFLINE_ERROR_CODE",
    "OFFLINE_ERROR_MESSAGE",
    "OFFLINE_FAILURE_FIXTURE",
    "PRIVATE_LEARNING_COMMAND_PATHS",
    "PRIVATE_LEARNING_COMMAND_REGISTRARS",
    "PRIVATE_LEARNING_CONTRACT_FIXTURES",
    "PRIVACY_POLICY_ERROR_CODE",
    "PRIVACY_POLICY_ERROR_MESSAGE",
    "PRIVACY_POLICY_FAILURE_FIXTURE",
    "SUCCESS_FIXTURE",
    "TRAINING_ROUND_SCHEMA_VERSION",
    "VALIDATION_ERROR_CODE",
    "VALIDATION_ERROR_MESSAGE",
    "VALIDATION_FAILURE_FIXTURE",
    "CliContractFixture",
    "CliContractResult",
    "render_contract_fixture",
]
