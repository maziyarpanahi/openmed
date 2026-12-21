"""Local operator commands for the federated training round lifecycle.

``openmed training round`` binds the released federated metadata modules
(:mod:`openmed.training.federated_round`, ``federated_schedule``,
``federated_status`` and ``federated_update_metadata``) to seven commands:

* ``plan`` and ``inspect`` are read-only. They validate local lifecycle and
  schedule records, report the lifecycle digest an operator approves, and
  never call a lifecycle service, so they cannot start training.
* ``run-client`` and ``advance-coordinator`` call an injected client runner or
  round coordinator. Without one they fail with
  ``federated_client_unavailable`` or ``federated_coordinator_unavailable``.
* ``hold`` and ``abort`` go through an injected coordinator when there is
  one, and otherwise update only the local lifecycle record.
* ``evidence`` calls an injected signed-evidence exporter and otherwise fails
  with ``federated_evidence_unavailable``.

Every effect needs ``--approve-lifecycle`` set to the lifecycle digest the
operator inspected, so an approval given for one state cannot be used after
the round moved to another. The digest covers only the record's schema
version and state; it confirms what the operator saw and is not a credential
for a particular round or action. Manifests, schedules, update metadata,
adapters and budgets are checked before any service runs. Interruptions are
reported as resumable or aborted, never as completed. No command publishes a
model, and no command lets a service send anything off the site unless
``--allow-egress`` is given.

Output carries only states, phases, controlled codes, counts at or above the
minimum group size, and digests. It never contains paths, timestamps,
identifiers or input values. The commands are experimental and part of the
``private_learning`` feature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import IO, Any, Final, Mapping, NoReturn, Protocol

from openmed.training.federated_round import (
    FEDERATED_ROUND_STATES,
    FederatedRoundLifecycle,
    FederatedRoundState,
    FederatedRoundStateError,
    allowed_round_transitions,
    can_transition_round,
)
from openmed.training.federated_schedule import (
    FederatedRoundSchedule,
    FederatedScheduleError,
    FederatedSchedulePhase,
)
from openmed.training.federated_status import (
    DEFAULT_FEDERATED_MINIMUM_GROUP_SIZE,
    FederatedRoundReasonCode,
    FederatedRoundStatusError,
    build_federated_round_status,
)
from openmed.training.federated_update_metadata import (
    FederatedParameterMetadata,
    FederatedUpdateMetadata,
    FederatedUpdateMetadataError,
    FederatedUpdatePolicy,
)

from ._output import EXIT_ERROR, EXIT_USAGE, CliError, add_json_flag, emit

# Windows opens descriptors in text mode unless O_BINARY is set, which would
# turn every written newline into CRLF; POSIX has no such flag.
_O_BINARY: Final = getattr(os, "O_BINARY", 0)

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

TRAINING_ROUND_CLI_SCHEMA_VERSION: Final = "openmed.cli.training_round.v1"
"""Version of the ``data`` object every ``training round`` command emits."""

MAX_ROUND_INPUT_BYTES: Final = 1024 * 1024
"""Largest local input file a command reads."""

MAX_EVIDENCE_DIGESTS: Final = 64
"""Most evidence digests a service result may report."""

ROUND_COMMANDS: Final = (
    "plan",
    "inspect",
    "run-client",
    "advance-coordinator",
    "hold",
    "abort",
    "evidence",
)
"""Leaf commands registered under ``openmed training round``."""

ROUND_ERRORS: Final[Mapping[str, tuple[str, int]]] = MappingProxyType(
    {
        "federated_input_unreadable": (
            "A required local input could not be read.",
            EXIT_USAGE,
        ),
        "federated_lifecycle_invalid": (
            "The round lifecycle record is invalid.",
            EXIT_USAGE,
        ),
        "federated_schedule_invalid": ("The round schedule is invalid.", EXIT_USAGE),
        "federated_update_policy_invalid": (
            "The update policy is invalid.",
            EXIT_USAGE,
        ),
        "federated_update_invalid": (
            "The update metadata does not satisfy the update policy.",
            EXIT_USAGE,
        ),
        "federated_timestamp_invalid": (
            "The --at value must be a canonical UTC timestamp.",
            EXIT_USAGE,
        ),
        "federated_status_invalid": (
            "The aggregate round status inputs are invalid.",
            EXIT_USAGE,
        ),
        "federated_approval_required": (
            "Effects require --approve-lifecycle with the inspected lifecycle digest.",
            EXIT_USAGE,
        ),
        "federated_approval_mismatch": (
            "The approved lifecycle digest does not match the current record.",
            EXIT_ERROR,
        ),
        "federated_round_terminal": (
            "The round is in a terminal state.",
            EXIT_ERROR,
        ),
        "federated_transition_invalid": (
            "The requested lifecycle transition is not allowed.",
            EXIT_ERROR,
        ),
        "federated_promotion_unavailable": (
            "Promotion needs a private-model promotion decision and is not "
            "available from this command.",
            EXIT_ERROR,
        ),
        "federated_phase_mismatch": (
            "The round is not in a phase that allows this action.",
            EXIT_ERROR,
        ),
        "federated_manifest_stale": (
            "The round schedule has finished or the round record changed.",
            EXIT_ERROR,
        ),
        "federated_adapter_unavailable": (
            "The local training adapter is unavailable.",
            EXIT_ERROR,
        ),
        "federated_budget_exhausted": (
            "The privacy budget for this round is exhausted.",
            EXIT_ERROR,
        ),
        "federated_client_unavailable": (
            "No federated client runner is configured.",
            EXIT_ERROR,
        ),
        "federated_coordinator_unavailable": (
            "No federated round coordinator is configured.",
            EXIT_ERROR,
        ),
        "federated_evidence_unavailable": (
            "Signed round evidence export is not configured.",
            EXIT_ERROR,
        ),
        "federated_service_failed": (
            "The federated round service failed.",
            EXIT_ERROR,
        ),
        "federated_service_result_invalid": (
            "The federated round service returned an invalid result.",
            EXIT_ERROR,
        ),
        "federated_output_exists": (
            "The output file already exists.",
            EXIT_ERROR,
        ),
        "federated_output_unwritable": (
            "The output file could not be written.",
            EXIT_ERROR,
        ),
    }
)
"""Every stable error code the commands raise, with its message and exit."""

_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_HOLD_REASONS: Final = (
    FederatedRoundReasonCode.PRIVACY_REVIEW_REQUIRED,
    FederatedRoundReasonCode.QUALITY_REVIEW_REQUIRED,
    FederatedRoundReasonCode.POLICY_REVIEW_REQUIRED,
)
_ABORT_REASONS: Final = (
    FederatedRoundReasonCode.QUORUM_NOT_MET,
    FederatedRoundReasonCode.PRIVACY_GATE_FAILED,
    FederatedRoundReasonCode.QUALITY_GATE_FAILED,
    FederatedRoundReasonCode.POLICY_GATE_FAILED,
    FederatedRoundReasonCode.OPERATOR_CANCELLED,
    FederatedRoundReasonCode.ROUND_ERROR,
)
_FORWARD_PATH: Final = (
    FederatedRoundState.PLANNED,
    FederatedRoundState.PREFLIGHT,
    FederatedRoundState.COLLECTING,
    FederatedRoundState.AGGREGATING,
    FederatedRoundState.EVALUATING,
)
_POLICY_FIELDS: Final = frozenset(
    {
        "adapter_format",
        "max_total_elements",
        "model_digest",
        "parameters",
        "require_clipped",
    }
)


class RoundAction(str, Enum):
    """The effect a lifecycle service is asked to perform."""

    RUN_CLIENT = "run_client"
    ADVANCE_COORDINATOR = "advance_coordinator"
    HOLD = "hold"
    ABORT = "abort"

    def __str__(self) -> str:
        return self.value


class RoundOutcome(str, Enum):
    """How a lifecycle service reports the end of one operation."""

    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    ABORTED = "aborted"

    def __str__(self) -> str:
        return self.value


PREFLIGHT_REASONS: Final = (
    "ready",
    "adapter_unavailable",
    "budget_exhausted",
    "manifest_stale",
)
"""Reasons a service preflight may return; anything but ``ready`` stops."""

_PREFLIGHT_ERRORS: Final = MappingProxyType(
    {
        "adapter_unavailable": "federated_adapter_unavailable",
        "budget_exhausted": "federated_budget_exhausted",
        "manifest_stale": "federated_manifest_stale",
    }
)


@dataclass(frozen=True)
class RoundOperationRequest:
    """Validated, metadata-only input handed to a lifecycle service.

    Attributes:
        action: The requested effect.
        lifecycle: The current lifecycle record.
        lifecycle_digest: Digest of ``lifecycle`` that the operator approved.
        schedule_digest: Digest of the round schedule, when one applies.
        at: The UTC instant the command evaluated the schedule at.
        target_state: Lifecycle state requested by a transition.
        reason_code: Hold or abort reason.
        update: Update metadata already validated against the update policy.
        allow_egress: Whether the operator allowed the service to submit an
            update or message another site.
    """

    action: RoundAction
    lifecycle: FederatedRoundLifecycle
    lifecycle_digest: str
    schedule_digest: str | None
    at: datetime
    target_state: FederatedRoundState | None = None
    reason_code: FederatedRoundReasonCode | None = None
    update: FederatedUpdateMetadata | None = None
    allow_egress: bool = False


@dataclass(frozen=True)
class RoundPreflight:
    """A service's answer to whether an operation can start.

    Attributes:
        reason: One of :data:`PREFLIGHT_REASONS`.
    """

    reason: str


@dataclass(frozen=True)
class RoundOperationResult:
    """A service's metadata-only account of one operation.

    Attributes:
        outcome: Completed, interrupted (resumable) or aborted.
        state: Lifecycle state of the round after the operation.
        egress_count: Updates submitted or messages sent off the site.
        published: Whether a model was published. The commands treat ``True``
            as an invalid result; they never authorize publication.
        evidence_digests: ``sha256:`` digests of evidence the service wrote.
    """

    outcome: RoundOutcome
    state: FederatedRoundState
    egress_count: int = 0
    published: bool = False
    evidence_digests: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoundEvidenceRequest:
    """Input handed to a signed-evidence exporter.

    Attributes:
        lifecycle: The current lifecycle record.
        lifecycle_digest: Digest of ``lifecycle``.
        output: Local file the exporter writes the evidence to.
    """

    lifecycle: FederatedRoundLifecycle
    lifecycle_digest: str
    output: Path


@dataclass(frozen=True)
class RoundEvidenceResult:
    """A signed-evidence exporter's account of one export.

    Attributes:
        evidence_digest: ``sha256:`` digest of the written evidence.
        signed: Whether the evidence carries a verified signature.
    """

    evidence_digest: str
    signed: bool


class FederatedClientPort(Protocol):
    """A local client runner that trains and optionally submits one update."""

    def preflight(self, request: RoundOperationRequest) -> RoundPreflight:
        """Check adapters, budgets and manifests before any work starts."""

    def run(self, request: RoundOperationRequest) -> RoundOperationResult:
        """Run the client step of one round."""


class FederatedCoordinatorPort(Protocol):
    """A round coordinator that owns lifecycle transitions."""

    def preflight(self, request: RoundOperationRequest) -> RoundPreflight:
        """Check fencing, budgets and manifests before a transition."""

    def transition(self, request: RoundOperationRequest) -> RoundOperationResult:
        """Move the round to ``request.target_state``."""


class FederatedEvidencePort(Protocol):
    """An exporter of signed round evidence."""

    def export(self, request: RoundEvidenceRequest) -> RoundEvidenceResult:
        """Write signed evidence for the round to ``request.output``."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class FederatedRoundServices:
    """Lifecycle services injected into the commands.

    Every service is optional. The default instance has none, so effects that
    need a service report it as unavailable.

    Attributes:
        client: Client runner used by ``run-client``.
        coordinator: Coordinator used by ``advance-coordinator``, ``hold``
            and ``abort``.
        evidence: Signed-evidence exporter used by ``evidence``.
        clock: Source of the current UTC time when ``--at`` is not given.
    """

    client: FederatedClientPort | None = None
    coordinator: FederatedCoordinatorPort | None = None
    evidence: FederatedEvidencePort | None = None
    clock: Callable[[], datetime] = field(default=_utc_now)


# ---------------------------------------------------------------------------
# Parser registration
# ---------------------------------------------------------------------------


def add_training_round_commands(
    subparsers: argparse._SubParsersAction,
    *,
    services: FederatedRoundServices | None = None,
) -> argparse.ArgumentParser:
    """Register ``openmed training round`` and its leaf commands.

    The ``training`` group is reused when another module already registered
    it, so other ``openmed training`` commands can share it.

    Args:
        subparsers: The top-level subparsers action.
        services: Lifecycle services to bind. Defaults to none.

    Returns:
        The ``round`` parser.
    """

    training = _training_group(subparsers)
    round_parser = training.add_parser(
        "round",
        help="Experimental: plan, inspect and operate federated rounds locally.",
        description=(
            "Experimental private-learning operator commands. plan and inspect "
            "are read-only; effects need --approve-lifecycle."
        ),
    )
    leaves = round_parser.add_subparsers(dest="round_command", required=True)
    _add_leaves(leaves, services or FederatedRoundServices(), "training round")
    return round_parser


def build_training_round_parser(
    services: FederatedRoundServices | None = None,
) -> argparse.ArgumentParser:
    """Build a standalone parser for the ``training round`` leaf commands.

    Args:
        services: Lifecycle services to bind. Defaults to none.

    Returns:
        A parser whose first argument is the leaf command name.
    """

    parser = argparse.ArgumentParser(
        prog="openmed training round",
        description="Experimental federated round operator commands.",
    )
    leaves = parser.add_subparsers(dest="round_command", required=True)
    _add_leaves(leaves, services or FederatedRoundServices(), "training round")
    return parser


def run_training_round_cli(
    argv: Sequence[str],
    *,
    services: FederatedRoundServices | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
) -> int:
    """Run one ``training round`` leaf command with injected services.

    Args:
        argv: Leaf command and its arguments, for example
            ``["inspect", "--lifecycle", "round.json", "--json"]``.
        services: Lifecycle services to bind. Defaults to none.
        stdout: Stream for results and JSON errors.
        stderr: Stream for text errors.

    Returns:
        The documented process exit status.
    """

    from ._output import emit_error

    parser = build_training_round_parser(services)
    args = parser.parse_args(list(argv))
    try:
        return args.handler(args, stdout=stdout)
    except CliError as error:
        return emit_error(args, error, json_stream=stdout, text_stream=stderr)


def _training_group(
    subparsers: argparse._SubParsersAction,
) -> argparse._SubParsersAction:
    training = subparsers.choices.get("training")
    if training is None:
        training = subparsers.add_parser(
            "training",
            help="Experimental private-learning training commands.",
        )
    for action in training._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return training.add_subparsers(dest="training_command", required=True)


def _add_leaves(
    leaves: argparse._SubParsersAction,
    services: FederatedRoundServices,
    prefix: str,
) -> None:
    def leaf(name: str, help_text: str, handler: Callable[..., int]):
        parser = leaves.add_parser(name, help=help_text, description=help_text)
        parser.set_defaults(
            handler=handler,
            round_services=services,
            command_path=f"{prefix} {name}",
        )
        add_json_flag(parser)
        return parser

    plan = leaf(
        "plan",
        "Validate a round schedule and lifecycle record without effects.",
        _run_plan,
    )
    plan.add_argument("--schedule", required=True, help="Round schedule JSON.")
    plan.add_argument(
        "--lifecycle", help="Lifecycle record JSON (default: a new planned round)."
    )
    _add_at(plan)
    plan.add_argument(
        "--output", help="Write the planned lifecycle record to this new file."
    )

    inspect = leaf(
        "inspect",
        "Report round state, digests and aggregate status without effects.",
        _run_inspect,
    )
    inspect.add_argument("--lifecycle", required=True, help="Lifecycle record JSON.")
    inspect.add_argument("--schedule", help="Round schedule JSON.")
    _add_at(inspect)
    inspect.add_argument(
        "--participants", type=int, help="Aggregate participant count."
    )
    inspect.add_argument(
        "--completed", type=int, help="Aggregate completed participant count."
    )
    inspect.add_argument("--quorum", type=int, help="Required participant quorum.")
    inspect.add_argument(
        "--minimum-group-size",
        type=int,
        default=DEFAULT_FEDERATED_MINIMUM_GROUP_SIZE,
        help="Counts below this size are suppressed (default: %(default)s).",
    )
    inspect.add_argument(
        "--aggregate-digest",
        action="append",
        default=[],
        help="sha256 digest of an aggregate artifact; repeatable.",
    )
    inspect.add_argument(
        "--reason",
        choices=[item.value for item in FederatedRoundReasonCode],
        help="Reason code of a held or aborted round.",
    )

    client = leaf(
        "run-client",
        "Run the local client step through the injected client runner.",
        _run_client,
    )
    client.add_argument("--lifecycle", required=True, help="Lifecycle record JSON.")
    client.add_argument("--schedule", required=True, help="Round schedule JSON.")
    client.add_argument(
        "--update-policy", required=True, help="Trusted update policy JSON."
    )
    client.add_argument(
        "--update-metadata", required=True, help="Local update metadata JSON."
    )
    _add_effect_flags(client, egress=True)
    _add_at(client)

    advance = leaf(
        "advance-coordinator",
        "Advance the round one state through the injected coordinator.",
        _run_advance,
    )
    advance.add_argument("--lifecycle", required=True, help="Lifecycle record JSON.")
    advance.add_argument("--schedule", required=True, help="Round schedule JSON.")
    advance.add_argument(
        "--to",
        dest="target_state",
        required=True,
        choices=[item.value for item in FEDERATED_ROUND_STATES],
        help="Lifecycle state to move to.",
    )
    advance.add_argument(
        "--output", required=True, help="Lifecycle record to write the result to."
    )
    _add_effect_flags(advance, egress=True)
    _add_at(advance)

    hold = leaf("hold", "Hold an evaluating round for review.", _run_hold)
    hold.add_argument("--lifecycle", required=True, help="Lifecycle record JSON.")
    hold.add_argument(
        "--reason",
        required=True,
        choices=[item.value for item in _HOLD_REASONS],
        help="Hold reason code.",
    )
    hold.add_argument(
        "--output", required=True, help="Lifecycle record to write the result to."
    )
    _add_effect_flags(hold, egress=False)
    _add_at(hold)

    abort = leaf("abort", "Abort a round that has not finished.", _run_abort)
    abort.add_argument("--lifecycle", required=True, help="Lifecycle record JSON.")
    abort.add_argument(
        "--reason",
        required=True,
        choices=[item.value for item in _ABORT_REASONS],
        help="Abort reason code.",
    )
    abort.add_argument(
        "--output", required=True, help="Lifecycle record to write the result to."
    )
    _add_effect_flags(abort, egress=False)
    _add_at(abort)

    evidence = leaf(
        "evidence",
        "Export signed round evidence through the injected exporter.",
        _run_evidence,
    )
    evidence.add_argument("--lifecycle", required=True, help="Lifecycle record JSON.")
    evidence.add_argument(
        "--output", required=True, help="New file to write the evidence to."
    )


def _add_at(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--at",
        help="Evaluate the schedule at this UTC time (YYYY-MM-DDTHH:MM:SSZ).",
    )


def _add_effect_flags(parser: argparse.ArgumentParser, *, egress: bool) -> None:
    parser.add_argument(
        "--approve-lifecycle",
        metavar="DIGEST",
        help="Lifecycle digest reported by inspect; required for effects.",
    )
    if egress:
        parser.add_argument(
            "--allow-egress",
            action="store_true",
            help="Allow the service to submit an update or message other sites.",
        )


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


def _run_plan(
    args: argparse.Namespace,
    *,
    stdout: IO[str] | None = None,
) -> int:
    services = _services(args)
    schedule = _load_schedule(args.schedule)
    if args.lifecycle is None:
        lifecycle = FederatedRoundLifecycle()
    else:
        lifecycle = _load_lifecycle(args.lifecycle)
    at = _resolve_at(args.at, services)
    phase = _phase_view(schedule, at)
    startable = lifecycle.state in _FORWARD_PATH
    checks = [
        {"name": "schedule_current", "passed": not phase["stale"]},
        {"name": "lifecycle_active", "passed": startable},
    ]
    passed = all(check["passed"] for check in checks)
    written = False
    if args.output is not None and passed:
        _write_new(args.output, lifecycle.to_json())
        written = True
    remaining = (
        [item.value for item in _FORWARD_PATH[_FORWARD_PATH.index(lifecycle.state) :]]
        if startable
        else []
    )
    data = {
        **_lifecycle_view("plan", lifecycle),
        **phase,
        "checks": checks,
        "lifecycle_path": remaining,
        "lifecycle_written": written,
    }
    return emit(
        args,
        data,
        human=_human(data),
        stream=stdout,
        outcome="completed" if passed else "check_failed",
    )


def _run_inspect(
    args: argparse.Namespace,
    *,
    stdout: IO[str] | None = None,
) -> int:
    services = _services(args)
    lifecycle = _load_lifecycle(args.lifecycle)
    if args.schedule is not None:
        phase = _phase_view(
            _load_schedule(args.schedule), _resolve_at(args.at, services)
        )
    else:
        phase = {
            "schedule_digest": None,
            "active_phase": None,
            "next_phase": None,
            "stale": None,
        }
    data = {
        **_lifecycle_view("inspect", lifecycle),
        **phase,
        "status": _status(args, lifecycle),
    }
    return emit(args, data, human=_human(data), stream=stdout, outcome="completed")


def _run_client(
    args: argparse.Namespace,
    *,
    stdout: IO[str] | None = None,
) -> int:
    services = _services(args)
    lifecycle, digest = _approved_lifecycle(args)
    if lifecycle.state is not FederatedRoundState.COLLECTING:
        _fail("federated_phase_mismatch")
    schedule = _load_schedule(args.schedule)
    at = _resolve_at(args.at, services)
    phase = _phase_view(schedule, at)
    if phase["stale"]:
        _fail("federated_manifest_stale")
    if phase["active_phase"] != FederatedSchedulePhase.UPDATE_SUBMISSION.value:
        _fail("federated_phase_mismatch")
    policy = _load_policy(args.update_policy)
    update = _load_update(args.update_metadata, policy)
    if services.client is None:
        _fail("federated_client_unavailable")
    request = RoundOperationRequest(
        action=RoundAction.RUN_CLIENT,
        lifecycle=lifecycle,
        lifecycle_digest=digest,
        schedule_digest=phase["schedule_digest"],
        at=at,
        update=update,
        allow_egress=bool(args.allow_egress),
    )
    result = _call_service(services.client.preflight, services.client.run, request)
    return _emit_effect(args, request, result, applied_by="client", stdout=stdout)


def _run_advance(
    args: argparse.Namespace,
    *,
    stdout: IO[str] | None = None,
) -> int:
    services = _services(args)
    lifecycle, digest = _approved_lifecycle(args)
    target = FederatedRoundState(args.target_state)
    if target is FederatedRoundState.PROMOTED:
        _fail("federated_promotion_unavailable")
    if target in {
        FederatedRoundState.HELD,
        FederatedRoundState.ABORTED,
    } or not can_transition_round(lifecycle.state, target):
        _fail("federated_transition_invalid")
    at = _resolve_at(args.at, services)
    phase = _phase_view(_load_schedule(args.schedule), at)
    if phase["stale"]:
        _fail("federated_manifest_stale")
    _check_output(args.output, args.lifecycle)
    if services.coordinator is None:
        _fail("federated_coordinator_unavailable")
    request = RoundOperationRequest(
        action=RoundAction.ADVANCE_COORDINATOR,
        lifecycle=lifecycle,
        lifecycle_digest=digest,
        schedule_digest=phase["schedule_digest"],
        at=at,
        target_state=target,
        allow_egress=bool(args.allow_egress),
    )
    coordinator = services.coordinator
    result = _call_service(coordinator.preflight, coordinator.transition, request)
    return _emit_effect(args, request, result, applied_by="coordinator", stdout=stdout)


def _run_hold(
    args: argparse.Namespace,
    *,
    stdout: IO[str] | None = None,
) -> int:
    services = _services(args)
    return _run_operator_transition(
        args,
        services,
        RoundAction.HOLD,
        FederatedRoundState.HELD,
        stdout=stdout,
    )


def _run_abort(
    args: argparse.Namespace,
    *,
    stdout: IO[str] | None = None,
) -> int:
    services = _services(args)
    return _run_operator_transition(
        args,
        services,
        RoundAction.ABORT,
        FederatedRoundState.ABORTED,
        stdout=stdout,
    )


def _run_operator_transition(
    args: argparse.Namespace,
    services: FederatedRoundServices,
    action: RoundAction,
    target: FederatedRoundState,
    *,
    stdout: IO[str] | None,
) -> int:
    lifecycle, digest = _approved_lifecycle(args)
    if not can_transition_round(lifecycle.state, target):
        _fail("federated_transition_invalid")
    at = _resolve_at(args.at, services)
    _check_output(args.output, args.lifecycle)
    request = RoundOperationRequest(
        action=action,
        lifecycle=lifecycle,
        lifecycle_digest=digest,
        schedule_digest=None,
        at=at,
        target_state=target,
        reason_code=FederatedRoundReasonCode(args.reason),
    )
    coordinator = services.coordinator
    if coordinator is None:
        result = RoundOperationResult(outcome=RoundOutcome.COMPLETED, state=target)
        applied_by = "local_record"
    else:
        result = _call_service(coordinator.preflight, coordinator.transition, request)
        applied_by = "coordinator"
    return _emit_effect(args, request, result, applied_by=applied_by, stdout=stdout)


def _run_evidence(
    args: argparse.Namespace,
    *,
    stdout: IO[str] | None = None,
) -> int:
    services = _services(args)
    lifecycle = _load_lifecycle(args.lifecycle)
    digest = _lifecycle_digest(lifecycle)
    _check_output(args.output, None)
    if services.evidence is None:
        _fail("federated_evidence_unavailable")
    request = RoundEvidenceRequest(
        lifecycle=lifecycle, lifecycle_digest=digest, output=Path(args.output)
    )
    try:
        result = services.evidence.export(request)
    except KeyboardInterrupt:
        _fail("federated_service_failed")
    except Exception:
        _fail("federated_service_failed")
    if (
        type(result) is not RoundEvidenceResult
        or type(result.evidence_digest) is not str
        or _DIGEST.fullmatch(result.evidence_digest) is None
        or type(result.signed) is not bool
    ):
        _fail("federated_service_result_invalid")
    data = {
        **_lifecycle_view("evidence", lifecycle),
        "evidence_digest": result.evidence_digest,
        "evidence_written": Path(args.output).is_file(),
        "signed": result.signed,
    }
    return emit(args, data, human=_human(data), stream=stdout, outcome="completed")


# ---------------------------------------------------------------------------
# Service calls and results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Interrupted:
    """Marker for an operation interrupted before the service answered."""


def _call_service(
    preflight: Callable[[RoundOperationRequest], RoundPreflight],
    perform: Callable[[RoundOperationRequest], RoundOperationResult],
    request: RoundOperationRequest,
) -> RoundOperationResult | _Interrupted:
    try:
        answer = preflight(request)
    except KeyboardInterrupt:
        return _Interrupted()
    except Exception:
        _fail("federated_service_failed")
    if type(answer) is not RoundPreflight or answer.reason not in PREFLIGHT_REASONS:
        _fail("federated_service_result_invalid")
    if answer.reason != "ready":
        _fail(_PREFLIGHT_ERRORS[answer.reason])
    try:
        return perform(request)
    except KeyboardInterrupt:
        return _Interrupted()
    except Exception:
        _fail("federated_service_failed")


def _validated_result(
    request: RoundOperationRequest, result: RoundOperationResult
) -> RoundOperationResult:
    if (
        type(result) is not RoundOperationResult
        or not isinstance(result.outcome, RoundOutcome)
        or not isinstance(result.state, FederatedRoundState)
        or type(result.egress_count) is not int
        or result.egress_count < 0
        or result.published is not False
        or (result.egress_count and not request.allow_egress)
        or type(result.evidence_digests) is not tuple
        or len(result.evidence_digests) > MAX_EVIDENCE_DIGESTS
        or any(
            type(item) is not str or _DIGEST.fullmatch(item) is None
            for item in result.evidence_digests
        )
    ):
        _fail("federated_service_result_invalid")
    before = request.lifecycle.state
    if result.outcome is RoundOutcome.COMPLETED:
        expected = request.target_state or before
        valid = result.state is expected
    elif result.outcome is RoundOutcome.INTERRUPTED:
        valid = result.state is before
    else:
        valid = result.state is before or result.state is FederatedRoundState.ABORTED
    if not valid:
        _fail("federated_service_result_invalid")
    return result


def _emit_effect(
    args: argparse.Namespace,
    request: RoundOperationRequest,
    raw: RoundOperationResult | _Interrupted,
    *,
    applied_by: str,
    stdout: IO[str] | None,
) -> int:
    before = request.lifecycle
    if isinstance(raw, _Interrupted):
        result = RoundOperationResult(
            outcome=RoundOutcome.INTERRUPTED, state=before.state
        )
        confirmed = False
    else:
        result = _validated_result(request, raw)
        confirmed = True
    after = FederatedRoundLifecycle(state=result.state)
    written = False
    output = getattr(args, "output", None)
    if result.state is not before.state and output is not None:
        _replace_lifecycle(output, args.lifecycle, request.lifecycle_digest, after)
        written = True
    resumable = not after.is_terminal and result.outcome is not RoundOutcome.ABORTED
    data = {
        **_lifecycle_view(args.round_command, after),
        "state_before": before.state.value,
        "lifecycle_digest_before": request.lifecycle_digest,
        "round_outcome": result.outcome.value,
        "state_confirmed": confirmed,
        "resumable": resumable,
        "applied_by": applied_by,
        "reason_code": (
            request.reason_code.value if request.reason_code is not None else None
        ),
        "egress_allowed": request.allow_egress,
        "egress_count": result.egress_count,
        "published": False,
        "lifecycle_written": written,
        "evidence_digests": sorted(set(result.evidence_digests)),
    }
    outcome = "completed" if result.outcome is RoundOutcome.COMPLETED else "refused"
    return emit(args, data, human=_human(data), stream=stdout, outcome=outcome)


# ---------------------------------------------------------------------------
# Inputs and views
# ---------------------------------------------------------------------------


def _services(args: argparse.Namespace) -> FederatedRoundServices:
    services = getattr(args, "round_services", None)
    if isinstance(services, FederatedRoundServices):
        return services
    return FederatedRoundServices()


def _fail(code: str) -> NoReturn:
    message, exit_code = ROUND_ERRORS[code]
    raise CliError(message, code=code, exit_code=exit_code)


def _read_input(path: str) -> str:
    try:
        info = os.stat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_ROUND_INPUT_BYTES:
            raise ValueError
        with open(path, "rb") as handle:
            raw = handle.read(MAX_ROUND_INPUT_BYTES + 1)
        if len(raw) > MAX_ROUND_INPUT_BYTES:
            raise ValueError
        return raw.decode("utf-8")
    except (OSError, ValueError):
        _fail("federated_input_unreadable")


def _load_lifecycle(path: str) -> FederatedRoundLifecycle:
    text = _read_input(path)
    try:
        return FederatedRoundLifecycle.from_json(text)
    except FederatedRoundStateError:
        _fail("federated_lifecycle_invalid")


def _load_schedule(path: str) -> FederatedRoundSchedule:
    text = _read_input(path)
    try:
        return FederatedRoundSchedule.from_json(text)
    except FederatedScheduleError:
        _fail("federated_schedule_invalid")


def _load_policy(path: str) -> FederatedUpdatePolicy:
    text = _read_input(path)
    try:
        payload = json.loads(text, object_pairs_hook=_unique_keys)
        if (
            type(payload) is not dict
            or not {"model_digest", "parameters"} <= set(payload)
            or not set(payload) <= _POLICY_FIELDS
            or type(payload["parameters"]) is not list
        ):
            raise ValueError
        parameters = []
        for item in payload["parameters"]:
            if (
                type(item) is not dict
                or set(item) != {"name", "shape", "dtype"}
                or type(item["shape"]) is not list
            ):
                raise ValueError
            parameters.append(
                FederatedParameterMetadata(
                    name=item["name"], shape=tuple(item["shape"]), dtype=item["dtype"]
                )
            )
        options = {
            key: payload[key]
            for key in ("adapter_format", "require_clipped", "max_total_elements")
            if key in payload
        }
        return FederatedUpdatePolicy(
            model_digest=payload["model_digest"],
            parameters=tuple(parameters),
            **options,
        )
    except (ValueError, TypeError, RecursionError, FederatedUpdateMetadataError):
        _fail("federated_update_policy_invalid")


def _load_update(path: str, policy: FederatedUpdatePolicy) -> FederatedUpdateMetadata:
    text = _read_input(path)
    try:
        return FederatedUpdateMetadata.from_json(text, policy=policy)
    except FederatedUpdateMetadataError:
        _fail("federated_update_invalid")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _resolve_at(value: str | None, services: FederatedRoundServices) -> datetime:
    if value is None:
        try:
            moment = services.clock()
        except Exception:
            _fail("federated_service_failed")
        if (
            not isinstance(moment, datetime)
            or moment.utcoffset() is None
            or moment.utcoffset() != timedelta(0)
        ):
            _fail("federated_service_failed")
        return moment.astimezone(timezone.utc)
    if type(value) is not str or not value.endswith("Z"):
        _fail("federated_timestamp_invalid")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        _fail("federated_timestamp_invalid")
    timespec = "microseconds" if parsed.microsecond else "seconds"
    if parsed.isoformat(timespec=timespec).replace("+00:00", "Z") != value:
        _fail("federated_timestamp_invalid")
    return parsed


def _approved_lifecycle(
    args: argparse.Namespace,
) -> tuple[FederatedRoundLifecycle, str]:
    lifecycle = _load_lifecycle(args.lifecycle)
    digest = _lifecycle_digest(lifecycle)
    approval = getattr(args, "approve_lifecycle", None)
    if approval is None:
        _fail("federated_approval_required")
    if type(approval) is not str or approval != digest:
        _fail("federated_approval_mismatch")
    if lifecycle.is_terminal:
        _fail("federated_round_terminal")
    return lifecycle, digest


def _status(
    args: argparse.Namespace, lifecycle: FederatedRoundLifecycle
) -> dict[str, Any] | None:
    counts = (args.participants, args.completed, args.quorum)
    requested = (*counts, args.reason, *args.aggregate_digest)
    if all(value is None for value in requested):
        return None
    if any(value is None for value in counts):
        _fail("federated_status_invalid")
    try:
        status = build_federated_round_status(
            state=lifecycle.state,
            participant_count=args.participants,
            completed_participant_count=args.completed,
            required_quorum=args.quorum,
            minimum_group_size=args.minimum_group_size,
            aggregate_digest_refs=tuple(args.aggregate_digest),
            reason_code=(
                FederatedRoundReasonCode(args.reason)
                if args.reason is not None
                else None
            ),
        )
    except FederatedRoundStatusError:
        _fail("federated_status_invalid")
    return status.to_dict()


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _lifecycle_digest(lifecycle: FederatedRoundLifecycle) -> str:
    return _canonical_digest(lifecycle.to_dict())


def _lifecycle_view(action: str, lifecycle: FederatedRoundLifecycle) -> dict[str, Any]:
    return {
        "schema_version": TRAINING_ROUND_CLI_SCHEMA_VERSION,
        "action": action,
        "state": lifecycle.state.value,
        "terminal": lifecycle.is_terminal,
        "resumable": not lifecycle.is_terminal,
        "allowed_transitions": [
            item.value for item in allowed_round_transitions(lifecycle.state)
        ],
        "lifecycle_digest": _lifecycle_digest(lifecycle),
    }


def _phase_view(schedule: FederatedRoundSchedule, at: datetime) -> dict[str, Any]:
    active = schedule.active_phase_at(at)
    upcoming = schedule.next_phase_at(at)
    return {
        "schedule_digest": _canonical_digest(schedule.to_dict()),
        "active_phase": active.value if active is not None else None,
        "next_phase": upcoming.value if upcoming is not None else None,
        "stale": at >= schedule.finishes_at,
    }


def _human(data: Mapping[str, Any]) -> str:
    lines = [f"training round {data['action']}"]
    for key in sorted(data):
        if key in {"action", "schema_version"}:
            continue
        value = data[key]
        if isinstance(value, (list, dict)):
            value = json.dumps(value, sort_keys=True)
        lines.append(f"  {key}: {value}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------


def _same_file(first: str, second: str | None) -> bool:
    if second is None:
        return False
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def _check_output(output: str, lifecycle_path: str | None) -> None:
    if os.path.lexists(output) and not _same_file(output, lifecycle_path):
        _fail("federated_output_exists")
    parent = os.path.dirname(os.path.abspath(output))
    if not os.path.isdir(parent):
        _fail("federated_output_unwritable")


def _write_new(output: str, text: str) -> None:
    _check_output(output, None)
    _atomic_write(output, text, exclusive=True)


def _replace_lifecycle(
    output: str,
    lifecycle_path: str,
    approved_digest: str,
    lifecycle: FederatedRoundLifecycle,
) -> None:
    _check_output(output, lifecycle_path)
    if os.path.lexists(output):
        # The record is replaced in place only if nobody changed it since it
        # was read and approved.
        current = _load_lifecycle(output)
        if _lifecycle_digest(current) != approved_digest:
            _fail("federated_manifest_stale")
    _atomic_write(output, lifecycle.to_json(), exclusive=False)


def _atomic_write(output: str, text: str, *, exclusive: bool) -> None:
    directory = os.path.dirname(os.path.abspath(output))
    temporary = os.path.join(
        directory, f".{os.path.basename(output)}.{os.getpid()}.tmp"
    )
    try:
        descriptor = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            os.unlink(temporary)
            raise
        if exclusive:
            try:
                os.link(temporary, output)
            finally:
                os.unlink(temporary)
        else:
            os.replace(temporary, output)
    except FileExistsError:
        _fail("federated_output_exists")
    except OSError:
        _fail("federated_output_unwritable")


__all__ = [
    "MAX_EVIDENCE_DIGESTS",
    "MAX_ROUND_INPUT_BYTES",
    "PREFLIGHT_REASONS",
    "ROUND_COMMANDS",
    "ROUND_ERRORS",
    "TRAINING_ROUND_CLI_SCHEMA_VERSION",
    "FederatedClientPort",
    "FederatedCoordinatorPort",
    "FederatedEvidencePort",
    "FederatedRoundServices",
    "RoundAction",
    "RoundEvidenceRequest",
    "RoundEvidenceResult",
    "RoundOperationRequest",
    "RoundOperationResult",
    "RoundOutcome",
    "RoundPreflight",
    "add_training_round_commands",
    "build_training_round_parser",
    "run_training_round_cli",
]
