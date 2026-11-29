"""Argparse integration for offline private-learning metadata self-checks."""

from __future__ import annotations

import argparse
from typing import TextIO

from openmed.cli._output import EXIT_ERROR, EXIT_OK, CliError, add_json_flag, emit


def add_private_learning_check_command(subparsers: argparse._SubParsersAction) -> None:
    """Register ``openmed training self-check`` without models or training execution.

    The ``training`` group is reused when another module already registered it
    (the federated round commands share it), so registration order does not
    matter. The leaf adds its own ``--json`` flag, as private-learning leaves do.

    Args:
        subparsers: The top-level subparsers action.
    """
    commands = _training_group(subparsers)
    check = commands.add_parser(
        "self-check", help="Check bundled private-learning metadata contracts offline."
    )
    add_json_flag(check)
    check.set_defaults(handler=run_from_args)


def _training_group(
    subparsers: argparse._SubParsersAction,
) -> argparse._SubParsersAction:
    training = subparsers.choices.get("training")
    if training is None:
        training = subparsers.add_parser(
            "training", help="Experimental private-learning training commands."
        )
    for action in training._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return training.add_subparsers(dest="training_command", required=True)


def run_from_args(args: argparse.Namespace, *, stdout: TextIO | None = None) -> int:
    """Emit a deterministic report and fail the process when a mandatory check fails."""
    from openmed.training.private_learning_check import run_private_learning_check

    try:
        report = run_private_learning_check()
        payload, human, passed = report.to_dict(), report.to_text(), report.passed
    except Exception:
        failed = True
    else:
        failed = False
    if failed:
        raise CliError(
            "Private-learning self-check could not complete.",
            code="private_learning_check_unavailable",
            exit_code=EXIT_ERROR,
        ) from None
    emit(
        args,
        payload,
        human=human,
        stream=stdout,
        outcome=None if passed else "check_failed",
    )
    return EXIT_OK if passed else EXIT_ERROR
