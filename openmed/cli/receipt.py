"""Offline CLI verification for ``PolicyReceipt`` files."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from openmed.core.schemas.policy_receipt import (
    PolicyReceiptError,
    verify_policy_receipt,
)

from ._output import (
    EXIT_USAGE,
    CliError,
    add_json_flag,
    emit,
)


def add_receipt_command(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``openmed receipt`` command group."""
    receipt_parser = subparsers.add_parser(
        "receipt",
        help="Verify signed policy receipt files offline.",
    )
    receipt_sub = receipt_parser.add_subparsers(
        dest="receipt_command",
        required=True,
    )

    verify_parser = receipt_sub.add_parser(
        "verify",
        help="Verify an HMAC-SHA256 signed policy receipt.",
    )
    verify_parser.add_argument(
        "receipt",
        type=Path,
        help="Path to the policy receipt JSON file.",
    )
    verify_parser.add_argument(
        "--key-file",
        type=Path,
        required=True,
        help="Path to a file containing the HMAC key.",
    )
    verify_parser.add_argument(
        "--key-id",
        default=None,
        help="Expected signing key_id.",
    )
    add_json_flag(verify_parser)
    verify_parser.set_defaults(
        handler=run_verify_from_args,
        command_path="receipt verify",
    )


def _read_key_bytes(key_file: Path) -> bytes:
    try:
        raw = key_file.read_bytes()
    except OSError:
        raise CliError(
            "Key file could not be read.",
            code="key_file_error",
            exit_code=EXIT_USAGE,
        ) from None
    if raw.endswith(b"\r\n"):
        key = raw[:-2]
    elif raw.endswith((b"\n", b"\r")):
        key = raw[:-1]
    else:
        key = raw
    if not key:
        raise CliError(
            "Key file is empty.",
            code="signing_key_missing",
            exit_code=EXIT_USAGE,
        )
    return key


def run_verify_from_args(args: argparse.Namespace) -> int:
    """Verify a policy receipt from parsed CLI arguments."""
    receipt_path: Path = args.receipt
    key_file: Path = args.key_file

    try:
        receipt_text = receipt_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise CliError(
            "Receipt file could not be read.",
            code="receipt_file_error",
            exit_code=EXIT_USAGE,
        ) from None

    key = _read_key_bytes(key_file)
    try:
        result = verify_policy_receipt(
            receipt_text,
            key,
            key_id=getattr(args, "key_id", None),
        )
    except PolicyReceiptError as error:
        raise CliError(
            "Receipt verification failed due to invalid key input.",
            code=error.reason_code,
            exit_code=EXIT_USAGE,
        ) from None

    payload: dict[str, Any] = {
        "valid": result.valid,
        "reason_code": result.reason_code,
        "key_id": result.key_id,
        "receipt_digest": result.receipt_digest,
    }
    status = "VALID" if result.valid else "INVALID"
    human = (
        f"{status}: reason_code={result.reason_code} "
        f"key_id={result.key_id or '-'} "
        f"receipt_digest={result.receipt_digest or '-'}"
    )
    return emit(
        args,
        payload,
        human=human,
        outcome="completed" if result.valid else "check_failed",
    )


__all__ = [
    "add_receipt_command",
    "run_verify_from_args",
]
