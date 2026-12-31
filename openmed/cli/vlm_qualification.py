"""Supported offline qualification command for local edge VLM providers."""

import argparse
import importlib
import os
from pathlib import Path

from ._output import CliError, add_json_flag, emit


def add_vlm_qualification_command(subparsers: argparse._SubParsersAction) -> None:
    """Register the local edge VLM qualification command."""
    parser = subparsers.add_parser(
        "vlm-qualify",
        help="Run a VLM qualification profile against a local provider.",
    )
    parser.add_argument(
        "--provider-factory",
        required=True,
        help="Trusted installed module:function returning a local VLM provider.",
    )
    parser.add_argument(
        "--profile",
        required=True,
        type=Path,
        help="Qualification profile JSON registered before inference.",
    )
    parser.add_argument(
        "--cases",
        required=True,
        type=Path,
        help="Synthetic case JSONL; image paths are relative to its directory.",
    )
    parser.add_argument(
        "--device-gates",
        action="store_true",
        help="Measure latency and evaluate the profile's device gates.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        help="New file for the report; written whether or not it qualifies.",
    )
    add_json_flag(parser)
    parser.set_defaults(handler=handle_vlm_qualification)


def handle_vlm_qualification(args: argparse.Namespace) -> int:
    """Emit only the value-free report; never echo inputs or provider errors."""
    from openmed.eval.vlm_qualification import (
        VLMQualificationError,
        load_vlm_qualification_cases,
        load_vlm_qualification_profile,
        run_vlm_qualification,
    )

    code = None
    try:
        output = args.report_output
        if output is not None and os.path.lexists(output):
            raise VLMQualificationError("report_output_exists")
        profile = load_vlm_qualification_profile(args.profile)
        cases = load_vlm_qualification_cases(args.cases)
        report = run_vlm_qualification(
            _provider(args.provider_factory, VLMQualificationError),
            profile,
            cases,
            device_gates=args.device_gates,
        )
        if output is not None:
            try:
                _write_new(output, report.to_json() + "\n")
            except OSError:
                raise VLMQualificationError("report_output_unavailable") from None
    except VLMQualificationError as error:
        code = error.code
    except Exception:
        code = "qualification_unavailable"
    if code is not None:
        raise CliError(
            f"VLM qualification failed: {code}.", code="vlm_qualification_failed"
        )
    payload = report.to_dict()
    notice = " Report written." if output is not None else ""
    emit(
        args,
        payload,
        human=(
            f"VLM qualification: {payload['status']}; not clinical validation; "
            f"human review required.{notice}"
        ),
    )
    return 0 if payload["qualified"] else 1


def _provider(reference: str, error: type[Exception]):
    from openmed.multimodal.vision.providers.base import EdgeVLMProvider

    parts = reference.split(":")
    if (
        len(parts) != 2
        or not all(part.isidentifier() for part in parts[0].split("."))
        or not parts[1].isidentifier()
    ):
        raise error("provider_factory_invalid")
    try:
        provider = getattr(importlib.import_module(parts[0]), parts[1])()
    except Exception:
        raise error("provider_unavailable") from None
    if not isinstance(provider, EdgeVLMProvider):
        raise error("provider_factory_invalid")
    return provider


def _write_new(path: Path, content: str) -> None:
    # Exclusive creation refuses existing files and symlinks without loss.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
    except Exception:
        path.unlink(missing_ok=True)
        raise
