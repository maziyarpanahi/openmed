"""Argparse surface for ``openmed eval study``: clinical-validation study runs.

The command is a thin binding over
:func:`openmed.clinical.validation.run_validation_study`. It reads a JSON study
config, runs the study against the user-supplied labeled dataset that config
names, and writes the signed JSON validation report. Metrics, acceptance
thresholds and signing stay in :mod:`openmed.clinical.validation`.

The study runs under OpenMed's outbound socket guard. Standard output and error
carry only controlled codes, aggregate acceptance outcomes and hashes: never
document text, spans, exception details or filesystem paths.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, TextIO

from ._output import EXIT_ERROR, EXIT_USAGE, CliError, emit

if TYPE_CHECKING:
    from openmed.clinical.validation import (
        StudyConfig,
        ValidationReport,
        ValidationRunner,
    )

_REQUIRED_FIELDS = ("dataset_path", "model_name", "dataset_id", "data_revision")
_OVERRIDE_FIELDS = frozenset({"threshold", "direction", "primary", "description"})
_MAX_SIGNING_KEY_BYTES = 4096


def default_runner() -> ValidationRunner:
    """Return the runner used when none is injected: the shared PII runtime."""
    from openmed.eval.harness import default_model_runner

    return default_model_runner


def add_eval_study_command(eval_sub: argparse._SubParsersAction) -> None:
    """Register ``openmed eval study`` under the ``eval`` command group."""
    parser = eval_sub.add_parser(
        "study",
        help="Run a clinical-validation study and write its signed report.",
        description=(
            "Run the clinical-validation study described by a JSON config "
            "against its user-supplied labeled dataset and write the signed "
            "JSON validation report. Runs offline; the model must already be "
            "cached locally. Exit codes: 0 accepted; 1 not accepted (the "
            "report is still written) or the study failed; 2 invalid config, "
            "dataset or signing key."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        metavar="PATH",
        required=True,
        help=(
            "Study config JSON (StudyConfig fields). A relative dataset_path "
            "resolves against the config file's directory."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="PATH",
        required=True,
        help="Where to write the signed JSON validation report.",
    )
    parser.add_argument(
        "--signing-key-file",
        type=Path,
        metavar="PATH",
        default=None,
        help=(
            "File holding the HMAC signing key (trailing newlines ignored). "
            "Defaults to the built-in local key."
        ),
    )
    parser.set_defaults(handler=run_from_args)


def run_from_args(
    args: argparse.Namespace,
    *,
    runner: ValidationRunner | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Run a clinical-validation study and write its signed JSON report.

    Args:
        args: Parsed ``openmed eval study`` arguments.
        runner: Optional model runner with the harness ``ModelRunner``
            signature. Defaults to :func:`default_runner`.
        stdout: Optional stream for the command result (stdout by default).

    Returns:
        ``0`` when every primary acceptance criterion passed, or ``1`` when the
        signed report was written but the study was not accepted.

    Raises:
        CliError: Exit status 2 for an invalid config, dataset or signing key;
            exit status 1 when the study cannot complete or the report cannot
            be written. Messages never include paths or exception details.
    """
    config = _load_config(args.config)
    signing_key = (
        _read_signing_key(args.signing_key_file)
        if args.signing_key_file is not None
        else None
    )
    _check_dataset(Path(config.dataset_path))
    report = _run_study(
        config,
        runner if runner is not None else default_runner(),
        signing_key,
    )

    try:
        report.write_json(args.output)
    except OSError:
        raise CliError(
            "Could not write the validation report.",
            code="output_unwritable",
            exit_code=EXIT_ERROR,
        ) from None

    payload = _summary(report, caller_key=signing_key is not None)
    return emit(
        args,
        payload,
        human=_human_summary(payload),
        stream=stdout,
        outcome="completed" if report.accepted else "check_failed",
    )


def _invalid_config(message: str) -> CliError:
    return CliError(message, code="invalid_study_config", exit_code=EXIT_USAGE)


def _reject_constant(_constant: str) -> NoReturn:
    raise ValueError("non-finite JSON number")


def _load_config(path: Path) -> StudyConfig:
    from openmed.clinical.validation import StudyConfig

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise _invalid_config("Study config is not valid JSON.") from None
    except OSError:
        raise CliError(
            "Study config file not found or unreadable.",
            code="study_config_missing",
            exit_code=EXIT_USAGE,
        ) from None
    try:
        payload = json.loads(text, parse_constant=_reject_constant)
    except ValueError:
        raise _invalid_config("Study config is not valid JSON.") from None
    if not isinstance(payload, dict):
        raise _invalid_config("Study config must be a JSON object.")

    missing = [field for field in _REQUIRED_FIELDS if not payload.get(field)]
    if missing:
        raise _invalid_config(
            "Study config is missing required fields: " + ", ".join(missing) + "."
        )
    axes = payload.get("subgroup_axes")
    if axes is not None and not (
        isinstance(axes, list) and all(isinstance(a, str) and a for a in axes)
    ):
        raise _invalid_config("Study config subgroup_axes must be a list of strings.")
    overrides = payload.get("threshold_overrides")
    if overrides is not None and not _valid_overrides(overrides):
        raise _invalid_config("Study config threshold_overrides are invalid.")

    config = StudyConfig.from_mapping(payload)
    dataset_path = Path(config.dataset_path)
    if not dataset_path.is_absolute():
        dataset_path = path.parent / dataset_path
    return replace(config, dataset_path=dataset_path)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _valid_overrides(overrides: Any) -> bool:
    from openmed.clinical.validation.protocol import (
        LOWER_BOUND,
        UPPER_BOUND,
        default_thresholds_by_metric,
    )

    if not isinstance(overrides, dict):
        return False
    metrics = default_thresholds_by_metric()
    for metric, override in overrides.items():
        if metric not in metrics:
            return False
        if _is_number(override):
            continue
        if not isinstance(override, dict) or set(override) - _OVERRIDE_FIELDS:
            return False
        if "threshold" in override and not _is_number(override["threshold"]):
            return False
        if override.get("direction", LOWER_BOUND) not in (LOWER_BOUND, UPPER_BOUND):
            return False
        if not isinstance(override.get("primary", False), bool):
            return False
        if not isinstance(override.get("description", ""), str):
            return False
    return True


def _read_signing_key(path: Path) -> bytes:
    try:
        with path.open("rb") as handle:
            raw = handle.read(_MAX_SIGNING_KEY_BYTES + 1)
    except OSError:
        raise CliError(
            "Signing key file could not be read.",
            code="signing_key_unreadable",
            exit_code=EXIT_USAGE,
        ) from None
    key = raw.rstrip(b"\r\n")
    if not key or len(raw) > _MAX_SIGNING_KEY_BYTES:
        raise CliError(
            "Signing key file must hold 1 to 4096 bytes.",
            code="invalid_signing_key",
            exit_code=EXIT_USAGE,
        )
    return key


def _check_dataset(path: Path) -> None:
    from openmed.clinical.validation import load_study_dataset

    try:
        if not path.is_file():
            raise FileNotFoundError
        fixtures = load_study_dataset(path)
    except OSError:
        raise CliError(
            "Study dataset not found or unreadable.",
            code="study_dataset_missing",
            exit_code=EXIT_USAGE,
        ) from None
    except (AttributeError, KeyError, TypeError, ValueError):
        fixtures = []
    if not fixtures:
        raise CliError(
            "Study dataset holds no valid labeled fixtures.",
            code="invalid_study_dataset",
            exit_code=EXIT_USAGE,
        )


def _run_study(
    config: StudyConfig,
    runner: ValidationRunner,
    signing_key: bytes | None,
) -> ValidationReport:
    from openmed.clinical.validation import run_validation_study
    from openmed.core.offline import OfflineModeError, network_blocked_if_offline

    from .contract import OFFLINE_ERROR_CODE, OFFLINE_ERROR_MESSAGE

    try:
        with network_blocked_if_offline(local_only=True):
            return run_validation_study(config, runner=runner, signing_key=signing_key)
    except OfflineModeError:
        raise CliError(
            OFFLINE_ERROR_MESSAGE, code=OFFLINE_ERROR_CODE, exit_code=EXIT_ERROR
        ) from None
    except Exception:
        raise CliError(
            "Validation study could not complete.",
            code="study_failed",
            exit_code=EXIT_ERROR,
        ) from None


def _summary(report: ValidationReport, *, caller_key: bool) -> dict[str, Any]:
    payload = report.to_dict()
    signature = payload["signature"] or {}
    return {
        "acceptance": payload["acceptance"],
        "accepted": payload["accepted"],
        "disclaimer": payload["disclaimer"],
        "fixture_count": payload["fixture_count"],
        "output_written": True,
        "protocol_id": payload["protocol_id"],
        "repro_hash": payload["repro_hash"],
        "schema_version": payload["schema_version"],
        "signature": {
            "algorithm": signature.get("algorithm"),
            "key_id": signature.get("key_id"),
        },
        "signing_key": "caller" if caller_key else "built_in",
        "study_id": payload["study_id"],
    }


def _human_summary(payload: dict[str, Any]) -> str:
    verdict = "accepted" if payload["accepted"] else "not accepted"
    lines = [
        f"Clinical validation study {payload['study_id']!r}: {verdict} "
        f"({payload['fixture_count']} fixtures)."
    ]
    for primary, label in ((True, "primary"), (False, "secondary")):
        failed = [
            result["metric"]
            for result in payload["acceptance"]
            if result["primary"] is primary and not result["passed"]
        ]
        if failed:
            lines.append(f"Failed {label} criteria: {', '.join(failed)}.")
    signature = payload["signature"]
    lines.append(
        f"Signed report written ({signature['algorithm']}, "
        f"key id {signature['key_id']!r})."
    )
    if payload["signing_key"] == "built_in":
        lines.append(
            "Signed with the built-in local key; pass --signing-key-file to "
            "sign with a key you hold."
        )
    lines.append(payload["disclaimer"])
    return "\n".join(lines)


__all__ = ["add_eval_study_command", "default_runner", "run_from_args"]
