"""Offline redaction of ordinary text and line-delimited files."""

from __future__ import annotations

import argparse
import codecs
import fnmatch
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from openmed.core.config import get_config
from openmed.core.errors import LegacyRootedError
from openmed.core.offline import network_blocked_if_offline
from openmed.core.pii_i18n import DEFAULT_PII_MODELS
from openmed.core.policy import canonical_policy_name
from openmed.core.redact import PII_SOURCE, SECRETS_SOURCE, redact
from openmed.core.secrets import SecretFinding, detect_secrets

from ._output import EXIT_ERROR, EXIT_OK, EXIT_USAGE, CliError, emit, wants_json

DEFAULT_PII_MODEL = DEFAULT_PII_MODELS["en"]
_FileRedactionMethod = Literal[
    "mask",
    "aadhaar_mask",
    "remove",
    "replace",
    "hash",
    "shift_dates",
    "format_preserve",
]
REDACTION_METHODS: tuple[_FileRedactionMethod, ...] = (
    "mask",
    "aadhaar_mask",
    "remove",
    "replace",
    "hash",
    "shift_dates",
    "format_preserve",
)
_FORMAT_ALIASES = {
    "auto": "auto",
    "text": "text",
    "txt": "text",
    "lines": "lines",
    "line": "lines",
    "line-delimited": "lines",
    "jsonl": "jsonl",
    "ndjson": "jsonl",
}
_SAFE_LABEL = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
DETECTOR_CHOICES = (PII_SOURCE, SECRETS_SOURCE)


class UnknownEncodingError(ValueError, LegacyRootedError):
    """Raised when the requested text encoding has no registered codec."""


@dataclass(frozen=True)
class RedactionOffset:
    """PHI-free location metadata for one redacted span."""

    document: int
    start: int
    end: int
    label: str
    replacement_length: int
    line: int | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return counts and offsets without the source span value."""
        payload: dict[str, Any] = {
            "document": self.document,
            "start": self.start,
            "end": self.end,
            "label": self.label,
            "replacement_length": self.replacement_length,
        }
        if self.line is not None:
            payload["line"] = self.line
        if self.source is not None:
            payload["source"] = self.source
        return payload


@dataclass
class FileRedactionSummary:
    """Aggregate, PHI-free outcome for a file redaction run."""

    input_format: str
    documents: int
    redacted_documents: int
    total_spans: int
    per_label_counts: dict[str, int]
    offsets: list[RedactionOffset]
    secret_counts: dict[str, int] = field(default_factory=dict)
    detectors: tuple[str, ...] = DETECTOR_CHOICES

    def to_dict(self, *, include_offsets: bool = True) -> dict[str, Any]:
        """Serialize the summary without source values or file paths.

        Args:
            include_offsets: Include one record per redacted span. When false,
                ``offsets`` is empty and every count stays unchanged.
        """
        counts = dict(sorted(self.per_label_counts.items()))
        return {
            "format": self.input_format,
            "input_format": self.input_format,
            "documents": self.documents,
            "redacted_documents": self.redacted_documents,
            "total_spans": self.total_spans,
            "per_label_counts": counts,
            "secret_counts": dict(sorted(self.secret_counts.items())),
            "detectors": list(self.detectors),
            "offsets": (
                [offset.to_dict() for offset in self.offsets] if include_offsets else []
            ),
            "offsets_omitted": not include_offsets,
        }


@dataclass
class FileRedactionResult:
    """Redacted output path and its PHI-free summary."""

    output_path: Path
    summary: FileRedactionSummary


def add_redact_files_command(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``openmed redact-files`` command."""
    parser = subparsers.add_parser(
        "redact-files",
        aliases=("redact-file", "redact"),
        help="Redact a local text or line-delimited file offline.",
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        type=Path,
        help="Input file path or - for stdin with an explicit --format.",
    )
    parser.add_argument(
        "output_path",
        nargs="?",
        type=Path,
        help="Output file path or - for stdout without the JSON summary.",
    )
    parser.add_argument(
        "--input",
        "--input-path",
        dest="input_option",
        type=Path,
        help="Input file path.",
    )
    parser.add_argument(
        "--output",
        "--output-path",
        "-o",
        dest="output_option",
        type=Path,
        help="Output file path.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional PHI-free JSON report path.",
    )
    parser.add_argument(
        "--no-offsets",
        dest="include_offsets",
        action="store_false",
        help="Leave span offsets out of the printed summary and the report.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Report whether anything would be redacted, write no output, and "
            "exit 1 when at least one span is found."
        ),
    )
    parser.add_argument(
        "--format",
        "--input-format",
        dest="input_format",
        type=_format_arg,
        default="auto",
        help="Input format: auto, text, lines, or jsonl (default: auto).",
    )
    parser.add_argument(
        "--encoding",
        type=_encoding_arg,
        default="utf-8",
        help="Input and redacted-output text encoding (default: utf-8).",
    )
    parser.add_argument(
        "--policy",
        type=_policy_arg,
        default="hipaa_safe_harbor",
        help="Policy profile to apply.",
    )
    parser.add_argument(
        "--lang",
        "--language",
        default="en",
        help="Language hint for detection and replacement (default: en).",
    )
    parser.add_argument(
        "--method",
        choices=REDACTION_METHODS,
        default="mask",
        help="De-identification method (default: mask).",
    )
    parser.add_argument(
        "--model",
        "--model-name",
        dest="model_name",
        default=DEFAULT_PII_MODEL,
        help="PII model or local model path.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=_confidence_arg,
        default=0.7,
        help="Minimum confidence for redaction (default: 0.7).",
    )
    parser.add_argument(
        "--keep-year",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep the year in dates where applicable.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic seed for replacement and date shifting (default: 0).",
    )
    parser.add_argument(
        "--locale",
        default=None,
        help="Optional Faker locale for replacement methods.",
    )
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help=(
            "Treat the input as a directory and redact every text file under it "
            "into --output-dir, mirroring relative paths."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory for --recursive. Must be outside the input directory.",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=None,
        metavar="GLOB",
        help="With --recursive, only redact files whose relative path matches.",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=None,
        metavar="GLOB",
        help="With --recursive, skip files whose relative path matches.",
    )
    parser.add_argument(
        "--report-paths",
        action="store_true",
        help=(
            "With --recursive, include plain relative paths in the report. "
            "By default entries are keyed by opaque digests."
        ),
    )
    sweep_group = parser.add_mutually_exclusive_group()
    sweep_group.add_argument(
        "--use-safety-sweep",
        "--safety-sweep",
        dest="use_safety_sweep",
        action="store_true",
        help="Enable deterministic structured-identifier detection (default).",
    )
    sweep_group.add_argument(
        "--no-safety-sweep",
        dest="use_safety_sweep",
        action="store_false",
        help="Disable deterministic structured-identifier detection.",
    )
    parser.add_argument(
        "--secrets",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Also redact API keys, tokens, and other secrets (default: on).",
    )
    parser.add_argument(
        "--only",
        choices=DETECTOR_CHOICES,
        default=None,
        help="Run one detector only. --only secrets loads no model.",
    )
    parser.set_defaults(handler=run_from_args, use_safety_sweep=True)


def run_from_args(args: argparse.Namespace, *, config: Any | None = None) -> int:
    """Run file redaction from parsed CLI arguments."""
    if config is None:
        from .main import _load_and_apply_config

        config = _load_and_apply_config(args)

    if getattr(args, "recursive", False):
        return _run_recursive(args, config)
    if _recursive_only_options(args):
        raise CliError(
            "--output-dir, --include, --exclude and --report-paths require "
            "--recursive.",
            code="recursive_required",
            exit_code=EXIT_USAGE,
        )

    input_path: Path
    output_path: Path | None
    check_mode = bool(getattr(args, "check", False))
    if check_mode:
        input_path = _resolve_check_paths(args)
        output_path = None
    else:
        input_path, output_path = _resolve_paths(args)

    input_format = getattr(args, "input_format", getattr(args, "format", "auto"))
    if input_path == Path("-") and input_format == "auto":
        raise CliError(
            "Standard input requires --format text, lines or jsonl.",
            code="stdin_requires_format",
            exit_code=EXIT_USAGE,
        )
    if output_path == Path("-") and wants_json(args):
        raise CliError(
            "Use --report with a file path instead of --json for standard output.",
            code="stdout_json_conflict",
            exit_code=EXIT_USAGE,
        )
    secrets, only = _detector_args(args)
    report_path = getattr(args, "report", None)
    if report_path == Path("-"):
        raise CliError(
            "Use a file path for --report.",
            code="report_requires_path",
            exit_code=EXIT_USAGE,
        )
    if report_path is not None:
        _ensure_distinct_paths(input_path, report_path, "input and report")
        if output_path is not None:
            _ensure_distinct_paths(output_path, report_path, "output and report")

    scan_options: dict[str, Any] = {
        "format": input_format,
        "secrets": secrets,
        "only": only,
        "encoding": getattr(args, "encoding", "utf-8"),
        "policy": getattr(args, "policy", "hipaa_safe_harbor"),
        "lang": getattr(args, "lang", getattr(args, "language", "en")),
        "method": getattr(args, "method", "mask"),
        "model_name": getattr(args, "model_name", DEFAULT_PII_MODEL),
        "confidence_threshold": getattr(args, "confidence_threshold", 0.7),
        "keep_year": getattr(args, "keep_year", False),
        "seed": getattr(args, "seed", 0),
        "locale": getattr(args, "locale", None),
        "use_safety_sweep": getattr(args, "use_safety_sweep", True),
        "config": config,
    }

    try:
        if check_mode:
            summary = check_file(input_path, **scan_options)
        else:
            assert output_path is not None
            result = redact_file(input_path, output_path, **scan_options)
            summary = result.summary
    except FileNotFoundError:
        raise CliError(
            "Input file was not found.",
            code="input_not_found",
            exit_code=EXIT_ERROR,
        ) from None
    except UnicodeError:
        raise CliError(
            "Input file could not be decoded with the selected encoding.",
            code="encoding_error",
            exit_code=EXIT_ERROR,
        ) from None
    except UnknownEncodingError:
        raise CliError(
            "Unknown text encoding. Pass a Python codec name to --encoding.",
            code="unknown_encoding",
            exit_code=EXIT_USAGE,
        ) from None
    except ValueError:
        raise CliError(
            "File redaction arguments or input are invalid.",
            code="invalid_argument",
            exit_code=EXIT_USAGE,
        ) from None
    except OSError:
        raise CliError(
            "File redaction could not read or write the requested files.",
            code="file_error",
            exit_code=EXIT_ERROR,
        ) from None
    except Exception:
        raise CliError(
            "File redaction failed.",
            code="redaction_failed",
            exit_code=EXIT_ERROR,
        ) from None

    payload = summary.to_dict(include_offsets=getattr(args, "include_offsets", True))
    if report_path is not None:
        try:
            _write_report(report_path, payload)
        except OSError:
            raise CliError(
                "The redaction report could not be written.",
                code="report_error",
                exit_code=EXIT_ERROR,
            ) from None

    if output_path == Path("-"):
        return EXIT_OK
    human = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    if check_mode:
        outcome = "check_failed" if summary.total_spans else "completed"
        return emit(args, payload, human=human, outcome=outcome)
    return emit(args, payload, human=human)


def redact_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    format: str = "auto",
    input_format: str | None = None,
    encoding: str = "utf-8",
    policy: str = "hipaa_safe_harbor",
    lang: str = "en",
    method: _FileRedactionMethod = "mask",
    model_name: str = DEFAULT_PII_MODEL,
    confidence_threshold: float = 0.7,
    keep_year: bool = False,
    seed: int = 0,
    locale: str | None = None,
    use_safety_sweep: bool = True,
    config: Any | None = None,
    deidentify_fn: Callable[..., Any] | None = None,
    secrets: bool = True,
    only: str | None = None,
) -> FileRedactionResult:
    """Redact a local file without making network requests.

    ``text`` format treats the complete file as one document. ``lines`` and
    ``jsonl`` formats treat each non-empty physical line as one document and
    preserve the original line endings. JSONL is intentionally transformed as
    text so the command remains useful for arbitrary support exports without
    guessing a schema or selecting fields.

    A dash selects standard input or output. Standard input requires an
    explicit format. Only filesystem destinations support atomic replacement.

    The replacement path is always seeded and consistent. Callers must provide
    a cached model or a local model path; the local-only guard prevents an
    implicit model download.

    PII and secrets are redacted in one pass through :func:`openmed.redact`.
    ``secrets=False`` keeps the PII-only behaviour; ``only="pii"`` does the
    same and ``only="secrets"`` redacts secrets without loading any model. In
    ``lines`` and ``jsonl`` formats the secret detector scans the whole file
    once, so multi-line secrets such as private-key blocks are redacted on
    every line they cover.

    Raises:
        UnknownEncodingError: If ``encoding`` is not a known codec name. It is
            raised before the input file is opened.
    """
    source = Path(input_path)
    target = Path(output_path)
    if source != Path("-") and target != Path("-"):
        _ensure_distinct_paths(source, target, "input and output")
    redacted_text, summary = _scan_file(
        source,
        format=format,
        input_format=input_format,
        encoding=encoding,
        policy=policy,
        lang=lang,
        method=method,
        model_name=model_name,
        confidence_threshold=confidence_threshold,
        keep_year=keep_year,
        seed=seed,
        locale=locale,
        use_safety_sweep=use_safety_sweep,
        config=config,
        deidentify_fn=deidentify_fn,
        secrets=secrets,
        only=only,
    )
    _write_text(target, redacted_text, encoding)
    return FileRedactionResult(output_path=target, summary=summary)


def check_file(
    input_path: str | Path,
    *,
    format: str = "auto",
    input_format: str | None = None,
    encoding: str = "utf-8",
    policy: str = "hipaa_safe_harbor",
    lang: str = "en",
    method: _FileRedactionMethod = "mask",
    model_name: str = DEFAULT_PII_MODEL,
    confidence_threshold: float = 0.7,
    keep_year: bool = False,
    seed: int = 0,
    locale: str | None = None,
    use_safety_sweep: bool = True,
    config: Any | None = None,
    deidentify_fn: Callable[..., Any] | None = None,
    secrets: bool = True,
    only: str | None = None,
) -> FileRedactionSummary:
    """Report what a redaction run would change without writing any output.

    The summary contains only document and span counts, labels, and offsets,
    so a caller can gate on ``summary.total_spans`` without exposing source
    values. The input file is left untouched and no output file is created.
    """
    _, summary = _scan_file(
        Path(input_path),
        format=format,
        input_format=input_format,
        encoding=encoding,
        policy=policy,
        lang=lang,
        method=method,
        model_name=model_name,
        confidence_threshold=confidence_threshold,
        keep_year=keep_year,
        seed=seed,
        locale=locale,
        use_safety_sweep=use_safety_sweep,
        config=config,
        deidentify_fn=deidentify_fn,
        secrets=secrets,
        only=only,
    )
    return summary


def _scan_file(
    source: Path,
    *,
    format: str,
    input_format: str | None,
    encoding: str,
    policy: str,
    lang: str,
    method: _FileRedactionMethod,
    model_name: str,
    confidence_threshold: float,
    keep_year: bool,
    seed: int,
    locale: str | None,
    use_safety_sweep: bool,
    config: Any | None,
    deidentify_fn: Callable[..., Any] | None,
    secrets: bool,
    only: str | None,
) -> tuple[str, FileRedactionSummary]:
    """Redact a file in memory and return its output text and safe summary."""
    if input_format is not None:
        if format != "auto" and format != input_format:
            raise ValueError("format and input_format disagree")
        format = input_format
    resolved_format = _resolve_format(source, format)
    if method not in REDACTION_METHODS:
        raise ValueError("unsupported redaction method")
    if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence threshold must be between 0 and 1")
    _check_encoding(encoding)
    pii_enabled, secrets_enabled = _resolve_detectors(only, secrets)

    if source == Path("-"):
        # The text wrapper may translate CRLF or use a different encoding.
        stdin = getattr(sys.stdin, "buffer", None)
        source_text = (
            sys.stdin.read() if stdin is None else stdin.read().decode(encoding)
        )
    else:
        with source.open("r", encoding=encoding, newline="") as handle:
            source_text = handle.read()

    if config is None:
        config = get_config()

    offsets: list[RedactionOffset] = []
    label_counts: Counter[str] = Counter()
    redacted_documents = 0
    if resolved_format == "text":
        documents = 1
        if source_text.strip():
            with network_blocked_if_offline(config, local_only=True):
                redacted_text, unit_offsets = _redact_unit(
                    source_text,
                    document=0,
                    line=1,
                    method=method,
                    model_name=model_name,
                    confidence_threshold=confidence_threshold,
                    keep_year=keep_year,
                    seed=seed,
                    locale=locale,
                    policy=policy,
                    lang=lang,
                    use_safety_sweep=use_safety_sweep,
                    config=config,
                    deidentify_fn=deidentify_fn,
                    pii=pii_enabled,
                    secrets=secrets_enabled,
                )
            offsets.extend(unit_offsets)
            redacted_documents = int(redacted_text != source_text)
        else:
            redacted_text = source_text
    else:
        redacted_text, documents, redacted_documents, line_offsets = _redact_lines(
            source_text,
            method=method,
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            keep_year=keep_year,
            seed=seed,
            locale=locale,
            policy=policy,
            lang=lang,
            use_safety_sweep=use_safety_sweep,
            config=config,
            deidentify_fn=deidentify_fn,
            pii=pii_enabled,
            secrets=secrets_enabled,
        )
        offsets.extend(line_offsets)

    secret_counts: Counter[str] = Counter()
    for offset in offsets:
        label_counts[offset.label] += 1
        if offset.source == SECRETS_SOURCE:
            secret_counts[offset.label.lower()] += 1

    summary = FileRedactionSummary(
        input_format=resolved_format,
        documents=documents,
        redacted_documents=redacted_documents,
        total_spans=len(offsets),
        per_label_counts=dict(label_counts),
        offsets=offsets,
        secret_counts=dict(secret_counts),
        detectors=tuple(
            source
            for source, enabled in (
                (PII_SOURCE, pii_enabled),
                (SECRETS_SOURCE, secrets_enabled),
            )
            if enabled
        ),
    )
    return redacted_text, summary


def _redact_lines(
    source_text: str,
    *,
    method: _FileRedactionMethod,
    model_name: str,
    confidence_threshold: float,
    keep_year: bool,
    seed: int,
    locale: str | None,
    policy: str,
    lang: str,
    use_safety_sweep: bool,
    config: Any,
    deidentify_fn: Callable[..., Any] | None,
    pii: bool = True,
    secrets: bool = True,
) -> tuple[str, int, int, list[RedactionOffset]]:
    """Redact physical lines while preserving their exact delimiters."""
    output_parts: list[str] = []
    offsets: list[RedactionOffset] = []
    documents = 0
    redacted_documents = 0
    file_findings = detect_secrets(source_text) if secrets else []
    finding_index = 0
    line_start = 0
    with network_blocked_if_offline(config, local_only=True):
        for line_number, raw_line in enumerate(
            source_text.splitlines(keepends=True),
            start=1,
        ):
            line, ending = _split_line_ending(raw_line)
            unit_start = line_start
            line_start += len(raw_line)
            if not line.strip():
                output_parts.append(raw_line)
                continue
            while (
                finding_index < len(file_findings)
                and file_findings[finding_index].end <= unit_start
            ):
                finding_index += 1
            documents += 1
            redacted_line, line_offsets = _redact_unit(
                line,
                document=documents - 1,
                line=line_number,
                method=method,
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                keep_year=keep_year,
                seed=seed,
                locale=locale,
                policy=policy,
                lang=lang,
                use_safety_sweep=use_safety_sweep,
                config=config,
                deidentify_fn=deidentify_fn,
                pii=pii,
                secrets=secrets,
                secret_findings=(
                    _clip_findings(
                        file_findings,
                        finding_index,
                        unit_start,
                        unit_start + len(line),
                    )
                    if secrets
                    else None
                ),
            )
            output_parts.append(redacted_line + ending)
            offsets.extend(line_offsets)
            redacted_documents += int(redacted_line != line)

    return "".join(output_parts), documents, redacted_documents, offsets


def _redact_unit(
    text: str,
    *,
    document: int,
    line: int | None,
    method: _FileRedactionMethod,
    model_name: str,
    confidence_threshold: float,
    keep_year: bool,
    seed: int,
    locale: str | None,
    policy: str,
    lang: str,
    use_safety_sweep: bool,
    config: Any,
    deidentify_fn: Callable[..., Any] | None,
    pii: bool = True,
    secrets: bool = True,
    secret_findings: Sequence[SecretFinding] | None = None,
) -> tuple[str, list[RedactionOffset]]:
    """Redact one text unit and retain only safe span metadata."""
    result = redact(
        text,
        pii=pii,
        secrets=secrets,
        method=method,
        model_name=model_name,
        confidence_threshold=confidence_threshold,
        keep_year=keep_year,
        config=config,
        policy=policy,
        lang=lang,
        use_safety_sweep=use_safety_sweep,
        consistent=True,
        seed=seed,
        locale=locale,
        deidentify_fn=deidentify_fn,
        secret_findings=secret_findings,
    )
    offsets = [
        RedactionOffset(
            document=document,
            line=line,
            start=span.start,
            end=span.end,
            label=_safe_label(span.label),
            replacement_length=span.replacement_length,
            source=span.source,
        )
        for span in result.spans
    ]
    offsets.sort(key=lambda item: (item.document, item.start, item.end, item.label))
    return result.text, offsets


_BINARY_SNIFF_BYTES = 8192
_TREE_REPORT_VERSION = 1


def _recursive_only_options(args: argparse.Namespace) -> bool:
    return bool(
        getattr(args, "output_dir", None) is not None
        or getattr(args, "include", None)
        or getattr(args, "exclude", None)
        or getattr(args, "report_paths", False)
    )


@dataclass
class TreeRedactionResult:
    """PHI-free outcome of a directory redaction run."""

    output_dir: Path
    totals: dict[str, int]
    files: dict[str, dict[str, Any]]
    paths_included: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report without source values.

        Entries are keyed by salted path digests unless plain relative paths
        were requested.
        """
        return {
            "recursive": True,
            "report_version": _TREE_REPORT_VERSION,
            "paths_included": self.paths_included,
            "totals": dict(sorted(self.totals.items())),
            "files": {key: self.files[key] for key in sorted(self.files)},
        }


def redact_tree(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    report_paths: bool = False,
    include_offsets: bool = True,
    deidentify_fn: Callable[..., Any] | None = None,
    **redact_options: Any,
) -> TreeRedactionResult:
    """Redact every text file under a directory into a mirrored output tree.

    Binary files (a NUL byte in the first block) and symlinks whose target
    leaves the input root are skipped and counted. Symlinked directories are
    never followed. ``redact_options`` are forwarded to :func:`redact_file`.

    Args:
        input_dir: Directory to read.
        output_dir: Directory to write; must be outside ``input_dir`` and must
            not contain it.
        include: Optional globs matched against the POSIX relative path (or the
            file name when the glob has no ``/``). Empty means everything.
        exclude: Optional globs with the same matching; exclusion wins.
        report_paths: Key report entries by plain relative path instead of a
            salted digest.
        include_offsets: Include per-span offsets in each file report.
        deidentify_fn: Optional injected de-identification callable.
        **redact_options: Extra keyword arguments for :func:`redact_file`.

    Returns:
        A :class:`TreeRedactionResult` with no source text or file names unless
        ``report_paths`` is true.

    Raises:
        ValueError: If the directories are invalid or overlap.
    """
    root = Path(input_dir)
    out_root = Path(output_dir)
    if not root.is_dir():
        raise ValueError("input must be a directory")
    root_resolved = root.resolve()
    out_resolved = out_root.resolve()
    if out_resolved == root_resolved or _is_within(out_resolved, root_resolved):
        raise ValueError("output directory must be outside the input directory")
    if _is_within(root_resolved, out_resolved):
        raise ValueError("input directory must be outside the output directory")

    include = list(include or [])
    exclude = list(exclude or [])
    salt = secrets.token_bytes(16)
    totals: Counter[str] = Counter()
    files: dict[str, dict[str, Any]] = {}

    def key_for(relative: str) -> str:
        if report_paths:
            return relative
        return hmac.new(salt, relative.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

    def record(relative: str, entry: dict[str, Any]) -> None:
        if report_paths:
            entry = {"path": relative, **entry}
        files[key_for(relative)] = entry

    out_root.mkdir(parents=True, exist_ok=True)
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        current_path = Path(current)
        for name in list(dirnames):
            candidate = current_path / name
            if candidate.is_symlink():
                dirnames.remove(name)
                relative = candidate.relative_to(root).as_posix()
                if _symlink_leaves_root(candidate, root_resolved):
                    totals["skipped_symlink_outside_root"] += 1
                    record(relative, {"status": "skipped_symlink_outside_root"})
                else:
                    totals["skipped_symlink_directory"] += 1
                    record(relative, {"status": "skipped_symlink_directory"})
        for name in sorted(filenames):
            source = current_path / name
            relative = source.relative_to(root).as_posix()
            if not _glob_selected(relative, include, exclude):
                totals["skipped_by_glob"] += 1
                continue
            if source.is_symlink() and _symlink_leaves_root(source, root_resolved):
                totals["skipped_symlink_outside_root"] += 1
                record(relative, {"status": "skipped_symlink_outside_root"})
                continue
            if not source.is_file():
                totals["skipped_not_regular"] += 1
                continue
            try:
                with source.open("rb") as handle:
                    binary = b"\0" in handle.read(_BINARY_SNIFF_BYTES)
            except OSError:
                totals["errors"] += 1
                record(relative, {"status": "error", "code": "file_error"})
                continue
            if binary:
                totals["skipped_binary"] += 1
                record(relative, {"status": "skipped_binary"})
                continue
            target = out_root / Path(relative)
            try:
                if not _is_within(target.resolve(), out_resolved):
                    raise ValueError("output must remain inside the output directory")
                target.parent.mkdir(parents=True, exist_ok=True)
                result = redact_file(
                    source,
                    target,
                    deidentify_fn=deidentify_fn,
                    **redact_options,
                )
            except UnicodeError:
                code = "encoding_error"
            except OSError:
                code = "file_error"
            except ValueError:
                code = "invalid_argument"
            except Exception:
                code = "redaction_failed"
            else:
                totals["processed"] += 1
                totals["total_spans"] += result.summary.total_spans
                record(
                    relative,
                    {
                        "status": "redacted",
                        **result.summary.to_dict(include_offsets=include_offsets),
                    },
                )
                continue
            totals["errors"] += 1
            record(relative, {"status": "error", "code": code})

    for name in (
        "processed",
        "errors",
        "skipped_binary",
        "skipped_symlink_outside_root",
        "skipped_symlink_directory",
        "skipped_by_glob",
        "skipped_not_regular",
        "total_spans",
    ):
        totals.setdefault(name, 0)
    return TreeRedactionResult(
        output_dir=out_root,
        totals=dict(totals),
        files=files,
        paths_included=report_paths,
    )


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _symlink_leaves_root(path: Path, root_resolved: Path) -> bool:
    try:
        return not _is_within(path.resolve(), root_resolved)
    except (OSError, RuntimeError):
        return True


def _glob_selected(relative: str, include: list[str], exclude: list[str]) -> bool:
    def matches(patterns: list[str]) -> bool:
        base = relative.rsplit("/", 1)[-1]
        return any(
            fnmatch.fnmatchcase(base if "/" not in pattern else relative, pattern)
            for pattern in patterns
        )

    if exclude and matches(exclude):
        return False
    return not include or matches(include)


def _run_recursive(args: argparse.Namespace, config: Any) -> int:
    positional = getattr(args, "input_path", None)
    option = getattr(args, "input_option", getattr(args, "input", None))
    if positional is not None and option is not None:
        raise CliError(
            "Specify the input directory once, either positionally or with --input.",
            code="duplicate_input",
            exit_code=EXIT_USAGE,
        )
    input_dir = option or positional
    output_dir = getattr(args, "output_dir", None)
    if input_dir is None or output_dir is None:
        raise CliError(
            "--recursive requires an input directory and --output-dir.",
            code="missing_paths",
            exit_code=EXIT_USAGE,
        )
    if (
        getattr(args, "output_path", None) is not None
        or getattr(args, "output_option", None) is not None
    ):
        raise CliError(
            "--recursive writes to --output-dir; do not pass an output file.",
            code="invalid_argument",
            exit_code=EXIT_USAGE,
        )
    if getattr(args, "check", False):
        raise CliError(
            "Check mode accepts one input file.",
            code="check_output_conflict",
            exit_code=EXIT_USAGE,
        )
    secrets_enabled, only = _detector_args(args)
    report_path = getattr(args, "report", None)
    if report_path == Path("-"):
        raise CliError(
            "Use a file path for --report.",
            code="report_requires_path",
            exit_code=EXIT_USAGE,
        )
    try:
        if report_path is not None and any(
            _is_within(report_path.resolve(), Path(folder).resolve())
            for folder in (input_dir, output_dir)
        ):
            raise ValueError("report must be outside the input and output trees")
        result = redact_tree(
            input_dir,
            output_dir,
            include=getattr(args, "include", None),
            exclude=getattr(args, "exclude", None),
            report_paths=getattr(args, "report_paths", False),
            include_offsets=getattr(args, "include_offsets", True),
            secrets=secrets_enabled,
            only=only,
            format=getattr(args, "input_format", getattr(args, "format", "auto")),
            encoding=getattr(args, "encoding", "utf-8"),
            policy=getattr(args, "policy", "hipaa_safe_harbor"),
            lang=getattr(args, "lang", getattr(args, "language", "en")),
            method=getattr(args, "method", "mask"),
            model_name=getattr(args, "model_name", DEFAULT_PII_MODEL),
            confidence_threshold=getattr(args, "confidence_threshold", 0.7),
            keep_year=getattr(args, "keep_year", False),
            seed=getattr(args, "seed", 0),
            locale=getattr(args, "locale", None),
            use_safety_sweep=getattr(args, "use_safety_sweep", True),
            config=config,
        )
    except ValueError:
        raise CliError(
            "Use separate input and output directories and a report outside both.",
            code="invalid_directories",
            exit_code=EXIT_USAGE,
        ) from None
    except OSError:
        raise CliError(
            "Directory redaction could not read or write the requested paths.",
            code="file_error",
            exit_code=EXIT_ERROR,
        ) from None

    payload = result.to_dict()
    if report_path is not None:
        try:
            _write_report(report_path, payload)
        except OSError:
            raise CliError(
                "The redaction report could not be written.",
                code="report_error",
                exit_code=EXIT_ERROR,
            ) from None
    human = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    outcome = "check_failed" if result.totals.get("errors") else "completed"
    return emit(args, payload, human=human, outcome=outcome)


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    """Resolve positional and option path spellings without echoing values."""
    positional_input = getattr(args, "input_path", None)
    positional_output = getattr(args, "output_path", None)
    option_input = getattr(args, "input_option", getattr(args, "input", None))
    option_output = getattr(args, "output_option", getattr(args, "output", None))
    if positional_input is not None and option_input is not None:
        raise CliError(
            "Specify the input path once, either positionally or with --input.",
            code="duplicate_input",
            exit_code=EXIT_USAGE,
        )
    if positional_output is not None and option_output is not None:
        raise CliError(
            "Specify the output path once, either positionally or with --output.",
            code="duplicate_output",
            exit_code=EXIT_USAGE,
        )
    input_path = option_input or positional_input
    output_path = option_output or positional_output
    if input_path is None or output_path is None:
        raise CliError(
            "Both an input path and an output path are required.",
            code="missing_paths",
            exit_code=EXIT_USAGE,
        )
    return Path(input_path), Path(output_path)


def _resolve_check_paths(args: argparse.Namespace) -> Path:
    """Resolve the --check input and refuse any output path."""
    positional_input = getattr(args, "input_path", None)
    positional_output = getattr(args, "output_path", None)
    option_input = getattr(args, "input_option", getattr(args, "input", None))
    option_output = getattr(args, "output_option", getattr(args, "output", None))
    if positional_output is not None or option_output is not None:
        raise CliError(
            "--check does not accept an output path.",
            code="check_output_conflict",
            exit_code=EXIT_USAGE,
        )
    if positional_input is not None and option_input is not None:
        raise CliError(
            "Specify the input path once, either positionally or with --input.",
            code="duplicate_input",
            exit_code=EXIT_USAGE,
        )
    input_path = option_input or positional_input
    if input_path is None:
        raise CliError(
            "An input path is required.",
            code="missing_input",
            exit_code=EXIT_USAGE,
        )
    return Path(input_path)


def _ensure_distinct_paths(first: Path, second: Path, description: str) -> None:
    try:
        same_path = first.resolve() == second.resolve()
    except OSError:
        same_path = first.absolute() == second.absolute()
    if same_path:
        raise CliError(
            f"The {description} paths must be different.",
            code="same_path",
            exit_code=EXIT_USAGE,
        )


def _resolve_format(path: Path, requested: str) -> str:
    normalized = _FORMAT_ALIASES.get(str(requested).strip().lower())
    if normalized is None:
        raise ValueError("unsupported input format")
    if normalized != "auto":
        return normalized
    if path == Path("-"):
        raise ValueError("standard input requires an explicit format")
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return "jsonl"
    return "text"


def _format_arg(value: str) -> str:
    normalized = _FORMAT_ALIASES.get(value.strip().lower())
    if normalized is None:
        raise argparse.ArgumentTypeError(
            "format must be one of: auto, text, lines, jsonl, ndjson"
        )
    return normalized


def _check_encoding(encoding: str) -> None:
    try:
        codecs.lookup(encoding)
    except (LookupError, ValueError):
        raise UnknownEncodingError("unknown text encoding") from None


def _encoding_arg(value: str) -> str:
    try:
        _check_encoding(value)
    except UnknownEncodingError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _policy_arg(value: str) -> str:
    try:
        return canonical_policy_name(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _confidence_arg(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("confidence must be a number") from exc
    if not math.isfinite(parsed) or not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("confidence must be between 0 and 1")
    return parsed


def _clip_findings(
    findings: Sequence[SecretFinding],
    first_index: int,
    unit_start: int,
    unit_end: int,
) -> list[SecretFinding]:
    """Return file-level secret findings clipped to one unit's offsets."""
    clipped: list[SecretFinding] = []
    for finding in findings[first_index:]:
        if finding.start >= unit_end:
            break
        start = max(finding.start, unit_start)
        end = min(finding.end, unit_end)
        if start < end:
            clipped.append(
                SecretFinding(
                    category=finding.category,
                    offset=(start - unit_start, end - unit_start),
                    fingerprint=finding.fingerprint,
                )
            )
    return clipped


def _detector_args(args: argparse.Namespace) -> tuple[bool, str | None]:
    """Resolve ``--secrets`` and ``--only`` into redact_file arguments."""
    secrets = getattr(args, "secrets", None)
    only = getattr(args, "only", None)
    if (only == PII_SOURCE and secrets is True) or (
        only == SECRETS_SOURCE and secrets is False
    ):
        raise CliError(
            "--only conflicts with the --secrets/--no-secrets choice.",
            code="conflicting_detectors",
            exit_code=EXIT_USAGE,
        )
    return secrets is not False, only


def _resolve_detectors(only: str | None, secrets: bool) -> tuple[bool, bool]:
    """Return which detectors run as ``(pii, secrets)``."""
    if only is None:
        return True, bool(secrets)
    if only == PII_SOURCE:
        return True, False
    if only == SECRETS_SOURCE and secrets:
        return False, True
    raise ValueError("unsupported or conflicting detector selection")


def _safe_label(value: Any) -> str:
    label = str(value or "UNKNOWN")
    return label if _SAFE_LABEL.fullmatch(label) else "UNKNOWN"


def _split_line_ending(value: str) -> tuple[str, str]:
    if value.endswith("\r\n"):
        return value[:-2], "\r\n"
    if value.endswith(("\n", "\r")):
        return value[:-1], value[-1]
    return value, ""


def _write_text(path: Path, value: str, encoding: str) -> None:
    if path == Path("-"):
        stdout = getattr(sys.stdout, "buffer", None)
        if stdout is None:
            sys.stdout.write(value)
        else:
            stdout.write(value.encode(encoding))
        sys.stdout.flush()
        return
    _atomic_write(path, value, encoding=encoding)


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    report = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    _atomic_write(path, report, encoding="utf-8")


def _atomic_write(path: Path, value: str, *, encoding: str) -> None:
    parent = path.parent
    temporary_path: Path | None = None
    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=".openmed-redact-",
            suffix=".tmp",
            dir=str(parent),
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(
            file_descriptor,
            "w",
            encoding=encoding,
            newline="",
        ) as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


__all__ = [
    "DEFAULT_PII_MODEL",
    "FileRedactionResult",
    "FileRedactionSummary",
    "RedactionOffset",
    "TreeRedactionResult",
    "REDACTION_METHODS",
    "UnknownEncodingError",
    "add_redact_files_command",
    "check_file",
    "redact_file",
    "redact_tree",
    "run_from_args",
]
