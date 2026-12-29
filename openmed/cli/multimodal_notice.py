"""Offline CLI rendering for digest-bound multimodal review results."""

from __future__ import annotations

import argparse
from pathlib import Path

from ._output import EXIT_USAGE, CliError, emit

NOTICE_CATALOG_SCHEMA_VERSION = "openmed.multimodal.notice_catalog.v1"


def add_multimodal_notice_command(subparsers: argparse._SubParsersAction) -> None:
    """Register notice-preserving JSON and text output for review references."""
    parser = subparsers.add_parser(
        "multimodal-notice",
        help="Validate and render a multimodal review result, or list the notices.",
    )
    parser.add_argument(
        "--catalog",
        action="store_true",
        help="List every published notice; takes neither --input nor --kind.",
    )
    parser.add_argument(
        "--input", type=Path, help="Review-result file; required without --catalog."
    )
    parser.add_argument(
        "--kind",
        choices=("measurement_for_review", "visual_description", "draft_for_review"),
        help="Kind of the review result; required without --catalog.",
    )
    parser.set_defaults(handler=run_from_args, usage_error=parser.error)


def run_from_args(args: argparse.Namespace) -> int:
    """Emit the notice catalog, or only a validated notice and digest.

    Input failures are value-free.
    """
    if args.catalog:
        return _emit_catalog(args)
    missing = [
        flag
        for flag, value in (("--input", args.input), ("--kind", args.kind))
        if value is None
    ]
    if missing:
        # argparse's own wording and exit, as when both flags were always required.
        args.usage_error(f"the following arguments are required: {', '.join(missing)}")

    from openmed.multimodal.notices import (
        MAX_NOTICE_RESULT_JSON_BYTES,
        NOTICE_RESULT_TYPES,
        MultimodalNoticeError,
    )

    failed = False
    try:
        with args.input.open("rb") as source:
            payload = source.read(MAX_NOTICE_RESULT_JSON_BYTES + 1)
        result = NOTICE_RESULT_TYPES[args.kind].from_json(payload)
    except (OSError, MultimodalNoticeError):
        failed = True
    if failed:
        raise CliError(
            "Multimodal review result is invalid or unavailable.",
            code="invalid_multimodal_notice",
            exit_code=EXIT_USAGE,
        )
    return emit(args, result.to_dict(), human=result.render_text())


def _emit_catalog(args: argparse.Namespace) -> int:
    """Print every published notice in ``NoticeKind`` order without reading a file."""
    from openmed.multimodal.notices import NOTICE_CATALOG, NoticeKind

    if args.input is not None or args.kind is not None:
        raise CliError(
            "--catalog cannot be combined with --input or --kind.",
            code="invalid_multimodal_notice_arguments",
            exit_code=EXIT_USAGE,
        )
    notices = [
        {"kind": kind.value, **NOTICE_CATALOG[kind].to_dict()} for kind in NoticeKind
    ]
    return emit(
        args,
        {"schema_version": NOTICE_CATALOG_SCHEMA_VERSION, "notices": notices},
        human="\n".join(f"[{item['identifier']}] {item['text']}" for item in notices),
    )
