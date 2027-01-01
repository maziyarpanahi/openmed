"""Render the planned OpenMed 5.0 removals ledger as a documentation page."""

from __future__ import annotations

import argparse
import json
import posixpath
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:  # Support direct execution by path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.release.check_removals_ledger import LEDGER

PAGE = LEDGER.with_suffix(".md")
RENDER_COMMAND = "python scripts/release/render_removals_ledger.py"
MISSING = "-"
COLUMNS = (
    "ID",
    "Surfaces",
    "Symbols",
    "Replacement",
    "Status",
    "Since",
    "Remove in",
    "Migration",
)
HEADER = f"""\
# Planned 5.0 removals

<!-- Generated from {LEDGER.name} by {RENDER_COMMAND}. Do not edit by hand. -->

Each row is one planned removal, in ledger order. A dash means that the ledger
does not record a value. The [JSON ledger]({LEDGER.name}) is the source for this
page.
"""


def _text(value: object) -> str:
    """Return prose that cannot break out of a Markdown table cell."""
    text = " ".join(str(value).split())
    for character in ("\\", "|", "`", "*", "_", "[", "]", "<", ">"):
        text = text.replace(character, f"\\{character}")
    return text


def _code(value: str) -> str:
    """Return an inline code span for a path or symbol."""
    return f"`{value.replace('|', chr(92) + '|')}`"


def _symbols(symbols: dict[str, list[str]]) -> str:
    return "<br>".join(
        f"{_code(filename)}: {', '.join(_code(name) for name in names)}"
        for filename, names in symbols.items()
    )


def _migration_link(anchor: str) -> str:
    filename, _, fragment = anchor.partition("#")
    target = posixpath.relpath(filename, LEDGER.parent.as_posix())
    return f"[Guide]({target}#{fragment})"


def _row(entry: dict[str, Any]) -> str:
    cells = (
        _code(entry["id"]),
        _text(", ".join(entry["surfaces"])),
        _symbols(entry["symbols"]),
        _text(entry["replacement"]),
        _text(entry["status"]),
        _text(entry.get("since") or MISSING),
        _text(entry.get("remove_in") or MISSING),
        _migration_link(entry["migration_anchor"]),
    )
    return f"| {' | '.join(cells)} |"


def render(entries: list[dict[str, Any]]) -> str:
    """Return the Markdown page for ledger entries, keeping their order."""
    lines = [
        HEADER,
        f"| {' | '.join(COLUMNS)} |",
        f"|{' --- |' * len(COLUMNS)}",
        *(_row(entry) for entry in entries),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write the page, or report whether the committed page is current."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero when the committed page is out of date",
    )
    args = parser.parse_args(argv)
    page = args.root / PAGE
    rendered = render(json.loads((args.root / LEDGER).read_text(encoding="utf-8")))
    if not args.check:
        page.write_text(rendered, encoding="utf-8", newline="\n")
        return 0
    if not page.is_file() or page.read_text(encoding="utf-8") != rendered:
        print(f"{PAGE.as_posix()} is out of date. Run: {RENDER_COMMAND}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
