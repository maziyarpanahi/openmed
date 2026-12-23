"""Check that every announced 5.0 break links to a section of the 5.0 guide.

Three sources record sanctioned breaks:

* ``announced_breaks`` in ``scripts/release/public_api_allowlist.json`` (Python
  API breaks). Each value must contain a link of the form
  ``docs/migration/4.3-to-5.0.md#<anchor>``.
* ``scripts/release/openapi_break_allowlist.json`` (REST breaks), when present.
  Each entry needs a ``migration_anchor`` into the guide.
* ``docs/migration/5.0-removals.json`` entries whose ``status`` is ``removed``.
  Their ``migration_anchor`` must point into the guide.

Every link must resolve to a heading of the guide. Failures name the entry and
the link, never anything else.

Usage::

    python scripts/release/check_migration_guide_coverage.py
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator
from pathlib import Path

try:
    from scripts.release.check_removals_ledger import (
        LEDGER,
        _migration_anchor_issue,
    )
except ModuleNotFoundError:  # run directly as scripts/release/<this file>
    from check_removals_ledger import LEDGER, _migration_anchor_issue

GUIDE = Path("docs/migration/4.3-to-5.0.md")
PUBLIC_API_ALLOWLIST = Path("scripts/release/public_api_allowlist.json")
REST_ALLOWLIST = Path("scripts/release/openapi_break_allowlist.json")
_GUIDE_LINK = re.compile(re.escape(GUIDE.as_posix()) + r"#[\w-]+")


def _rest_entries(data: object) -> Iterator[tuple[str, object]]:
    rows = data.get("breaks", []) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        yield "openapi_break_allowlist", None
        return
    for index, row in enumerate(rows):
        name = None
        if isinstance(row, dict):
            name = row.get("id") or row.get("break")
        yield str(name or f"entry {index}"), row


def _anchor_failure(root: Path, label: str, anchor: object) -> str | None:
    if not isinstance(anchor, str) or not anchor.startswith(f"{GUIDE.as_posix()}#"):
        return f"{label}: no link to {GUIDE.as_posix()}"
    issue = _migration_anchor_issue(root, anchor)
    return f"{label}: {issue} {anchor}" if issue else None


def coverage_failures(root: Path) -> list[str]:
    """Return one message per announced break that the 5.0 guide does not cover.

    Args:
        root: Repository root holding the guide, allowlists and ledger.

    Returns:
        Failure messages naming the uncovered entry, in a stable order.
    """
    root = root.resolve()
    if not (root / GUIDE).is_file():
        return [f"missing migration guide {GUIDE.as_posix()}"]
    failures: list[str] = []

    allowlist = json.loads((root / PUBLIC_API_ALLOWLIST).read_text("utf-8"))
    breaks = allowlist.get("announced_breaks", {})
    for key in sorted(breaks):
        label = f"announced_breaks {key}"
        links = _GUIDE_LINK.findall(str(breaks[key]))
        if not links:
            failures.append(f"{label}: no link to {GUIDE.as_posix()}")
            continue
        failures.extend(
            failure
            for link in links
            if (failure := _anchor_failure(root, label, link)) is not None
        )

    rest_path = root / REST_ALLOWLIST
    if rest_path.is_file():
        for name, row in _rest_entries(json.loads(rest_path.read_text("utf-8"))):
            anchor = row.get("migration_anchor") if isinstance(row, dict) else None
            failure = _anchor_failure(root, f"openapi_break_allowlist {name}", anchor)
            if failure is not None:
                failures.append(failure)

    for row in json.loads((root / LEDGER).read_text("utf-8")):
        if isinstance(row, dict) and row.get("status") == "removed":
            failure = _anchor_failure(
                root, f"removals ledger {row.get('id')}", row.get("migration_anchor")
            )
            if failure is not None:
                failures.append(failure)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    failures = coverage_failures(parser.parse_args().root)
    for failure in failures:
        print(failure)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
