"""Every announced 5.0 break must link to a section of the 5.0 migration guide."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.release.check_migration_guide_coverage import (
    GUIDE,
    PUBLIC_API_ALLOWLIST,
    REST_ALLOWLIST,
    coverage_failures,
    main,
)
from scripts.release.check_removals_ledger import LEDGER, _migration_anchor_issue

ROOT = Path(__file__).resolve().parents[3]

# Each 4.3 deprecation scheduled for 5.0 needs a planned section in the guide.
# Add the section, then the ledger id here, when a new entry joins the ledger.
PLANNED_SECTIONS = {
    "E2": "web-span-evidence",
    "E2-span-schema": "typed-span-evidence",
    "P3": "audit-chain",
    "P5-decisions": "decision-receipts",
    "P5-deidentify": "rest-deidentification-receipts",
    "G2": "generated-clients-go",
    "G2-typescript": "generated-clients-typescript",
    "C2": "service-settings",
    "android-mlx": "android-model-acquisition",
    "mcp-non-loopback-bind": "mcp-local-only",
    "mcp-auth-config-alias": "mcp-auth-config-alias",
    "fhir-bulk-module": "fhir-bulk-import-path",
    "shift-dates-alias": "date-shift-boolean-alias",
}
OTHER_SECTIONS = (
    "removed-apis",
    "redact-secrets-default",
    "dicom-uid-salt",
    "rest-api-changes",
)
GUIDE_TEXT = (
    "# Migrating from 4.x to 5.0\n\n## Span evidence {#span-evidence}\n\n"
    "```text\n## Fenced {#fenced}\n```\n\n### Audit chain\n"
)


def _repo(tmp_path: Path, *, breaks=None, rest=None, ledger=None) -> Path:
    (tmp_path / GUIDE).parent.mkdir(parents=True)
    (tmp_path / GUIDE).write_text(GUIDE_TEXT, encoding="utf-8")
    (tmp_path / PUBLIC_API_ALLOWLIST).parent.mkdir(parents=True)
    (tmp_path / PUBLIC_API_ALLOWLIST).write_text(
        json.dumps({"announced_breaks": breaks or {}}), encoding="utf-8"
    )
    if rest is not None:
        (tmp_path / REST_ALLOWLIST).write_text(json.dumps(rest), encoding="utf-8")
    (tmp_path / LEDGER).write_text(json.dumps(ledger or []), encoding="utf-8")
    return tmp_path


def _link(anchor: str) -> str:
    return f"{GUIDE.as_posix()}#{anchor}"


def test_committed_guide_covers_every_announced_break():
    assert coverage_failures(ROOT) == []


def test_every_ledger_entry_has_a_planned_section():
    ledger_ids = {row["id"] for row in json.loads((ROOT / LEDGER).read_text())}

    assert ledger_ids == set(PLANNED_SECTIONS)
    for anchor in (*PLANNED_SECTIONS.values(), *OTHER_SECTIONS):
        assert _migration_anchor_issue(ROOT, _link(anchor)) is None, anchor


def test_guide_is_published_in_the_nav():
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    index = (ROOT / "docs/migration.md").read_text(encoding="utf-8")

    assert "migration/4.3-to-5.0.md" in nav
    assert "migration/4.3-to-5.0.md" in index


def test_announced_break_needs_a_guide_link(tmp_path):
    root = _repo(
        tmp_path,
        breaks={
            "openmed.core.linked": f"Removed in 5.0, see {_link('span-evidence')}.",
            "openmed.core.unlinked": "Removed in 5.0 after the 4.3 deprecation.",
            "openmed.core.other_page": "See docs/migration.md#audit-chain.",
        },
    )

    assert coverage_failures(root) == [
        f"announced_breaks openmed.core.other_page: no link to {GUIDE.as_posix()}",
        f"announced_breaks openmed.core.unlinked: no link to {GUIDE.as_posix()}",
    ]


def test_announced_break_link_must_resolve_to_a_heading(tmp_path):
    root = _repo(
        tmp_path,
        breaks={
            "openmed.core.slug": f"See {_link('audit-chain')}.",
            "openmed.core.fenced": f"See {_link('fenced')}.",
            "openmed.core.missing": f"See {_link('nowhere')}.",
        },
    )

    assert coverage_failures(root) == [
        "announced_breaks openmed.core.fenced: missing migration anchor "
        + _link("fenced"),
        "announced_breaks openmed.core.missing: missing migration anchor "
        + _link("nowhere"),
    ]


@pytest.mark.parametrize("shape", ["object", "list"])
def test_rest_allowlist_entries_need_a_guide_anchor(tmp_path, shape):
    rows = [
        {"id": "evidence-array", "migration_anchor": _link("span-evidence")},
        {"id": "receipt-required"},
        {"break": "removed-route", "migration_anchor": "docs/migration.md#x"},
        {"migration_anchor": _link("nowhere")},
    ]
    root = _repo(tmp_path, rest={"breaks": rows} if shape == "object" else rows)

    assert coverage_failures(root) == [
        f"openapi_break_allowlist receipt-required: no link to {GUIDE.as_posix()}",
        f"openapi_break_allowlist removed-route: no link to {GUIDE.as_posix()}",
        "openapi_break_allowlist entry 3: missing migration anchor " + _link("nowhere"),
    ]


def test_missing_rest_allowlist_is_not_a_failure(tmp_path):
    assert coverage_failures(_repo(tmp_path)) == []


def test_removed_ledger_entries_must_link_the_guide(tmp_path):
    row = {"surfaces": ["python"], "symbols": {"openmed/x.py": ["Old"]}}
    root = _repo(
        tmp_path,
        ledger=[
            {**row, "id": "kept", "status": "deprecated", "migration_anchor": "x"},
            {
                **row,
                "id": "done",
                "status": "removed",
                "migration_anchor": _link("span-evidence"),
            },
            {
                **row,
                "id": "stale",
                "status": "removed",
                "migration_anchor": "docs/migration/4.2-to-4.3.md#old",
            },
        ],
    )

    assert coverage_failures(root) == [
        f"removals ledger stale: no link to {GUIDE.as_posix()}"
    ]


def test_missing_guide_fails(tmp_path):
    root = _repo(tmp_path)
    (root / GUIDE).unlink()

    assert coverage_failures(root) == [f"missing migration guide {GUIDE.as_posix()}"]


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    root = _repo(tmp_path, breaks={"openmed.core.unlinked": "no link"})
    monkeypatch.setattr("sys.argv", ["check", "--root", str(root)])

    assert main() == 1
    assert "openmed.core.unlinked" in capsys.readouterr().out

    _repo(tmp_path / "clean")
    monkeypatch.setattr("sys.argv", ["check", "--root", str(tmp_path / "clean")])
    assert main() == 0
