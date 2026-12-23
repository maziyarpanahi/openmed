"""The release candidate fails while an API scheduled for removal still ships."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.release.check_removals_ledger import LEDGER
from scripts.release.check_scheduled_removals import main, scheduled_removals

ROOT = Path(__file__).resolve().parents[3]
SECRET = "Synthetic Patient Jane Roe"


def _tree(tmp_path: Path, files: dict[str, str], ledger: list | None = None) -> Path:
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    (tmp_path / LEDGER).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / LEDGER).write_text(json.dumps(ledger or []), encoding="utf-8")
    return tmp_path


def _codes(report) -> list[tuple[str, str, str, int]]:
    return [(f.code, f.symbol, f.file, f.line) for f in report.findings]


PYTHON = (
    "from openmed.utils.deprecation import deprecated\n"
    "\n"
    '@deprecated(since="4.3", remove_in="{remove_in}")\n'
    "def legacy():\n"
    f'    return "{SECRET}"\n'
    "\n"
    "def current():\n"
    "    return None\n"
)


@pytest.mark.parametrize("version", ["4.3.0", "4.3.7", "4.9.0"])
def test_python_marker_passes_below_the_removal_release(tmp_path, version):
    root = _tree(tmp_path, {"openmed/api.py": PYTHON.format(remove_in="5.0")})
    report = scheduled_removals(root, version)
    assert report.passed and not report.enforced


def test_python_marker_fails_at_the_removal_release(tmp_path):
    root = _tree(tmp_path, {"openmed/api.py": PYTHON.format(remove_in="5.0")})
    report = scheduled_removals(root, "5.0.0")
    assert report.enforced and not report.passed
    assert _codes(report) == [("due_removal_marker", "legacy", "openmed/api.py", 3)]


def test_later_removal_releases_are_not_due_yet(tmp_path):
    root = _tree(tmp_path, {"openmed/api.py": PYTHON.format(remove_in="5.1")})
    assert scheduled_removals(root, "5.0.0").passed
    assert _codes(scheduled_removals(root, "5.1.0")) == [
        ("due_removal_marker", "legacy", "openmed/api.py", 3)
    ]


def test_every_python_helper_and_coded_warning_is_found(tmp_path):
    source = (
        "deprecated_module(__name__, since='4.3', remove_in='5.0', replacement='x')\n"
        "class Model:\n"
        "    new = None\n"
        "    old = deprecated_attribute('new', since='4.3', remove_in='5.0')\n"
        "    @deprecated_parameter('flag', since='4.3', remove_in='5.0')\n"
        "    def run(self, flag=None):\n"
        "        warn_deprecated('legacy_shape', '4.3', '5.0', stacklevel=2)\n"
        "        warn_deprecated('later_shape', '4.3', remove_in='6.0')\n"
    )
    root = _tree(tmp_path, {"openmed/legacy.py": source})
    assert _codes(scheduled_removals(root, "5.0.0")) == [
        ("due_removal_marker", "__module__", "openmed/legacy.py", 1),
        ("due_removal_marker", "Model.old", "openmed/legacy.py", 4),
        ("due_removal_marker", "Model.run.flag", "openmed/legacy.py", 5),
        ("due_removal_marker", "Model.run", "openmed/legacy.py", 7),
    ]


KOTLIN = (
    "package com.example\n"
    "\n"
    "object Store {\n"
    "    @JvmStatic\n"
    "    @Deprecated(\n"
    '        "Scheduled for removal in {release}. Use acquire().",\n'
    '        ReplaceWith("Store.acquire(name)"),\n'
    "        level = DeprecationLevel.WARNING,\n"
    "    )\n"
    "    fun legacyDownload(name: String): String = name\n"
    "\n"
    '    @Deprecated("Kept for binary compatibility.", level = DeprecationLevel.HIDDEN)\n'
    '    fun copy(): String = ""\n'
    "}\n"
)


def test_kotlin_marker_fails_at_its_removal_release_only(tmp_path):
    name = "android/openmedkit/src/main/kotlin/com/example/Store.kt"
    root = _tree(tmp_path, {name: KOTLIN.replace("{release}", "5.0")})
    assert scheduled_removals(root, "4.3.2").passed
    assert _codes(scheduled_removals(root, "5.0.0")) == [
        ("due_removal_marker", "legacyDownload", name, 5)
    ]
    root = _tree(tmp_path, {name: KOTLIN.replace("{release}", "6.0")})
    assert scheduled_removals(root, "5.0.0").passed


@pytest.mark.parametrize(
    ("name", "source", "symbol", "line"),
    [
        (
            "swift/OpenMedKit/Sources/OpenMedKit/Store.swift",
            "public struct Store {\n"
            '    @available(*, deprecated, message: "Scheduled for removal in 5.0.")\n'
            "    public static func legacyDownload() {}\n"
            "    @available(iOS 17, *)\n    public func current() {}\n}\n",
            "legacyDownload",
            2,
        ),
        (
            "js/openmedkit-web/src/store.ts",
            "/**\n * Old download.\n * @deprecated Scheduled for removal in 5.0.\n */\n"
            "export function legacyDownload(): void {}\n"
            "/** @deprecated Kept for now. */\nexport function kept(): void {}\n",
            "legacyDownload",
            1,
        ),
        (
            "clients/go/store.go",
            "package store\n\n// LegacyDownload fetches a model.\n//\n"
            "// Deprecated: scheduled for removal in 5.0.\n"
            "func (s *Store) LegacyDownload() {}\n",
            "LegacyDownload",
            3,
        ),
    ],
    ids=["swift", "typescript", "go"],
)
def test_native_markers_name_their_removal_release(
    tmp_path, name, source, symbol, line
):
    root = _tree(tmp_path, {name: source})
    assert scheduled_removals(root, "4.3.1").passed
    assert _codes(scheduled_removals(root, "5.0.0")) == [
        ("due_removal_marker", symbol, name, line)
    ]


def test_generated_and_vendored_native_sources_are_skipped(tmp_path):
    marker = "/** @deprecated Scheduled for removal in 5.0. */\nexport const old = 1;\n"
    root = _tree(
        tmp_path,
        {
            "js/openmedkit-web/node_modules/dep/index.ts": marker,
            "js/openmedkit-web/dist/index.ts": marker,
            "js/openmedkit-web/src/index.d.ts": marker,
        },
    )
    assert scheduled_removals(root, "5.0.0").passed


def _entry(entry_id, status, symbols, **extra):
    return {
        "id": entry_id,
        "status": status,
        "surfaces": ["python"],
        "symbols": symbols,
        "replacement": "New",
        "migration_anchor": "docs/migration/4.3-to-5.0.md#removed-apis",
        **extra,
    }


def test_ledger_entries_must_be_removed_at_the_removal_release(tmp_path):
    root = _tree(
        tmp_path,
        {"openmed/api.py": "def current():\n    return None\n"},
        [_entry("pending", "deprecated", {"openmed/gone.py": ["Old"]})],
    )
    assert scheduled_removals(root, "4.3.1").passed
    report = scheduled_removals(root, "5.0.0")
    assert [(f.code, f.entry, f.file) for f in report.findings] == [
        ("pending_removal", "pending", LEDGER.as_posix())
    ]


def test_removed_python_entries_must_be_gone_from_the_source(tmp_path):
    source = (
        "class Client:\n"
        "    alias = None\n"
        "def setup(url=None, token=None):\n"
        "    token_value = token\n"
        "def kept(url=None):\n"
        "    legacy_flag = None\n"
    )
    ledger = [
        _entry("class", "removed", {"openmed/api.py": ["Client.alias"]}),
        _entry("parameter", "removed", {"openmed/api.py": ["setup.token"]}),
        _entry("local-only", "removed", {"openmed/api.py": ["kept.legacy_flag"]}),
        _entry("module", "removed", {"openmed/legacy.py": ["__module__"]}),
        _entry("deleted", "removed", {"openmed/deleted.py": ["Old"]}),
    ]
    root = _tree(
        tmp_path, {"openmed/api.py": source, "openmed/legacy.py": "VALUE = 1\n"}, ledger
    )
    report = scheduled_removals(root, "5.0.0")
    assert [(f.code, f.entry, f.symbol, f.line) for f in report.findings] == [
        ("removed_api_ships", "class", "Client.alias", 2),
        ("removed_api_ships", "parameter", "setup.token", 3),
        ("removed_api_ships", "module", "__module__", 1),
    ]


def test_removed_native_entries_must_drop_their_deprecation_marker(tmp_path):
    name = "clients/typescript/src/index.ts"
    ledger = [
        _entry("native", "removed", {name: ["OpenMedClient"]}, surfaces=["typescript"])
    ]
    deprecated = "/** @deprecated Since 4.3. */\nexport class OpenMedClient {}\n"
    root = _tree(tmp_path, {name: deprecated}, ledger)
    assert [(f.code, f.symbol) for f in scheduled_removals(root, "5.0.0").findings] == [
        ("removed_api_ships", "OpenMedClient")
    ]
    # A generated client may reuse the name; only the 4.x marker must be gone.
    root = _tree(tmp_path, {name: "export class OpenMedClient {}\n"}, ledger)
    assert scheduled_removals(root, "5.0.0").passed


def test_ledger_and_marker_findings_merge_for_one_declaration(tmp_path):
    root = _tree(
        tmp_path,
        {"openmed/api.py": PYTHON.format(remove_in="5.0")},
        [_entry("legacy", "deprecated", {"openmed/api.py": ["legacy"]})],
    )
    assert [
        (f.code, f.entry, f.symbol, f.line)
        for f in scheduled_removals(root, "5.0.0").findings
    ] == [("pending_removal", "legacy", "legacy", 3)]


def test_report_lists_codes_symbols_and_locations_only(tmp_path, capsys):
    root = _tree(
        tmp_path,
        {
            "openmed/api.py": PYTHON.format(remove_in="5.0"),
            "android/app/src/main/kotlin/Store.kt": KOTLIN.replace("{release}", "5.0"),
        },
    )
    output = tmp_path / "out" / "report.json"
    assert main(["--root", str(root), "--version", "5.0.0", "--json", str(output)]) == 1
    payload = json.loads(output.read_text())
    assert set(payload) == {
        "schema_version",
        "release",
        "removal_release",
        "enforced",
        "passed",
        "findings",
    }
    assert payload["release"] == "5.0.0" and payload["enforced"] is True
    assert {key for finding in payload["findings"] for key in finding} == {
        "code",
        "symbol",
        "file",
        "line",
    }
    printed = capsys.readouterr().out
    for text in (output.read_text(), printed):
        assert SECRET not in text
        assert "Use acquire()" not in text
        assert str(tmp_path) not in text


def test_cli_passes_below_the_removal_release_and_rejects_bad_versions(tmp_path):
    root = _tree(tmp_path, {"openmed/api.py": PYTHON.format(remove_in="5.0")})
    output = tmp_path / "report.json"
    assert main(["--root", str(root), "--version", "4.3.1", "--json", str(output)]) == 0
    payload = json.loads(output.read_text())
    assert payload["enforced"] is False and payload["findings"] == []
    assert main(["--root", str(root), "--version", "five"]) == 2


def test_committed_tree_passes_for_a_4_3_patch_candidate():
    report = scheduled_removals(ROOT, "4.3.1")
    assert report.passed and not report.enforced


def test_committed_tree_reports_only_controlled_codes_at_5_0():
    report = scheduled_removals(ROOT, "5.0.0")
    assert {finding.code for finding in report.findings} <= {
        "pending_removal",
        "removed_api_ships",
        "due_removal_marker",
    }


def test_release_candidate_workflows_run_the_check():
    sdk = yaml.safe_load(
        (ROOT / ".github/workflows/sdk-release-candidate.yml").read_text()
    )
    steps = {step.get("name"): step for step in sdk["jobs"]["readiness"]["steps"]}
    check = steps["Check scheduled removals"]
    assert check["if"] == "steps.candidate.outputs.evaluate == 'true'"
    assert "scripts/release/check_scheduled_removals.py" in check["run"]
    assert '--version "$RELEASE_VERSION"' in check["run"]
    readiness = steps["Verify SDK readiness without model promotion"]["run"]
    assert "--scheduled-removals-report" in readiness
    names = list(steps)
    assert names.index("Check scheduled removals") < names.index(
        "Verify SDK readiness without model promotion"
    )

    gates = yaml.safe_load((ROOT / ".github/workflows/release-gates.yml").read_text())
    steps = {s.get("name"): s for s in gates["jobs"]["release-gates"]["steps"]}
    assert "check_scheduled_removals.py" in steps["Check scheduled removals"]["run"]
    readiness = steps["Run release-readiness gate"]
    assert "steps.scheduled_removals.outcome == 'success'" in readiness["if"]
    assert "--scheduled-removals-report" in readiness["run"]
