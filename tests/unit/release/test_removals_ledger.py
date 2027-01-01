import json
from pathlib import Path

import pytest

from scripts.release.check_removals_ledger import LEDGER, _has_marker, validate
from scripts.release.render_removals_ledger import PAGE, RENDER_COMMAND, main, render


def test_committed_ledger():
    root = Path(__file__).resolve().parents[3]
    assert validate(root) == []
    assert {"E2", "P3", "P5-deidentify", "P5-decisions", "G2", "C2", "android-mlx"} <= {
        entry["id"] for entry in json.loads((root / LEDGER).read_text())
    }


def test_deprecated_entry_needs_the_named_marker_and_reverse_coverage(tmp_path):
    ledger = tmp_path / LEDGER
    ledger.parent.mkdir(parents=True)
    row = dict(
        id="test",
        surfaces=["python"],
        symbols={"openmed/test.py": ["Old"]},
        status="deprecated",
        replacement="New",
        migration_anchor="docs/migration.md#test",
    )
    ledger.write_text(json.dumps([row]))
    (tmp_path / "docs/migration.md").write_text("# Migration\n\n## Test\n")
    source = tmp_path / "openmed/test.py"
    source.parent.mkdir()
    source.write_text(
        "class Old: pass\n@deprecated(remove_in='5.0')\nclass Other: pass"
    )
    assert validate(tmp_path) == [
        "test: missing deprecation marker for openmed/test.py#Old",
        "unlisted 5.0 removal: openmed/test.py#Other",
    ]
    source.write_text("@deprecated(remove_in='5.0')\nclass Old: pass")
    assert validate(tmp_path) == []


@pytest.mark.parametrize(
    ("suffix", "source"),
    [
        (
            "kt",
            '@Deprecated("removed", ReplaceWith("new()"))\nfun old() {}\nfun other() {}',
        ),
        (
            "ts",
            "/** @deprecated use New */\nexport class old {}\nexport class other {}",
        ),
        (
            "swift",
            '@available(*, deprecated, renamed: "new")\npublic func old() {}\npublic func other() {}',
        ),
        ("go", "// Deprecated: use New.\ntype old struct{}\ntype other struct{}"),
    ],
)
def test_marker_must_apply_to_named_declaration(suffix, source):
    path = Path("fixture." + suffix)
    assert _has_marker(path, "old", source)
    assert not _has_marker(path, "other", source)


def test_parameter_marker_tracks_only_the_named_parameter(tmp_path):
    from scripts.release.check_removals_ledger import _python_markers

    source = tmp_path / "fixture.py"
    source.write_text(
        '@deprecated_parameter("old", since="4.3", remove_in="5.0", replacement="new")\ndef setup(*, old=None, new=None): pass'
    )
    assert _python_markers(source) == {"setup.old"}


def test_markers_cover_every_helper_with_their_versions(tmp_path):
    from scripts.release.check_removals_ledger import (
        PythonMarker,
        _python_markers,
        python_deprecation_markers,
    )

    source = tmp_path / "fixture.py"
    source.write_text(
        "deprecated_module(__name__, since='4.3', remove_in='5.0', replacement='x.y')\n"
        "class Model:\n"
        "    new = None\n"
        "    old = deprecated_attribute('new', since='4.3', remove_in='5.0')\n"
        "    later: object = deprecated_attribute('new', since='4.3', remove_in='6.0')\n"
        "    @deprecated(since='4.2', remove_in='5.0')\n"
        "    def legacy(self): pass\n"
    )
    assert python_deprecation_markers(source.read_text()) == {
        "__module__": PythonMarker("deprecated_module", "4.3", "5.0"),
        "Model.old": PythonMarker("deprecated_attribute", "4.3", "5.0"),
        "Model.later": PythonMarker("deprecated_attribute", "4.3", "6.0"),
        "Model.legacy": PythonMarker("deprecated", "4.2", "5.0"),
    }
    assert _python_markers(source) == {"__module__", "Model.old", "Model.legacy"}


def test_entries_need_a_migration_heading_and_the_5_0_release(tmp_path):
    ledger = tmp_path / LEDGER
    ledger.parent.mkdir(parents=True)
    (tmp_path / "openmed").mkdir()
    (tmp_path / "openmed/old.py").write_text("class Old: pass\n")
    guide = tmp_path / "docs/migration.md"
    guide.write_text(
        "# Migration\n\n```text\n## Fenced heading\n```\n\n"
        "## `Old` API changes\n\n### Custom {#custom-id}\n"
    )
    row = dict(
        id="test",
        surfaces=["python"],
        symbols={"openmed/old.py": ["Old"]},
        status="planned",
        replacement="New",
    )
    rows = [
        {
            **row,
            "id": "heading",
            "migration_anchor": "docs/migration.md#old-api-changes",
        },
        {**row, "id": "explicit", "migration_anchor": "docs/migration.md#custom-id"},
        {**row, "id": "fenced", "migration_anchor": "docs/migration.md#fenced-heading"},
        {**row, "id": "no-file", "migration_anchor": "docs/missing.md#old"},
        {**row, "id": "outside", "migration_anchor": "../migration.md#old"},
        {
            **row,
            "id": "release",
            "since": "",
            "remove_in": "6.0",
            "migration_anchor": "docs/migration.md#old-api-changes",
        },
    ]
    ledger.write_text(json.dumps(rows))

    assert validate(tmp_path) == [
        "fenced: missing migration anchor",
        "no-file: invalid migration anchor",
        "outside: invalid migration anchor",
        "release: invalid since version",
        "release: remove_in must be 5.0",
    ]


def test_removed_entries_need_no_source_but_keep_their_anchor(tmp_path):
    ledger = tmp_path / LEDGER
    ledger.parent.mkdir(parents=True)
    (tmp_path / "docs/migration.md").write_text("# Migration\n\n## Gone\n")
    row = dict(
        surfaces=["python"],
        replacement="New",
        status="removed",
        migration_anchor="docs/migration.md#gone",
    )
    ledger.write_text(
        json.dumps(
            [
                {**row, "id": "gone", "symbols": {"openmed/deleted.py": ["Old"]}},
                {**row, "id": "empty", "symbols": {"openmed/deleted.py": []}},
                {
                    **row,
                    "id": "anchor",
                    "symbols": {"openmed/deleted.py": ["Other"]},
                    "migration_anchor": "docs/migration.md#missing",
                },
                {
                    **row,
                    "id": "status",
                    "status": "retired",
                    "symbols": {"openmed/deleted.py": ["Retired"]},
                },
            ]
        )
    )

    assert validate(tmp_path) == [
        "empty: invalid source or symbols",
        "anchor: missing migration anchor",
        "status: duplicate id or invalid status",
        "status: invalid source or symbols",
    ]


def test_committed_page_matches_the_ledger():
    root = Path(__file__).resolve().parents[3]
    entries = json.loads((root / LEDGER).read_text(encoding="utf-8"))
    page = (root / PAGE).read_text(encoding="utf-8")

    assert main(["--root", str(root), "--check"]) == 0
    rows = [line for line in page.splitlines() if line.startswith("| `")]
    assert [row.split("`")[1] for row in rows] == [entry["id"] for entry in entries]


def test_render_check_reports_a_stale_page_and_the_command(tmp_path, capsys):
    entry = dict(
        id="test",
        surfaces=["python", "rest"],
        symbols={"openmed/old.py": ["Old", "older"]},
        status="planned",
        replacement="New | other[int]",
        migration_anchor="docs/migration.md#test",
    )
    ledger = tmp_path / LEDGER
    ledger.parent.mkdir(parents=True)
    ledger.write_text(json.dumps([entry]), encoding="utf-8")
    arguments = ["--root", str(tmp_path)]

    assert main([*arguments, "--check"]) == 1
    assert main(arguments) == 0
    assert main([*arguments, "--check"]) == 0
    capsys.readouterr()

    ledger.write_text(json.dumps([{**entry, "since": "4.3"}]), encoding="utf-8")
    assert main([*arguments, "--check"]) == 1
    assert RENDER_COMMAND in capsys.readouterr().out


def test_render_uses_dashes_relative_links_and_escaped_cells():
    entry = dict(
        id="test",
        surfaces=["python", "rest"],
        symbols={"openmed/old.py": ["Old", "older"]},
        status="planned",
        replacement="New | other[int]",
        migration_anchor="docs/migration.md#test",
    )

    assert render([entry]).splitlines()[-1] == (
        "| `test` | python, rest | `openmed/old.py`: `Old`, `older` "
        r"| New \| other\[int\] | planned | - | - | [Guide](../migration.md#test) |"
    )
