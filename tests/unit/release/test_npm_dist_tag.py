"""Keep npm ``latest`` on the newest release line."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/release/npm_dist_tag.py"
SPEC = importlib.util.spec_from_file_location("npm_dist_tag", SCRIPT)
npm_dist_tag = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(npm_dist_tag)


@pytest.mark.parametrize(
    ("version", "latest", "expected"),
    [
        ("4.3.0", None, "latest"),
        ("4.3.0", "4.2.0", "latest"),
        ("4.3.0", "4.3.0", "latest"),
        ("4.10.0", "4.9.3", "latest"),
        ("5.0.0", "4.3.7", "latest"),
        ("4.3.5", "4.4.0", "maintenance-4.3"),
        ("4.3.12", "5.0.0", "maintenance-4.3"),
        ("4.2.1", "4.3.0", "maintenance-4.2"),
    ],
)
def test_older_release_lines_never_move_latest(version, latest, expected):
    assert npm_dist_tag.choose_dist_tag(version, latest) == expected


@pytest.mark.parametrize(
    ("version", "latest"),
    [("4.3.0-rc.1", "4.2.0"), ("4.3", "4.2.0"), ("v4.3.0", None), ("4.3.0", "4.x")],
)
def test_non_stable_versions_are_refused(version, latest):
    with pytest.raises(ValueError):
        npm_dist_tag.choose_dist_tag(version, latest)


def test_cli_prints_the_tag(capsys):
    assert npm_dist_tag.main(["--version", "4.3.1", "--latest", "4.4.0"]) == 0
    assert capsys.readouterr().out.strip() == "maintenance-4.3"
    assert npm_dist_tag.main(["--version", "4.3.0", "--latest", ""]) == 0
    assert capsys.readouterr().out.strip() == "latest"


def test_maintenance_tags_are_not_semver_ranges():
    # npm refuses a dist-tag that parses as a semver range.
    tag = npm_dist_tag.choose_dist_tag("4.3.5", "4.4.0")
    assert not tag[0].isdigit() and not tag.startswith(("v", "=", "<", ">", "~", "^"))
