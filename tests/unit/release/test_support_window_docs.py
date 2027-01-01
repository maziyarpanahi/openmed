"""Keep the release channels and security support windows consistent."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
WINDOWS = {"4.3": "February 2028", "6.2": "June 2028"}


def _lts_rows(text: str) -> dict[str, str]:
    rows = {}
    for line in text.splitlines():
        match = re.match(r"^\| (\d+\.\d+) LTS(?: \(planned\))? \|", line)
        if not match:
            continue
        version = match[1]
        dates = re.findall(
            r"\b(?:January|February|March|April|May|June|July|August|"
            r"September|October|November|December) \d{4}\b",
            line,
        )
        assert len(dates) == 1, f"LTS {version} must name one support end date"
        assert version not in rows, f"Duplicate LTS row for {version}"
        rows[version] = dates[0]
    return rows


@pytest.mark.parametrize(
    "relative_path",
    ["docs/release/semver-and-channels.md", "SECURITY.md"],
)
def test_support_windows_match_roadmap(relative_path: str) -> None:
    text = (ROOT / relative_path).read_text(encoding="utf-8")
    assert _lts_rows(text) == WINDOWS
    assert "| 6.2 LTS (planned) |" in text
    assert "`release/v6.2`" in text
    assert "Python 3.11 users remain on" in text


def test_dropped_window_is_detected() -> None:
    text = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    incomplete = "\n".join(
        line for line in text.splitlines() if not line.startswith("| 6.2 LTS ")
    )
    assert _lts_rows(incomplete) != WINDOWS
