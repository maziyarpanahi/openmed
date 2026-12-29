"""Checks that the re-identification guide keeps its sources and definitions."""

from __future__ import annotations

import re
from pathlib import Path

from openmed.risk import assess_population_risk

_GUIDE = Path(__file__).resolve().parents[3] / "docs" / "reidentification-risk.md"


def _section(heading: str) -> str:
    text = _GUIDE.read_text(encoding="utf-8")
    match = re.search(
        rf"^(#+) {re.escape(heading)}\n(.*?)(?=^#{{1,3}} |\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, f"missing section: {heading}"
    return match.group(2)


def test_every_reference_has_a_year_and_a_link() -> None:
    entries = re.findall(
        r"^- .*(?:\n  .*)*", _section("References"), flags=re.MULTILINE
    )

    assert entries
    for entry in entries:
        assert re.search(r"\b(?:19|20)\d{2}\.", entry), entry
        assert re.search(r"\]\(https://[^)]+\)", entry), entry


def test_thresholds_paragraph_names_its_source() -> None:
    thresholds = " ".join(_section("Thresholds").split())

    assert "sets no numeric threshold" in thresholds
    assert "Public Release of Clinical Information: guidance document" in thresholds
    assert "advisory" in thresholds


def test_documented_singleton_rate_matches_the_assessment() -> None:
    guide = " ".join(_GUIDE.read_text(encoding="utf-8").split())
    assessment = assess_population_risk(
        [{"age": 30}, {"age": 40}, {"age": 50}, {"age": 60}],
        [{"age": 30}, {"age": 40}, {"age": 40}],
        ("age",),
        target_k_map=2,
        max_delta_presence=0.5,
    )

    assert "`population_singleton_rate`: the fraction of sample analysis units" in guide
    # One singleton unit over all four units, including the two unmatched ones.
    assert assessment.unmatched_sample_unit_count == 2
    assert assessment.population_singleton_count == 1
    assert assessment.population_singleton_rate == 0.25
