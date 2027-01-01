"""Keep the planned benchmark rules discoverable with the public leaderboard."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
PATH = "evaluation/benchmark-rules.md"


@pytest.mark.parametrize(
    "heading",
    [
        "Equal scoring",
        "Ranking",
        "Guard against adaptive overfitting",
        "Corrections and appeals",
    ],
)
def test_benchmark_rules_explain_required_topics(heading: str) -> None:
    content = (ROOT / "docs" / PATH).read_text(encoding="utf-8")
    assert f"## {heading}" in content


def test_benchmark_rules_are_linked_from_leaderboard_and_navigation() -> None:
    leaderboard = (ROOT / "docs/eval/leaderboard.md").read_text(encoding="utf-8")
    assert "../evaluation/benchmark-rules.md" in leaderboard
    nav = yaml.load(
        (ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader
    )["nav"]

    def leaves(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            for item in value:
                yield from leaves(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from leaves(item)

    assert list(leaves(nav)).count(PATH) == 1
    publication = yaml.safe_load(
        (ROOT / "docs/brand/system/publication.yml").read_text(encoding="utf-8")
    )
    assert publication["classification"]["navigated"].count(PATH) == 1
