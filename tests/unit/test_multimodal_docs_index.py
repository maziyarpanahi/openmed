"""Regression tests for the multimodal overview page links."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MULTIMODAL = ROOT / "docs" / "multimodal"
INDEX = MULTIMODAL / "index.md"
MARKDOWN_LINK = re.compile(r"\]\((?P<target>[^)\s#]+\.md)(?:#[^)\s]*)?\)")


def _linked_pages() -> set[Path]:
    content = INDEX.read_text(encoding="utf-8")
    return {
        (MULTIMODAL / match.group("target")).resolve()
        for match in MARKDOWN_LINK.finditer(content)
    }


def test_every_multimodal_page_is_linked_from_index() -> None:
    linked = _linked_pages()
    pages = {
        path.resolve() for path in MULTIMODAL.glob("*.md") if path.name != "index.md"
    }

    unlinked = sorted(path.name for path in pages - linked)
    assert not unlinked, f"Pages missing from docs/multimodal/index.md: {unlinked}"


def test_every_index_link_points_to_an_existing_page() -> None:
    linked = _linked_pages()

    assert linked
    missing = sorted(
        path.relative_to(ROOT).as_posix() for path in linked if not path.is_file()
    )
    assert not missing, f"docs/multimodal/index.md links missing pages: {missing}"


def test_body_signals_section_states_review_only_outputs() -> None:
    content = INDEX.read_text(encoding="utf-8")
    section = content.split("## Body signals", 1)[1].split("\n## ", 1)[0]

    assert "non-diagnostic" in section
    assert "review only" in section
