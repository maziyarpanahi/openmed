"""Regression tests for executable detection-normalization documentation."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

from openmed.core.text_normalize import (
    normalize_for_detection,
    normalize_unicode_with_offsets,
)

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "reference" / "detection-normalization.md"
MKDOCS = ROOT / "mkdocs.yml"
FENCED = re.compile(r"```(\w+)\n(.*?)\n```", re.DOTALL)


def _fenced_blocks() -> list[tuple[str, str]]:
    return [
        (m.group(1), m.group(2))
        for m in FENCED.finditer(PAGE.read_text(encoding="utf-8"))
    ]


def test_documented_examples_run_and_print_the_shown_output() -> None:
    blocks = _fenced_blocks()
    pairs: list[tuple[str, str]] = []
    index = 0
    while index < len(blocks):
        lang, code = blocks[index]
        assert lang == "python", (
            f"unexpected fenced block before python example: {lang}"
        )
        assert index + 1 < len(blocks), (
            "python example is missing its expected output block"
        )
        out_lang, expected = blocks[index + 1]
        assert out_lang == "text", (
            f"python example must be followed by a text output block, got {out_lang}"
        )
        pairs.append((code, expected))
        index += 2

    assert len(pairs) >= 3
    for code, expected in pairs:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exec(
                compile(code, "<detection-normalization.md>", "exec"),
                {"__name__": "__main__"},
            )
        assert stdout.getvalue().strip() == expected.strip()


def test_page_documents_opt_in_boundary_digit_sets_and_redaction_rule() -> None:
    content = PAGE.read_text(encoding="utf-8")
    assert "opt-in" in content
    assert "to_original_span" in content
    assert "before redacting" in content
    for zero in ("\u0660", "\u06f0", "\u0966", "\u09e6", "\u0e50", "\uff10", "\u0c66"):
        assert zero in content
    for link in (
        "../clinical/clinical-brief.md",
        "../structured/offset-properties.md",
        "../training/synthetic/offset-projection.md",
    ):
        assert (PAGE.parent / link).is_file(), f"broken related link: {link}"
    assert (
        "Detection Normalization and Offset Maps: reference/detection-normalization.md"
        in MKDOCS.read_text(encoding="utf-8")
    )


def test_examples_use_synthetic_text_only() -> None:
    content = PAGE.read_text(encoding="utf-8")
    for forbidden in ("C:/", "D:/", "/Users/", "api_key", "Bearer "):
        assert forbidden not in content


def test_offset_map_bounds_and_composition_have_negative_controls() -> None:
    normalized, offset_map = normalize_for_detection("prefix ﬁle suffix")
    start = normalized.index("file")
    assert offset_map.to_original_span(start, start + 4) == (7, 10)
    with pytest.raises(ValueError, match="span must satisfy"):
        offset_map.to_original_span(0, len(normalized) + 1)
    with pytest.raises(ValueError, match="span must satisfy"):
        offset_map.to_original_span(5, 2)

    composed, composed_map = normalize_unicode_with_offsets("before e\u0301 after")
    accent = composed.index("é")
    assert composed_map.to_original_span(accent, accent + 1) == (7, 9)
