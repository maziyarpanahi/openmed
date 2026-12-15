"""Conformance checks for the pure-Python UAX #29 grapheme segmenter.

Validates ``openmed.core.decoding.iter_grapheme_clusters`` against a vendored
subset of Unicode 16.0.0 ``GraphemeBreakTest.txt`` (see
``tests/fixtures/unicode/grapheme_break_subset.txt`` and the accompanying
Unicode license in ``tests/fixtures/unicode/LICENSE``).

Known intended deviations from UAX #29:
- Rule GB999 (Ideographic Description Sequences, ``U+2FF0``–``U+2FFF``):
  ``_ideographic_description_internal_boundaries`` intentionally keeps a
  well-formed IDS tree together as a single cluster rather than splitting on
  each operator/ideograph under GB999.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from openmed.core.decoding import iter_grapheme_clusters

_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "unicode"
_SUBSET_PATH = _FIXTURE_DIR / "grapheme_break_subset.txt"
_LICENSE_PATH = _FIXTURE_DIR / "LICENSE"


def _parse_grapheme_break_cases(path: Path) -> list[tuple[int, str, list[int], str]]:
    cases: list[tuple[int, str, list[int], str]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        data, _, comment = stripped.partition("#")
        chars: list[str] = []
        boundaries: list[int] = []
        pos = 0
        for token in data.split():
            if token == "÷":
                boundaries.append(pos)
            elif token == "×":
                continue
            else:
                chars.append(chr(int(token, 16)))
                pos += 1
        cases.append((line_no, "".join(chars), boundaries, comment.strip()))
    return cases


_CONFORMANCE_CASES = _parse_grapheme_break_cases(_SUBSET_PATH)


def test_unicode_fixture_includes_version_and_license() -> None:
    header = _SUBSET_PATH.read_text(encoding="utf-8")
    assert "GraphemeBreakTest-16.0.0.txt" in header
    license_text = _LICENSE_PATH.read_text(encoding="utf-8")
    assert "UNICODE" in license_text
    assert len(_CONFORMANCE_CASES) >= 200


@pytest.mark.parametrize(
    ("line_no", "text", "expected_boundaries", "comment"),
    _CONFORMANCE_CASES,
    ids=[f"line-{case[0]}" for case in _CONFORMANCE_CASES],
)
def test_grapheme_break_subset_conformance(
    line_no: int,
    text: str,
    expected_boundaries: list[int],
    comment: str,
) -> None:
    actual = [0, *(end for _, end in iter_grapheme_clusters(text))]
    assert actual == expected_boundaries, f"Line {line_no}: {comment}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Intentional deviation from UAX #29 GB999: OpenMed keeps Ideographic "
        "Description Sequences (U+2FF0..U+2FFF) atomic in "
        "_ideographic_description_internal_boundaries."
    ),
)
def test_ideographic_description_sequence_uax29_gb999_deviation() -> None:
    # Standard UAX #29 breaks between IDC U+2FF0 and operands under GB999 -> [0, 1, 2, 3].
    text = "\u2ff0\u65e5\u6708"
    actual = [0, *(end for _, end in iter_grapheme_clusters(text))]
    assert actual == [0, 1, 2, 3]
