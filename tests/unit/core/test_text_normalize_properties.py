"""Property tests for the NFKC offset map in ``text_normalize``."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openmed.core.text_normalize import normalize_unicode_with_offsets

pytestmark = pytest.mark.fuzz

_ALPHABET = st.sampled_from(
    [
        "a",
        "e",
        "x",
        " ",
        "̀",  # combining grave, class 230
        "́",  # combining acute, class 230
        "̧",  # combining cedilla, class 202
        "̣",  # combining dot below, class 220
        "ﬁ",  # fi ligature
        "Ａ",  # fullwidth A
        "١",  # Arabic-Indic digit one
        "ᄀ",  # Hangul choseong kiyeok
        "ᅡ",  # Hangul jungseong a
        "ᆨ",  # Hangul jongseong kiyeok
        "가",  # precomposed Hangul syllable
    ]
)
_TEXTS = st.lists(_ALPHABET, max_size=12).map("".join)


def _codepoints(text: str) -> str:
    return " ".join(f"U+{ord(char):04X}" for char in text)


@settings(max_examples=400, deadline=None, derandomize=True)
@given(_TEXTS)
def test_offset_map_spans_stay_inside_source_and_cover_all_of_it(text):
    normalized, offset_map = normalize_unicode_with_offsets(text)
    context = _codepoints(text)

    assert len(offset_map) == len(normalized), context
    previous_start = 0
    for start, end in offset_map.source_spans:
        assert 0 <= start <= end <= len(text), context
        assert start >= previous_start, context
        previous_start = start

    if normalized:
        assert offset_map.to_original_span(0, len(normalized)) == (0, len(text)), (
            context
        )

    # Every source code point must be inside the span of some output code point
    covered = set()
    for start, end in offset_map.source_spans:
        covered.update(range(start, end))
    assert covered == set(range(len(text))), context


# Inputs found with canonical reordering of combining marks: the map used to
# attach an empty span to the first output and drop the cedilla from the
# composed ȩ.
@pytest.mark.parametrize(
    ("text", "expected_spans"),
    [
        ("̧̀", ((0, 2), (0, 2))),
        ("ȩ́x", ((0, 3), (0, 3), (3, 4))),
        # Leading mark with no starter before it: it is its own run and must
        # not shift the runs that follow (review of #5938).
        ("\u0301a", ((0, 1), (1, 2))),
        ("\u0301\u0301a", ((0, 1), (1, 2), (2, 3))),
        # Canonical decomposition grows the run (U+0344 -> U+0308 U+0301):
        # later runs must stay aligned after the expansion.
        ("\u0344a", ((0, 1), (0, 1), (1, 2))),
        # Leading orphan mark followed by a Hangul jamo pair that composes.
        ("\u0301\u1100\u1161", ((0, 1), (1, 3))),
    ],
)
def test_offset_map_covers_reordered_combining_marks(text, expected_spans):
    normalized, offset_map = normalize_unicode_with_offsets(text)

    assert offset_map.source_spans == expected_spans
    assert offset_map.to_original_span(0, len(normalized)) == (0, len(text))


# No code point normalizes to nothing under NFC/NFKC, so a run cannot shrink to
# empty; this sweeps single marks and orphan-mark prefixes to keep the
# per-run cursor aligned if that ever changes.
@pytest.mark.parametrize("form", ["NFC", "NFKC"])
def test_offset_map_stays_aligned_for_leading_and_shrinking_marks(form):
    import unicodedata

    marks = [chr(cp) for cp in range(0x300, 0x370)] + ["\u0f73", "\u0f75", "\u0f81"]
    for mark in marks:
        for text in (mark, mark + "a", mark + "a" + mark, "a" + mark + "\u1100\u1161"):
            normalized, offset_map = normalize_unicode_with_offsets(text, form=form)
            assert normalized == unicodedata.normalize(form, text)
            assert len(offset_map.source_spans) == len(normalized)
            assert offset_map.to_original_span(0, len(normalized)) == (0, len(text))
