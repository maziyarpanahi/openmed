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
    ],
)
def test_offset_map_covers_reordered_combining_marks(text, expected_spans):
    normalized, offset_map = normalize_unicode_with_offsets(text)

    assert offset_map.source_spans == expected_spans
    assert offset_map.to_original_span(0, len(normalized)) == (0, len(text))
