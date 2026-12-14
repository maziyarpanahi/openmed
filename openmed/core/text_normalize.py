"""Small, opt-in text normalizers for deterministic PII detection.

Detection patterns in the language packs intentionally remain ASCII-oriented
by default.  Callers that want native digit support can normalize their input
with :func:`normalize_for_detection`, run the existing patterns on the
returned text, and project each match back through its offset map.

The map is expressed in Python code-point offsets, matching the offsets used
by the rest of the core package.  NFKC can expand one source character into
several output characters (for example, ``ﬁ`` becomes ``fi``), so each output
character keeps both its source index and its source span.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

_DIGIT_TRANSLATION = str.maketrans(
    {
        **{
            chr(base + digit): str(digit)
            for base in (
                0x0660,  # Arabic-Indic
                0x06F0,  # Eastern Arabic-Indic (Persian)
                0x0966,  # Devanagari
                0x09E6,  # Bengali
                0x0E50,  # Thai
                0xFF10,  # Fullwidth
                0x0C66,  # Telugu
            )
            for digit in range(10)
        }
    }
)


@dataclass(frozen=True)
class OffsetMap(Sequence[int]):
    """Map normalized code points back to source code-point offsets.

    ``offset_map[index]`` is the source index that produced the normalized
    code point at ``index``.  Expanded or composed output can cover multiple
    source code points; :meth:`to_original_span` uses the retained source
    spans to project a complete normalized span without losing those offsets.

    The class deliberately behaves like a read-only sequence of integers so a
    caller can use the simple index-map form while still getting an exact span
    helper for length-changing normalization.
    """

    indices: tuple[int, ...]
    source_spans: tuple[tuple[int, int], ...]
    original_length: int

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.source_spans):
            raise ValueError("indices and source_spans must have equal lengths")
        if self.original_length < 0:
            raise ValueError("original_length must be non-negative")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        return self.indices[index]

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, OffsetMap):
            return (
                self.indices == other.indices
                and self.source_spans == other.source_spans
                and self.original_length == other.original_length
            )
        if isinstance(other, Sequence):
            return self.indices == tuple(other)
        return NotImplemented

    def to_original_span(self, start: int, end: int) -> tuple[int, int]:
        """Translate a normalized half-open span to source offsets.

        Args:
            start: Inclusive normalized code-point offset.
            end: Exclusive normalized code-point offset.

        Returns:
            The smallest source half-open span covering the normalized span.

        Raises:
            ValueError: If the span is outside the normalized text or reversed.
        """

        if not (0 <= start <= end <= len(self)):
            raise ValueError("span must satisfy 0 <= start <= end <= normalized length")
        if start == end:
            if start < len(self.source_spans):
                anchor = self.source_spans[start][0]
            elif self.source_spans:
                anchor = self.source_spans[-1][1]
            else:
                anchor = self.original_length
            return anchor, anchor

        spans = self.source_spans[start:end]
        return min(span[0] for span in spans), max(span[1] for span in spans)

    # These aliases make the map convenient for callers that use the naming
    # conventions of the other offset-aware normalization helpers.
    map_span = to_original_span
    normalized_span_to_original_offsets = to_original_span


def _require_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return text


def normalize_digits(text: str) -> str:
    """Fold supported native decimal digits to ASCII.

    Arabic-Indic, Persian/Eastern Arabic-Indic, Devanagari, Telugu, Bengali,
    Thai, and fullwidth decimal digits are mapped one code point at a time.
    Letters, punctuation, whitespace, and digits from other scripts are left
    unchanged.  The operation is length-preserving.

    Args:
        text: Text that may contain supported native decimal digits.

    Returns:
        ``text`` with the supported digits rendered as ``0`` through ``9``.
    """

    return _require_text(text).translate(_DIGIT_TRANSLATION)


def normalize_unicode(text: str, form: str = "NFKC") -> str:
    """Apply a Unicode normalization form to ``text``.

    ``NFKC`` is the default because it folds compatibility forms such as
    fullwidth Latin characters and ligatures.  This function does not fold
    native decimal digits that are not affected by the selected Unicode form;
    use :func:`normalize_digits` or :func:`normalize_for_detection` for that
    opt-in detection behavior.
    """

    return unicodedata.normalize(form, _require_text(text))


def _normalization_groups(text: str, form: str) -> list[tuple[int, int, str]]:
    """Split ``text`` into runs that normalize independently of each other.

    Each run starts at a starter (combining class 0) and keeps the combining
    marks that follow it.  Two neighbouring runs are merged when normalizing
    them together differs from normalizing them apart, which covers Hangul
    jamo and starter-starter compositions.  Returns ``(start, end,
    normalized_run)`` triples that tile ``text``.
    """

    starts = [0]
    for index in range(1, len(text)):
        first = unicodedata.normalize("NFKD", text[index])[:1]
        if first and not unicodedata.combining(first):
            starts.append(index)
    starts.append(len(text))

    groups: list[tuple[int, int, str]] = []
    for start, end in zip(starts, starts[1:]):
        if start == end:
            continue
        piece = text[start:end]
        if groups:
            group_start, _group_end, group_normalized = groups[-1]
            joined = unicodedata.normalize(form, text[group_start:end])
            if joined != group_normalized + unicodedata.normalize(form, piece):
                groups[-1] = (group_start, end, joined)
                continue
        groups.append((start, end, unicodedata.normalize(form, piece)))
    return groups


def _normalization_map(
    text: str,
    normalized: str,
    per_character_text: str,
    per_character_spans: Sequence[tuple[int, int]],
    form: str,
) -> OffsetMap:
    """Build the offset map for ``normalized`` from ``text``.

    Per-code-point normalization is exact for the common compatibility and
    width folds.  Canonical reordering and composition combine several source
    code points, so the uncommon case is resolved per independent run (see
    :func:`_normalization_groups`): a run whose output differs from its
    per-code-point output maps every output code point to the whole run, the
    only safe mapping once marks have been reordered or composed.
    """

    if per_character_text == normalized:
        spans = tuple(per_character_spans)
        return OffsetMap(
            indices=tuple(start for start, _end in spans),
            source_spans=spans,
            original_length=len(text),
        )

    output_spans: list[tuple[int, int]] = []
    cursor = 0
    for start, end, group_normalized in _normalization_groups(text, form):
        per_character_length = sum(
            len(unicodedata.normalize(form, character)) for character in text[start:end]
        )
        per_character_group = per_character_text[cursor : cursor + per_character_length]
        if per_character_group == group_normalized:
            output_spans.extend(
                per_character_spans[cursor : cursor + per_character_length]
            )
        else:
            output_spans.extend([(start, end)] * len(group_normalized))
        cursor += per_character_length

    if len(output_spans) != len(normalized):
        raise RuntimeError("failed to build Unicode normalization offset map")

    return OffsetMap(
        indices=tuple(start for start, _end in output_spans),
        source_spans=tuple(output_spans),
        original_length=len(text),
    )


def normalize_unicode_with_offsets(
    text: str,
    form: str = "NFKC",
) -> tuple[str, OffsetMap]:
    """Normalize Unicode and retain a source map for every output code point.

    The returned map uses source character offsets, not UTF-8 byte offsets.
    For a one-to-many expansion, every output index points to the source
    character that expanded.  For a many-to-one composition, the map's
    :meth:`OffsetMap.to_original_span` method covers all source characters.
    """

    text = _require_text(text)
    normalized = normalize_unicode(text, form=form)

    per_character_parts: list[str] = []
    per_character_spans: list[tuple[int, int]] = []
    for index, character in enumerate(text):
        normalized_character = unicodedata.normalize(form, character)
        per_character_parts.append(normalized_character)
        per_character_spans.extend((index, index + 1) for _ in normalized_character)

    return normalized, _normalization_map(
        text,
        normalized,
        "".join(per_character_parts),
        per_character_spans,
        form,
    )


def normalize_for_detection(
    text: str,
    *,
    form: str = "NFKC",
) -> tuple[str, OffsetMap]:
    """Return normalized detection text and a map back to the original text.

    This is the opt-in boundary for ASCII-oriented language-pack patterns:
    callers can pass the returned text to an existing detector and use
    ``offset_map.to_original_span(start, end)`` for every match.  Digit folding
    is length-preserving, so the Unicode map remains valid after that final
    stage.
    """

    normalized, offset_map = normalize_unicode_with_offsets(text, form=form)
    return normalize_digits(normalized), offset_map


__all__ = [
    "OffsetMap",
    "normalize_digits",
    "normalize_for_detection",
    "normalize_unicode",
    "normalize_unicode_with_offsets",
]
