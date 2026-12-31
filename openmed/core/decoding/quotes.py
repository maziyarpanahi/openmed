"""Resolve model-quoted evidence text to exact source offsets.

Generative models copy evidence text rather than computing offsets. This
module finds a copied quote in the exact, unnormalized source and returns
half-open Unicode scalar offsets into that source, following
``OFFSET_CONTRACT.md``: a span that would start or end inside an extended
grapheme cluster is expanded outward to whole clusters.

Matching is exact first and then under Unicode NFC normalization only; it is
never fuzzy, case-insensitive or whitespace-tolerant. When a quote occurs more
than once, an optional position hint picks the occurrence whose start is
nearest to it; without a hint, or when two occurrences are equally near, the
result is the fixed code ``ambiguous``. A quote that does not occur is
``not_found``. Results never carry the quote or the source text.

The module is standard-library only and has no I/O.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from typing import Final, Literal

from .spans import iter_grapheme_cluster_spans, snap_span_to_grapheme_boundaries

__all__ = [
    "QUOTE_AMBIGUOUS",
    "QUOTE_NOT_FOUND",
    "QuoteResolutionCode",
    "resolve_quote_span",
]

QUOTE_AMBIGUOUS: Final = "ambiguous"
QUOTE_NOT_FOUND: Final = "not_found"

QuoteResolutionCode = Literal["ambiguous", "not_found"]


def resolve_quote_span(
    source: str,
    quote: str,
    *,
    hint: int | None = None,
    exclude: Iterable[tuple[int, int]] = (),
) -> tuple[int, int] | QuoteResolutionCode:
    """Return the source offsets of one copied quote, or a fixed code.

    Args:
        source: Exact, unnormalized source text.
        quote: Text the model copied from ``source``.
        hint: Optional Unicode scalar offset used only to break ties between
            several occurrences: the occurrence whose start is nearest wins.
        exclude: Half-open ranges already claimed by earlier quotes; an
            occurrence overlapping any of them is ignored.

    Returns:
        ``(start, end)`` offsets into ``source`` snapped outward to grapheme
        boundaries, ``"ambiguous"`` when several occurrences remain and the
        hint does not pick exactly one, or ``"not_found"``.

    Raises:
        TypeError: ``source`` or ``quote`` is not a string, or ``hint`` is not
            an integer. Messages never include input text.
    """

    if type(source) is not str or type(quote) is not str:
        raise TypeError("source and quote must be strings")
    if hint is not None and (type(hint) is not int or hint < 0):
        raise TypeError("hint must be a non-negative integer")
    claimed = tuple(_ranges(exclude))
    if not quote or not quote.strip() or not source:
        return QUOTE_NOT_FOUND
    candidates = _exact_candidates(source, quote, claimed)
    if not candidates:
        candidates = _normalized_candidates(source, quote, claimed)
    if not candidates:
        return QUOTE_NOT_FOUND
    if len(candidates) == 1:
        return candidates[0]
    if hint is None:
        return QUOTE_AMBIGUOUS
    ranked = sorted(candidates, key=lambda span: abs(span[0] - hint))
    if abs(ranked[0][0] - hint) == abs(ranked[1][0] - hint):
        return QUOTE_AMBIGUOUS
    return ranked[0]


def _ranges(exclude: Iterable[tuple[int, int]]) -> Iterable[tuple[int, int]]:
    for item in exclude:
        if (
            not isinstance(item, (tuple, list, range))
            or len(item) != 2
            or type(item[0]) is not int
            or type(item[1]) is not int
        ):
            raise TypeError("exclude must hold (start, end) integer pairs")
        yield item[0], item[1]


def _overlaps(start: int, end: int, claimed: tuple[tuple[int, int], ...]) -> bool:
    return any(start < stop and begin < end for begin, stop in claimed)


def _exact_candidates(
    source: str, quote: str, claimed: tuple[tuple[int, int], ...]
) -> list[tuple[int, int]]:
    found: dict[tuple[int, int], None] = {}
    cursor = source.find(quote)
    while cursor >= 0:
        span = snap_span_to_grapheme_boundaries(cursor, cursor + len(quote), source)
        if not _overlaps(*span, claimed):
            found.setdefault(span, None)
        cursor = source.find(quote, cursor + 1)
    return list(found)


def _normalized_candidates(
    source: str, quote: str, claimed: tuple[tuple[int, int], ...]
) -> list[tuple[int, int]]:
    target = unicodedata.normalize("NFC", quote)
    if not target:
        return []
    # Normalize cluster by cluster so every normalized offset maps back to the
    # whole cluster that produced it. Composition never crosses an extended
    # grapheme cluster boundary in practice; if it ever does, the per-cluster
    # text differs from the whole-text NFC form and the stage declines.
    pieces: list[str] = []
    origins: list[tuple[int, int]] = []
    for start, end in iter_grapheme_cluster_spans(source):
        piece = unicodedata.normalize("NFC", source[start:end])
        pieces.append(piece)
        origins.extend([(start, end)] * len(piece))
    normalized = "".join(pieces)
    if normalized != unicodedata.normalize("NFC", source):
        return []
    found: dict[tuple[int, int], None] = {}
    cursor = normalized.find(target)
    while cursor >= 0:
        span = (origins[cursor][0], origins[cursor + len(target) - 1][1])
        if not _overlaps(*span, claimed):
            found.setdefault(span, None)
        cursor = normalized.find(target, cursor + 1)
    return list(found)
