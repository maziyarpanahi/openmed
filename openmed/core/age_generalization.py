"""HIPAA Safe Harbor age generalization for free-text spans.

45 CFR 164.514(b)(2)(i)(C) treats an age as an identifier only when it is over
89, and allows those ages to be aggregated into one "90 or older" category.
This module applies that rule to a detected ``AGE`` span: ages 89 and below are
kept, ages 90 and above are rendered as the top band, and a span whose age
cannot be read with confidence is reported as unparseable so the caller can
fall back to a stronger action.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Final

#: First age that Safe Harbor requires to be aggregated.
AGE_TOP_THRESHOLD: Final = 90
#: Rendering of the aggregated "90 or older" category.
AGE_TOP_BAND: Final = "90+"
#: Largest value accepted as an age; larger numbers are not treated as ages.
AGE_MAX: Final = 150

AGE_OUTCOME_KEPT: Final = "kept"
AGE_OUTCOME_TOP_BAND: Final = "top_band"
AGE_OUTCOME_UNPARSEABLE: Final = "unparseable"

_NUMBER_RE: Final = re.compile(r"\d+")
#: English words that change the value of a digit next to them, as in
#: ``"one hundred and 3"`` or ``"9 decades"``.
_NUMBER_WORD_RE: Final = re.compile(r"ninety|hundred|decade|score", re.IGNORECASE)


@dataclass(frozen=True)
class AgeGeneralization:
    """Result of applying the Safe Harbor age rule to one span.

    Attributes:
        outcome: ``"kept"``, ``"top_band"``, or ``"unparseable"``.
        text: Replacement text for the span, or ``None`` when unparseable.
    """

    outcome: str
    text: str | None


def _is_numeric(char: str) -> bool:
    """Return whether ``char`` has a numeric value in any script."""
    return unicodedata.numeric(char, None) is not None


def generalize_age_span(
    text: str, *, before: str = "", after: str = ""
) -> AgeGeneralization:
    """Apply the Safe Harbor age rule to the surface text of an ``AGE`` span.

    The span must contain exactly one number in ``0..AGE_MAX``. Spans with no
    digits (``"ninety-three"``), several numbers (``"65-70"``, ``"2.5"``),
    another numeral or number word next to the digits (``"one hundred and
    3"``), or an implausible value are unparseable; the rule never guesses. A
    span that covers only part of a number (``"9"`` in ``"96-year-old"``) is
    unparseable too, because the visible digits are not the age.

    Args:
        text: Surface text of the detected span, such as ``"93-year-old"``.
        before: Document character directly before the span, if any.
        after: Document character directly after the span, if any.

    Returns:
        The outcome and the replacement text. Ages 89 and below return the
        span unchanged. Ages 90 and above replace only the number, so the
        surrounding token shape survives (``"93-year-old"`` becomes
        ``"90+-year-old"``).
    """

    matches = list(_NUMBER_RE.finditer(text))
    if len(matches) != 1:
        return AgeGeneralization(AGE_OUTCOME_UNPARSEABLE, None)
    match = matches[0]
    prefix, suffix = text[: match.start()], text[match.end() :]
    if any(_is_numeric(char) for char in prefix + suffix):
        return AgeGeneralization(AGE_OUTCOME_UNPARSEABLE, None)
    if _NUMBER_WORD_RE.search(text):
        return AgeGeneralization(AGE_OUTCOME_UNPARSEABLE, None)
    if (not prefix and before and _is_numeric(before)) or (
        not suffix and after and _is_numeric(after)
    ):
        return AgeGeneralization(AGE_OUTCOME_UNPARSEABLE, None)
    try:
        age = int(match.group())
    except ValueError:
        return AgeGeneralization(AGE_OUTCOME_UNPARSEABLE, None)
    if age > AGE_MAX:
        return AgeGeneralization(AGE_OUTCOME_UNPARSEABLE, None)
    if age < AGE_TOP_THRESHOLD:
        return AgeGeneralization(AGE_OUTCOME_KEPT, text)
    # Text that already carries the band (``"90+"``) must not gain a second
    # plus sign when it is de-identified again.
    band = AGE_TOP_BAND
    if (suffix or after).startswith("+"):
        band = band.removesuffix("+")
    return AgeGeneralization(AGE_OUTCOME_TOP_BAND, prefix + band + suffix)


__all__ = [
    "AGE_MAX",
    "AGE_OUTCOME_KEPT",
    "AGE_OUTCOME_TOP_BAND",
    "AGE_OUTCOME_UNPARSEABLE",
    "AGE_TOP_BAND",
    "AGE_TOP_THRESHOLD",
    "AgeGeneralization",
    "generalize_age_span",
]
