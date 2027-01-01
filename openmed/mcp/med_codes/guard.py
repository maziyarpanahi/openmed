"""Input checks that keep patient text out of the med-codes server.

Codes must match their system's code pattern. Terms must be short, single-line
and free of structured identifiers: the deterministic safety sweep (the same
check the privacy gateway runs as its outbound tripwire) refuses any SSN,
email, phone number, date, record number, card number, address or URL it
finds. Refusals carry a stable code and value-free details only.

The sweep finds structured identifiers, not names. The caps on length and
word count, the single-line rule and the long-number rule keep pasted notes
out; the server never logs or echoes tool arguments either way.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

from .errors import MedCodesToolError

__all__ = [
    "CODE_PATTERNS",
    "MAX_TERM_CHARS",
    "MAX_TERM_WORDS",
    "check_code",
    "check_term",
]

MAX_TERM_CHARS = 120
MAX_TERM_WORDS = 12
_MAX_DIGIT_RUN = 5

CODE_PATTERNS: Mapping[str, re.Pattern[str]] = {
    "icd10cm": re.compile(r"[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?"),
    "icd10": re.compile(r"[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?"),
    "icd10cn": re.compile(r"[A-Z][0-9][0-9A-Z](?:\.[0-9A-Za-z]{1,8})?"),
    "hpo": re.compile(r"HP:[0-9]{7}"),
    "chpo": re.compile(r"CHPO:[0-9]{7}"),
    "openmed-indic-alias": re.compile(r"OM-[A-Z]{2}-[0-9]{4}"),
    "loinc": re.compile(r"(?:L[AGP])?[0-9]{1,8}-[0-9]"),
    "rxnorm": re.compile(r"[0-9]{1,8}"),
    "mesh": re.compile(r"[CDQ][0-9]{6,9}"),
    "cvx": re.compile(r"[0-9]{1,3}"),
}

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_DIGIT_RUN_RE = re.compile(rf"[0-9]{{{_MAX_DIGIT_RUN + 1},}}")


def check_code(system: str, code: str, *, argument: str = "code") -> str:
    """Return ``code`` unchanged if it matches ``system``'s code pattern.

    Args:
        system: Canonical system key.
        code: Normalized code.
        argument: Argument name for the refusal details.

    Returns:
        The code.

    Raises:
        MedCodesToolError: ``invalid_code_format`` if the code does not
            match, or the system has no known pattern.
    """

    pattern = CODE_PATTERNS.get(system)
    if pattern is None or pattern.fullmatch(code) is None:
        raise MedCodesToolError(
            "invalid_code_format", details={"argument": argument, "system": system}
        )
    return code


def check_term(term: str, *, argument: str = "term") -> str:
    """Return the stripped term if it is a short clinical term.

    Checks run cheapest first, so an over-length input is refused before the
    safety sweep or any lookup sees it.

    Args:
        term: Term as received.
        argument: Argument name for the refusal details.

    Returns:
        The term without surrounding whitespace.

    Raises:
        MedCodesToolError: ``input_too_long`` over the character or word
            cap; ``phi_input_refused`` for multi-line text, a long number or
            a structured identifier.
    """

    if len(term) > MAX_TERM_CHARS:
        raise MedCodesToolError(
            "input_too_long",
            details={"argument": argument, "limit": "characters"},
        )
    if any(unicodedata.category(char) == "Cc" for char in term):
        raise MedCodesToolError(
            "phi_input_refused",
            details={"argument": argument, "reason": "multi_line"},
        )
    stripped = term.strip()
    if len(_WORD_RE.findall(stripped)) > MAX_TERM_WORDS:
        raise MedCodesToolError(
            "input_too_long", details={"argument": argument, "limit": "words"}
        )
    if _DIGIT_RUN_RE.search(stripped):
        raise MedCodesToolError(
            "phi_input_refused",
            details={"argument": argument, "reason": "long_number"},
        )
    categories = _structured_identifiers(stripped)
    if categories:
        raise MedCodesToolError(
            "phi_input_refused",
            details={
                "argument": argument,
                "reason": "structured_identifier",
                "categories": categories,
            },
        )
    return stripped


def _structured_identifiers(term: str) -> list[str]:
    # Same call as openmed.service.privacy_gateway.safety_sweep_tripwire,
    # without importing the gateway module into the PHI-free server.
    from openmed.core.safety_sweep import safety_sweep

    return sorted(
        {str(getattr(span, "label", "identifier")) for span in safety_sweep(term, [])}
    )
