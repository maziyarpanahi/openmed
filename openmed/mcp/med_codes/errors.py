"""Stable, value-free error codes for the med-codes server."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from openmed.core.errors import InputError

__all__ = ["MED_CODES_ERROR_CODES", "MedCodesToolError"]

MED_CODES_ERROR_CODES: Mapping[str, str] = {
    "invalid_arguments": "The tool arguments do not match the tool's input schema.",
    "unknown_tool": "The tool is not offered by this server.",
    "unknown_system": "The code system is not supported by this server.",
    "vocabulary_unavailable": "No release of this code system is loaded.",
    "invalid_code_format": "The code does not match the code system's format.",
    "input_too_long": "The term is longer than this server accepts.",
    "phi_input_refused": (
        "The input looks like patient text or an identifier. Send a code or a "
        "short clinical term only."
    ),
    "internal_error": "The tool could not complete the request.",
}


class MedCodesToolError(InputError):
    """A med-codes tool call was refused with a stable, value-free code.

    Args:
        code: One of :data:`MED_CODES_ERROR_CODES`.
        details: Optional value-free context such as an argument name, a
            limit or identifier categories. Never argument values.
    """

    def __init__(self, code: str, *, details: Mapping[str, Any] | None = None):
        super().__init__(MED_CODES_ERROR_CODES[code], code=code, details=details)
