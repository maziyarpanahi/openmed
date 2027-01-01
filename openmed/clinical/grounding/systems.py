"""Canonical terminology system identifiers used by grounding outputs.

The table lives in :mod:`openmed.core.code_systems` so that modules which must
not import ``openmed.clinical`` can share it; this module re-exports it.
"""

from __future__ import annotations

from openmed.core.code_systems import (
    RESTRICTED_SYSTEMS,
    SYSTEM_ALIASES,
    SYSTEM_URIS,
    canonical_system,
    system_uri,
)

__all__ = [
    "RESTRICTED_SYSTEMS",
    "SYSTEM_ALIASES",
    "SYSTEM_URIS",
    "canonical_system",
    "system_uri",
]
