"""PHI-free MCP server for medical code lookup, validation and hierarchy.

``openmed-med-codes`` answers questions about code systems: what a code means,
whether it is valid or billable, its ancestors and children, how it maps
across systems, and which codes match a short term. It takes codes and short
terms only, never patient text, so it is the OpenMed MCP server to install in
hosted agents. The PHI-capable ``openmed-mcp`` server stays local.

Vocabularies come only from release files the operator supplies and the CC0
crosswalks OpenMed bundles; restricted-license systems are refused. Every tool
is declared ``phi_free``, read-only and closed-world.

Install with: ``pip install "openmed[mcp]"``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "MED_CODES_REGISTRY",
    "PHI_FREE",
    "MedCodesToolSpec",
    "MedCodesVocabularies",
    "create_med_codes_server",
    "load_code_table",
    "load_vocabularies",
    "main",
]

_EXPORTS = {
    "MED_CODES_REGISTRY": ".tools",
    "PHI_FREE": ".tools",
    "MedCodesToolSpec": ".tools",
    "MedCodesVocabularies": ".vocabularies",
    "load_code_table": ".vocabularies",
    "load_vocabularies": ".vocabularies",
    "create_med_codes_server": ".server",
    "main": ".server",
}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module, __name__), name)
