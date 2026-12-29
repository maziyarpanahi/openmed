"""Regression tests ensuring __all__ exports resolve on package modules."""

from __future__ import annotations

import importlib


def test_eval_and_grounding_all_exports_exist() -> None:
    for module_name in ("openmed.eval", "openmed.clinical.grounding"):
        mod = importlib.import_module(module_name)
        missing = [name for name in mod.__all__ if not hasattr(mod, name)]
        assert not missing, f"{module_name}.__all__ has missing exports: {missing}"
