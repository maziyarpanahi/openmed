"""Tests that package export lists only name attributes that exist."""

from __future__ import annotations

import importlib

import pytest

PACKAGES = ("openmed.eval", "openmed.clinical.grounding")


@pytest.mark.parametrize("package", PACKAGES)
def test_every_exported_name_resolves(package: str) -> None:
    module = importlib.import_module(package)

    missing = [name for name in module.__all__ if not hasattr(module, name)]

    assert missing == []


@pytest.mark.parametrize("package", PACKAGES)
def test_star_import_succeeds(package: str) -> None:
    namespace: dict[str, object] = {}

    exec(f"from {package} import *", namespace)  # noqa: S102

    module = importlib.import_module(package)
    assert set(module.__all__) <= set(namespace)


@pytest.mark.parametrize("package", PACKAGES)
def test_export_list_has_no_duplicates(package: str) -> None:
    module = importlib.import_module(package)

    assert len(module.__all__) == len(set(module.__all__))


def test_previously_missing_names_are_the_defining_objects() -> None:
    import openmed.eval as evaluation
    from openmed.clinical import grounding
    from openmed.clinical.grounding.loaders import icd10cm_loader
    from openmed.eval import coverage

    assert evaluation.naamapadam_language_coverage is (
        coverage.naamapadam_language_coverage
    )
    assert grounding.Icd10cmCode is icd10cm_loader.Icd10cmCode
