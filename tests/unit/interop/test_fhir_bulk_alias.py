"""Check both import paths from a fresh module cache."""

import os
import subprocess
import sys


def test_legacy_module_import_warns_once_and_preserves_exports():
    script = """
import importlib
import warnings
from openmed.interop.fhir import bulk
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", DeprecationWarning)
    legacy = importlib.import_module("openmed.interop.fhir_bulk")
    assert importlib.import_module("openmed.interop.fhir_bulk") is legacy
    for name in legacy.__all__:
        assert getattr(legacy, name) is getattr(bulk, name)
assert len(caught) == 1 and caught[0].category is DeprecationWarning
assert "openmed.interop.fhir.bulk" in str(caught[0].message)
"""
    subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", script], check=True
    )


def test_canonical_path_and_openmrs_import_without_alias():
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error::DeprecationWarning",
            "-c",
            "import sys, openmed.interop.fhir.bulk, openmed.interop.openmrs; "
            "assert 'openmed.interop.fhir_bulk' not in sys.modules",
        ],
        check=True,
    )


def test_legacy_import_warning_names_the_importer_under_default_filters():
    env = {key: value for key, value in os.environ.items() if key != "PYTHONWARNINGS"}
    completed = subprocess.run(
        [sys.executable, "-c", "import openmed.interop.fhir_bulk"],
        capture_output=True,
        check=True,
        env=env,
        text=True,
    )
    assert "<string>:1: DeprecationWarning" in completed.stderr
    assert "openmed.interop.fhir.bulk" in completed.stderr
