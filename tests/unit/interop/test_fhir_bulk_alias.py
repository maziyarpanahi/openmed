"""OpenMed 5.0 removed the legacy FHIR Bulk import path.

The 4.3 shim re-exported :mod:`openmed.interop.fhir.bulk` under a deprecated
module name. These tests pin its removal: the old module no longer imports,
the canonical module and the OpenMRS adapter import without any deprecation
warning, and nothing in the repository still points at the old path outside
the migration records that explain it.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
# Assembled so this file does not match its own scan.
LEGACY_MODULE = ".".join(("openmed", "interop", "fhir_bulk"))
LEGACY_FILE = "/".join(("openmed", "interop", "fhir_bulk.py"))
SCANNED_ROOTS = (
    "openmed",
    "tests",
    "examples",
    "docs",
    "scripts",
    "skills",
    "swift",
    "android",
    "js",
    "clients",
)
SCANNED_TOP_LEVEL = ("README.md", "AGENTS.md", "mkdocs.yml", "pyproject.toml")
SCANNED_SUFFIXES = {
    ".py",
    ".pyi",
    ".md",
    ".ipynb",
    ".json",
    ".toml",
    ".yml",
    ".yaml",
    ".txt",
    ".cfg",
    ".ini",
    ".sh",
}
SKIPPED_PARTS = {
    "node_modules",
    "__pycache__",
    ".build",
    "build",
    "dist",
    ".gradle",
}
# Migration records that must keep naming the removed path for upgraders,
# including the page for the codemod that rewrites it.
MIGRATION_RECORDS = {
    "docs/cli/migrate.md",
    "docs/migration.md",
    "docs/migration/4.2-to-4.3.md",
    "docs/migration/4.3-to-5.0.md",
    "docs/migration/5.0-removals.json",
    "docs/migration/5.0-removals.md",
}


def _scanned_files():
    for name in SCANNED_TOP_LEVEL:
        path = ROOT / name
        if path.is_file():
            yield path
    for root in SCANNED_ROOTS:
        base = ROOT / root
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if path.suffix not in SCANNED_SUFFIXES or not path.is_file():
                continue
            if SKIPPED_PARTS.intersection(path.relative_to(ROOT).parts):
                continue
            yield path


def test_legacy_module_no_longer_imports():
    sys.modules.pop(LEGACY_MODULE, None)

    with pytest.raises(ModuleNotFoundError) as raised:
        importlib.import_module(LEGACY_MODULE)

    assert raised.value.name == LEGACY_MODULE
    assert not (ROOT / LEGACY_FILE).exists()
    with pytest.raises(ImportError):
        exec(f"from {LEGACY_MODULE.rsplit('.', 1)[0]} import fhir_bulk", {})


def test_canonical_path_and_openmrs_import_without_warnings():
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error::DeprecationWarning",
            "-c",
            "import sys, openmed.interop.fhir.bulk, openmed.interop.openmrs; "
            f"assert {LEGACY_MODULE!r} not in sys.modules",
        ],
        check=True,
    )


def test_no_repository_file_references_the_legacy_module():
    offenders = []
    records = set()
    for path in _scanned_files():
        relative = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="ignore")
        if LEGACY_MODULE not in text and LEGACY_FILE not in text:
            continue
        if relative in MIGRATION_RECORDS:
            records.add(relative)
        else:
            offenders.append(relative)

    assert offenders == []
    # Positive control: the scan reaches the guide that explains the removal.
    assert "docs/migration/4.3-to-5.0.md" in records
    assert "docs/migration/5.0-removals.md" in records
