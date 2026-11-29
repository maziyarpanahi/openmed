"""Contract tests for the experimental ``openmed[federated]`` install extra.

The extra is a packaging surface only: it must stay small and permissively
licensed, must never pull in a training framework, Flower or a DP training
library, and ``openmed doctor`` must report whether it is importable. These
tests read checked-in metadata and monkeypatch imports, so they stay offline
and do not depend on the versions currently pinned in ``uv.lock``.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

from openmed.core import doctor

ROOT = Path(__file__).resolve().parents[3]
PYPROJECT = ROOT / "pyproject.toml"
LOCKFILE = ROOT / "uv.lock"
TROUBLESHOOTING = ROOT / "docs" / "troubleshooting.md"
INVENTORY_SCRIPT = ROOT / "scripts" / "licenses" / "inventory.py"

# Heavy runtimes the federated extra must never install on its own.
FORBIDDEN_DISTRIBUTIONS = frozenset(
    {"flwr", "opacus", "tensorflow", "torch", "transformers"}
)


def _name(requirement: str) -> str:
    return re.split(r"[<>=!~;\s\[]", requirement, maxsplit=1)[0].lower()


def _federated_requirements() -> list[str]:
    with PYPROJECT.open("rb") as handle:
        extras = tomllib.load(handle)["project"]["optional-dependencies"]
    return list(extras["federated"])


def _load_inventory_module():
    spec = importlib.util.spec_from_file_location(
        "federated_extra_license_inventory", INVENTORY_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _diagnostics_with(monkeypatch, *, cryptography_available: bool) -> dict:
    real_import = importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == "cryptography":
            if cryptography_available:
                return object()
            raise ImportError("synthetic missing optional dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(doctor.importlib, "import_module", fake_import)
    checks = doctor.run_diagnostics()
    return {check["name"]: check for check in checks}


def test_federated_extra_is_declared_with_cryptography_only_runtime() -> None:
    names = {_name(requirement) for requirement in _federated_requirements()}

    assert "cryptography" in names
    assert not names & FORBIDDEN_DISTRIBUTIONS


def test_federated_extra_distributions_have_permissive_reviewed_licenses() -> None:
    inventory = _load_inventory_module()
    reviewed = {
        entry.name: entry for entry in inventory.parse_inventory()
    }  # normalized distribution names

    for requirement in _federated_requirements():
        name = inventory.normalize_name(inventory.dependency_name(requirement))
        assert name in reviewed, name
        entry = reviewed[name]
        assert (
            inventory.classify_license(entry.license_expression)
            == inventory.LicenseClass.PERMISSIVE
        ), name
        assert "federated" in entry.scope, name


def test_lockfile_records_the_federated_extra_resolution() -> None:
    with LOCKFILE.open("rb") as handle:
        lock = tomllib.load(handle)
    project = next(
        package
        for package in lock["package"]
        if package["name"] == "openmed" and "source" in package
    )

    assert "federated" in project["metadata"]["provides-extras"]
    locked = {entry["name"] for entry in project["optional-dependencies"]["federated"]}
    assert locked == {_name(requirement) for requirement in _federated_requirements()}
    assert not locked & FORBIDDEN_DISTRIBUTIONS


def test_doctor_lists_the_federated_extra_by_its_import_name() -> None:
    assert doctor.OPTIONAL_EXTRAS["federated"] == "cryptography"


def test_doctor_warns_with_an_experimental_hint_when_cryptography_is_missing(
    monkeypatch,
) -> None:
    federated = _diagnostics_with(monkeypatch, cryptography_available=False)[
        "federated"
    ]

    assert federated["status"] == "WARN"
    assert federated["details"] == "cryptography not installed"
    assert "Install with:" in federated["hint"]
    assert "openmed[federated]" in federated["hint"]
    assert "experimental" in federated["hint"]
    assert "synthetic missing optional dependency" not in json.dumps(federated)


def test_doctor_passes_without_a_hint_when_cryptography_imports(monkeypatch) -> None:
    federated = _diagnostics_with(monkeypatch, cryptography_available=True)["federated"]

    assert federated == {"name": "federated", "status": "PASS", "details": "installed"}


@pytest.mark.parametrize("failure", [OSError, RuntimeError])
def test_doctor_reports_broken_cryptography_without_echoing_the_error(
    monkeypatch, failure
) -> None:
    real_import = importlib.import_module

    def broken(name, *args, **kwargs):
        if name == "cryptography":
            raise failure("SYNTHETIC_PRIVATE_IMPORT_DETAIL")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(doctor.importlib, "import_module", broken)
    checks: list[dict] = []
    doctor._check_optional_dependencies(checks)
    federated = next(check for check in checks if check["name"] == "federated")

    assert federated["status"] == "WARN"
    assert federated["details"] == f"cryptography import failed ({failure.__name__})"
    assert "SYNTHETIC_PRIVATE" not in json.dumps(checks)


def test_troubleshooting_guide_documents_the_federated_install_lines() -> None:
    guide = TROUBLESHOOTING.read_text(encoding="utf-8")
    normalized = re.sub(r"\s+", " ", guide)

    assert '| `federated` | `pip install "openmed[federated]"` |' in guide
    assert 'pip install "openmed[federated,hf]"' in normalized
    assert "experimental" in normalized
