"""Import-isolation tests for the PHI-free med-codes MCP server.

Each check runs in a clean interpreter, so modules other tests imported cannot
hide a regression. Negative controls prove the checks name the offending
module.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import pytest

from openmed.core.errors import ConfigurationError
from openmed.mcp.med_codes.tools import (
    MED_CODES_REGISTRY,
    PHI_CAPABLE,
    PHI_FREE,
    MedCodesToolRegistry,
    MedCodesToolSpec,
)

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = ROOT / "openmed" / "mcp" / "med_codes"
FIXTURE = ROOT / "tests" / "fixtures" / "mcp" / "med_codes" / "icd10cm_projection.csv"

# PHI-capable OpenMed modules and model runtimes. A module or any submodule
# of one of these must never load in the med-codes server.
FORBIDDEN_MODULES = (
    "openmed.mcp.server",
    "openmed.mcp.tool_registry",
    "openmed.core.pii",
    "openmed.clinical",
    "openmed.service.privacy_gateway",
    "openmed.agent",
    "torch",
    "transformers",
    "onnxruntime",
    "mlx",
)

_MODULE_DUMP = "\nimport json as _j, sys as _s\nprint(_j.dumps(sorted(_s.modules)))\n"


def _forbidden(modules: Iterable[str]) -> list[str]:
    """Return the forbidden entries that ``modules`` hit, sorted by name."""

    loaded = set(modules)
    return sorted(
        name
        for name in FORBIDDEN_MODULES
        if any(module == name or module.startswith(f"{name}.") for module in loaded)
    )


def _loaded_modules(script: str, *extra_paths: Path) -> list[str]:
    env = {key: value for key, value in os.environ.items() if key != "HF_TOKEN"}
    # Nix supplies installed dependencies through PYTHONPATH. Keep the checkout
    # and the isolation probes ahead of them in the child interpreter.
    paths = [str(ROOT), *map(str, extra_paths)]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (*paths, env.get("PYTHONPATH"))))
    completed = subprocess.run(
        [sys.executable, "-c", script + _MODULE_DUMP],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return json.loads(completed.stdout.strip().splitlines()[-1])


def assert_isolated(script: str, *extra_paths: Path) -> None:
    """Fail, naming each module, if ``script`` loads a forbidden module."""

    loaded = _forbidden(_loaded_modules(script, *extra_paths))
    assert not loaded, "med-codes loaded PHI-capable modules: " + ", ".join(loaded)


def _med_codes_modules() -> list[str]:
    return sorted(
        "openmed.mcp.med_codes"
        if path.stem == "__init__"
        else f"openmed.mcp.med_codes.{path.stem}"
        for path in PACKAGE_DIR.glob("*.py")
    )


# --- runtime isolation ----------------------------------------------------


def test_package_import_is_isolated() -> None:
    assert_isolated("import openmed.mcp.med_codes")


def test_every_med_codes_module_import_is_isolated() -> None:
    modules = _med_codes_modules()
    assert "openmed.mcp.med_codes.server" in modules

    assert_isolated("\n".join(f"import {module}" for module in modules))


def test_serving_every_tool_stays_isolated() -> None:
    pytest.importorskip("mcp")
    script = f"""
import asyncio
from openmed.mcp.med_codes.server import create_med_codes_server
from openmed.mcp.med_codes.vocabularies import load_vocabularies

server = create_med_codes_server(load_vocabularies({{"icd10cm": {str(FIXTURE)!r}}}))
asyncio.run(server.list_tools())
calls = [
    ("list_vocabularies", {{}}),
    ("lookup_code", {{"system": "icd10cm", "code": "E11.9"}}),
    ("validate_code", {{"system": "icd10cm", "code": "E11"}}),
    ("code_ancestors", {{"system": "icd10cm", "code": "E11.65"}}),
    ("code_children", {{"system": "icd10cm", "code": "E11"}}),
    ("crosswalk_code", {{"source_system": "icd10cn", "code": "E11.900"}}),
    ("search_terms", {{"term": "type 2 diabetes"}}),
    ("search_terms", {{"term": "fever jane.doe@example.com"}}),
]
for name, arguments in calls:
    asyncio.run(server.call_tool(name, arguments))
"""
    assert_isolated(script)


def test_cli_entry_point_stays_isolated() -> None:
    assert_isolated(
        "import contextlib, io\n"
        "from openmed.mcp.med_codes.server import main\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    main(['--version'])"
    )


@pytest.mark.parametrize("phi_capable", ["openmed.core.pii", "openmed.mcp.server"])
def test_a_phi_capable_import_fails_the_check_with_its_name(
    tmp_path: Path, phi_capable: str
) -> None:
    if phi_capable == "openmed.mcp.server":
        pytest.importorskip("mcp")
    probe = tmp_path / "med_codes_probe.py"
    probe.write_text(
        f"import openmed.mcp.med_codes\nimport {phi_capable}\n", encoding="utf-8"
    )

    with pytest.raises(AssertionError, match=phi_capable.replace(".", r"\.")):
        assert_isolated("import med_codes_probe", tmp_path)


# --- static imports -------------------------------------------------------


def _imported_modules(source: str, module: str) -> set[str]:
    if module.endswith(".__init__"):
        package = module.removesuffix(".__init__")
    else:
        package = module.rpartition(".")[0]
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                anchor = ".".join(parts[: len(parts) - node.level + 1])
                base = f"{anchor}.{base}" if base else anchor
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def _static_violations(source: str, module: str) -> list[str]:
    return _forbidden(_imported_modules(source, module))


def test_no_med_codes_module_imports_a_phi_capable_module_even_lazily() -> None:
    violations = {
        path.name: _static_violations(
            path.read_text(encoding="utf-8"), f"openmed.mcp.med_codes.{path.stem}"
        )
        for path in sorted(PACKAGE_DIR.glob("*.py"))
    }

    assert {name: found for name, found in violations.items() if found} == {}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "def loader():\n    from openmed.clinical.grounding import api\n",
            "openmed.clinical",
        ),
        ("from ..server import create_mcp_server\n", "openmed.mcp.server"),
        ("from .. import tool_registry\n", "openmed.mcp.tool_registry"),
        ("import torch\n", "torch"),
    ],
)
def test_static_check_names_lazy_and_relative_imports(source, expected) -> None:
    assert expected in _static_violations(source, "openmed.mcp.med_codes.tools")


# --- registry -------------------------------------------------------------


def _non_phi_free(specs: Iterable[MedCodesToolSpec]) -> list[str]:
    return sorted(spec.name for spec in specs if spec.data_class != PHI_FREE)


def test_registry_exposes_only_phi_free_specs() -> None:
    assert MED_CODES_REGISTRY.specs()
    assert _non_phi_free(MED_CODES_REGISTRY.specs()) == []


def test_registering_a_phi_capable_spec_fails() -> None:
    registry = MedCodesToolRegistry()
    spec = replace(MED_CODES_REGISTRY.specs()[0], data_class=PHI_CAPABLE)

    with pytest.raises(ConfigurationError) as raised:
        registry.register(spec, lambda vocabularies, arguments: {})

    assert raised.value.details["data_class"] == PHI_CAPABLE
    assert registry.specs() == ()


def test_registry_audit_names_a_phi_capable_spec() -> None:
    # Negative control for test_registry_exposes_only_phi_free_specs: a spec
    # that slipped past register() is still caught by the audit.
    leaked = replace(
        MED_CODES_REGISTRY.specs()[0], name="leaked_tool", data_class=PHI_CAPABLE
    )

    assert _non_phi_free([*MED_CODES_REGISTRY.specs(), leaked]) == ["leaked_tool"]


# --- shared helpers -------------------------------------------------------


def test_shared_code_system_table_is_dependency_free() -> None:
    modules = _loaded_modules("import openmed.core.code_systems")

    assert _forbidden(modules) == []
    source = (ROOT / "openmed" / "core" / "code_systems.py").read_text("utf-8")
    assert {
        name
        for name in _imported_modules(source, "openmed.core.code_systems")
        if name.split(".")[0] not in sys.stdlib_module_names
    } == set()


def test_med_codes_refuses_every_system_grounding_restricts() -> None:
    from openmed.core.code_systems import RESTRICTED_SYSTEMS, SYSTEM_ALIASES
    from openmed.mcp.med_codes import vocabularies

    assert vocabularies.RESTRICTED_SYSTEMS is RESTRICTED_SYSTEMS
    restricted_aliases = [
        alias for alias, key in SYSTEM_ALIASES.items() if key in RESTRICTED_SYSTEMS
    ]
    assert restricted_aliases
    for alias in restricted_aliases:
        assert vocabularies.canonical_system(alias) in RESTRICTED_SYSTEMS
        with pytest.raises(ConfigurationError):
            vocabularies.load_code_table(alias, FIXTURE)


def test_grounding_reexports_the_shared_table() -> None:
    import openmed.clinical.grounding.systems as grounding_systems
    import openmed.core.code_systems as code_systems

    for name in grounding_systems.__all__:
        assert getattr(grounding_systems, name) is getattr(code_systems, name)
