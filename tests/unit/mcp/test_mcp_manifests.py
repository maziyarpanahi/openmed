"""Tests for the generated ``server.json`` manifests of both MCP servers."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import tomllib
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "generate_mcp_manifests.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_mcp_manifests", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


generator = _load_generator()

# The parts of the registry's server.json schema (2025-12-11) these manifests
# use, kept offline so the test needs no network.
_ARGUMENT = {
    "type": "object",
    "required": ["type"],
    "properties": {"type": {"enum": ["named", "positional"]}},
    "if": {"properties": {"type": {"const": "named"}}},
    "then": {"required": ["name"]},
}
_ENVIRONMENT_VARIABLE = {
    "type": "object",
    "required": ["name", "description"],
    "properties": {
        "name": {"type": "string", "pattern": "^[A-Z][A-Z0-9_]*$"},
        "format": {"enum": ["string", "number", "boolean", "filepath"]},
        "isRequired": {"type": "boolean"},
        "isSecret": {"type": "boolean"},
        "choices": {"type": "array", "items": {"type": "string"}},
    },
    "not": {"anyOf": [{"required": ["value"]}, {"required": ["default"]}]},
}
SERVER_SCHEMA = {
    "type": "object",
    "required": ["$schema", "name", "description", "version", "packages"],
    "properties": {
        "$schema": {"const": generator.SCHEMA_URL},
        "name": {
            "type": "string",
            "minLength": 3,
            "maxLength": 200,
            "pattern": "^[a-zA-Z0-9.-]+/[a-zA-Z0-9._-]+$",
        },
        "description": {"type": "string", "minLength": 1, "maxLength": 100},
        "version": {"type": "string", "minLength": 1, "not": {"const": "latest"}},
        "packages": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["registryType", "identifier", "version", "transport"],
                "properties": {
                    "registryType": {"const": "pypi"},
                    "registryBaseUrl": {"const": "https://pypi.org"},
                    "identifier": {"const": "openmed"},
                    "transport": {
                        "oneOf": [
                            {
                                "type": "object",
                                "required": ["type"],
                                "properties": {"type": {"const": "stdio"}},
                                "not": {"required": ["url"]},
                            },
                            {
                                "type": "object",
                                "required": ["type", "url"],
                                "properties": {
                                    "type": {"const": "streamable-http"},
                                    "url": {
                                        "type": "string",
                                        "pattern": "^https?://[^\\s]+$",
                                    },
                                },
                            },
                        ]
                    },
                    "packageArguments": {"type": "array", "items": _ARGUMENT},
                    "environmentVariables": {
                        "type": "array",
                        "items": _ENVIRONMENT_VARIABLE,
                    },
                },
            },
        },
    },
}


def _manifest(path: Path) -> dict[str, Any]:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _publisher(manifest: dict[str, Any]) -> dict[str, Any]:
    return manifest["_meta"][generator.PUBLISHER_META]


@pytest.fixture(scope="module")
def openmed_mcp() -> dict[str, Any]:
    return _manifest(generator.OPENMED_MCP_PATH)


@pytest.fixture(scope="module")
def med_codes() -> dict[str, Any]:
    return _manifest(generator.MED_CODES_PATH)


def test_committed_manifests_match_their_sources() -> None:
    assert generator.stale_files(ROOT) == []
    assert generator.missing_readme_markers(ROOT) == []
    assert generator.main(["--check"]) == 0


@pytest.mark.parametrize("path", ["OPENMED_MCP_PATH", "MED_CODES_PATH"])
def test_manifests_carry_the_current_package_version(path: str) -> None:
    from openmed import __version__

    manifest = _manifest(getattr(generator, path))

    assert generator.package_version(ROOT) == __version__
    assert manifest["version"] == __version__
    assert {package["version"] for package in manifest["packages"]} == {__version__}
    assert f"openmed[mcp]=={__version__}" in _publisher(manifest)["install"]


@pytest.mark.parametrize("path", ["OPENMED_MCP_PATH", "MED_CODES_PATH"])
def test_manifests_follow_the_server_json_shape(path: str) -> None:
    manifest = _manifest(getattr(generator, path))
    errors = list(Draft202012Validator(SERVER_SCHEMA).iter_errors(manifest))

    assert errors == []
    assert manifest["name"].startswith(f"{generator.NAMESPACE}/")


def _set_description(manifest: dict[str, Any]) -> None:
    manifest["description"] = "x" * 101


def _drop_namespace(manifest: dict[str, Any]) -> None:
    manifest["name"] = "openmed-mcp"


def _pin_latest(manifest: dict[str, Any]) -> None:
    manifest["version"] = "latest"


def _add_env_value(manifest: dict[str, Any]) -> None:
    manifest["packages"][0]["environmentVariables"][0]["value"] = "strict"


def _add_stdio_url(manifest: dict[str, Any]) -> None:
    manifest["packages"][0]["transport"]["url"] = "http://localhost:8081/mcp"


@pytest.mark.parametrize(
    "mutate",
    [_set_description, _drop_namespace, _pin_latest, _add_env_value, _add_stdio_url],
)
def test_shape_check_rejects_malformed_manifests(openmed_mcp, mutate) -> None:
    manifest = copy.deepcopy(openmed_mcp)
    mutate(manifest)

    assert list(Draft202012Validator(SERVER_SCHEMA).iter_errors(manifest))


def test_openmed_mcp_declares_stdio_only(openmed_mcp) -> None:
    assert "remotes" not in openmed_mcp
    for package in openmed_mcp["packages"]:
        assert package["transport"] == {"type": "stdio"}
        assert {"type": "named", "name": "--transport", "value": "stdio"} in package[
            "packageArguments"
        ]
        names = {item["name"] for item in package.get("environmentVariables", ())}
        assert names.isdisjoint(generator._NOT_FOR_STDIO)
    assert _publisher(openmed_mcp)["console_script"] == "openmed-mcp"


def test_med_codes_declares_stdio_and_streamable_http(med_codes) -> None:
    transports = {package["transport"]["type"] for package in med_codes["packages"]}
    assert transports == {"stdio", "streamable-http"}

    (http,) = [
        package
        for package in med_codes["packages"]
        if package["transport"]["type"] == "streamable-http"
    ]
    arguments = {argument["name"]: argument for argument in http["packageArguments"]}
    assert http["transport"]["url"] == "http://localhost:{--port}/mcp"
    assert arguments["--port"]["default"] == "8082"
    assert arguments["--transport"]["value"] == "streamable-http"
    assert arguments["--vocabulary"]["isRepeated"] is True
    assert "environmentVariables" not in http
    assert _publisher(med_codes)["console_script"] == "openmed-med-codes"


def test_environment_variables_come_from_the_settings_schema(openmed_mcp) -> None:
    from openmed.core.settings_registry import (
        load_settings_schema,
        parse_settings_schema,
    )

    declared = {
        setting.name: setting
        for section in parse_settings_schema(load_settings_schema())
        for setting in section.settings
    }
    (package,) = openmed_mcp["packages"]
    for item in package["environmentVariables"]:
        setting = declared[item["name"]]
        assert item["description"] == setting.description
        assert item["isSecret"] is bool(setting.secret)
        assert "value" not in item and "default" not in item


def test_tool_lists_come_from_the_registries(openmed_mcp, med_codes) -> None:
    from openmed.mcp.med_codes.tools import MED_CODES_REGISTRY
    from openmed.mcp.tool_registry import TOOL_SPECS

    assert _publisher(openmed_mcp)["tools"] == sorted(
        {spec.name for spec in TOOL_SPECS}
    )
    assert _publisher(openmed_mcp)["data_class"] == "phi_capable"
    assert [tool["name"] for tool in _publisher(med_codes)["tools"]] == [
        spec.name for spec in MED_CODES_REGISTRY.specs()
    ]
    assert {tool["data_class"] for tool in _publisher(med_codes)["tools"]} == {
        "phi_free"
    }
    assert _publisher(med_codes)["data_class"] == "phi_free"


def test_readme_long_description_names_both_servers() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    readme = (ROOT / pyproject["project"]["readme"]).read_text(encoding="utf-8")

    assert pyproject["project"]["readme"] == "README.md"
    for name in (generator.OPENMED_MCP_NAME, generator.MED_CODES_NAME):
        assert f"mcp-name: {name}" in readme


def test_manifests_ship_as_package_data() -> None:
    manifests = resources.files("openmed.mcp").joinpath("manifests")

    assert manifests.joinpath("openmed-mcp.server.json").is_file()
    assert manifests.joinpath("med-codes.server.json").is_file()


# --- --check negative controls --------------------------------------------


@pytest.fixture
def scratch_root(tmp_path: Path) -> Path:
    for relative in (
        Path("openmed/__about__.py"),
        generator.README_PATH,
        generator.OPENMED_MCP_PATH,
        generator.MED_CODES_PATH,
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    assert generator.main(["--check", "--root", str(tmp_path)]) == 0
    return tmp_path


def test_check_fails_when_a_manifest_is_edited(scratch_root, capsys) -> None:
    path = scratch_root / generator.MED_CODES_PATH
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["description"] = "Edited by hand."
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    assert generator.main(["--check", "--root", str(scratch_root)]) == 1
    assert str(generator.MED_CODES_PATH) in capsys.readouterr().err


def test_check_fails_after_a_version_bump(scratch_root, capsys) -> None:
    about = scratch_root / "openmed" / "__about__.py"
    about.write_text('__version__ = "99.0.0"\n', encoding="utf-8")

    assert generator.main(["--check", "--root", str(scratch_root)]) == 1
    err = capsys.readouterr().err
    assert str(generator.OPENMED_MCP_PATH) in err
    assert str(generator.MED_CODES_PATH) in err

    assert generator.main(["--root", str(scratch_root)]) == 0
    assert generator.main(["--check", "--root", str(scratch_root)]) == 0
    rewritten = json.loads(
        (scratch_root / generator.OPENMED_MCP_PATH).read_text(encoding="utf-8")
    )
    assert rewritten["version"] == "99.0.0"


def test_check_fails_when_a_readme_marker_is_missing(scratch_root, capsys) -> None:
    readme = scratch_root / generator.README_PATH
    readme.write_text(
        readme.read_text(encoding="utf-8").replace(
            f"mcp-name: {generator.MED_CODES_NAME}", ""
        ),
        encoding="utf-8",
    )

    assert generator.main(["--check", "--root", str(scratch_root)]) == 1
    assert generator.MED_CODES_NAME in capsys.readouterr().err


def test_an_unclassified_mcp_setting_stops_generation(monkeypatch) -> None:
    monkeypatch.setattr(
        generator,
        "_NOT_FOR_STDIO",
        generator._NOT_FOR_STDIO - {"OPENMED_MCP_PORT"},
    )

    with pytest.raises(generator.ManifestError, match="OPENMED_MCP_PORT"):
        generator.build_openmed_mcp_manifest("0.0.0")
