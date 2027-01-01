"""Drift and packaging checks for the generated TypeScript REST client.

The client in ``clients/typescript/src/rest.generated.ts`` is rendered from
``docs/api/openapi.json`` by ``scripts/generate_rest_clients.py``. Its parity
with the service is the committed file being exactly what the generator
renders, so these tests render the client in memory and diff it against the
committed file instead of matching names with regular expressions.
"""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import pytest
import yaml

from scripts import generate_rest_clients as generator

ROOT = Path(__file__).resolve().parents[3]
OPENAPI_PATH = ROOT / "docs/api/openapi.json"
SDK_ROOT = ROOT / "clients/typescript"
SDK_SOURCE_PATH = SDK_ROOT / "src/rest.generated.ts"
SDK_RUNTIME_PATH = SDK_ROOT / "src/runtime.ts"
SDK_README_PATH = SDK_ROOT / "README.md"
SDK_TSCONFIG_PATH = SDK_ROOT / "tsconfig.json"
SDK_PACKAGE_PATH = SDK_ROOT / "package.json"
GENERATED_RELPATH = "clients/typescript/src/rest.generated.ts"


def _document() -> dict:
    return json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))


def _drift_report(rendered: str, committed: str) -> str:
    """Return a short unified diff naming the generated file, or ``""``."""
    if rendered == committed:
        return ""
    diff = difflib.unified_diff(
        committed.splitlines(keepends=True),
        rendered.splitlines(keepends=True),
        fromfile=f"{GENERATED_RELPATH} (committed)",
        tofile=f"{GENERATED_RELPATH} (rendered from docs/api/openapi.json)",
        n=1,
    )
    lines = list(diff)
    shown = "".join(lines[:40])
    more = f"... {len(lines) - 40} more diff lines\n" if len(lines) > 40 else ""
    return (
        f"{GENERATED_RELPATH} is stale; run "
        "`python scripts/generate_rest_clients.py`.\n" + shown + more
    )


@pytest.fixture
def scratch_client(tmp_path, monkeypatch) -> Path:
    """Point the generator at a scratch copy of the committed client."""
    output = tmp_path / GENERATED_RELPATH
    output.parent.mkdir(parents=True)
    output.write_text(SDK_SOURCE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    monkeypatch.setitem(
        generator.TARGETS, "typescript", (output, generator.render_typescript)
    )
    return output


def test_committed_typescript_client_matches_the_rendered_client() -> None:
    rendered = generator.render_typescript(_document())
    committed = SDK_SOURCE_PATH.read_text(encoding="utf-8")

    report = _drift_report(rendered, committed)

    assert not report, report


def test_hand_edited_client_fails_the_diff_with_the_file_name(
    scratch_client, capsys
) -> None:
    committed = scratch_client.read_text(encoding="utf-8")
    edited = committed.replace("async piiDeidentify(", "async piiDeidentifyNow(", 1)
    assert edited != committed
    scratch_client.write_text(edited, encoding="utf-8")

    report = _drift_report(generator.render_typescript(_document()), edited)
    assert report.startswith(f"{GENERATED_RELPATH} is stale")
    assert "piiDeidentifyNow" in report

    assert generator.main(["--check", "--target", "typescript"]) == 1
    assert GENERATED_RELPATH in capsys.readouterr().err


def test_openapi_change_without_regeneration_fails_the_diff(
    scratch_client, tmp_path, capsys
) -> None:
    document = _document()
    document["paths"]["/livez"]["get"]["operationId"] = "synthetic_probe_livez_get"
    changed = tmp_path / "openapi.json"
    changed.write_text(json.dumps(document), encoding="utf-8")

    report = _drift_report(
        generator.render_typescript(document),
        scratch_client.read_text(encoding="utf-8"),
    )
    assert report.startswith(f"{GENERATED_RELPATH} is stale")
    assert "syntheticProbe" in report

    assert (
        generator.main(["--check", "--target", "typescript", "--openapi", str(changed)])
        == 1
    )
    error = capsys.readouterr().err
    assert GENERATED_RELPATH in error
    assert "synthetic_probe" not in error


def test_regenerating_after_an_openapi_change_clears_the_drift(
    scratch_client, tmp_path
) -> None:
    document = _document()
    document["paths"]["/livez"]["get"]["operationId"] = "synthetic_probe_livez_get"
    changed = tmp_path / "openapi.json"
    changed.write_text(json.dumps(document), encoding="utf-8")

    assert generator.main(["--target", "typescript", "--openapi", str(changed)]) == 0
    assert (
        generator.main(["--check", "--target", "typescript", "--openapi", str(changed)])
        == 0
    )
    assert not _drift_report(
        generator.render_typescript(document),
        scratch_client.read_text(encoding="utf-8"),
    )


def test_typescript_decision_schema_versions_match_the_contract() -> None:
    from openmed.structured.decision import SUPPORTED_DECISION_SCHEMA_VERSIONS

    source = SDK_SOURCE_PATH.read_text(encoding="utf-8")
    request = re.search(
        r"^export interface FixedOptionDecisionRequest \{\n(?P<body>.*?)^\}",
        source,
        re.MULTILINE | re.DOTALL,
    )
    assert request is not None
    match = re.search(r"^  schema_version\?: (?P<body>[^;]*);", request["body"], re.M)
    assert match is not None
    assert set(re.findall(r'"([0-9.]+)"', match.group("body"))) == set(
        SUPPORTED_DECISION_SCHEMA_VERSIONS
    )


def test_typescript_client_package_is_dependency_light_and_strict() -> None:
    package = json.loads(SDK_PACKAGE_PATH.read_text(encoding="utf-8"))
    tsconfig = json.loads(SDK_TSCONFIG_PATH.read_text(encoding="utf-8"))

    assert package["dependencies"] == {}
    assert package["scripts"]["typecheck"] == "tsc -p tsconfig.json --noEmit"
    assert tsconfig["compilerOptions"]["strict"] is True
    assert "src/**/*.ts" in tsconfig["include"]


def test_typescript_client_api_baseline_is_committed_and_gated_in_ci() -> None:
    package = json.loads(SDK_PACKAGE_PATH.read_text(encoding="utf-8"))
    baseline = (SDK_ROOT / "api" / "rest-client.api.d.ts").read_text(encoding="utf-8")
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8"))
    job = ci["jobs"]["typescript-rest-client"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])

    assert package["scripts"]["api:check"] == "node scripts/api-baseline.mjs --check"
    assert package["scripts"]["api:update"] == "node scripts/api-baseline.mjs --update"
    assert package["scripts"]["test:api"] == "node --test tests/api-baseline.test.mjs"
    assert "api" not in package["files"] and "scripts" not in package["files"]
    assert baseline.startswith("// Public API baseline of @openmed/rest-client.\n")
    for declaration_file in (
        "index.d.ts",
        "journey-workflows.generated.d.ts",
        "rest.generated.d.ts",
        "runtime.d.ts",
        "workflow-client.d.ts",
    ):
        assert f"\n// {declaration_file}\n" in baseline, declaration_file
    for operation in generator.collect_operations(_document()):
        method_name = generator.camel_case(operation.base_name)
        assert re.search(rf"^ {{4}}{method_name}\(", baseline, re.MULTILINE), (
            method_name
        )
    for script in (
        "generate:check",
        "typecheck",
        "build",
        "test:workflow",
        "test:rest",
        "test:api",
        "api:check",
    ):
        assert f"npm --prefix clients/typescript run {script}" in commands, script
    assert "npm ci --prefix clients/typescript" in commands


def test_typescript_drift_check_runs_in_ci_before_the_build() -> None:
    package = json.loads(SDK_PACKAGE_PATH.read_text(encoding="utf-8"))
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8"))
    job = ci["jobs"]["typescript-rest-client"]
    runs = [step.get("run", "") for step in job["steps"]]
    check = next(i for i, run in enumerate(runs) if "run generate:check" in run)
    build = next(i for i, run in enumerate(runs) if "run build" in run)

    assert package["scripts"]["generate"] == (
        "python3 ../../scripts/generate_rest_clients.py --target typescript"
    )
    assert package["scripts"]["generate:check"] == (
        "python3 ../../scripts/generate_rest_clients.py --target typescript --check"
    )
    assert check < build
    # The job must run for every pull request, so a change to the client or to
    # docs/api/openapi.json can never skip it.
    assert "if" not in job
    assert "paths" not in ci[True]["pull_request"]


def test_typescript_pii_languages_match_core_and_openapi() -> None:
    from openmed.core.pii_i18n import (
        INDIC_NER_LANGUAGES,
        SUPPORTED_LANGUAGES,
        USER_SUPPLIED_MODEL_LANGUAGES,
    )

    registered_languages = (
        SUPPORTED_LANGUAGES | INDIC_NER_LANGUAGES | USER_SUPPLIED_MODEL_LANGUAGES
    )

    source = SDK_SOURCE_PATH.read_text(encoding="utf-8")
    match = re.search(
        r"export type PIILanguage =(?P<body>.*?);",
        source,
        flags=re.DOTALL,
    )
    assert match is not None
    typescript_languages = set(re.findall(r'\|\s*"([a-z]{2})"', match.group("body")))

    spec = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    openapi_language_sets = {
        frozenset(properties["lang"]["enum"])
        for schema in spec["components"]["schemas"].values()
        if isinstance(schema, dict)
        for properties in [schema.get("properties", {})]
        if isinstance(properties.get("lang"), dict) and "enum" in properties["lang"]
    }

    assert typescript_languages == registered_languages
    assert openapi_language_sets == {frozenset(registered_languages)}


def test_typescript_client_error_mapping_is_implemented_and_documented() -> None:
    source = SDK_RUNTIME_PATH.read_text(encoding="utf-8")
    readme = SDK_README_PATH.read_text(encoding="utf-8")

    assert "class OpenMedApiError extends Error" in source
    assert "code = envelope.error.code" in source
    assert "message = payload.error.message" in source
    assert "details" in source
    assert "response.ok" in source

    assert "OpenMedApiError" in readme
    assert "error.code" in readme
    assert "error.message" in readme
    assert "error.details" in readme


def test_stream_binding_accepts_only_the_declared_line_format():
    doc = json.loads(OPENAPI_PATH.read_text())
    path = "/pii/deidentify/stream"
    content = doc["paths"][path]["post"]["responses"]["200"]["content"]
    op = next(op for op in generator.collect_operations(doc) if op.path == path)
    assert op.binding == "ndjson"
    assert op.response == content["application/x-ndjson"]["schema"]
    content["text/html"] = {}
    with pytest.raises(generator.GenerationError, match="unsupported media type"):
        generator.collect_operations(doc)
