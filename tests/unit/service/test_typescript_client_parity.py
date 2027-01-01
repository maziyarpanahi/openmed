"""Parity checks for the generated TypeScript REST client SDK."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
OPENAPI_PATH = ROOT / "docs/api/openapi.json"
SDK_ROOT = ROOT / "clients/typescript"
SDK_SOURCE_PATH = SDK_ROOT / "src/rest.generated.ts"
SDK_RUNTIME_PATH = SDK_ROOT / "src/runtime.ts"
SDK_README_PATH = SDK_ROOT / "README.md"
SDK_TSCONFIG_PATH = SDK_ROOT / "tsconfig.json"
SDK_PACKAGE_PATH = SDK_ROOT / "package.json"

CLIENT_METHOD_BY_PATH = {
    "/v1/workflows/preflight": "workflowPreflight",
    "/v1/workflows/preview": "workflowPreview",
    "/v1/workflows/status": "workflowStatus",
    "/v1/workflows/review-receipts": "workflowReviewReceipts",
    "/v1/workflows/cancel": "workflowCancel",
    "/brief": "brief",
    "/analyze": "analyze",
    "/cohort/resolve": "cohortResolve",
    "/v1/decisions": "fixedOptionDecision",
    "/v1/systemone": "privateSystemOne",
    "/fhir/smart-backend/ingestions": "startSmartBackendIngestion",
    "/fhir/smart-backend/ingestions/{job_id}": "smartBackendIngestionStatus",
    "/fhir/smart-backend/ingestions/{job_id}/summary": ("smartBackendIngestionSummary"),
    "/ground": "ground",
    "/health": "health",
    "/jobs": "createJob",
    "/jobs/{job_id}": "getJob",
    "/livez": "livez",
    "/models/loaded": "loadedModels",
    "/v1/capabilities": "capabilities",
    "/models/unload": "unloadModels",
    "/omop/load": "omopLoad",
    "/pii/deidentify": "piiDeidentify",
    "/pii/deidentify/stream": "piiDeidentifyStream",
    "/pii/extract": "piiExtract",
    "/pii/extract/stream": "piiExtractStream",
    "/privacy-gateway/complete": "privacyGatewayComplete",
    "/profile": "profile",
    "/readyz": "readyz",
    "/v1/journey/resources": "listJourneyResources",
}


def test_typescript_client_covers_openapi_paths_and_request_fields() -> None:
    spec = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    source = SDK_SOURCE_PATH.read_text(encoding="utf-8")

    assert set(spec["paths"]) == set(CLIENT_METHOD_BY_PATH)

    for path, method_name in CLIENT_METHOD_BY_PATH.items():
        assert re.search(rf"^\s{{2}}async {method_name}\(", source, re.MULTILINE), (
            f"{path} is missing OpenMedClient.{method_name}()."
        )
        assert f'"{path}"' in source, f"{path} is not called by the SDK."

        operation = _first_operation(spec["paths"][path])
        for request_schema in _request_schemas(operation):
            assert request_schema.get("properties"), f"{path} has no fields."
            for field_name in sorted(request_schema["properties"]):
                assert re.search(rf"\b{re.escape(field_name)}\??:", source), (
                    f"{field_name!r} from {path} is missing from TypeScript types."
                )


def test_typescript_decision_shapes_share_one_generated_method() -> None:
    source = SDK_SOURCE_PATH.read_text(encoding="utf-8")

    assert (
        "export type FixedOptionDecisionBody =\n"
        "  | FixedOptionDecisionRequest\n"
        "  | OpenAIDecisionsRequest;\n"
    ) in source
    assert re.search(
        r"async fixedOptionDecision\(\s*body: FixedOptionDecisionBody,\s*"
        r"params\?: FixedOptionDecisionParams,\s*options\?: RequestOptions,\s*\): "
        r"Promise<FixedOptionDecisionResponse> \{\s*return this\.call<"
        r"FixedOptionDecisionResponse>\(\s*\{\s*method: \"POST\",\s*"
        r"path: \"/v1/decisions\"",
        source,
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
    for method_name in set(CLIENT_METHOD_BY_PATH.values()):
        assert re.search(rf"^ {{4}}{method_name}\(", baseline, re.MULTILINE), (
            method_name
        )
    for script in (
        "typecheck",
        "build",
        "test:workflow",
        "test:rest",
        "test:api",
        "api:check",
    ):
        assert f"npm --prefix clients/typescript run {script}" in commands, script
    assert "npm ci --prefix clients/typescript" in commands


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


def _first_operation(path_item: dict[str, Any]) -> dict[str, Any]:
    for method_name in ("get", "post", "put", "patch", "delete"):
        operation = path_item.get(method_name)
        if operation is not None:
            return operation
    raise AssertionError(f"No HTTP operation found in path item: {path_item}")


def _request_schemas(operation: dict[str, Any]) -> list[dict[str, Any]]:
    request_body = operation.get("requestBody")
    if request_body is None:
        return []

    content = request_body["content"]["application/json"]
    schema = content["schema"]
    # A negotiated body lists one variant per accepted shape.
    return [_resolve(variant) for variant in schema.get("oneOf", [schema])]


def _resolve(schema: dict[str, Any]) -> dict[str, Any]:
    ref = schema.get("$ref")
    if not ref:
        return schema

    schema_name = ref.removeprefix("#/components/schemas/")
    spec = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    return spec["components"]["schemas"][schema_name]
