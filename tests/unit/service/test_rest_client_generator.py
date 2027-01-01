"""Tests for the OpenAPI REST client generator (scripts/generate_rest_clients.py)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from scripts import generate_rest_clients as generator

ROOT = Path(__file__).resolve().parents[3]
OPENAPI_PATH = ROOT / "docs/api/openapi.json"
TS_OUTPUT = ROOT / "clients/typescript/src/rest.generated.ts"
HTTP_METHODS = ("get", "put", "post", "delete", "patch")


def _document() -> dict:
    return json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))


def _operations(document: dict) -> list[tuple[str, str]]:
    return [
        (method, path)
        for path, item in document["paths"].items()
        for method in HTTP_METHODS
        if method in item
    ]


def _ts_methods(source: str) -> list[str]:
    return re.findall(r"^  async (\w+)\(", source, re.MULTILINE)


def _ts_interface(source: str, name: str) -> str:
    match = re.search(
        rf"^export interface {name} \{{\n(?P<body>.*?)^\}}\n",
        source,
        re.MULTILINE | re.DOTALL,
    )
    assert match is not None, name
    return match.group("body")


def test_rendering_twice_gives_identical_output() -> None:
    document = _document()

    first = generator.render_typescript(document)
    second = generator.render_typescript(copy.deepcopy(document))

    assert first == second
    assert first.startswith(
        "// Code generated from docs/api/openapi.json with "
        "scripts/generate_rest_clients.py. DO NOT EDIT.\n"
    )


def test_committed_typescript_client_matches_the_document() -> None:
    assert generator.main(["--check", "--target", "typescript"]) == 0


def test_check_fails_when_the_document_changes_without_regeneration(
    tmp_path, capsys
) -> None:
    document = _document()
    document["components"]["schemas"]["AnalyzeRequest"]["properties"][
        "synthetic_flag"
    ] = {"type": "boolean"}
    changed = tmp_path / "openapi.json"
    changed.write_text(json.dumps(document), encoding="utf-8")

    assert generator.main(["--check", "--openapi", str(changed)]) == 1
    error = capsys.readouterr().err
    assert "clients/typescript/src/rest.generated.ts" in error
    assert "synthetic_flag" not in error


def test_write_then_check_round_trips(tmp_path, monkeypatch) -> None:
    output = tmp_path / "rest.generated.ts"
    monkeypatch.setitem(
        generator.TARGETS,
        "typescript",
        (output, generator.render_typescript),
    )
    monkeypatch.setattr(generator, "ROOT", tmp_path)

    assert generator.main(["--check", "--target", "typescript"]) == 1
    assert generator.main(["--target", "typescript"]) == 0
    assert generator.main(["--check", "--target", "typescript"]) == 0

    output.write_text(output.read_text(encoding="utf-8") + "// edit\n", "utf-8")
    assert generator.main(["--check", "--target", "typescript"]) == 1


def test_every_operation_has_exactly_one_typescript_method() -> None:
    document = _document()
    source = TS_OUTPUT.read_text(encoding="utf-8")
    methods = _ts_methods(source)

    assert len(methods) == len(_operations(document))
    assert len(set(methods)) == len(methods)
    for method, path in _operations(document):
        operation_id = document["paths"][path][method]["operationId"]
        assert source.count(f"(operation `{operation_id}`)") == 1, operation_id
        assert f'"{path}"' in source, path


def test_operation_names_follow_the_documented_rule() -> None:
    names = {
        op.operation_id: generator.camel_case(op.base_name)
        for op in generator.collect_operations(_document())
    }

    assert names["analyze_analyze_post"] == "analyze"
    assert names["brief_route_brief_post"] == "brief"
    assert names["pii_deidentify_pii_deidentify_post"] == "piiDeidentify"
    assert names["get_job_jobs__job_id__get"] == "getJob"
    assert names["workflow_review_receipts_v1_workflows_review_receipts_post"] == (
        "workflowReviewReceipts"
    )
    assert generator.operation_base_name("custom", "get", "/custom") == "custom"
    assert generator.pascal_case("pii_extract_stream") == "PIIExtractStream"
    assert generator.pascal_case("start_smart_backend_ingestion") == (
        "StartSmartBackendIngestion"
    )


def test_component_interfaces_match_the_schemas() -> None:
    document = _document()
    source = TS_OUTPUT.read_text(encoding="utf-8")

    for name, schema in document["components"]["schemas"].items():
        properties = schema.get("properties")
        if not properties or not re.search(
            rf"^export interface {name} \{{", source, re.M
        ):
            continue
        body = _ts_interface(source, name)
        fields = dict(re.findall(r"^  (\"[^\"]+\"|[\w$]+)(\??):", body, re.MULTILINE))
        assert set(fields) == set(properties), name
        required = set(schema.get("required", []))
        for field_name, optional in fields.items():
            assert (optional == "") == (field_name in required), f"{name}.{field_name}"


def test_type_mapping_follows_json_schema() -> None:
    source = TS_OUTPUT.read_text(encoding="utf-8")
    analyze = _ts_interface(source, "AnalyzeRequest")
    job = _ts_interface(source, "DeidentifyJobRequest")

    assert "  text: string;\n" in analyze
    assert "  confidence_threshold?: number | null;\n" in analyze
    assert "  aggregation_strategy?: AggregationStrategy | null;\n" in analyze
    assert "  keep_alive?: number | string | null;\n" in analyze
    assert "  documents: Array<DeidentifyJobDocument>;\n" in job
    assert "  webhook?: JobWebhookRequest | null;\n" in job
    assert "  lang?: PIILanguage;\n" in job
    assert (
        "export type FixedOptionDecisionBody =\n"
        "  | FixedOptionDecisionRequest\n"
        "  | OpenAIDecisionsRequest;\n"
    ) in source
    assert "export type HealthResponse = Record<string, string>;\n" in source
    assert "[key: string]: unknown;" in _ts_interface(source, "PIIDeidentifyResponse")


def test_bindings_route_streams_and_workflows_to_the_runtime() -> None:
    source = TS_OUTPUT.read_text(encoding="utf-8")

    assert source.count("return this.stream(") == 2
    assert source.count("return this.workflowRead(") == 3
    assert source.count("return this.workflowMutate(") == 2
    assert 'return this.workflowMutate("/v1/workflows/cancel", body, options);' in (
        source
    )


@pytest.fixture
def no_bindings(monkeypatch):
    """Drop the transport bindings, which name routes of the real document."""
    monkeypatch.setattr(generator, "BINDINGS", {})


def _minimal_document() -> dict:
    return {
        "openapi": "3.1.0",
        "info": {"title": "Synthetic", "version": "0.0.0"},
        "components": {"schemas": {}},
        "paths": {
            "/a": {"get": {"operationId": "read_a_get", "responses": {}}},
        },
    }


def test_duplicate_method_names_fail_generation(no_bindings) -> None:
    document = _minimal_document()
    document["paths"]["/b"] = {"get": {"operationId": "read_b_get", "responses": {}}}

    with pytest.raises(generator.GenerationError, match="duplicate client method"):
        generator.collect_operations(document)


def test_workflow_operation_without_binding_fails_generation(no_bindings) -> None:
    document = _minimal_document()
    document["paths"]["/a"]["get"]["tags"] = [generator.WORKFLOW_TAG]

    with pytest.raises(generator.GenerationError, match="has no binding"):
        generator.collect_operations(document)


def test_stale_binding_fails_generation(monkeypatch) -> None:
    monkeypatch.setitem(generator.BINDINGS, ("post", "/missing"), "ndjson")

    with pytest.raises(generator.GenerationError, match="stale transport binding"):
        generator.collect_operations(_document())


def test_unsupported_media_type_fails_without_echoing_values(
    no_bindings, tmp_path, capsys
) -> None:
    document = _minimal_document()
    document["paths"]["/a"]["get"]["responses"] = {
        "200": {"content": {"text/plain": {"schema": {"type": "string"}}}}
    }
    path = tmp_path / "openapi.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    assert generator.main(["--check", "--openapi", str(path)]) == 2
    assert capsys.readouterr().err == (
        "generate_rest_clients: unsupported media type for GET /a\n"
    )


def test_shared_enum_drift_fails_generation(no_bindings) -> None:
    document = _minimal_document()
    document["components"]["schemas"] = {
        "One": {"type": "object", "properties": {"lang": {"enum": ["en"]}}},
        "Two": {"type": "object", "properties": {"lang": {"enum": ["en", "fr"]}}},
    }

    with pytest.raises(generator.GenerationError, match="PIILanguage differs"):
        generator.render_typescript(document)


# ---------------------------------------------------------------------------
# Go target
# ---------------------------------------------------------------------------

GO_OUTPUT = ROOT / "clients/go/client_gen.go"


def _go_methods(source: str) -> list[str]:
    return re.findall(r"^func \(c \*Client\) (\w+)\(", source, re.MULTILINE)


def _go_struct(source: str, name: str) -> dict[str, tuple[str, str]]:
    match = re.search(
        rf"^type {name} struct \{{\n(?P<body>.*?)^\}}\n",
        source,
        re.MULTILINE | re.DOTALL,
    )
    assert match is not None, name
    return {
        tag: (field_type, options)
        for field_type, tag, options in re.findall(
            r'^\t\w+ +(\S+) +`json:"([^",]+)([^"]*)"`$',
            match.group("body"),
            re.MULTILINE,
        )
    }


def test_go_rendering_is_deterministic_and_marked_generated() -> None:
    document = _document()

    first = generator.render_go(document)

    assert first == generator.render_go(copy.deepcopy(document))
    assert re.match(r"^// Code generated .* DO NOT EDIT\.$", first.splitlines()[0])
    assert "\npackage openmed\n" in first


def test_committed_go_client_matches_the_document() -> None:
    assert generator.main(["--check", "--target", "go"]) == 0


def test_go_check_names_the_stale_file(tmp_path, capsys) -> None:
    document = _document()
    document["info"]["version"] = "0.0.0-synthetic"
    changed = tmp_path / "openapi.json"
    changed.write_text(json.dumps(document), encoding="utf-8")

    assert generator.main(["--check", "--target", "go", "--openapi", str(changed)]) == 1
    error = capsys.readouterr().err
    assert "clients/go/client_gen.go" in error
    assert "0.0.0-synthetic" not in error


def test_every_operation_has_exactly_one_go_method() -> None:
    document = _document()
    source = GO_OUTPUT.read_text(encoding="utf-8")
    operations = generator.collect_operations(document)

    methods = _go_methods(source)

    assert len(methods) == len(_operations(document)) == len(operations)
    assert methods == [generator.pascal_case(op.base_name) for op in operations]
    assert {"PIIDeidentify", "OMOPLoad", "FixedOptionDecision"} <= set(methods)


def test_go_structs_match_the_component_schemas() -> None:
    document = _document()
    source = GO_OUTPUT.read_text(encoding="utf-8")

    for name, schema in document["components"]["schemas"].items():
        if not schema.get("properties"):
            continue
        fields = _go_struct(source, generator.pascal_case(name))
        assert set(fields) == set(schema["properties"]), name
        required = set(schema.get("required", []))
        for prop, (_, options) in fields.items():
            assert ("omitempty" in options) is (prop not in required), (name, prop)


def test_go_field_types_follow_the_zero_value_rules() -> None:
    source = GO_OUTPUT.read_text(encoding="utf-8")

    analyze = _go_struct(source, "AnalyzeRequest")
    assert analyze["text"] == ("string", "")
    assert analyze["group_entities"] == ("bool", ",omitempty")  # default false
    assert analyze["sentence_detection"] == ("*bool", ",omitempty")  # default true
    assert analyze["confidence_threshold"] == ("*float64", ",omitempty")  # nullable
    assert analyze["aggregation_strategy"] == ("*AggregationStrategy", ",omitempty")
    assert analyze["keep_alive"] == ("any", ",omitempty")  # union

    stream = _go_struct(source, "PIIExtractStreamRequest")
    assert stream["tokenizer_context_chars"] == ("*int", ",omitempty")  # zero valid
    assert stream["chunk_size"] == ("int", ",omitempty")  # zero rejected
    assert stream["lang"] == ("PIILanguage", ",omitempty")

    reference = _go_struct(source, "GovernedWorkflowReference")
    assert reference["expected_state_digest"] == ("*string", "")  # required, null
    job = _go_struct(source, "DeidentifyJobRequest")
    assert job["webhook"] == ("*JobWebhookRequest", ",omitempty")
    assert job["documents"] == ("[]DeidentifyJobDocument", "")
    assert _go_struct(source, "GovernedWorkflowReview")["receipt"] == (
        "GovernedWorkflowReviewReceipt",
        "",
    )


def test_go_unions_and_open_objects_keep_every_member() -> None:
    source = GO_OUTPUT.read_text(encoding="utf-8")

    assert "type FixedOptionDecisionBody interface {" in source
    assert "func (OpenAIDecisionsRequest) isFixedOptionDecisionBody() {}" in source
    assert (
        "func (v FixedOptionDecisionResponse) AsOpenAICompatibleDecisionsResponse() "
        "(*OpenAICompatibleDecisionsResponse, error) {"
    ) in source
    assert '\tExtra map[string]any `json:"-"`\n' in source
    assert 'unmarshalWithExtra(data, (*declared)(v), []string{"receipt"})' in source
    assert "\treturn c.stream(ctx, req)\n" in source


def test_go_enum_constants_cover_every_value() -> None:
    document = _document()
    source = GO_OUTPUT.read_text(encoding="utf-8")
    kinds = document["components"]["schemas"]["JourneyResourceKind"]["enum"]

    for value in kinds:
        constant = "JourneyResourceKind" + generator.pascal_case(
            value, initialisms=False
        )
        assert re.search(
            rf'^\t{constant} +JourneyResourceKind = "{value}"$', source, re.MULTILINE
        ), value
    assert 'PIILanguageEs PIILanguage = "es"' in source


def test_go_aligned_reproduces_gofmt_columns() -> None:
    rows = [
        (["A doc"], ["A", "int", '`json:"a"`']),
        (["Bee doc"], ["BeeLong", "*string", '`json:"bee"`']),
        ([], ["C", "[]map[string]any", '`json:"c"`']),
    ]

    assert generator.go_aligned(rows) == [
        "\t// A doc",
        '\tA int `json:"a"`',
        "\t// Bee doc",
        '\tBeeLong *string          `json:"bee"`',
        '\tC       []map[string]any `json:"c"`',
    ]


def test_go_comments_drop_quote_markup_gofmt_would_rewrite() -> None:
    assert generator.go_comment(["Request for ``POST /x`` and ''y''.", ""]) == [
        "// Request for POST /x and 'y'.",
        "//",
    ]


def test_go_rejects_a_non_string_path_parameter(no_bindings) -> None:
    document = _minimal_document()
    document["paths"]["/items/{item_id}"] = {
        "get": {
            "operationId": "read_item_get",
            "parameters": [
                {
                    "name": "item_id",
                    "in": "path",
                    "required": True,
                    "schema": {"type": "integer"},
                }
            ],
            "responses": {},
        }
    }

    with pytest.raises(generator.GenerationError, match="path parameters"):
        generator.render_go(document)


def test_go_rejects_colliding_type_names(no_bindings) -> None:
    document = _minimal_document()
    document["components"] = {
        "schemas": {
            "Thing": {
                "type": "object",
                "properties": {
                    "inner": {"type": "object", "properties": {"x": {"type": "string"}}}
                },
            },
            "ThingInner": {"type": "object", "properties": {"y": {"type": "string"}}},
        }
    }

    with pytest.raises(generator.GenerationError, match="collides"):
        generator.render_go(document)
