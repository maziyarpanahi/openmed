"""REST and MCP spans carry typed ``EvidenceRef`` locators (#5104)."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from openmed.core.schemas import OpenMedSpan, hmac_text_hash, load_schema
from openmed.core.schemas.span import span_text_locator
from openmed.mcp import server as mcp_server
from openmed.mcp.tool_registry import (
    CLINICAL_WORKFLOW_NAME,
    SPAN_EVIDENCE_TOOL_VERSION,
    TOOL_REGISTRY,
    ToolCompatibilityError,
    ToolSpec,
    check_tool_registry_compatibility,
)
from openmed.mcp.workflow import ClinicalPipelineArtifact
from openmed.processing.outputs import EntityPrediction, PredictionResult
from openmed.service import runtime as service_runtime
from openmed.service.app import create_app
from scripts.export_openapi import DEFAULT_OUTPUT_PATH as OPENAPI_PATH

SYNTHETIC_MARKER = "Zyx Synthetic"
SPAN_VALIDATOR = Draft202012Validator(load_schema("span"))
OUTPUT_SCHEMA_VERSIONS = {
    "openmed_clinical_pipeline": "openmed.clinical_pipeline.v2",
    "openmed_export_fhir": "openmed.export_fhir.v2",
    "openmed_ground": "openmed.ground.v2",
    "openmed_risk_score": "openmed.risk_score.v2",
}
SPAN_TOOLS = tuple(OUTPUT_SCHEMA_VERSIONS)


class _FakeLoader:
    def __init__(self, config: Any) -> None:
        self.config = config

    def resolve_model_name(self, model_name: str) -> str:
        return model_name

    def loaded_models(self) -> dict[str, Any]:
        return {}

    def unload_model(self, model_name: str) -> dict[str, Any]:
        return {"model_name": model_name, "models": 0, "tokenizers": 0, "pipelines": 0}

    def unload_all_models(self) -> dict[str, int]:
        return {"models": 0, "tokenizers": 0, "pipelines": 0}


def _marker_prediction(text: str, *args: Any, **kwargs: Any) -> PredictionResult:
    del args
    start = text.find(SYNTHETIC_MARKER)
    entities = []
    if start >= 0:
        entities.append(
            EntityPrediction(
                text=SYNTHETIC_MARKER,
                label="NAME",
                confidence=0.99,
                start=start,
                end=start + len(SYNTHETIC_MARKER),
            )
        )
    return PredictionResult(
        text=text,
        entities=entities,
        model_name=str(kwargs.get("model_name") or "stub"),
        timestamp=datetime.now().isoformat(),
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    for name in (
        "OPENMED_SERVICE_PRELOAD_MODELS",
        "OPENMED_SERVICE_KEEP_ALIVE",
        "OPENMED_SERVICE_CORS_ORIGINS",
        "OPENMED_SERVICE_TRUSTED_HOSTS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(service_runtime, "ModelLoader", _FakeLoader)
    with TestClient(
        create_app(), base_url="http://127.0.0.1", raise_server_exceptions=False
    ) as test_client:
        yield test_client


def _assert_own_locator(span: dict[str, Any]) -> None:
    assert span["schema_version"] == 2
    assert span["evidence"] == [
        {
            "schema_version": 1,
            "kind": "text_span",
            "evidence_type": "text",
            "digest": span["text_hash"],
            "location": {"start": span["start"], "end": span["end"]},
        }
    ]


def _openapi() -> dict[str, Any]:
    # The committed document; test_openapi_spec.py keeps it in sync with the app.
    return json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))


def test_openapi_publishes_span_and_evidence_ref_components() -> None:
    spec = _openapi()
    schemas = spec["components"]["schemas"]

    evidence = schemas["OpenMedSpan"]["properties"]["evidence"]
    assert evidence["type"] == "array"
    assert evidence["items"] == {"$ref": "#/components/schemas/EvidenceRef"}
    assert "$defs" not in schemas["OpenMedSpan"]
    expected_ref = load_schema("evidence_ref")
    assert schemas["EvidenceRef"]["properties"] == expected_ref["properties"]
    assert schemas["EvidenceRef"]["required"] == expected_ref["required"]
    assert set(schemas["OpenMedSpan"]["required"]) == set(
        load_schema("span")["required"]
    )


def test_stream_route_documents_final_event_spans() -> None:
    spec = _openapi()
    content = spec["paths"]["/pii/deidentify/stream"]["post"]["responses"]["200"][
        "content"
    ]
    event = content["application/x-ndjson"]["schema"]
    assert event["properties"]["spans"]["items"] == {
        "$ref": "#/components/schemas/OpenMedSpan"
    }
    assert event["properties"]["type"]["enum"] == ["chunk", "final", "error", "receipt"]
    assert "receipt_type" in event["properties"]["receipt"]["required"]


@patch("openmed.core.pii.extract_pii", side_effect=_marker_prediction)
def test_stream_final_event_spans_carry_value_free_locators(
    _mock_extract: Any, client: TestClient
) -> None:
    text = f"Patient {SYNTHETIC_MARKER} reviewed the synthetic plan."
    with client.stream(
        "POST", "/pii/deidentify/stream", json={"text": text, "method": "mask"}
    ) as response:
        assert response.status_code == 200
        events = [json.loads(line) for line in response.iter_lines() if line]

    assert [event["type"] for event in events[-2:]] == ["final", "receipt"]
    assert sum(event["type"] == "receipt" for event in events) == 1
    assert "receipt" in events[-1]
    assert SYNTHETIC_MARKER not in json.dumps(events[-1])
    final = events[-2]
    assert final["type"] == "final"
    assert len(final["spans"]) == 1
    span = final["spans"][0]
    SPAN_VALIDATOR.validate(span)
    _assert_own_locator(span)
    assert (span["start"], span["end"]) == (
        text.index(SYNTHETIC_MARKER),
        text.index(SYNTHETIC_MARKER) + len(SYNTHETIC_MARKER),
    )
    assert SYNTHETIC_MARKER not in json.dumps(final)


def test_mcp_detect_stage_spans_carry_own_locator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    note = f"Assessment: {SYNTHETIC_MARKER} has no synthetic finding."
    start = note.index(SYNTHETIC_MARKER)

    def analyze(text: str, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        return {
            "text": text,
            "entities": [
                {
                    "text": SYNTHETIC_MARKER,
                    "label": "NAME",
                    "confidence": 0.97,
                    "start": start,
                    "end": start + len(SYNTHETIC_MARKER),
                    "metadata": {},
                }
            ],
            "model_name": "synthetic-offline-model",
        }

    monkeypatch.setattr(mcp_server, "openmed_analyze_text", analyze)
    artifact = ClinicalPipelineArtifact(text=note)
    payload = mcp_server._clinical_detect_stage(artifact, {}, runtime_provider=None)

    (span,) = payload["spans"]
    SPAN_VALIDATOR.validate(span)
    _assert_own_locator(span)
    assert span["metadata"]["detection"] == {"pipeline_stage": "detect"}
    assert SYNTHETIC_MARKER not in json.dumps(payload)


def test_mcp_span_inputs_keep_locators_intact() -> None:
    start, end = 5, 5 + len(SYNTHETIC_MARKER)
    text_hash = hmac_text_hash(SYNTHETIC_MARKER, "synthetic-test-key")
    span = OpenMedSpan(
        doc_id="synthetic-note",
        start=start,
        end=end,
        text_hash=text_hash,
        entity_type="NAME",
        canonical_label="PERSON",
        policy_label="DIRECT_IDENTIFIER",
        evidence=span_text_locator(start, end, text_hash),
    )
    validated, (safe,) = mcp_server._prepare_clinical_spans([span.to_dict()])
    assert validated == [span]
    assert safe["evidence"] == span.to_dict()["evidence"]
    _assert_own_locator(safe)


@pytest.mark.parametrize("name", SPAN_TOOLS)
def test_span_bearing_tools_are_on_a_new_major_version(name: str) -> None:
    spec = TOOL_REGISTRY.get(name)
    assert spec.version == SPAN_EVIDENCE_TOOL_VERSION == "2.0.0"
    assert '"evidence_type"' in json.dumps(
        [spec.input_schema, spec.output_schema], sort_keys=True
    )
    assert spec.output_schema["properties"]["schema_version"]["enum"] == [
        OUTPUT_SCHEMA_VERSIONS[name]
    ]


def test_clinical_workflow_artifacts_move_to_v2_schema_ids() -> None:
    workflow = TOOL_REGISTRY.get_workflow(CLINICAL_WORKFLOW_NAME)
    assert workflow.version == "2.0.0"
    ids = {artifact.name: artifact.schema_id for artifact in workflow.artifacts}
    assert ids["deidentify"] == "openmed.deidentified_handoff.v1"
    for name in ("detect", "context", "sections", "relations"):
        assert ids[name] == f"openmed.clinical_artifact.{name}.v2"
    assert ids["ground"] == "openmed.ground.v2"
    assert ids["export"] == "openmed.export_fhir.v2"
    assert ids["risk"] == "openmed.risk_score.v2"


def _as_4x(schema: Any) -> Any:
    """Rewrite a 5.0 tool schema to its 4.x shape.

    Embedded span ``evidence`` becomes the free-form object and the output
    ``schema_version`` tokens go back to ``.v1``.
    """
    if isinstance(schema, dict):
        rewritten = {key: _as_4x(value) for key, value in schema.items()}
        properties = rewritten.get("properties")
        if isinstance(properties, dict) and {"text_hash", "evidence"} <= set(
            properties
        ):
            properties["evidence"] = {"type": "object"}
        return rewritten
    if isinstance(schema, list):
        return [_as_4x(item) for item in schema]
    if isinstance(schema, str) and schema in OUTPUT_SCHEMA_VERSIONS.values():
        return schema.removesuffix(".v2") + ".v1"
    return schema


def _respec(spec: ToolSpec, *, version: str, legacy: bool) -> ToolSpec:
    transform = _as_4x if legacy else copy.deepcopy
    return ToolSpec(
        name=spec.name,
        title=spec.title,
        description=spec.description,
        input_schema=transform(spec.input_schema),
        output_schema=transform(spec.output_schema),
        parameters=spec.parameters,
        read_only_hint=spec.read_only_hint,
        destructive_hint=spec.destructive_hint,
        idempotent_hint=spec.idempotent_hint,
        open_world_hint=spec.open_world_hint,
        version=version,
    )


@pytest.mark.parametrize("name", SPAN_TOOLS)
def test_typed_evidence_needs_the_major_bump(name: str) -> None:
    current = TOOL_REGISTRY.get(name)
    previous = _respec(current, version="1.0.0", legacy=True)

    check_tool_registry_compatibility([previous], [current])
    with pytest.raises(ToolCompatibilityError, match="major version bump"):
        check_tool_registry_compatibility(
            [previous], [_respec(current, version="1.1.0", legacy=False)]
        )
