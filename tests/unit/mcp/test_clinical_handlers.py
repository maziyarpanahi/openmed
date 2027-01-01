"""Standalone MCP clinical handler tests with synthetic offline artifacts."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from openmed.core.schemas import OpenMedSpan, hmac_text_hash
from openmed.mcp import server as mcp_server
from openmed.mcp.tool_registry import validate_registered_tool_output

_SYNTHETIC_SURFACE = "aster syndrome alpha"
_SYNTHETIC_PRIVATE_MARKER = "synthetic-person-marker-alpha"


def _clinical_span() -> dict[str, object]:
    return OpenMedSpan(
        doc_id="synthetic-note-1301",
        start=12,
        end=12 + len(_SYNTHETIC_SURFACE),
        text_hash=hmac_text_hash(_SYNTHETIC_SURFACE, "synthetic-test-key"),
        entity_type="synthetic_condition",
        canonical_label="CONDITION",
        score=0.99,
        detector="synthetic-unit-detector",
        metadata={
            "grounding_surface": _SYNTHETIC_SURFACE,
            "nested": {"text": _SYNTHETIC_PRIVATE_MARKER},
            "synthetic": True,
            "detection": {"synthetic": True},
        },
    ).to_dict()


def _install_synthetic_vocabulary(cache_root: Path) -> None:
    vocabulary = cache_root / "grounding" / "icd10cm" / "concepts.jsonl"
    vocabulary.parent.mkdir(parents=True)
    vocabulary.write_text(
        json.dumps(
            {
                "aliases": [_SYNTHETIC_SURFACE],
                "canonical_term": "Aster syndrome",
                "concept_id": "SYN-COND-1301",
                "system": "icd10cm",
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def test_standalone_ground_and_fhir_handlers_are_deterministic_and_phi_safe(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _install_synthetic_vocabulary(tmp_path)
    monkeypatch.setenv("OPENMED_CACHE_DIR", str(tmp_path))
    span = _clinical_span()

    first = mcp_server.openmed_ground(
        spans=[deepcopy(span)],
        vocabularies=["icd10cm"],
        max_candidates=1,
    )
    second = mcp_server.openmed_ground(
        spans=[deepcopy(span)],
        vocabularies=["icd10cm"],
        max_candidates=1,
    )

    assert first == second
    assert first["status"] == "completed"
    assert first["error"] is None
    assert first["grounded_concepts"][0]["code"] == "SYN-COND-1301"
    assert first["grounded_concepts"][0]["display"] == "Aster syndrome"
    assert validate_registered_tool_output("openmed_ground", first) == first
    grounding_json = json.dumps(first, sort_keys=True)
    assert _SYNTHETIC_SURFACE not in grounding_json
    assert _SYNTHETIC_PRIVATE_MARKER not in grounding_json

    exported = mcp_server.openmed_export_fhir(
        spans=first["spans"],
        doc_id="synthetic-note-1301",
        bundle_type="collection",
    )

    assert exported["status"] == "completed"
    assert exported["error"] is None
    assert exported["resource_count"] == 1
    resource = exported["bundle"]["entry"][0]["resource"]
    assert resource["resourceType"] == "Condition"
    assert resource["code"]["coding"][0]["code"] == "SYN-COND-1301"
    assert validate_registered_tool_output("openmed_export_fhir", exported) == exported
    export_json = json.dumps(exported, sort_keys=True)
    assert _SYNTHETIC_SURFACE not in export_json
    assert _SYNTHETIC_PRIVATE_MARKER not in export_json


def test_fhir_handler_removes_direct_patient_identifier_fields() -> None:
    response = mcp_server.openmed_export_fhir(
        spans=[_clinical_span()],
        resources=[
            {
                "resourceType": "Patient",
                "id": "synthetic-patient-1301",
                "name": [{"text": _SYNTHETIC_PRIVATE_MARKER}],
                "identifier": [{"value": _SYNTHETIC_PRIVATE_MARKER}],
            }
        ],
    )

    assert response["status"] == "completed"
    patient = response["bundle"]["entry"][0]["resource"]
    assert "name" not in patient
    assert "identifier" not in patient
    assert _SYNTHETIC_PRIVATE_MARKER not in json.dumps(response, sort_keys=True)


def test_risk_handler_returns_only_aggregate_phi_safe_output() -> None:
    records = [
        {
            "age": 93,
            "city": "Synthetic Harbor Alpha",
            "condition": "Aster syndrome",
        }
    ]

    first = mcp_server.openmed_risk_score(
        spans=[_clinical_span()],
        records=deepcopy(records),
        quasi_identifiers=["age", "city"],
    )
    second = mcp_server.openmed_risk_score(
        spans=[_clinical_span()],
        records=deepcopy(records),
        quasi_identifiers=["age", "city"],
    )

    assert first == second
    assert first["status"] == "completed"
    assert first["error"] is None
    assert first["risk_report"]["detail_level"] == "aggregate_phi_safe"
    assert first["risk_report"]["record_count"] == 1
    assert first["risk_report"]["minimum_k"] == 1
    assert first["risk_report"]["singleton_record_count"] == 1
    assert validate_registered_tool_output("openmed_risk_score", first) == first
    serialized = json.dumps(first, sort_keys=True)
    assert "Synthetic Harbor Alpha" not in serialized
    assert _SYNTHETIC_PRIVATE_MARKER not in serialized
    assert "quasi_identifier_key" not in serialized


# ---------------------------------------------------------------------------
# External stage routing through the model router
# ---------------------------------------------------------------------------

_SOURCE_TEXT = "Synthetic subject Cedar Example reports aster syndrome alpha."
_GROUNDER_URL = "https://grounder.example.test/v1/complete"
_LEGACY_URL = "https://legacy-grounder.example.test/v1/complete"


def _external_output(span: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": "openmed.ground.v1",
        "status": "completed",
        "spans": [span],
        "grounded_concepts": [{"system": "ICD10CM", "code": "SYN-ROUTED-1301"}],
        "error": None,
    }


def _grounder_table(*, surface: str = "mcp", task: str = "code_lookup"):
    from openmed.service.model_router import RouteTable

    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "mcp-grounder",
                    "api_shape": "openmed_local",
                    "egress_class": "public_internet",
                    "endpoint": _GROUNDER_URL,
                }
            ],
            "routes": [
                {
                    "route_id": "mcp-grounding",
                    "surface": surface,
                    "tasks": [task],
                    "models": ["*"],
                    "providers": ["mcp-grounder"],
                    "data_class": "redacted_text",
                }
            ],
        }
    )


def _offline_gateway(monkeypatch) -> list[tuple[str, str]]:
    """Keep the privacy gateway local: no detector model, no socket."""

    import socket

    from openmed.service import privacy_gateway

    monkeypatch.setattr(privacy_gateway, "default_entity_extractor", lambda *a, **k: [])
    monkeypatch.setattr(privacy_gateway, "safety_sweep_tripwire", lambda *a, **k: [])
    monkeypatch.delenv(
        privacy_gateway.SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR, raising=False
    )

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the external stage opened a socket")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)

    calls: list[tuple[str, str]] = []

    def record(self, redacted_text: str, **_kwargs: object) -> str:
        calls.append((self.endpoint, redacted_text))
        return json.dumps(_external_output(_clinical_span()), sort_keys=True)

    monkeypatch.setattr(privacy_gateway.HttpExternalLLMTransport, "__call__", record)
    return calls


def _mock_grounder(span: dict[str, object]):
    import httpx

    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, json={"text": json.dumps(_external_output(span), sort_keys=True)}
        )

    client = httpx.Client(transport=httpx.MockTransport(handle))

    def transport(redacted_text: str, *, request_id: str, metadata: object) -> str:
        del metadata
        response = client.post(
            _GROUNDER_URL,
            json={"prompt": redacted_text, "request_id": request_id},
        )
        return response.json()["text"]

    return transport, requests


def test_external_stage_without_a_route_is_denied_with_no_network_call(
    monkeypatch,
) -> None:
    http_calls = _offline_gateway(monkeypatch)
    span = _clinical_span()

    result = mcp_server.openmed_clinical_pipeline(
        stages=["ground"],
        text=_SOURCE_TEXT,
        spans=[deepcopy(span)],
        options={"ground": {"vocabularies": ["icd10cm"]}},
        allow_external_llm=True,
    )

    assert result["status"] == "failed"
    assert result["error"]["code"] == "model_route_denied"
    assert result["error"]["stage"] == "ground"
    assert result["error"]["details"] == {
        "reason_code": "no_route",
        "provider_id": None,
        "egress_class": None,
    }
    assert http_calls == []
    assert validate_registered_tool_output("openmed_clinical_pipeline", result)
    serialized = json.dumps(result, sort_keys=True)
    assert _SOURCE_TEXT not in serialized
    assert _SYNTHETIC_SURFACE not in serialized


def test_denied_external_stage_keeps_the_output_of_the_stages_that_ran(
    monkeypatch,
) -> None:
    from openmed.mcp.workflow import execute_clinical_pipeline

    _offline_gateway(monkeypatch)
    span = _clinical_span()
    calls: list[str] = []

    def detect(artifact, stage_options):
        del stage_options
        calls.append("detect")
        return {
            "spans": artifact.public_spans(),
            "model_name": "synthetic-unit-detector",
            "entity_count": len(artifact.spans),
        }

    def unreachable(artifact, stage_options):
        del artifact, stage_options
        raise AssertionError("a stage after the denied stage ran")

    result = execute_clinical_pipeline(
        ["detect", "ground", "export"],
        text=None,
        spans=[deepcopy(span)],
        stage_handlers={"detect": detect, "ground": unreachable, "export": unreachable},
        allow_external_llm=True,
        external_stage_gateway=mcp_server._clinical_external_stage_gateway(
            None,
            route_table=_grounder_table(surface="gateway"),
        ),
    )

    assert calls == ["detect"]
    assert result["status"] == "failed"
    assert result["error"]["code"] == "model_route_denied"
    assert result["error"]["details"]["reason_code"] == "no_route"
    assert list(result["artifacts"]) == ["detect"]
    assert result["trace"] == [{"stage": "detect", "status": "completed"}]


def test_routed_external_stage_reaches_the_routed_provider(monkeypatch) -> None:
    http_calls = _offline_gateway(monkeypatch)
    monkeypatch.setenv("OPENMED_SERVICE_PRIVACY_GATEWAY_ENDPOINT", _LEGACY_URL)
    span = _clinical_span()
    transport, requests = _mock_grounder(span)
    injected: list[str] = []

    def injected_gateway() -> object:
        injected.append("gateway")
        raise AssertionError("the route table must take precedence")

    result = mcp_server.openmed_clinical_pipeline(
        stages=["ground"],
        text=_SOURCE_TEXT,
        spans=[deepcopy(span)],
        options={"ground": {"vocabularies": ["icd10cm"]}},
        allow_external_llm=True,
        privacy_gateway_provider=injected_gateway,
        model_route_table=_grounder_table(),
        model_route_transports={"mcp-grounder": transport},
    )

    assert result["status"] == "completed", result["error"]
    assert result["artifacts"]["ground"] == _external_output(span)
    assert [str(request.url) for request in requests] == [_GROUNDER_URL]
    forwarded = json.loads(json.loads(requests[0].content)["prompt"])
    assert forwarded["stage"] == "ground"
    assert "text" not in forwarded
    assert _SOURCE_TEXT not in requests[0].content.decode("utf-8")
    assert _SOURCE_TEXT not in json.dumps(result, sort_keys=True)
    assert injected == []
    assert http_calls == []


def test_routed_external_stage_builds_the_http_transport_for_the_provider(
    monkeypatch,
) -> None:
    http_calls = _offline_gateway(monkeypatch)

    result = mcp_server.openmed_clinical_pipeline(
        stages=["ground"],
        spans=[_clinical_span()],
        options={"ground": {"vocabularies": ["icd10cm"]}},
        allow_external_llm=True,
        model_route_table=_grounder_table(),
    )

    assert result["status"] == "completed", result["error"]
    assert [endpoint for endpoint, _ in http_calls] == [_GROUNDER_URL]


def test_legacy_endpoint_routes_the_external_stage_as_public_internet(
    monkeypatch,
) -> None:
    from openmed.service.model_router.routes import RouteSurface
    from openmed.service.privacy_gateway_routing import (
        LEGACY_GATEWAY_PROVIDER_ID,
        gateway_route_binding,
        gateway_route_context,
    )

    http_calls = _offline_gateway(monkeypatch)
    monkeypatch.setenv("OPENMED_SERVICE_PRIVACY_GATEWAY_ENDPOINT", _LEGACY_URL)

    result = mcp_server.openmed_clinical_pipeline(
        stages=["ground"],
        spans=[_clinical_span()],
        options={"ground": {"vocabularies": ["icd10cm"]}},
        allow_external_llm=True,
    )
    binding = gateway_route_binding(surface=RouteSurface.MCP)
    assert binding is not None
    decision = binding.select(
        gateway_route_context(RouteSurface.MCP, "code_lookup", tripwire_passed=True)
    ).decision

    assert result["status"] == "completed", result["error"]
    assert [endpoint for endpoint, _ in http_calls] == [_LEGACY_URL]
    assert decision.provider_id == LEGACY_GATEWAY_PROVIDER_ID
    assert decision.egress_class.value == "public_internet"


def test_external_stage_denial_names_the_provider_without_values(monkeypatch) -> None:
    http_calls = _offline_gateway(monkeypatch)
    table = _grounder_table()

    def no_transport(provider: object) -> None:
        del provider
        return None

    monkeypatch.setattr(
        "openmed.service.privacy_gateway_routing.http_transport_factory",
        no_transport,
    )

    result = mcp_server.openmed_clinical_pipeline(
        stages=["ground"],
        text=_SOURCE_TEXT,
        spans=[_clinical_span()],
        options={"ground": {"vocabularies": ["icd10cm"]}},
        allow_external_llm=True,
        model_route_table=table,
    )

    assert result["error"]["code"] == "model_route_denied"
    assert result["error"]["details"] == {
        "reason_code": "provider_transport_missing",
        "provider_id": "mcp-grounder",
        "egress_class": "public_internet",
    }
    serialized = json.dumps(result, sort_keys=True)
    for value in (_SOURCE_TEXT, "example.test", table.digest):
        assert value not in serialized
    assert http_calls == []


def test_external_stage_route_must_list_the_code_lookup_task(monkeypatch) -> None:
    http_calls = _offline_gateway(monkeypatch)

    result = mcp_server.openmed_clinical_pipeline(
        stages=["ground"],
        spans=[_clinical_span()],
        options={"ground": {"vocabularies": ["icd10cm"]}},
        allow_external_llm=True,
        model_route_table=_grounder_table(task="chat"),
    )

    assert result["error"]["code"] == "model_route_denied"
    assert result["error"]["details"]["reason_code"] == "task_not_allowed"
    assert http_calls == []


def test_offline_mode_denies_a_remote_external_stage(monkeypatch) -> None:
    http_calls = _offline_gateway(monkeypatch)
    monkeypatch.setenv("OPENMED_OFFLINE", "1")

    result = mcp_server.openmed_clinical_pipeline(
        stages=["ground"],
        text=_SOURCE_TEXT,
        spans=[_clinical_span()],
        options={"ground": {"vocabularies": ["icd10cm"]}},
        allow_external_llm=True,
        model_route_table=_grounder_table(),
    )

    assert result["status"] == "failed"
    assert result["error"]["code"] == "model_route_denied"
    assert result["error"]["details"]["reason_code"] == "offline_mode"
    assert http_calls == []
    assert _SOURCE_TEXT not in json.dumps(result, sort_keys=True)


def test_external_stage_reads_provider_health_from_the_runtime(monkeypatch) -> None:
    from types import SimpleNamespace

    from openmed.service.model_router import provider_circuit_key
    from openmed.service.resilience import ResilienceManager, ServiceResilienceConfig

    http_calls = _offline_gateway(monkeypatch)
    resilience = ResilienceManager(ServiceResilienceConfig(failure_threshold=1))
    resilience.record_failure(provider_circuit_key("mcp-grounder"))
    runtime = SimpleNamespace(get_resilience=lambda: resilience, config=None)

    result = mcp_server.openmed_clinical_pipeline(
        stages=["ground"],
        spans=[_clinical_span()],
        options={"ground": {"vocabularies": ["icd10cm"]}},
        allow_external_llm=True,
        runtime_provider=lambda: runtime,
        model_route_table=_grounder_table(),
    )

    assert result["error"]["code"] == "model_route_denied"
    assert result["error"]["details"] == {
        "reason_code": "no_eligible_fallback",
        "provider_id": None,
        "egress_class": None,
    }
    assert http_calls == []


def test_routed_external_stage_call_is_recorded_in_the_runtime_breaker(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from openmed.service.model_router import provider_circuit_key
    from openmed.service.resilience import ResilienceManager, ServiceResilienceConfig

    _offline_gateway(monkeypatch)
    resilience = ResilienceManager(ServiceResilienceConfig(failure_threshold=1))
    runtime = SimpleNamespace(get_resilience=lambda: resilience, config=None)

    def failing(*_args: object, **_kwargs: object) -> str:
        raise RuntimeError("synthetic outage")

    result = mcp_server.openmed_clinical_pipeline(
        stages=["ground"],
        spans=[_clinical_span()],
        options={"ground": {"vocabularies": ["icd10cm"]}},
        allow_external_llm=True,
        runtime_provider=lambda: runtime,
        model_route_table=_grounder_table(),
        model_route_transports={"mcp-grounder": failing},
    )

    assert result["error"]["code"] == "stage_execution_failed"
    assert not resilience.is_available(provider_circuit_key("mcp-grounder"))
