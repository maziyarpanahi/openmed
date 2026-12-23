"""gRPC and GraphQL carry span evidence as typed ``EvidenceRef`` locators."""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import grpc
import pytest
from fastapi.testclient import TestClient
from google.protobuf import descriptor_pb2

import openmed
from openmed.core.pii import DeidentificationResult, PIIEntity
from openmed.core.schemas import EvidenceRef, OpenMedSpan, hmac_text_hash, load_schema
from openmed.core.schemas.span import (
    SPAN_EVIDENCE_MAPPING,
    SpanEvidenceError,
    parse_span_evidence,
    span_text_locator,
)
from openmed.service import api_compatibility as gate
from openmed.service import grpc_server
from openmed.service import runtime as service_runtime
from openmed.service.app import _pii_deidentify_payload, create_app
from openmed.service.graphql_schema import OpenMedSpanType
from openmed.service.proto.generated import openmed_pb2, openmed_pb2_grpc
from openmed.service.schemas import PIIDeidentifyRequest
from scripts.codegen.span_graphql import camel_case

ROOT = Path(__file__).resolve().parents[3]
SOURCE_TEXT = "Patient Rowan Example visited cardiology."
SURFACE = "Rowan Example"
START = SOURCE_TEXT.index(SURFACE)
END = START + len(SURFACE)
KEY = "synthetic-rpc-key"
TEXT_HASH = hmac_text_hash(SURFACE, KEY)
RULE_PACK = EvidenceRef.for_json("synthetic_rule_pack", {"version": 1})
GRAPHQL_EVIDENCE_QUERY = """
query Spans($deidentify: DeidentifyInput!) {
  deidentify(input: $deidentify) {
    spans {
      start end textHash
      evidence {
        schemaVersion kind evidenceType digest mediaType evidenceSchema locator
        location { start end }
      }
    }
  }
}
"""


class FakeLoader:
    """Loader double; the fake de-identifier never loads a model."""

    def __init__(self, config: Any) -> None:
        self.config = config

    def resolve_model_name(self, model_name: str) -> str:
        return model_name

    def loaded_models(self) -> dict[str, Any]:
        return {}


class _ResultWithSpans:
    """A de-identification result whose payload carries canonical spans."""

    def __init__(self, spans: list[dict[str, Any]]) -> None:
        self._spans = spans
        self._result = DeidentificationResult(
            original_text=SOURCE_TEXT,
            deidentified_text="Patient [NAME] visited cardiology.",
            pii_entities=[
                PIIEntity(
                    text=SURFACE,
                    label="NAME",
                    confidence=0.98,
                    start=START,
                    end=END,
                    entity_type="NAME",
                    redacted_text="[NAME]",
                    canonical_label="PERSON",
                    evidence={"raw_label": "NAME", "language": "en"},
                    action="mask",
                )
            ],
            method="mask",
            timestamp=datetime(2026, 1, 1, 12, 0, 0),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = self._result.to_dict()
        payload["spans"] = copy.deepcopy(self._spans)
        return payload


def _span(evidence: tuple[EvidenceRef, ...] | None = None) -> OpenMedSpan:
    return OpenMedSpan(
        doc_id="synthetic-rpc-doc",
        start=START,
        end=END,
        text_hash=TEXT_HASH,
        entity_type="NAME",
        canonical_label="PERSON",
        detector="rules:synthetic",
        evidence=(
            (*span_text_locator(START, END, TEXT_HASH), RULE_PACK)
            if evidence is None
            else evidence
        ),
        action="mask",
        replacement="[NAME]",
        metadata={"detection": {"rule": "synthetic_name"}},
    )


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    for name in (
        "OPENMED_SERVICE_PRELOAD_MODELS",
        "OPENMED_SERVICE_KEEP_ALIVE",
        "OPENMED_SERVICE_MAX_RESIDENT_MODELS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(service_runtime, "ModelLoader", FakeLoader)
    return service_runtime.ServiceRuntime.from_env()


def _fake_deidentify(monkeypatch: pytest.MonkeyPatch, spans: list[dict[str, Any]]):
    monkeypatch.setattr(
        openmed, "deidentify", lambda *args, **kwargs: _ResultWithSpans(spans)
    )


def _evidence_ref_to_rest(message: openmed_pb2.EvidenceRef) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": message.schema_version,
        "kind": message.kind,
        "evidence_type": message.evidence_type,
        "digest": message.digest,
    }
    for name in ("media_type", "evidence_schema", "locator"):
        if message.HasField(name):
            payload[name] = getattr(message, name)
    if message.HasField("location"):
        payload["location"] = {
            "start": message.location.start,
            "end": message.location.end,
        }
    return payload


# ---------------------------------------------------------------------------
# gRPC


def test_grpc_deidentify_returns_typed_locators_matching_rest(
    runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_deidentify(monkeypatch, [_span().to_dict()])
    rest_payload = _pii_deidentify_payload(
        PIIDeidentifyRequest(text=SOURCE_TEXT, method="mask", lang="en"), runtime
    )
    server = grpc_server.create_grpc_server(runtime=runtime, max_workers=2)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    try:
        response = openmed_pb2_grpc.OpenMedServiceStub(channel).Deidentify(
            openmed_pb2.DeidentifyRequest(text=SOURCE_TEXT, method="mask", lang="en")
        )
    finally:
        channel.close()
        server.stop(0).wait()

    (rest_span,) = rest_payload["spans"]
    (span,) = response.spans
    assert span.schema_version == 2
    assert [_evidence_ref_to_rest(ref) for ref in span.evidence] == (
        rest_span["evidence"]
    )
    locator, document = span.evidence
    assert (locator.kind, locator.digest) == ("text_span", TEXT_HASH)
    assert (locator.location.start, locator.location.end) == (START, END)
    assert not document.HasField("location")
    assert SURFACE.encode("utf-8") not in span.SerializeToString()


def test_span_message_reserves_the_struct_evidence_number() -> None:
    proto = descriptor_pb2.DescriptorProto()
    openmed_pb2.OpenMedSpan.DESCRIPTOR.CopyToProto(proto)
    evidence = openmed_pb2.OpenMedSpan.DESCRIPTOR.fields_by_name["evidence"]

    assert [(item.start, item.end) for item in proto.reserved_range] == [(12, 13)]
    assert evidence.number == 18
    assert evidence.message_type.full_name == "openmed.service.v1.EvidenceRef"
    assert 12 not in {
        field.number for field in openmed_pb2.OpenMedSpan.DESCRIPTOR.fields
    }


def test_pii_entity_keeps_its_audit_evidence_struct() -> None:
    evidence = openmed_pb2.PIIEntity.DESCRIPTOR.fields_by_name["evidence"]

    assert evidence.number == 10
    assert evidence.message_type.full_name == "google.protobuf.Struct"


def test_evidence_ref_message_mirrors_the_evidence_ref_schema() -> None:
    schema = load_schema("evidence_ref")
    message = openmed_pb2.EvidenceRef.DESCRIPTOR

    assert set(message.fields_by_name) == set(schema["properties"])
    assert set(openmed_pb2.EvidenceLocation.DESCRIPTOR.fields_by_name) == set(
        schema["properties"]["location"]["properties"]
    )
    optional = set(schema["properties"]) - set(schema["required"]) - {"location"}
    for name in optional:
        assert message.fields_by_name[name].has_presence, name


def test_grpc_span_with_mapping_evidence_fails_closed_without_values() -> None:
    stale = _span().to_dict()
    stale["evidence"] = {"rule": "synthetic_name", "surface": SURFACE}

    with pytest.raises(SpanEvidenceError) as caught:
        grpc_server._openmed_span(stale)

    assert caught.value.reason_code == SPAN_EVIDENCE_MAPPING
    assert SURFACE not in str(caught.value)


def test_grpc_span_without_evidence_has_no_locators() -> None:
    message = grpc_server._openmed_span(_span(evidence=()).to_dict())

    assert list(message.evidence) == []


# ---------------------------------------------------------------------------
# GraphQL


@pytest.fixture
def graphql_client(runtime, monkeypatch: pytest.MonkeyPatch):
    with TestClient(
        create_app(), base_url="http://127.0.0.1", raise_server_exceptions=False
    ) as client:
        yield client


def _graphql_ref(ref: dict[str, Any]) -> dict[str, Any]:
    return {
        "schemaVersion": ref["schema_version"],
        "kind": ref["kind"],
        "evidenceType": ref["evidence_type"],
        "digest": ref["digest"],
        "mediaType": ref.get("media_type"),
        "evidenceSchema": ref.get("evidence_schema"),
        "locator": ref.get("locator"),
        "location": ref.get("location"),
    }


def test_graphql_span_evidence_is_typed_and_matches_rest(
    graphql_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    span = _span().to_dict()
    _fake_deidentify(monkeypatch, [span])

    response = graphql_client.post(
        "/graphql",
        json={
            "query": GRAPHQL_EVIDENCE_QUERY,
            "variables": {"deidentify": {"text": SOURCE_TEXT}},
        },
    )

    assert response.status_code == 200, response.text
    (returned,) = response.json()["data"]["deidentify"]["spans"]
    assert returned["evidence"] == [_graphql_ref(ref) for ref in span["evidence"]]
    assert returned["evidence"][0]["location"] == {"start": START, "end": END}
    assert SURFACE not in json.dumps(returned)


def test_graphql_canonical_span_with_mapping_evidence_is_refused(
    graphql_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = _span().to_dict()
    stale["evidence"] = {"rule": "synthetic_name", "surface": SURFACE}
    _fake_deidentify(monkeypatch, [stale])

    response = graphql_client.post(
        "/graphql",
        json={
            "query": GRAPHQL_EVIDENCE_QUERY,
            "variables": {"deidentify": {"text": SOURCE_TEXT}},
        },
    )

    body = response.json()
    assert body.get("errors")
    assert body.get("data") is None
    assert SURFACE not in response.text


def test_entity_fallback_spans_carry_no_locators() -> None:
    entity = {"label": "NAME", "start": START, "end": END, "evidence": {"x": 1}}

    view = OpenMedSpanType.from_mapping(entity, from_entity=True)

    assert view.evidence == []
    with pytest.raises(SpanEvidenceError):
        OpenMedSpanType.from_mapping(entity)


def test_sdl_snapshot_types_span_evidence_as_evidence_ref() -> None:
    from graphql import build_schema

    sdl = (ROOT / "docs" / "api" / "graphql-schema.graphql").read_text("utf-8")
    schema = build_schema(sdl)
    span = schema.get_type("OpenMedSpan")
    evidence_ref = schema.get_type("EvidenceRef")
    properties = load_schema("evidence_ref")["properties"]

    assert "  evidence: [EvidenceRef!]!\n" in sdl
    assert str(span.fields["evidence"].type) == "[EvidenceRef!]!"
    assert set(evidence_ref.fields) == {camel_case(name) for name in properties}
    assert str(evidence_ref.fields["location"].type) == "EvidenceLocation"


def test_parse_span_evidence_accepts_refs_and_their_json() -> None:
    refs = (*span_text_locator(START, END, TEXT_HASH), RULE_PACK)

    assert parse_span_evidence(None) == ()
    assert parse_span_evidence(list(refs)) == refs
    assert parse_span_evidence([ref.to_dict() for ref in refs]) == refs
    with pytest.raises(SpanEvidenceError):
        parse_span_evidence({"refs": []})


# ---------------------------------------------------------------------------
# Compatibility gate classification


def test_gate_classifies_the_graphql_evidence_retype_as_breaking() -> None:
    after = (ROOT / "docs" / "api" / "baselines" / "graphql-schema.graphql").read_text(
        "utf-8"
    )
    before = after.replace("  evidence: [EvidenceRef!]!\n", "  evidence: JSON!\n")

    report = gate.compare_graphql_schemas(before, after)

    assert [
        (issue.change, issue.type_name, issue.member) for issue in report.breaking
    ] == [("field_type_changed", "OpenMedSpan", "evidence")]


def test_gate_classifies_the_proto_evidence_move_as_breaking() -> None:
    baseline = gate.DEFAULT_PROTO_BASELINE_PATH
    after = json.loads(baseline.read_text(encoding="utf-8"))
    before = copy.deepcopy(after)
    before["messages"] = [
        message
        for message in before["messages"]
        if message["name"]
        not in {"openmed.service.v1.EvidenceRef", "openmed.service.v1.EvidenceLocation"}
    ]
    (span,) = [
        message
        for message in before["messages"]
        if message["name"] == "openmed.service.v1.OpenMedSpan"
    ]
    span.pop("reserved_numbers")
    (evidence,) = [field for field in span["fields"] if field["name"] == "evidence"]
    evidence.update(number=12, type_name="google.protobuf.Struct")
    evidence.pop("cardinality")

    report = gate.compare_proto_contracts(before, after)

    assert [
        (issue.change, issue.member, issue.field_number) for issue in report.breaking
    ] == [("field_number_changed", "evidence", 12)]
