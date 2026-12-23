"""Policy receipts on the MCP de-identify and extract tool results (#5111)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import jsonschema
import pytest

import openmed
from openmed.core.pii import DeidentificationResult, PIIEntity
from openmed.core.schemas import load_schema, verify_policy_receipt
from openmed.mcp.tool_registry import (
    TOOL_REGISTRY,
    ToolCompatibilityError,
    ToolSchemaValidationError,
    check_tool_registry_compatibility,
    validate_registered_tool_output,
)
from openmed.processing.outputs import EntityPrediction, PredictionResult

TOOLS_JSON = Path(__file__).resolve().parents[3] / "openmed" / "interop" / "tools.json"
SYNTHETIC_NAME = "Quorra Synthfield"
SYNTHETIC_PHONE = "555-0142"
SOURCE_TEXT = f"Patient {SYNTHETIC_NAME} called from {SYNTHETIC_PHONE}."
OUTPUT_TEXT = "Patient [NAME] called from [PHONE]."
RECEIPT_TOOLS = ("openmed_deidentify", "openmed_extract_pii")


class _Runtime:
    config = None

    def get_loader(self) -> None:
        return None

    def run_model_request(self, model_name, keep_alive, operation):
        return operation()

    def loaded_models(self) -> dict[str, Any]:
        return {"models": {}}


def _call(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    pytest.importorskip("mcp")
    from openmed.mcp.server import create_mcp_server

    runtime = _Runtime()
    server = create_mcp_server(runtime_provider=lambda: runtime)
    result = asyncio.run(server.call_tool(tool, arguments))
    assert result.isError is False, result.content
    return result.structuredContent


def _span(text: str, label: str) -> tuple[int, int]:
    start = SOURCE_TEXT.index(text)
    return start, start + len(text)


def _deidentified() -> DeidentificationResult:
    entities = []
    for text, label, placeholder in (
        (SYNTHETIC_NAME, "PERSON", "[NAME]"),
        (SYNTHETIC_PHONE, "PHONE", "[PHONE]"),
    ):
        start, end = _span(text, label)
        entities.append(
            PIIEntity(
                text=text,
                label=label,
                confidence=0.97,
                start=start,
                end=end,
                entity_type=label,
                redacted_text=placeholder,
                original_text=text,
                canonical_label=label,
                action="mask",
            )
        )
    return DeidentificationResult(
        original_text=SOURCE_TEXT,
        deidentified_text=OUTPUT_TEXT,
        pii_entities=entities,
        method="mask",
        timestamp=datetime(2026, 12, 1, 12, 0, 0),
    )


def _prediction(text: str, *args: Any, **kwargs: Any) -> PredictionResult:
    entities = []
    for surface, label in ((SYNTHETIC_NAME, "first_name"), (SYNTHETIC_PHONE, "PHONE")):
        start, end = _span(surface, label)
        entities.append(
            EntityPrediction(
                text=surface, label=label, confidence=0.91, start=start, end=end
            )
        )
    return PredictionResult(
        text=text,
        entities=entities,
        model_name=str(kwargs.get("model_name") or "synthetic/pii-model"),
        timestamp="2026-12-01T12:00:00",
    )


def _assert_value_free(receipt: dict[str, Any]) -> None:
    serialized = json.dumps(receipt)
    for value in (
        SOURCE_TEXT,
        SYNTHETIC_NAME,
        "Quorra",
        "Synthfield",
        SYNTHETIC_PHONE,
        OUTPUT_TEXT,
        "[NAME]",
        "0.97",
        "0.91",
    ):
        assert value not in serialized


def _validate(tool: str, payload: dict[str, Any]) -> None:
    schema = TOOL_REGISTRY.get(tool).output_schema
    jsonschema.Draft202012Validator(schema).validate(payload)
    jsonschema.Draft202012Validator(load_schema("policy_receipt")).validate(
        payload["receipt"]
    )


def test_deidentify_tool_returns_the_library_receipt(monkeypatch):
    library = _deidentified()
    monkeypatch.setattr(openmed, "deidentify", lambda text, **kwargs: library)

    payload = _call("openmed_deidentify", {"text": SOURCE_TEXT, "method": "mask"})

    _validate("openmed_deidentify", payload)
    receipt = payload["receipt"]
    assert receipt == library.receipt.to_dict()
    assert receipt["receipt_type"] == "deidentification"
    assert receipt["counts"] == {
        "actions.mask": 2,
        "entities": 2,
        "entities.PERSON": 1,
        "entities.PHONE": 1,
    }
    # The MCP server holds no receipt key, so the receipt is unsigned.
    assert receipt["signature"] is None
    assert receipt["digests"] == {}
    assert verify_policy_receipt(receipt, b"any-key").reason_code == (
        "receipt_unsigned"
    )
    _assert_value_free(receipt)


def test_deidentify_tool_derives_a_receipt_for_a_bare_result(monkeypatch):
    monkeypatch.setattr(
        openmed,
        "deidentify",
        lambda text, **kwargs: {
            "original_text": text,
            "deidentified_text": OUTPUT_TEXT,
            "pii_entities": [],
            "method": kwargs["method"],
            "timestamp": "2026-12-01",
            "num_entities_redacted": 0,
            "metadata": {},
            "audit_report": None,
        },
    )

    payload = _call(
        "openmed_deidentify", {"text": SOURCE_TEXT, "method": "replace", "lang": "fr"}
    )

    _validate("openmed_deidentify", payload)
    receipt = payload["receipt"]
    assert receipt["counts"] == {"entities": 0}
    assert receipt["labels"] == {"language": "fr", "method": "replace"}
    assert receipt["flags"] == {"mapping_returned": False}
    _assert_value_free(receipt)


def test_extract_tool_returns_an_extraction_receipt(monkeypatch):
    monkeypatch.setattr(openmed, "extract_pii", _prediction)

    payload = _call(
        "openmed_extract_pii",
        {"text": SOURCE_TEXT, "model_name": "synthetic/pii-model"},
    )

    _validate("openmed_extract_pii", payload)
    receipt = payload["receipt"]
    assert receipt["receipt_type"] == "pii_extraction"
    assert receipt["source_schema"] == "openmed.pii_extraction_result.v1"
    assert receipt["decision"] == "completed"
    assert receipt["counts"] == {
        "entities": 2,
        "entities.FIRST_NAME": 1,
        "entities.PHONE": 1,
    }
    assert receipt["labels"]["model.id"] == "synthetic:pii-model"
    assert receipt["labels"]["language"] == "en"
    assert receipt["flags"] == {"detector.ml": True}
    assert receipt["policy"] is None
    assert receipt["signature"] is None
    _assert_value_free(receipt)


def test_receipt_is_required_by_both_output_schemas():
    for tool in RECEIPT_TOOLS:
        spec = TOOL_REGISTRY.get(tool)
        assert spec.version == "2.0.0"
        assert "receipt" in spec.output_schema["required"]
        receipt_schema = spec.output_schema["properties"]["receipt"]
        assert receipt_schema["type"] == "object"
        assert "$ref" not in json.dumps(receipt_schema)

    analyze = TOOL_REGISTRY.get("openmed_analyze_text")
    assert analyze.version == "1.0.0"
    assert "receipt" not in analyze.output_schema["properties"]


def test_receipt_free_output_fails_the_new_schema():
    payload = _deidentified().to_dict()
    payload.pop("receipt")
    with pytest.raises(ToolSchemaValidationError, match="receipt"):
        validate_registered_tool_output("openmed_deidentify", payload)


def test_version_bump_records_the_schema_change():
    current = list(TOOL_REGISTRY.latest_specs())
    previous = []
    for spec in current:
        if spec.name not in RECEIPT_TOOLS:
            previous.append(spec)
            continue
        output = json.loads(json.dumps(spec.output_schema))
        output["properties"].pop("receipt")
        output["required"].remove("receipt")
        previous.append(replace(spec, output_schema=output, version="1.0.0"))

    check_tool_registry_compatibility(previous, current)

    # Negative control: the same change without the version bump fails.
    unbumped = [
        replace(spec, version="1.0.0") if spec.name in RECEIPT_TOOLS else spec
        for spec in current
    ]
    with pytest.raises(ToolCompatibilityError, match="without version bump"):
        check_tool_registry_compatibility(previous, unbumped)


def test_committed_tools_document_carries_the_bumped_contracts():
    document = json.loads(TOOLS_JSON.read_text(encoding="utf-8"))
    tools = {tool["name"]: tool for tool in document["tools"]}
    for name in RECEIPT_TOOLS:
        assert tools[name]["version"] == "2.0.0"
        assert "receipt" in tools[name]["output_schema"]["required"]
