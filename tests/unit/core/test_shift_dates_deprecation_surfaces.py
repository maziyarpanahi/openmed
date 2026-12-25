"""Every public surface that accepts the shift_dates alias warns before 5.0.

Each surface warns once, at the caller's line, and stays quiet for method-only
calls, including the internal layers that forward a caller's arguments.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import warnings
from datetime import datetime
from pathlib import Path

import httpx
import pytest

import openmed
from openmed.core.document_stream import DocumentStreamDeidentifier
from openmed.core.pipeline import Pipeline
from openmed.core.streaming import StreamingDeidentifier, deidentify_stream
from openmed.interop.gateway import PrivacyGatewayConfig
from openmed.processing.outputs import EntityPrediction, PredictionResult
from openmed.service.client import OpenMedClient, PIIDeidentifyRequest
from openmed.service.graphql_schema import DeidentifyInput

ROOT = Path(__file__).resolve().parents[3]
TEXT = "DOB 01/15/2020"
NOTICE = 'Use method="shift_dates" instead.'


def _prediction(text: str, *_: object, **__: object) -> PredictionResult:
    start = text.find("01/15/2020")
    entities = [] if start < 0 else [EntityPrediction("01/15/2020", "DATE", 1.0)]
    if entities:
        entities[0].start, entities[0].end = start, start + 10
    return PredictionResult(
        text=text,
        entities=entities,
        model_name="stub",
        timestamp=datetime(2026, 1, 1).isoformat(),
    )


def _pipeline() -> Pipeline:
    return Pipeline(model_detector=_prediction, use_safety_sweep=False)


def _alias_warnings(record: list[warnings.WarningMessage]) -> list:
    return [
        notice
        for notice in record
        if issubclass(notice.category, DeprecationWarning)
        and "'shift_dates'" in str(notice.message)
    ]


def _record(call):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        value = call()
    return value, _alias_warnings(record)


@pytest.fixture
def stub_model(monkeypatch):
    monkeypatch.setattr("openmed.core.pii.extract_pii", _prediction)


def test_deidentify_warns_once_through_the_pipeline(stub_model):
    _, notices = _record(
        lambda: openmed.deidentify(TEXT, shift_dates=True, date_shift_days=30)
    )
    assert len(notices) == 1
    assert notices[0].filename == __file__
    assert NOTICE in str(notices[0].message)


def test_async_deidentify_warns_once_at_the_caller(stub_model):
    async def caller():
        return await openmed.adeidentify(TEXT, shift_dates=True, date_shift_days=30)

    # The worker thread inherits the context, so deidentify stays quiet there.
    result, notices = _record(lambda: asyncio.run(caller()))
    assert result.deidentified_text == "DOB 02/14/2020"
    assert len(notices) == 1
    assert "adeidentify" in str(notices[0].message)
    assert notices[0].filename == __file__


def test_pipeline_run_warns_and_method_calls_stay_quiet():
    pipeline = _pipeline()
    shifted, notices = _record(
        lambda: pipeline.run(TEXT, shift_dates=True, date_shift_days=30)
    )
    assert len(notices) == 1 and "Pipeline.run" in str(notices[0].message)
    assert notices[0].filename == __file__
    canonical, quiet = _record(
        lambda: pipeline.run(TEXT, method="shift_dates", date_shift_days=30)
    )
    assert quiet == []
    assert shifted.redacted_text == canonical.redacted_text


@pytest.mark.parametrize(
    "factory",
    [
        lambda **kw: StreamingDeidentifier(pipeline=_pipeline(), **kw),
        lambda **kw: DocumentStreamDeidentifier(pipeline=_pipeline(), **kw),
    ],
    ids=["streaming", "document-stream"],
)
def test_streaming_constructors_warn_once_for_the_whole_stream(factory):
    def stream(**kw):
        streamer = factory(**kw)
        if isinstance(streamer, StreamingDeidentifier):
            events = [*streamer.feed(TEXT + " "), *streamer.flush()]
            return "".join(event.redacted_text for event in events)
        return streamer.run([TEXT]).redacted_text

    shifted, notices = _record(lambda: stream(shift_dates=True, date_shift_days=30))
    assert len(notices) == 1 and notices[0].filename == __file__
    assert "__init__" in str(notices[0].message)
    canonical, quiet = _record(lambda: stream(method="shift_dates", date_shift_days=30))
    assert quiet == []
    assert shifted == canonical


def test_stream_helper_without_the_alias_stays_quiet():
    _, quiet = _record(
        lambda: list(deidentify_stream([TEXT], pipeline=_pipeline(), method="mask"))
    )
    assert quiet == []


@pytest.mark.parametrize(
    ("build", "copy"),
    [
        (
            lambda **kw: PrivacyGatewayConfig(**kw),
            lambda config: dataclasses.replace(config, method="replace"),
        ),
        (
            lambda **kw: PIIDeidentifyRequest(text=TEXT, **kw),
            lambda request: dataclasses.replace(request, method="replace"),
        ),
        (
            lambda **kw: DeidentifyInput(text=TEXT, **kw),
            lambda graphql_input: graphql_input.to_request(),
        ),
    ],
    ids=["gateway-config", "client-request", "graphql-input"],
)
def test_data_class_fields_warn_only_for_a_set_value(build, copy):
    value, notices = _record(lambda: build(shift_dates=True))
    assert len(notices) == 1 and notices[0].filename == __file__
    for quiet_call in (
        lambda: build(),
        lambda: build(shift_dates=None),
        lambda: copy(build()),
    ):
        _, quiet = _record(quiet_call)
        assert quiet == []
    assert value.shift_dates is True


def test_rest_client_method_warns_once_and_still_sends_the_alias():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"deidentified_text": "DOB [DATE]"})

    with OpenMedClient(transport=httpx.MockTransport(handler)) as client:
        _, notices = _record(lambda: client.deidentify(TEXT, shift_dates=True))
        _, quiet = _record(lambda: client.deidentify(TEXT, method="shift_dates"))
    assert len(notices) == 1 and notices[0].filename == __file__
    assert "OpenMedClient.deidentify" in str(notices[0].message)
    assert quiet == []
    assert bodies[0]["shift_dates"] is True
    assert "shift_dates" not in bodies[1] or bodies[1]["shift_dates"] is None


def test_mcp_tool_warns_only_for_a_value_the_client_set(monkeypatch):
    from types import SimpleNamespace

    from openmed.mcp.server import openmed_deidentify

    runtime = SimpleNamespace(
        config=None,
        get_loader=lambda: None,
        run_model_request=lambda model, keep_alive, fn: fn(),
    )
    monkeypatch.setattr(
        openmed,
        "deidentify",
        lambda text, **kw: {
            "original_text": text,
            "deidentified_text": "sample",
            "pii_entities": [],
            "method": kw["method"],
            "timestamp": "2026-01-01",
            "num_entities_redacted": 0,
            "metadata": {},
            "audit_report": None,
        },
    )
    _, notices = _record(
        lambda: openmed_deidentify(
            "sample", shift_dates=True, runtime_provider=lambda: runtime
        )
    )
    assert len(notices) == 1
    # MCP fills in every argument, so an explicit default must stay quiet.
    _, quiet = _record(
        lambda: openmed_deidentify(
            "sample", shift_dates=None, runtime_provider=lambda: runtime
        )
    )
    assert quiet == []


def test_rest_contract_marks_every_shift_dates_field_deprecated():
    document = json.loads((ROOT / "docs/api/openapi.json").read_text())
    schemas = document["components"]["schemas"]
    for name in (
        "PIIDeidentifyRequest",
        "PIIDeidentifyStreamRequest",
        "DeidentifyJobRequest",
    ):
        assert schemas[name]["properties"]["shift_dates"]["deprecated"] is True


def test_removals_ledger_lists_every_warning_surface():
    rows = json.loads((ROOT / "docs/migration/5.0-removals.json").read_text())
    row = next(row for row in rows if row["id"] == "shift-dates-alias")
    assert row["status"] == "deprecated"
    assert row["symbols"] == {
        "openmed/aio.py": ["adeidentify.shift_dates"],
        "openmed/core/document_stream.py": [
            "DocumentStreamDeidentifier.__init__.shift_dates"
        ],
        "openmed/core/pii.py": ["deidentify.shift_dates"],
        "openmed/core/pipeline.py": ["Pipeline.run.shift_dates"],
        "openmed/core/streaming.py": ["StreamingDeidentifier.__init__.shift_dates"],
        "openmed/interop/gateway.py": ["PrivacyGatewayConfig.shift_dates"],
        "openmed/mcp/server.py": ["openmed_deidentify.shift_dates"],
        "openmed/service/client.py": [
            "OpenMedClient.deidentify.shift_dates",
            "PIIDeidentifyRequest.shift_dates",
        ],
        "openmed/service/graphql_schema.py": ["DeidentifyInput.shift_dates"],
    }
