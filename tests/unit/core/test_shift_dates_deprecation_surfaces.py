"""Verify removal of the boolean alias and keep the canonical method working."""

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


def test_deidentify_rejects_alias_and_accepts_method(stub_model):
    with pytest.raises(TypeError, match="shift_dates"):
        openmed.deidentify(TEXT, shift_dates=True)
    result, notices = _record(
        lambda: openmed.deidentify(TEXT, method="shift_dates", date_shift_days=30)
    )
    assert notices == []
    assert result.deidentified_text == "DOB 02/14/2020"


def test_async_requires_method(stub_model):
    with pytest.raises(TypeError, match="shift_dates"):
        asyncio.run(openmed.adeidentify(TEXT, shift_dates=True))
    result, notices = _record(
        lambda: asyncio.run(
            openmed.adeidentify(TEXT, method="shift_dates", date_shift_days=30)
        )
    )
    assert result.deidentified_text == "DOB 02/14/2020"
    assert notices == []


def test_pipeline_requires_method():
    pipeline = _pipeline()
    with pytest.raises(TypeError, match="shift_dates"):
        pipeline.run(TEXT, shift_dates=True)
    canonical, quiet = _record(
        lambda: pipeline.run(TEXT, method="shift_dates", date_shift_days=30)
    )
    assert quiet == []
    assert canonical.redacted_text == "DOB 02/14/2020"


@pytest.mark.parametrize(
    "factory",
    [
        lambda **kw: StreamingDeidentifier(pipeline=_pipeline(), **kw),
        lambda **kw: DocumentStreamDeidentifier(pipeline=_pipeline(), **kw),
    ],
    ids=["streaming", "document-stream"],
)
def test_streaming_constructors_require_method(factory):
    def stream(**kw):
        streamer = factory(**kw)
        if isinstance(streamer, StreamingDeidentifier):
            events = [*streamer.feed(TEXT + " "), *streamer.flush()]
            return "".join(event.redacted_text for event in events)
        return streamer.run([TEXT]).redacted_text

    with pytest.raises(TypeError, match="shift_dates"):
        stream(shift_dates=True, date_shift_days=30)
    canonical, quiet = _record(lambda: stream(method="shift_dates", date_shift_days=30))
    assert quiet == []
    assert canonical.strip() == "DOB 02/14/2020"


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
def test_data_classes_reject_removed_field(build, copy):
    for value in (True, False, None):
        with pytest.raises(TypeError, match="shift_dates"):
            build(shift_dates=value)
    for quiet_call in (lambda: build(), lambda: copy(build())):
        _, quiet = _record(quiet_call)
        assert quiet == []


def test_rest_client_rejects_alias_before_sending():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"deidentified_text": "DOB [DATE]"})

    with OpenMedClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(TypeError, match="shift_dates"):
            client.deidentify(TEXT, shift_dates=True)
        assert bodies == []
        _, quiet = _record(lambda: client.deidentify(TEXT, method="shift_dates"))
    assert quiet == []
    assert len(bodies) == 1
    assert bodies[0]["method"] == "shift_dates"
    assert "shift_dates" not in bodies[0]


def test_mcp_tool_rejects_alias_even_when_null(monkeypatch):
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
    for value in (True, False, None):
        with pytest.raises(TypeError, match="shift_dates"):
            openmed_deidentify(
                "sample", shift_dates=value, runtime_provider=lambda: runtime
            )
    _, quiet = _record(
        lambda: openmed_deidentify(
            "sample", method="shift_dates", runtime_provider=lambda: runtime
        )
    )
    assert quiet == []


def test_rest_contract_omits_every_removed_alias():
    document = json.loads((ROOT / "docs/api/openapi.json").read_text())
    schemas = document["components"]["schemas"]
    for name in (
        "PIIDeidentifyRequest",
        "PIIDeidentifyStreamRequest",
        "DeidentifyJobRequest",
    ):
        assert "shift_dates" not in schemas[name]["properties"]


def test_removals_ledger_lists_every_removed_surface():
    rows = json.loads((ROOT / "docs/migration/5.0-removals.json").read_text())
    row = next(row for row in rows if row["id"] == "shift-dates-alias")
    assert row["status"] == "removed"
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
