"""OpenMed 5.0 removed the ``shift_dates`` boolean alias from every surface.

Date shifting is selected only with ``method="shift_dates"``.  These tests pin
the removal: the Python entry points reject the keyword, the MCP tool and the
interop tool arguments no longer accept it, and the canonical method still
produces the same shifted text the alias used to produce.
"""

import asyncio
import inspect
from types import SimpleNamespace

import pytest

import openmed
from openmed.core.pipeline import Pipeline
from openmed.processing.outputs import EntityPrediction, PredictionResult

TEXT = "DOB 01/15/2020"


@pytest.fixture
def date_only_detection(monkeypatch):
    result = PredictionResult(
        text=TEXT,
        entities=[EntityPrediction("01/15/2020", "DATE", 1.0, 4, 14)],
        model_name="test",
        timestamp="2026-01-01",
    )
    monkeypatch.setattr("openmed.core.pii.extract_pii", lambda *a, **kw: result)
    return result


def test_canonical_method_still_shifts_dates(date_only_detection):
    shifted = openmed.deidentify(TEXT, method="shift_dates", date_shift_days=30)

    assert shifted.method == "shift_dates"
    assert shifted.deidentified_text == "DOB 02/14/2020"


def test_deidentify_rejects_the_removed_boolean(date_only_detection):
    with pytest.raises(TypeError, match="shift_dates"):
        openmed.deidentify(TEXT, shift_dates=True, date_shift_days=30)


def test_async_wrapper_rejects_the_removed_boolean(date_only_detection):
    with pytest.raises(TypeError, match="shift_dates"):
        asyncio.run(openmed.adeidentify(TEXT, shift_dates=True))

    shifted = asyncio.run(
        openmed.adeidentify(TEXT, method="shift_dates", date_shift_days=30)
    )
    assert shifted.deidentified_text == "DOB 02/14/2020"


@pytest.mark.parametrize(
    "target",
    [
        openmed.deidentify,
        openmed.adeidentify,
        openmed.DocumentStreamDeidentifier,
        openmed.StreamingDeidentifier,
        Pipeline.run,
    ],
    ids=lambda target: target.__qualname__,
)
def test_no_python_entry_point_accepts_the_boolean(target):
    assert "shift_dates" not in inspect.signature(target).parameters


def test_privacy_gateway_config_has_no_boolean_field():
    from openmed.interop import PrivacyGatewayConfig

    with pytest.raises(TypeError, match="shift_dates"):
        PrivacyGatewayConfig(shift_dates=True)


def test_mcp_tool_rejects_the_removed_boolean():
    from openmed.mcp.server import openmed_deidentify

    runtime = SimpleNamespace(
        config=None,
        get_loader=lambda: None,
        run_model_request=lambda model, keep_alive, fn: fn(),
    )
    with pytest.raises(TypeError, match="shift_dates"):
        openmed_deidentify("sample", shift_dates=True, runtime_provider=lambda: runtime)


def test_mcp_input_schema_drops_the_boolean_with_a_major_bump():
    from openmed.mcp.tool_registry import (
        TOOL_REGISTRY,
        ToolSchemaValidationError,
        validate_registered_tool_input,
    )

    spec = TOOL_REGISTRY.get("openmed_deidentify")
    assert spec.version == "2.0.0"
    assert "shift_dates" not in spec.input_schema["properties"]
    assert "shift_dates" in spec.input_schema["properties"]["method"]["enum"]
    with pytest.raises(ToolSchemaValidationError, match="shift_dates"):
        validate_registered_tool_input(
            "openmed_deidentify", {"text": "sample", "shift_dates": True}
        )


def test_interop_tool_arguments_reject_the_boolean():
    from openmed.interop.tools import DeidentifyArgs

    with pytest.raises(ValueError, match="shift_dates"):
        DeidentifyArgs(text="sample", shift_dates=True)
    with pytest.raises(ValueError, match="date_shift_days requires"):
        DeidentifyArgs(text="sample", date_shift_days=30)
    assert (
        DeidentifyArgs(
            text="sample", method="shift_dates", date_shift_days=30
        ).date_shift_days
        == 30
    )
