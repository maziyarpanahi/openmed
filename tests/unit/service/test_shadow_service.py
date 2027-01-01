"""Exercise opt-in local comparisons through the regular REST entry point."""

import asyncio
from threading import Event

import pytest
from fastapi.testclient import TestClient
from test_api import FakeLoader

import openmed
from openmed.service import runtime as rt
from openmed.service.app import create_app

ACTIVE = "synthetic/active"
CANDIDATE = "synthetic/candidate"
NOTE = "SYNTHETIC-SHADOW-INPUT"


def _without_receipt(body):
    # Every de-identification body carries a receipt; the shadow run must not
    # change the rest of it.
    assert body["receipt"]["receipt_type"] == "deidentification"
    return {key: value for key, value in body.items() if key != "receipt"}


def configure(monkeypatch, rate):
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    monkeypatch.setenv("OPENMED_OFFLINE", "1")
    monkeypatch.setenv("OPENMED_SERVICE_SERVED_MODELS", f"{ACTIVE},{CANDIDATE}")
    monkeypatch.setenv("OPENMED_SERVICE_SHADOW_MODEL", CANDIDATE)
    monkeypatch.setenv("OPENMED_SERVICE_SHADOW_SAMPLE_RATE", str(rate))
    monkeypatch.setenv("OPENMED_SERVICE_METRICS_ENABLED", "true")
    monkeypatch.setattr(rt, "ModelLoader", FakeLoader)


@pytest.mark.parametrize("enabled,fails", [(False, False), (True, False), (True, True)])
def test_response_returns_while_candidate_is_blocked(
    monkeypatch, enabled, fails, caplog
):
    configure(monkeypatch, int(enabled))
    started, release = Event(), Event()
    calls = []
    active = {
        "deidentified_text": "[NAME]",
        "pii_entities": [{"label": "NAME", "start": 0, "end": 4}],
    }

    def predict(text, *, model_name, **kwargs):
        calls.append(model_name)
        if model_name == ACTIVE:
            return active
        assert text == NOTE
        started.set()
        if not release.wait(10):
            raise AssertionError("response waited for shadow")
        if fails:
            raise RuntimeError(NOTE)
        return {"deidentified_text": "candidate private output", "pii_entities": []}

    monkeypatch.setattr(openmed, "deidentify", predict)
    app = create_app()
    with TestClient(app, base_url="http://127.0.0.1") as client:
        try:
            response = client.post(
                "/pii/deidentify", json={"text": NOTE, "model_name": ACTIVE}
            )
            assert response.status_code == 200
            assert _without_receipt(response.json()) == active
            if enabled:
                assert started.wait(5)
                assert not app.state.shadow_task.done()
                assert (
                    _without_receipt(
                        client.post(
                            "/pii/deidentify",
                            json={"text": NOTE, "model_name": ACTIVE},
                        ).json()
                    )
                    == active
                )
            else:
                assert calls == [ACTIVE]
        finally:
            release.set()
        if enabled:

            async def settle():
                await asyncio.shield(app.state.shadow_task)

            client.portal.call(settle)
        metrics = app.state.metrics.render()
        if enabled:
            event = "error" if fails else "compared"
            assert f'openmed_service_shadow_total{{outcome="{event}"}} 1' in metrics
            assert 'openmed_service_shadow_total{outcome="busy"} 1' in metrics
            if not fails:
                assert (
                    'openmed_service_shadow_total{outcome="active_only"} 1' in metrics
                )
        else:
            assert "openmed_service_shadow" not in metrics
        for private in [NOTE, "candidate private output"]:
            assert private not in metrics and private not in caplog.text


def test_shadow_refuses_over_budget_and_invalid_sampling(monkeypatch):
    configure(monkeypatch, 1)
    monkeypatch.setenv("OPENMED_SERVICE_PRELOAD_MODELS", ACTIVE)
    monkeypatch.setenv("OPENMED_SERVICE_DEFAULT_MODEL_FOOTPRINT_BYTES", "100")
    monkeypatch.setenv("OPENMED_SERVICE_MODEL_MEMORY_BUDGET_BYTES", "150")
    with pytest.raises(ValueError, match="warm-pool budget"):
        rt.ServiceRuntime.from_env()
    monkeypatch.setenv("OPENMED_SERVICE_SHADOW_SAMPLE_RATE", "nan")
    with pytest.raises(ValueError, match="SHADOW_SAMPLE_RATE"):
        rt.ServiceRuntime.from_env()


def test_shadow_comparison_runs_outside_the_request_context(monkeypatch):
    from openmed.service.logging import current_request_id

    configure(monkeypatch, 1)
    seen = {}
    active = {
        "deidentified_text": "[NAME]",
        "pii_entities": [{"label": "NAME", "start": 0, "end": 4}],
    }

    def predict(text, *, model_name, **kwargs):
        seen[model_name] = current_request_id()
        return active

    monkeypatch.setattr(openmed, "deidentify", predict)
    app = create_app()
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/pii/deidentify", json={"text": NOTE, "model_name": ACTIVE}
        )
        assert response.status_code == 200

        async def settle():
            await asyncio.shield(app.state.shadow_task)

        client.portal.call(settle)
    assert seen[ACTIVE] is not None
    assert seen[CANDIDATE] is None
    assert 'openmed_service_shadow_total{outcome="compared"} 1' in (
        app.state.metrics.render()
    )


@pytest.mark.parametrize("raw", ["", "  "])
def test_blank_sample_rate_disables_shadowing(monkeypatch, raw):
    configure(monkeypatch, 0)
    monkeypatch.setenv("OPENMED_SERVICE_SHADOW_SAMPLE_RATE", raw)
    assert rt.ServiceRuntime.from_env().shadow_sample_rate == 0.0


@pytest.mark.parametrize("raw", ["private-rate", "1.5", "-0.1", "inf"])
def test_invalid_sample_rate_names_the_setting_without_the_value(monkeypatch, raw):
    configure(monkeypatch, 0)
    monkeypatch.setenv("OPENMED_SERVICE_SHADOW_SAMPLE_RATE", raw)
    with pytest.raises(ValueError) as caught:
        rt.ServiceRuntime.from_env()
    assert "OPENMED_SERVICE_SHADOW_SAMPLE_RATE" in str(caught.value)
    assert raw not in str(caught.value)


def test_sampling_requires_a_shadow_model(monkeypatch):
    configure(monkeypatch, 1)
    monkeypatch.setenv("OPENMED_SERVICE_SHADOW_MODEL", " ")
    with pytest.raises(ValueError) as raised:
        rt.ServiceRuntime.from_env()
    assert [issue.to_dict() for issue in raised.value.issues] == [
        {
            "name": "OPENMED_SERVICE_SHADOW_SAMPLE_RATE",
            "code": "missing_required_setting",
            "related": "OPENMED_SERVICE_SHADOW_MODEL",
        }
    ]
