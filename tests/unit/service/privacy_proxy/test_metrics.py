"""Tests for the privacy proxy's opt-in, value-free Prometheus metrics."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from openmed.service import privacy_gateway
from openmed.service.privacy_proxy import app as proxy_app
from openmed.service.privacy_proxy import inbound
from openmed.service.privacy_proxy.app import (
    PrivacyProxy,
    PrivacyProxyError,
    PrivacyProxyLimits,
    create_app,
)
from openmed.service.privacy_proxy.metrics import (
    PLACEHOLDERS_TOTAL_NAME,
    REASONS,
    REQUESTS_TOTAL_NAME,
    PrivacyProxyMetrics,
)
from openmed.service.privacy_proxy.settings import (
    PRIVACY_PROXY_METRICS_ENABLED_ENV_VAR,
    privacy_proxy_metrics_enabled_from_env,
)

SYNTHETIC_NAME = "Avery Example"
SYNTHETIC_PHONE = "555-0100"
SYNTHETIC_MODEL = "synthetic-model-xyz"
SYNTHETIC_REQUEST_ID = "synthetic-request-0042"


def _extractor(text: str, **_: Any) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for value, label in ((SYNTHETIC_NAME, "NAME"), (SYNTHETIC_PHONE, "PHONE")):
        if value in text:
            start = text.index(value)
            entities.append(
                {
                    "label": label,
                    "start": start,
                    "end": start + len(value),
                    "confidence": 0.99,
                }
            )
    return entities


def _echo_transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
    return {"content": payload["messages"][0]["content"]}


def _client(transport: Any = _echo_transport, **kwargs: Any) -> TestClient:
    kwargs.setdefault("metrics_enabled", True)
    return TestClient(
        create_app(
            transport=transport,
            extractor=_extractor,
            tripwire_extractor=lambda *_args, **_kwargs: [],
            **kwargs,
        ),
        base_url="http://127.0.0.1",
    )


def _chat(client: TestClient, content: str, **extra: Any) -> Any:
    return client.post(
        "/v1/chat/completions",
        json={
            "model": SYNTHETIC_MODEL,
            "messages": [{"role": "user", "content": content}],
            **extra,
        },
        headers={"x-request-id": SYNTHETIC_REQUEST_ID},
    )


def _samples(text: str, name: str) -> dict[str, float]:
    samples: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith(name + "{"):
            labels, value = line.rsplit(" ", 1)
            samples[labels[len(name) :]] = float(value)
    return samples


def _request_key(api_shape: str, outcome: str, reason: str) -> str:
    return f'{{api_shape="{api_shape}",outcome="{outcome}",reason="{reason}"}}'


def test_metrics_route_is_absent_unless_enabled(monkeypatch):
    monkeypatch.delenv(PRIVACY_PROXY_METRICS_ENABLED_ENV_VAR, raising=False)

    with _client(metrics_enabled=None) as client:
        assert client.get("/metrics").status_code == 404
        assert client.app.state.privacy_proxy_metrics is None
        assert _chat(client, SYNTHETIC_NAME).status_code == 200

    with _client(metrics_enabled=False) as client:
        assert client.get("/metrics").status_code == 404

    monkeypatch.setenv(PRIVACY_PROXY_METRICS_ENABLED_ENV_VAR, "true")
    with _client(metrics_enabled=None) as client:
        response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")


def test_invalid_enable_flag_names_the_setting_but_not_the_value(monkeypatch):
    monkeypatch.setenv(PRIVACY_PROXY_METRICS_ENABLED_ENV_VAR, "synthetic-bad-flag")

    with pytest.raises(ValueError) as excinfo:
        privacy_proxy_metrics_enabled_from_env()

    assert PRIVACY_PROXY_METRICS_ENABLED_ENV_VAR in str(excinfo.value)
    assert "synthetic-bad-flag" not in str(excinfo.value)


def test_counters_match_redacted_refused_and_failed_requests():
    def flaky_transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        if "fail" in payload["messages"][0]["content"]:
            raise RuntimeError(f"synthetic transport failure for {SYNTHETIC_NAME}")
        return _echo_transport(payload)

    with _client(
        flaky_transport,
        limits=PrivacyProxyLimits(max_text_chars=64),
    ) as client:
        assert _chat(client, f"Call {SYNTHETIC_NAME}").status_code == 200
        assert _chat(client, f"Call {SYNTHETIC_PHONE}").status_code == 200
        assert _chat(client, "x" * 65).status_code == 413
        refused = client.post(
            "/v1/chat/completions",
            content=b"{not json",
            headers={"content-type": "application/json"},
        )
        assert refused.status_code == 400
        assert _chat(client, f"please fail {SYNTHETIC_NAME}").status_code == 502
        text = client.get("/metrics").text

    requests = _samples(text, REQUESTS_TOTAL_NAME)
    assert requests == {
        _request_key("chat_completions", "redacted", "none"): 2.0,
        _request_key("chat_completions", "refused", "text_length_exceeded"): 1.0,
        _request_key("chat_completions", "refused", "invalid_json"): 1.0,
        _request_key("chat_completions", "failed", "transport_failed"): 1.0,
    }
    placeholders = _samples(text, PLACEHOLDERS_TOTAL_NAME)
    # Three requests reached redaction with one identifier each; two echoed
    # their placeholder back and had it restored.
    assert placeholders == {
        '{direction="inbound"}': 2.0,
        '{direction="outbound"}': 3.0,
    }


def test_streaming_requests_are_counted_when_the_stream_ends():
    def transport(payload: dict[str, Any], **_: Any):
        content = payload["messages"][0]["content"]
        if "fail" in content:
            yield "<<OPENMED_PHI_NAME_DEADBEEF_000001>>"
            return
        yield "Contact: "
        yield content

    with _client(transport) as client:
        ok = _chat(client, SYNTHETIC_NAME, stream=True)
        assert SYNTHETIC_NAME in ok.text
        failed = _chat(client, "please fail", stream=True)
        assert "privacy_proxy_response_rejected" in failed.text
        text = client.get("/metrics").text

    requests = _samples(text, REQUESTS_TOTAL_NAME)
    assert requests == {
        _request_key("chat_completions_stream", "redacted", "none"): 1.0,
        _request_key("chat_completions_stream", "failed", "response_rejected"): 1.0,
    }
    assert _samples(text, PLACEHOLDERS_TOTAL_NAME)['{direction="inbound"}'] == 1.0


def test_stream_closed_early_counts_as_client_disconnected():
    metrics = PrivacyProxyMetrics()
    proxy = PrivacyProxy(
        extractor=_extractor,
        tripwire_extractor=lambda *_args, **_kwargs: [],
    )
    prepared = proxy.prepare(
        {"messages": [{"role": "user", "content": SYNTHETIC_NAME}], "stream": True}
    )

    async def scenario() -> None:
        body = cast(
            AsyncGenerator[bytes, None],
            proxy_app._stream_body(
                proxy, iter(["one", "two", "three"]), prepared, metrics=metrics
            ),
        )
        await body.__anext__()
        await body.aclose()

    asyncio.run(scenario())

    requests = _samples(metrics.render(), REQUESTS_TOTAL_NAME)
    assert requests == {
        _request_key("chat_completions_stream", "failed", "client_disconnected"): 1.0
    }


def test_unknown_reason_code_is_exported_as_other():
    def transport(*_: Any, **__: Any) -> Any:
        raise PrivacyProxyError(reason_code=f"synthetic_{SYNTHETIC_REQUEST_ID}")

    with _client(transport) as client:
        assert _chat(client, SYNTHETIC_NAME).status_code == 502
        text = client.get("/metrics").text

    assert _samples(text, REQUESTS_TOTAL_NAME) == {
        _request_key("chat_completions", "failed", "other"): 1.0
    }
    assert "synthetic_" not in text


def test_unknown_label_values_are_collapsed_to_other():
    metrics = PrivacyProxyMetrics()
    metrics.record_request(
        api_shape=SYNTHETIC_MODEL, outcome=SYNTHETIC_NAME, reason=SYNTHETIC_PHONE
    )
    metrics.record_placeholders(direction=SYNTHETIC_REQUEST_ID, count=2)
    metrics.record_placeholders(direction="inbound", count=-5)

    text = metrics.render()

    assert _samples(text, REQUESTS_TOTAL_NAME) == {
        _request_key("other", "other", "other"): 1.0
    }
    assert _samples(text, PLACEHOLDERS_TOTAL_NAME) == {
        '{direction="inbound"}': 0.0,
        '{direction="outbound"}': 0.0,
    }
    for value in (SYNTHETIC_MODEL, SYNTHETIC_NAME, SYNTHETIC_PHONE):
        assert value not in text


def test_metrics_output_contains_no_synthetic_identifiers():
    seen: list[str] = []

    def transport(payload: dict[str, Any], **_: Any) -> dict[str, Any]:
        seen.append(payload["messages"][0]["content"])
        return _echo_transport(payload)

    with _client(transport) as client:
        assert _chat(client, f"{SYNTHETIC_NAME} {SYNTHETIC_PHONE}").status_code == 200
        assert _chat(client, f"{SYNTHETIC_NAME}", stream=True).status_code == 200
        text = client.get("/metrics").text

    placeholders = re.findall(r"<<OPENMED_PHI_[^>]+>>", " ".join(seen))
    assert placeholders
    forbidden = [
        SYNTHETIC_NAME,
        SYNTHETIC_PHONE,
        SYNTHETIC_MODEL,
        SYNTHETIC_REQUEST_ID,
        "OPENMED_PHI",
        *placeholders,
    ]
    for value in forbidden:
        assert value not in text
    # Only closed-vocabulary label names appear.
    label_names = set(re.findall(r"([a-z_]+)=\"", text))
    assert label_names == {"api_shape", "outcome", "reason", "direction"}


def _declared_reason_codes() -> set[str]:
    codes: set[str] = set()
    for module in (proxy_app, inbound, privacy_gateway):
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module.__name__:
                continue
            code = getattr(cls, "reason_code", None)
            if isinstance(code, str):
                codes.add(code)
        source = Path(inspect.getfile(module)).read_text(encoding="utf-8")
        codes.update(re.findall(r'reason_code="([a-z_]+)"', source))
    return codes


def test_reason_vocabulary_covers_every_declared_reason_code():
    declared = _declared_reason_codes()

    assert declared, "no reason codes found; the scan is broken"
    assert declared - REASONS == set()
