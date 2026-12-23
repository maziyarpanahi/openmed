"""The REST privacy-gateway endpoint resolves a model-router decision first."""

from __future__ import annotations

import socket
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

import openmed
from openmed.processing.outputs import EntityPrediction, PredictionResult
from openmed.service import runtime as service_runtime
from openmed.service.app import create_app
from openmed.service.model_router import EgressClass, RouteTable
from openmed.service.privacy_gateway import (
    SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR,
    HttpExternalLLMTransport,
    InMemoryReidentificationStore,
    PrivacyGatewayAuditTrail,
    PrivacyGatewayConfigurationError,
)
from openmed.service.privacy_gateway_routing import (
    GATEWAY_MODEL_ALIAS,
    LEGACY_GATEWAY_PROVIDER_ID,
    legacy_endpoint_table,
    resolve_privacy_gateway_route,
)

NOTE = "Patient Maria Garcia called."
NAME = "Maria Garcia"
LEGACY_URL = "https://legacy-llm.example.test/v1/complete"
ROUTED_URL = "https://routed-llm.example.test/v1/complete"


class FakeLoader:
    """Minimal service loader double for gateway endpoint tests."""

    def __init__(self, config: Any) -> None:
        self.config = config

    def resolve_model_name(self, model_name: str) -> str:
        return model_name

    def loaded_models(self) -> dict[str, dict[str, int]]:
        return {}


@pytest.fixture
def extract_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(service_runtime, "ModelLoader", FakeLoader)
    monkeypatch.setenv("OPENMED_PROFILE", "test")
    monkeypatch.delenv(SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR, raising=False)
    for name in (
        "OPENMED_SERVICE_PRELOAD_MODELS",
        "OPENMED_SERVICE_KEEP_ALIVE",
        "OPENMED_SERVICE_MAX_RESIDENT_MODELS",
    ):
        monkeypatch.delenv(name, raising=False)

    def fake_extract(text: str, **_: Any) -> PredictionResult:
        calls.append("extract")
        entities = []
        if NAME in text:
            start = text.index(NAME)
            entities.append(
                EntityPrediction(
                    text=NAME,
                    label="NAME",
                    confidence=0.99,
                    start=start,
                    end=start + len(NAME),
                )
            )
        return PredictionResult(
            text=text,
            entities=entities,
            model_name="fixture-pii-model",
            timestamp=datetime.now().isoformat(),
        )

    monkeypatch.setattr(openmed, "extract_pii", fake_extract)
    return calls


@pytest.fixture
def http_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Record HTTP gateway transport calls instead of opening a socket."""

    calls: list[tuple[str, str]] = []

    def fake_call(
        self: HttpExternalLLMTransport,
        redacted_text: str,
        *,
        request_id: str,
        metadata: Any,
    ) -> str:
        del request_id, metadata
        calls.append((self.endpoint, redacted_text))
        return f"Echo: {redacted_text}"

    monkeypatch.setattr(HttpExternalLLMTransport, "__call__", fake_call)
    return calls


@pytest.fixture
def no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("the gateway opened a socket")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _app(**state: Any) -> Any:
    app = create_app()
    app.state.privacy_gateway_audit_trail = PrivacyGatewayAuditTrail()
    app.state.privacy_gateway_store = InMemoryReidentificationStore()
    for name, value in state.items():
        setattr(app.state, name, value)
    return app


def _post(app: Any) -> Any:
    with TestClient(app, base_url="http://127.0.0.1") as client:
        return client.post(
            "/privacy-gateway/complete",
            json={"text": NOTE, "confidence_threshold": 0.9},
        )


def _table(*, surface: str = "gateway", data_class: str = "redacted_text"):
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "gateway-local",
                    "api_shape": "openmed_local",
                    "egress_class": "local_only",
                },
                {
                    "provider_id": "gateway-remote",
                    "api_shape": "openmed_local",
                    "egress_class": "public_internet",
                    "endpoint": ROUTED_URL,
                },
            ],
            "routes": [
                {
                    "route_id": "gateway-chat",
                    "surface": surface,
                    "tasks": ["chat"],
                    "models": [GATEWAY_MODEL_ALIAS],
                    "providers": ["gateway-remote"],
                    "data_class": data_class,
                }
            ],
        }
    )


def _local_table() -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "gateway-local",
                    "api_shape": "openmed_local",
                    "egress_class": "local_only",
                }
            ],
            "routes": [
                {
                    "route_id": "gateway-local-chat",
                    "surface": "gateway",
                    "tasks": ["chat"],
                    "models": ["*"],
                    "providers": ["gateway-local"],
                    "data_class": "redacted_text",
                }
            ],
        }
    )


def test_legacy_endpoint_forwards_redacted_text_as_a_public_internet_route(
    monkeypatch: pytest.MonkeyPatch,
    extract_calls: list[str],
    http_calls: list[tuple[str, str]],
) -> None:
    monkeypatch.setenv(SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR, LEGACY_URL)

    response = _post(_app())
    routed = resolve_privacy_gateway_route()

    assert response.status_code == 200
    assert response.json()["reidentified_text"] == f"Echo: {NOTE}"
    assert len(http_calls) == 1
    endpoint, forwarded = http_calls[0]
    assert endpoint == LEGACY_URL
    assert NAME not in forwarded
    assert "OPENMED_PHI" in forwarded
    assert routed.decision.provider_id == LEGACY_GATEWAY_PROVIDER_ID
    assert routed.decision.egress_class is EgressClass.PUBLIC_INTERNET
    assert routed.decision.reason_code == "route_matched"
    assert isinstance(routed.transport, HttpExternalLLMTransport)


def test_legacy_translation_accepts_only_redacted_text() -> None:
    table = legacy_endpoint_table(LEGACY_URL)

    (provider,) = table.registry.providers
    (route,) = table.routes
    assert provider.egress_class is EgressClass.PUBLIC_INTERNET
    assert route.data_class.value == "redacted_text"
    assert route.models == ("*",)
    assert LEGACY_URL not in repr(table)
    assert LEGACY_URL not in str(table.to_safe_dict())


def test_route_table_selects_the_routed_provider_over_other_configuration(
    monkeypatch: pytest.MonkeyPatch,
    extract_calls: list[str],
    http_calls: list[tuple[str, str]],
) -> None:
    monkeypatch.setenv(SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR, LEGACY_URL)
    injected: list[str] = []

    def injected_transport(redacted_text: str, **_: Any) -> str:
        injected.append(redacted_text)
        return redacted_text

    response = _post(
        _app(model_route_table=_table(), privacy_gateway_transport=injected_transport)
    )

    assert response.status_code == 200
    assert [endpoint for endpoint, _ in http_calls] == [ROUTED_URL]
    assert injected == []


def test_route_table_uses_a_bound_transport_for_a_local_provider(
    extract_calls: list[str],
) -> None:
    seen: list[str] = []

    def local_transport(redacted_text: str, **_: Any) -> str:
        seen.append(redacted_text)
        return f"Local: {redacted_text}"

    response = _post(
        _app(
            model_route_table=_local_table(),
            model_route_transports={"gateway-local": local_transport},
        )
    )

    assert response.status_code == 200
    assert response.json()["reidentified_text"] == f"Local: {NOTE}"
    assert len(seen) == 1 and NAME not in seen[0]


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ({"model_route_table": _table(surface="proxy")}, "no_route"),
        (
            {"model_route_table": _table(data_class="value_free")},
            "data_class_not_allowed",
        ),
        ({"model_route_table": _local_table()}, "provider_transport_missing"),
        (
            {
                "model_route_table": _local_table(),
                "model_route_transports": {"undeclared": lambda *_a, **_k: ""},
            },
            "provider_not_declared",
        ),
    ],
    ids=["no-route", "data-class", "transport-missing", "undeclared-transport"],
)
def test_denied_route_returns_its_reason_and_makes_no_call(
    monkeypatch: pytest.MonkeyPatch,
    extract_calls: list[str],
    http_calls: list[tuple[str, str]],
    no_sockets: None,
    state: dict[str, Any],
    reason: str,
) -> None:
    monkeypatch.setenv(SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR, LEGACY_URL)

    response = _post(_app(**state))

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "privacy_gateway_not_configured"
    assert error["details"] == {"reason": reason}
    assert http_calls == []
    assert extract_calls == []
    for value in (NAME, "example.test", GATEWAY_MODEL_ALIAS):
        assert value not in response.text


def test_legacy_endpoint_that_cannot_be_declared_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    extract_calls: list[str],
    http_calls: list[tuple[str, str]],
    no_sockets: None,
) -> None:
    monkeypatch.setenv(
        SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR,
        "http://169.254.169.254/latest/complete",
    )

    response = _post(_app())

    assert response.status_code == 503
    assert response.json()["error"]["details"] == {
        "reason": "endpoint_address_not_permitted"
    }
    assert "169.254" not in response.text
    assert http_calls == []


def test_unconfigured_gateway_keeps_its_reason(
    extract_calls: list[str],
    http_calls: list[tuple[str, str]],
    no_sockets: None,
) -> None:
    response = _post(_app())

    assert response.status_code == 503
    assert response.json()["error"]["details"] == {
        "reason": "missing_external_endpoint"
    }
    assert http_calls == []


def test_injected_transport_is_the_local_only_provider() -> None:
    def transport(redacted_text: str, **_: Any) -> str:
        return redacted_text

    routed = resolve_privacy_gateway_route(injected_transport=transport)

    assert routed.transport is transport
    assert routed.decision.provider_id == "injected-transport"
    assert routed.decision.egress_class is EgressClass.LOCAL_ONLY


def test_denial_error_carries_the_reason_code_only() -> None:
    with pytest.raises(PrivacyGatewayConfigurationError) as exc_info:
        resolve_privacy_gateway_route(route_table=_table(surface="mcp"))

    assert exc_info.value.reason_code == "no_route"
    assert "example.test" not in str(exc_info.value)
    assert GATEWAY_MODEL_ALIAS not in str(exc_info.value)


def test_credentialed_provider_needs_a_bound_transport() -> None:
    table = RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "gateway-keyed",
                    "api_shape": "openmed_local",
                    "egress_class": "public_internet",
                    "endpoint": ROUTED_URL,
                    "credential_file": "/run/secrets/synthetic-gateway-key",
                }
            ],
            "routes": [
                {
                    "route_id": "gateway-keyed-chat",
                    "surface": "gateway",
                    "tasks": ["chat"],
                    "models": ["*"],
                    "providers": ["gateway-keyed"],
                    "data_class": "redacted_text",
                }
            ],
        }
    )

    with pytest.raises(PrivacyGatewayConfigurationError) as exc_info:
        resolve_privacy_gateway_route(route_table=table)

    assert exc_info.value.reason_code == "provider_transport_missing"


def _post_with_task(app: Any, task: str) -> Any:
    with TestClient(app, base_url="http://127.0.0.1") as client:
        return client.post(
            "/privacy-gateway/complete",
            json={"text": NOTE, "confidence_threshold": 0.9},
            headers={"x-openmed-task": task},
        )


def test_task_header_must_be_listed_by_the_route(
    extract_calls: list[str],
    http_calls: list[tuple[str, str]],
    no_sockets: None,
) -> None:
    listed = _post_with_task(_app(model_route_table=_table()), "chat")
    unlisted = _post_with_task(_app(model_route_table=_table()), "summarize")
    unknown = _post_with_task(_app(model_route_table=_table()), "task-sentinel-xyz")

    assert listed.status_code == 200
    for response in (unlisted, unknown):
        assert response.status_code == 503
        assert response.json()["error"]["details"] == {"reason": "task_not_allowed"}
    assert "task-sentinel-xyz" not in unknown.text
    assert [endpoint for endpoint, _ in http_calls] == [ROUTED_URL]


def test_legacy_endpoint_serves_every_task(
    monkeypatch: pytest.MonkeyPatch,
    extract_calls: list[str],
    http_calls: list[tuple[str, str]],
) -> None:
    monkeypatch.setenv(SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR, LEGACY_URL)

    response = _post_with_task(_app(), "summarize")

    assert response.status_code == 200
    assert [endpoint for endpoint, _ in http_calls] == [LEGACY_URL]


@pytest.mark.parametrize(
    "state",
    [
        pytest.param({"model_route_table": _table()}, id="route-table"),
        pytest.param({}, id="legacy-endpoint"),
    ],
)
def test_offline_mode_denies_a_remote_provider_before_any_work(
    monkeypatch: pytest.MonkeyPatch,
    extract_calls: list[str],
    http_calls: list[tuple[str, str]],
    no_sockets: None,
    state: dict[str, Any],
) -> None:
    monkeypatch.setenv(SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR, LEGACY_URL)
    monkeypatch.setenv("OPENMED_OFFLINE", "1")

    response = _post(_app(**state))

    assert response.status_code == 503
    assert response.json()["error"]["details"] == {"reason": "offline_mode"}
    assert http_calls == []
    assert extract_calls == []


def _fallback_table() -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "gateway-remote",
                    "api_shape": "openmed_local",
                    "egress_class": "public_internet",
                    "endpoint": ROUTED_URL,
                },
                {
                    "provider_id": "gateway-local",
                    "api_shape": "openmed_local",
                    "egress_class": "local_only",
                },
            ],
            "routes": [
                {
                    "route_id": "gateway-chat",
                    "surface": "gateway",
                    "tasks": ["chat"],
                    "models": ["*"],
                    "providers": ["gateway-remote", "gateway-local"],
                    "data_class": "redacted_text",
                }
            ],
        }
    )


def test_a_failing_route_table_provider_opens_its_runtime_circuit(
    monkeypatch: pytest.MonkeyPatch,
    extract_calls: list[str],
    no_sockets: None,
) -> None:
    from openmed.service.model_router import provider_circuit_key

    monkeypatch.setenv("OPENMED_SERVICE_RETRY_MAX_ATTEMPTS", "1")
    monkeypatch.setenv("OPENMED_SERVICE_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "1")
    remote_calls: list[str] = []

    def failing_remote(self: HttpExternalLLMTransport, *_a: Any, **_k: Any) -> str:
        remote_calls.append(self.endpoint)
        raise RuntimeError("synthetic outage")

    monkeypatch.setattr(HttpExternalLLMTransport, "__call__", failing_remote)
    app = _app(model_route_table=_fallback_table())

    response = _post(app)
    resilience = app.state.runtime.get_resilience()

    assert response.status_code == 502
    assert remote_calls == [ROUTED_URL]
    assert not resilience.is_available(provider_circuit_key("gateway-remote"))
    assert NAME not in response.text


def test_an_open_provider_circuit_fails_over_without_widening_egress(
    extract_calls: list[str],
    http_calls: list[tuple[str, str]],
    no_sockets: None,
) -> None:
    from openmed.service.model_router import provider_circuit_key

    local_calls: list[str] = []

    def local(redacted_text: str, **_: Any) -> str:
        local_calls.append(redacted_text)
        return f"Local: {redacted_text}"

    app = _app(
        model_route_table=_fallback_table(),
        model_route_transports={"gateway-local": local},
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        resilience = app.state.runtime.get_resilience()
        for _ in range(resilience.config.failure_threshold):
            resilience.record_failure(provider_circuit_key("gateway-remote"))
        response = client.post(
            "/privacy-gateway/complete",
            json={"text": NOTE, "confidence_threshold": 0.9},
        )

    assert response.status_code == 200
    assert response.json()["reidentified_text"] == f"Local: {NOTE}"
    assert http_calls == []
    assert len(local_calls) == 1 and NAME not in local_calls[0]
