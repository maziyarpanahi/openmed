"""Privacy-proxy requests resolve to a model-router decision before any call."""

from __future__ import annotations

import asyncio
import json
import socket
from typing import Any, Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from openmed.service.model_router import (
    EgressClass,
    ModelProviderError,
    RouteTable,
)
from openmed.service.privacy_proxy.app import (
    PrivacyProxy,
    PrivacyProxyConfigurationError,
    create_app,
)
from openmed.service.resilience import ResilienceManager, ServiceResilienceConfig

SYNTHETIC_NAME = "Avery Example"
ALPHA_URL = "http://127.0.0.1:9101/v1/chat/completions"
BETA_URL = "https://beta-upstream.example.test/v1/chat/completions"
UNROUTED_MODEL = "unrouted-model-sentinel"


def _extractor(text: str, **_: Any) -> list[dict[str, Any]]:
    if SYNTHETIC_NAME not in text:
        return []
    start = text.index(SYNTHETIC_NAME)
    return [
        {
            "label": "NAME",
            "start": start,
            "end": start + len(SYNTHETIC_NAME),
            "confidence": 0.99,
        }
    ]


def _no_tripwire(*_: Any, **__: Any) -> list[Any]:
    return []


def _table(*, beta_shape: str = "openai_chat", data_class: str = "redacted_text"):
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "alpha-upstream",
                    "api_shape": "openai_chat",
                    "egress_class": "loopback",
                    "endpoint": ALPHA_URL,
                },
                {
                    "provider_id": "beta-upstream",
                    "api_shape": beta_shape,
                    "egress_class": "public_internet",
                    "endpoint": BETA_URL,
                },
            ],
            "routes": [
                {
                    "route_id": "alpha-chat",
                    "surface": "proxy",
                    "tasks": ["chat"],
                    "models": ["alpha-model"],
                    "providers": ["alpha-upstream"],
                    "data_class": data_class,
                },
                {
                    "route_id": "beta-chat",
                    "surface": "proxy",
                    "tasks": ["chat"],
                    "models": ["beta-model"],
                    "providers": ["beta-upstream"],
                    "data_class": data_class,
                },
            ],
        }
    )


class _Upstreams:
    """Per-provider transports that post through one ``httpx.MockTransport``."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.client = httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": body["messages"][-1]["content"],
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    def transport_for(self, endpoint: str) -> Callable[..., Any]:
        def post(payload: dict[str, Any], **_: Any) -> Any:
            return self.client.post(endpoint, json=payload).json()

        return post

    def mapping(self) -> dict[str, Callable[..., Any]]:
        return {
            "alpha-upstream": self.transport_for(ALPHA_URL),
            "beta-upstream": self.transport_for(BETA_URL),
        }


@pytest.fixture
def no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("the proxy opened a socket")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _routed_client(
    upstreams: dict[str, Any],
    *,
    table: RouteTable | None = None,
    resilience: ResilienceManager | None = None,
) -> TestClient:
    return TestClient(
        create_app(
            route_table=table or _table(),
            upstreams=upstreams,
            extractor=_extractor,
            tripwire_extractor=_no_tripwire,
            resilience=resilience,
        ),
        base_url="http://127.0.0.1",
    )


def _chat(model: str, content: str = f"Call {SYNTHETIC_NAME}") -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": content}]}


def test_two_models_reach_their_routed_upstreams(no_sockets: None) -> None:
    upstreams = _Upstreams()
    with _routed_client(upstreams.mapping()) as client:
        alpha = client.post("/v1/chat/completions", json=_chat("alpha-model"))
        beta = client.post("/v1/chat/completions", json=_chat("beta-model"))

    assert alpha.status_code == beta.status_code == 200
    assert alpha.json()["choices"][0]["message"]["content"] == f"Call {SYNTHETIC_NAME}"
    assert beta.json()["choices"][0]["message"]["content"] == f"Call {SYNTHETIC_NAME}"
    assert [str(request.url) for request in upstreams.requests] == [ALPHA_URL, BETA_URL]
    for request in upstreams.requests:
        forwarded = request.content.decode("utf-8")
        assert SYNTHETIC_NAME not in forwarded
        assert "OPENMED_PHI" in forwarded


def test_unrouted_model_is_refused_before_any_transport_call(no_sockets: None) -> None:
    upstreams = _Upstreams()
    with _routed_client(upstreams.mapping()) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat(UNROUTED_MODEL),
        )

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "privacy_proxy_not_configured"
    assert error["details"] == {"reason": "no_route"}
    assert upstreams.requests == []
    for value in (UNROUTED_MODEL, SYNTHETIC_NAME, "OPENMED_PHI", "example.test"):
        assert value not in response.text


@pytest.mark.parametrize(
    ("table_kwargs", "model", "reason"),
    [
        ({"data_class": "value_free"}, "alpha-model", "data_class_not_allowed"),
        ({"beta_shape": "messages"}, "beta-model", "api_shape_unsupported"),
        ({}, "alias with spaces", "invalid_context"),
    ],
    ids=["data-class", "api-shape", "malformed-alias"],
)
def test_router_denials_return_their_reason_and_call_nothing(
    no_sockets: None,
    table_kwargs: dict[str, str],
    model: str,
    reason: str,
) -> None:
    upstreams = _Upstreams()
    with _routed_client(upstreams.mapping(), table=_table(**table_kwargs)) as client:
        response = client.post("/v1/chat/completions", json=_chat(model))

    assert response.status_code == 503
    assert response.json()["error"]["details"] == {"reason": reason}
    assert upstreams.requests == []
    assert SYNTHETIC_NAME not in response.text


def test_routed_provider_without_an_upstream_is_refused(no_sockets: None) -> None:
    upstreams = _Upstreams()
    alpha_only = {"alpha-upstream": upstreams.mapping()["alpha-upstream"]}
    with _routed_client(alpha_only) as client:
        response = client.post("/chat/completions", json=_chat("beta-model"))

    assert response.status_code == 503
    assert response.json()["error"]["details"] == {
        "reason": "provider_transport_missing"
    }
    assert upstreams.requests == []


def test_streaming_request_is_routed_before_the_stream_starts() -> None:
    seen: list[str] = []

    def alpha(payload: dict[str, Any], **_: Any):
        seen.append("alpha")
        yield payload["messages"][-1]["content"]

    def beta(payload: dict[str, Any], **_: Any):
        seen.append("beta")
        yield "unused"

    with _routed_client({"alpha-upstream": alpha, "beta-upstream": beta}) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={**_chat("alpha-model"), "stream": True},
        ) as response:
            body = "".join(response.iter_text())
        refused = client.post(
            "/v1/chat/completions",
            json={**_chat(UNROUTED_MODEL), "stream": True},
        )

    assert response.status_code == 200
    assert SYNTHETIC_NAME in body
    assert body.rstrip().endswith("data: [DONE]")
    assert refused.status_code == 503
    assert refused.json()["error"]["details"] == {"reason": "no_route"}
    assert seen == ["alpha"]


def test_route_exposes_the_value_free_decision_for_receipts() -> None:
    upstreams = _Upstreams()
    proxy = PrivacyProxy(
        route_table=_table(),
        upstreams=upstreams.mapping(),
        extractor=_extractor,
        tripwire_extractor=_no_tripwire,
    )
    prepared = proxy.prepare(_chat("beta-model"))

    routed = proxy.route(prepared)
    result = asyncio.run(proxy.call(prepared, routed=routed))

    assert routed.decision.to_safe_dict() == {
        "outcome": "allow",
        "reason_code": "route_matched",
        "route_id": "beta-chat",
        "provider_id": "beta-upstream",
        "egress_class": "public_internet",
        "fallback_reason": None,
        "fallback_from": None,
        "table_digest": proxy.route_table.digest,
    }
    assert result["choices"][0]["message"]["content"].startswith("Call <<OPENMED_PHI")
    assert [str(request.url) for request in upstreams.requests] == [BETA_URL]


def test_call_without_a_decision_routes_first() -> None:
    upstreams = _Upstreams()
    proxy = PrivacyProxy(
        route_table=_table(),
        upstreams=upstreams.mapping(),
        extractor=_extractor,
        tripwire_extractor=_no_tripwire,
    )
    prepared = proxy.prepare(_chat(UNROUTED_MODEL))

    with pytest.raises(PrivacyProxyConfigurationError) as exc_info:
        asyncio.run(proxy.call(prepared))

    assert exc_info.value.reason_code == "no_route"
    assert UNROUTED_MODEL not in str(exc_info.value)
    assert upstreams.requests == []


def test_injected_transport_is_the_local_only_provider_for_every_model() -> None:
    calls: list[str] = []

    def transport(payload: dict[str, Any], **_: Any) -> str:
        calls.append(payload["model"])
        return payload["messages"][-1]["content"]

    proxy = PrivacyProxy(
        transport=transport,
        extractor=_extractor,
        tripwire_extractor=_no_tripwire,
    )
    decisions = []
    for model in ("local-fixture", "vendor/any-model:v2"):
        prepared = proxy.prepare(_chat(model))
        routed = proxy.route(prepared)
        decisions.append(routed.decision)
        asyncio.run(proxy.call(prepared, routed=routed))

    assert calls == ["local-fixture", "vendor/any-model:v2"]
    assert {decision.provider_id for decision in decisions} == {"injected-transport"}
    assert {decision.egress_class for decision in decisions} == {EgressClass.LOCAL_ONLY}
    assert {decision.reason_code for decision in decisions} == {"route_matched"}


def test_health_reports_a_route_table_as_configured() -> None:
    with _routed_client(_Upstreams().mapping()) as client:
        health = client.get("/health")

    assert health.status_code == 200
    assert health.json()["transport_configured"] is True


def test_route_table_configuration_is_checked_at_construction() -> None:
    upstreams = _Upstreams().mapping()

    with pytest.raises(ValueError, match="transport or a route table"):
        PrivacyProxy(transport=lambda *_: "", route_table=_table())
    with pytest.raises(ValueError, match="require a route table"):
        PrivacyProxy(upstreams=upstreams)
    with pytest.raises(ValueError, match="resilience requires a route table"):
        PrivacyProxy(resilience=ResilienceManager())
    with pytest.raises(ModelProviderError) as exc_info:
        create_app(
            route_table=_table(), upstreams={"undeclared": upstreams["alpha-upstream"]}
        )

    assert exc_info.value.reason_code == "provider_not_declared"


def test_task_header_selects_the_task_and_is_never_echoed(no_sockets: None) -> None:
    upstreams = _Upstreams()
    with _routed_client(upstreams.mapping()) as client:
        chat = client.post(
            "/v1/chat/completions",
            json=_chat("alpha-model"),
            headers={"X-OpenMed-Task": "chat"},
        )
        unlisted = client.post(
            "/v1/chat/completions",
            json=_chat("alpha-model"),
            headers={"x-openmed-task": "summarize"},
        )
        unknown = client.post(
            "/v1/chat/completions",
            json=_chat("alpha-model"),
            headers={"x-openmed-task": "task-sentinel-xyz"},
        )

    assert chat.status_code == 200
    for response in (unlisted, unknown):
        assert response.status_code == 503
        assert response.json()["error"]["details"] == {"reason": "task_not_allowed"}
    assert "task-sentinel-xyz" not in unknown.text
    assert [str(request.url) for request in upstreams.requests] == [ALPHA_URL]


def test_offline_mode_refuses_a_remote_upstream_before_any_call(
    monkeypatch: pytest.MonkeyPatch, no_sockets: None
) -> None:
    monkeypatch.setenv("OPENMED_OFFLINE", "1")
    upstreams = _Upstreams()
    with _routed_client(upstreams.mapping()) as client:
        loopback = client.post("/v1/chat/completions", json=_chat("alpha-model"))
        remote = client.post("/v1/chat/completions", json=_chat("beta-model"))

    assert loopback.status_code == 200
    assert remote.status_code == 503
    assert remote.json()["error"]["details"] == {"reason": "offline_mode"}
    assert [str(request.url) for request in upstreams.requests] == [ALPHA_URL]


def _fallback_table() -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "primary-upstream",
                    "api_shape": "openai_chat",
                    "egress_class": "public_internet",
                    "endpoint": BETA_URL,
                },
                {
                    "provider_id": "alpha-upstream",
                    "api_shape": "openai_chat",
                    "egress_class": "loopback",
                    "endpoint": ALPHA_URL,
                },
            ],
            "routes": [
                {
                    "route_id": "chat",
                    "surface": "proxy",
                    "tasks": ["chat"],
                    "models": ["*"],
                    "providers": ["primary-upstream", "alpha-upstream"],
                    "data_class": "redacted_text",
                }
            ],
        }
    )


def test_upstream_failures_open_the_circuit_and_fail_over_without_widening(
    no_sockets: None,
) -> None:
    upstreams = _Upstreams()
    failures: list[str] = []

    def failing(payload: dict[str, Any], **_: Any) -> Any:
        failures.append("primary")
        raise RuntimeError("synthetic upstream outage")

    resilience = ResilienceManager(
        ServiceResilienceConfig(max_attempts=1, failure_threshold=2),
        sleep=lambda _seconds: None,
    )
    mapping = {
        "primary-upstream": failing,
        "alpha-upstream": upstreams.transport_for(ALPHA_URL),
    }
    with _routed_client(
        mapping, table=_fallback_table(), resilience=resilience
    ) as client:
        first = client.post("/v1/chat/completions", json=_chat("any-model"))
        second = client.post("/v1/chat/completions", json=_chat("any-model"))
        third = client.post("/v1/chat/completions", json=_chat("any-model"))

    assert first.status_code == second.status_code == 502
    assert failures == ["primary", "primary"]
    assert third.status_code == 200
    assert [str(request.url) for request in upstreams.requests] == [ALPHA_URL]
    assert SYNTHETIC_NAME not in first.text
