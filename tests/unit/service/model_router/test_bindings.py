"""Route bindings: a decision and its transport, or a value-free denial."""

from __future__ import annotations

import pickle
from typing import Any

import pytest

from openmed.core.errors import OpenMedError, PolicyError
from openmed.service.model_router import (
    ApiShape,
    EgressClass,
    ModelProviderError,
    RouteContext,
    RouteTable,
    RouteTask,
)
from openmed.service.model_router.bindings import (
    BINDING_REASON_CODES,
    INJECTED_TRANSPORT_PROVIDER_ID,
    MODEL_ROUTE_DENIED_REASON_CODES,
    ModelRouteDenied,
    RouteBinding,
    RoutedTransport,
    injected_transport_table,
)

SENTINEL = "SENTINEL-Jane-Roe-MRN-000123"
PUBLIC_URL = "https://llm.example.com/v1/chat/completions"


def _table() -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "local-chat",
                    "api_shape": "openmed_local",
                    "egress_class": "local_only",
                },
                {
                    "provider_id": "hosted-messages",
                    "api_shape": "messages",
                    "egress_class": "public_internet",
                    "endpoint": PUBLIC_URL,
                },
            ],
            "routes": [
                {
                    "route_id": "local-route",
                    "surface": "proxy",
                    "tasks": ["chat"],
                    "models": ["local-model"],
                    "providers": ["local-chat"],
                    "data_class": "redacted_text",
                },
                {
                    "route_id": "hosted-route",
                    "surface": "proxy",
                    "tasks": ["chat"],
                    "models": ["hosted-model"],
                    "providers": ["hosted-messages"],
                    "data_class": "redacted_text",
                },
            ],
        }
    )


def _context(model: str, **overrides: Any) -> RouteContext:
    values: dict[str, Any] = {
        "surface": "proxy",
        "task": "chat",
        "model": model,
        "data_class": "redacted_text",
        "tripwire_passed": True,
    }
    values.update(overrides)
    return RouteContext(**values)


def test_allowed_call_returns_the_decision_and_the_bound_transport() -> None:
    transport = object()
    binding = RouteBinding(_table(), {"local-chat": transport})

    routed = binding.select(_context("local-model"))

    assert isinstance(routed, RoutedTransport)
    assert routed.transport is transport
    assert routed.decision.allowed
    assert routed.decision.provider_id == "local-chat"
    assert routed.decision.egress_class is EgressClass.LOCAL_ONLY
    assert routed.decision.table_digest == binding.table.digest


def test_denied_call_raises_with_the_decision_reason_and_no_request_values() -> None:
    binding = RouteBinding(_table(), {"local-chat": object()})

    with pytest.raises(ModelRouteDenied) as exc_info:
        binding.select(_context(SENTINEL))

    error = exc_info.value
    assert error.reason_code == "no_route"
    assert error.decision is not None and not error.decision.allowed
    assert error.details == {"reason_code": "no_route"}
    assert error.to_safe_details() == {
        "reason_code": "no_route",
        "provider_id": None,
        "egress_class": None,
    }
    assert SENTINEL not in str(error)
    assert SENTINEL not in repr(error.decision)


def test_data_class_and_malformed_context_denials_keep_their_codes() -> None:
    binding = RouteBinding(_table(), {"local-chat": object()})

    with pytest.raises(ModelRouteDenied) as raw:
        binding.select(_context("local-model", data_class="raw_text"))
    with pytest.raises(ModelRouteDenied) as malformed:
        binding.select(_context("bad alias with spaces"))

    assert raw.value.reason_code == "data_class_not_allowed"
    assert raw.value.decision is not None
    assert raw.value.decision.route_id == "local-route"
    assert malformed.value.reason_code == "invalid_context"


def test_allowed_provider_without_a_transport_is_refused() -> None:
    binding = RouteBinding(_table())

    with pytest.raises(ModelRouteDenied) as exc_info:
        binding.select(_context("local-model"))

    assert exc_info.value.reason_code == "provider_transport_missing"
    assert exc_info.value.to_safe_details() == {
        "reason_code": "provider_transport_missing",
        "provider_id": "local-chat",
        "egress_class": "local_only",
    }


def test_transport_factory_serves_unbound_providers_or_declines() -> None:
    built: list[str] = []
    transport = object()

    def factory(provider: Any) -> Any:
        built.append(provider.provider_id)
        return transport if provider.provider_id == "local-chat" else None

    binding = RouteBinding(_table(), transport_factory=factory)

    assert binding.select(_context("local-model")).transport is transport
    with pytest.raises(ModelRouteDenied) as exc_info:
        binding.select(_context("hosted-model"))

    assert exc_info.value.reason_code == "provider_transport_missing"
    assert built == ["local-chat", "hosted-messages"]


def test_api_shape_filter_refuses_a_provider_that_speaks_another_shape() -> None:
    calls: list[str] = []

    def factory(provider: Any) -> Any:
        calls.append(provider.provider_id)
        return object()

    binding = RouteBinding(_table(), transport_factory=factory)

    with pytest.raises(ModelRouteDenied) as exc_info:
        binding.select(
            _context("hosted-model"),
            api_shapes={ApiShape.OPENAI_CHAT, ApiShape.OPENMED_LOCAL},
        )

    assert exc_info.value.reason_code == "api_shape_unsupported"
    assert exc_info.value.to_safe_details()["egress_class"] == "public_internet"
    assert calls == []


def test_transports_keyed_by_an_undeclared_provider_are_refused() -> None:
    with pytest.raises(ModelProviderError) as exc_info:
        RouteBinding(_table(), {"not-declared": object()})

    assert exc_info.value.reason_code == "provider_not_declared"


def test_repr_hides_transports() -> None:
    class Secretive:
        def __repr__(self) -> str:
            return PUBLIC_URL

    binding = RouteBinding(_table(), {"local-chat": Secretive()})
    routed = binding.select(_context("local-model"))

    assert PUBLIC_URL not in repr(binding)
    assert PUBLIC_URL not in repr(routed)
    assert binding.table.digest in repr(binding)


def test_injected_transport_table_is_one_local_only_wildcard_route() -> None:
    table = injected_transport_table("gateway")
    binding = RouteBinding(table, {INJECTED_TRANSPORT_PROVIDER_ID: object()})

    (provider,) = table.registry.providers
    (route,) = table.routes
    assert provider.provider_id == INJECTED_TRANSPORT_PROVIDER_ID
    assert provider.egress_class is EgressClass.LOCAL_ONLY
    assert provider.api_shape is ApiShape.OPENMED_LOCAL
    assert route.models == ("*",)
    assert set(route.tasks) == {task.value for task in RouteTask}
    decision = binding.select(
        _context("any-model:v1", surface="gateway"),
    ).decision
    assert decision.reason_code == "route_matched"
    with pytest.raises(ModelRouteDenied) as other_surface:
        binding.select(_context("any-model:v1", surface="proxy"))
    with pytest.raises(ModelRouteDenied) as raw_text:
        binding.select(
            _context("any-model:v1", surface="gateway", data_class="raw_text")
        )
    assert other_surface.value.reason_code == "no_route"
    assert raw_text.value.reason_code == "data_class_not_allowed"


def test_denial_error_is_a_policy_error_with_controlled_codes() -> None:
    assert MODEL_ROUTE_DENIED_REASON_CODES >= BINDING_REASON_CODES
    error = ModelRouteDenied(SENTINEL)

    assert isinstance(error, PolicyError)
    assert isinstance(error, OpenMedError)
    assert error.reason_code == "no_route"
    assert SENTINEL not in str(error)
    assert SENTINEL not in repr(error.details)


def test_denial_error_pickles_with_its_decision() -> None:
    binding = RouteBinding(_table())
    with pytest.raises(ModelRouteDenied) as exc_info:
        binding.select(_context("local-model"))

    restored = pickle.loads(pickle.dumps(exc_info.value))

    assert restored.reason_code == "provider_transport_missing"
    assert restored.decision == exc_info.value.decision
    assert str(restored) == str(exc_info.value)


def test_remote_provider_needs_a_passing_tripwire() -> None:
    binding = RouteBinding(_table(), {"hosted-messages": object()})

    with pytest.raises(ModelRouteDenied) as exc_info:
        binding.select(_context("hosted-model", tripwire_passed=False))

    assert exc_info.value.reason_code == "tripwire_not_passed"
    assert binding.select(_context("hosted-model")).decision.allowed


def test_offline_mode_denies_a_remote_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = RouteBinding(
        _table(), {"local-chat": object(), "hosted-messages": object()}
    )
    monkeypatch.setenv("OPENMED_OFFLINE", "1")

    with pytest.raises(ModelRouteDenied) as exc_info:
        binding.select(_context("hosted-model"))

    assert exc_info.value.reason_code == "offline_mode"
    assert binding.select(_context("local-model")).decision.allowed


def _fallback_table() -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": [
                {
                    "provider_id": "primary-gpu",
                    "api_shape": "openmed_local",
                    "egress_class": "private_network",
                    "endpoint": "http://10.0.0.7:8000/v1/complete",
                },
                {
                    "provider_id": "local-chat",
                    "api_shape": "openmed_local",
                    "egress_class": "local_only",
                },
            ],
            "routes": [
                {
                    "route_id": "chat",
                    "surface": "proxy",
                    "tasks": ["chat"],
                    "models": ["*"],
                    "providers": ["primary-gpu", "local-chat"],
                    "data_class": "redacted_text",
                }
            ],
        }
    )


def test_resilience_records_calls_and_fails_over_on_an_open_circuit() -> None:
    from openmed.service.model_router import provider_circuit_key
    from openmed.service.resilience import (
        ResilienceManager,
        ServiceResilienceConfig,
    )

    resilience = ResilienceManager(
        ServiceResilienceConfig(max_attempts=1, failure_threshold=1),
        sleep=lambda _seconds: None,
    )
    calls: list[str] = []

    def primary(text: str, **_: Any) -> str:
        calls.append("primary")
        raise RuntimeError("synthetic outage")

    def local(text: str, **_: Any) -> str:
        calls.append("local")
        return text

    binding = RouteBinding(
        _fallback_table(),
        {"primary-gpu": primary, "local-chat": local},
        resilience=resilience,
    )

    first = binding.select(_context("any-model"))
    with pytest.raises(RuntimeError):
        first.guarded_transport()("redacted", request_id="r1", metadata={})
    second = binding.select(_context("any-model"))

    assert first.decision.provider_id == "primary-gpu"
    assert not resilience.is_available(provider_circuit_key("primary-gpu"))
    assert second.decision.provider_id == "local-chat"
    assert second.decision.reason_code == "fallback_selected"
    assert second.run(lambda: second.transport("redacted")) == "redacted"
    assert calls == ["primary", "local"]


def test_guarded_transport_keeps_the_audit_metadata_of_the_transport() -> None:
    from openmed.service.resilience import ResilienceManager

    class Audited:
        def __call__(self, text: str, **_: Any) -> str:
            return text

        def audit_metadata(self) -> dict[str, str]:
            return {"type": "Audited", "endpoint_digest": "sha256:fixture"}

    plain = RouteBinding(_table(), {"local-chat": Audited()})
    guarded = RouteBinding(
        _table(), {"local-chat": Audited()}, resilience=ResilienceManager()
    )

    unguarded = plain.select(_context("local-model"))
    wrapped = guarded.select(_context("local-model")).guarded_transport()

    assert unguarded.guarded_transport() is unguarded.transport
    assert wrapped("redacted", request_id="r1", metadata={}) == "redacted"
    assert wrapped.audit_metadata() == {
        "type": "Audited",
        "endpoint_digest": "sha256:fixture",
    }
    assert "sha256" not in repr(wrapped)


def test_breaker_records_each_call_once_without_retrying() -> None:
    import asyncio

    from openmed.service.model_router import provider_circuit_key
    from openmed.service.resilience import (
        CircuitBreakerOpenError,
        ResilienceManager,
        ServiceResilienceConfig,
    )

    resilience = ResilienceManager(
        ServiceResilienceConfig(max_attempts=3, failure_threshold=2),
        sleep=lambda _seconds: None,
    )
    calls: list[str] = []

    async def failing(text: str, **_: Any) -> str:
        calls.append(text)
        raise RuntimeError("synthetic outage")

    binding = RouteBinding(_table(), {"local-chat": failing}, resilience=resilience)
    routed = binding.select(_context("local-model"))

    for attempt in ("first", "second"):
        with pytest.raises(RuntimeError):
            asyncio.run(routed.guarded_transport()(attempt))

    assert calls == ["first", "second"]
    assert not resilience.is_available(provider_circuit_key("local-chat"))
    with pytest.raises(CircuitBreakerOpenError):
        routed.run(lambda: "not called")
    with pytest.raises(ModelRouteDenied) as exc_info:
        binding.select(_context("local-model"))
    assert exc_info.value.reason_code == "no_eligible_fallback"
