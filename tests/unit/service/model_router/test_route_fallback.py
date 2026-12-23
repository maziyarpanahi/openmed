"""Route fallback never widens the egress class."""

from __future__ import annotations

import itertools
import json
from typing import Any

import pytest

from openmed.service.model_router import (
    FALLBACK_REASONS,
    ROUTE_DECISION_REASON_CODES,
    DataClass,
    EgressClass,
    RouteContext,
    RouteOutcome,
    RouteTable,
    circuit_availability,
    fallback_eligible,
    is_broader_egress,
    provider_circuit_key,
)
from openmed.service.resilience import ResilienceManager, ServiceResilienceConfig

PUBLIC_URL = "https://hosted.example.invalid/v1"
PRIVATE_URL = "http://10.0.0.8:9000/v1"
LOOPBACK_URL = "http://127.0.0.1:8081/v1"
SENTINEL = "SENTINEL-Jane-Roe-MRN-000123"
PROVIDERS = [
    {
        "provider_id": "local-primary",
        "api_shape": "openmed_local",
        "egress_class": "local_only",
    },
    {
        "provider_id": "local-spare",
        "api_shape": "openmed_local",
        "egress_class": "local_only",
    },
    {
        "provider_id": "loopback-chat",
        "api_shape": "openai_chat",
        "egress_class": "loopback",
        "endpoint": LOOPBACK_URL,
    },
    {
        "provider_id": "private-chat",
        "api_shape": "openai_chat",
        "egress_class": "private_network",
        "endpoint": PRIVATE_URL,
    },
    {
        "provider_id": "hosted-chat",
        "api_shape": "messages",
        "egress_class": "public_internet",
        "endpoint": PUBLIC_URL,
    },
]


def _table(providers: list[str], **overrides: Any) -> RouteTable:
    route: dict[str, Any] = {
        "route_id": "proxy-chat",
        "surface": "proxy",
        "tasks": ["chat"],
        "models": ["*"],
        "providers": providers,
        "data_class": "redacted_text",
    }
    route.update(overrides)
    return RouteTable.from_mapping({"providers": PROVIDERS, "routes": [route]})


def _context(**overrides: Any) -> RouteContext:
    values: dict[str, Any] = {
        "surface": "proxy",
        "task": "chat",
        "model": "notes-model",
        "data_class": "redacted_text",
        "tripwire_passed": True,
    }
    values.update(overrides)
    return RouteContext(**values)


def _down(*provider_ids: str):
    def available(provider_id: str) -> bool:
        return provider_id not in provider_ids

    return available


def test_fallback_reason_codes_are_registered() -> None:
    assert {"fallback_selected", "no_eligible_fallback"} <= (
        ROUTE_DECISION_REASON_CODES
    )
    assert FALLBACK_REASONS == frozenset({"primary_circuit_open"})


def test_available_primary_serves_without_fallback() -> None:
    table = _table(["local-primary", "local-spare"])

    decision = table.resolve(_context(), provider_available=_down())

    assert decision.reason_code == "route_matched"
    assert decision.provider_id == "local-primary"
    assert decision.fallback_reason is None
    assert decision.fallback_from is None
    assert table.resolve(_context()) == decision


def test_local_primary_down_never_fails_over_to_public_internet() -> None:
    table = _table(["local-primary", "hosted-chat"])

    decision = table.resolve(_context(), provider_available=_down("local-primary"))

    assert decision.outcome is RouteOutcome.DENY
    assert decision.reason_code == "no_eligible_fallback"
    assert decision.provider_id is None
    assert decision.egress_class is None
    assert decision.route_id == "proxy-chat"
    assert decision.fallback_reason == "primary_circuit_open"
    assert decision.fallback_from == "local-primary"


@pytest.mark.parametrize(
    "fallback",
    ["loopback-chat", "private-chat", "hosted-chat"],
)
def test_local_primary_never_fails_over_to_any_broader_class(fallback: str) -> None:
    table = _table(["local-primary", fallback])

    decision = table.resolve(_context(), provider_available=_down("local-primary"))

    assert decision.reason_code == "no_eligible_fallback"
    assert decision.provider_id is None


def test_equal_class_fallback_is_selected_and_records_why() -> None:
    table = _table(["local-primary", "hosted-chat", "local-spare"])

    decision = table.resolve(_context(), provider_available=_down("local-primary"))

    assert decision.allowed
    assert decision.reason_code == "fallback_selected"
    assert decision.provider_id == "local-spare"
    assert decision.egress_class is EgressClass.LOCAL_ONLY
    assert decision.fallback_reason == "primary_circuit_open"
    assert decision.fallback_from == "local-primary"
    safe = decision.to_safe_dict()
    assert safe["fallback_reason"] == "primary_circuit_open"
    assert safe["fallback_from"] == "local-primary"


def test_narrower_fallback_is_selected() -> None:
    table = _table(["hosted-chat", "private-chat", "local-spare"])

    decision = table.resolve(_context(), provider_available=_down("hosted-chat"))

    assert decision.reason_code == "fallback_selected"
    assert decision.provider_id == "private-chat"
    assert decision.egress_class is EgressClass.PRIVATE_NETWORK


def test_private_primary_never_fails_over_to_public_internet() -> None:
    table = _table(["private-chat", "hosted-chat"])

    decision = table.resolve(_context(), provider_available=_down("private-chat"))

    assert decision.reason_code == "no_eligible_fallback"


def test_unavailable_fallbacks_are_skipped_in_order() -> None:
    table = _table(["hosted-chat", "private-chat", "loopback-chat", "local-spare"])

    decision = table.resolve(
        _context(),
        provider_available=_down("hosted-chat", "private-chat", "loopback-chat"),
    )

    assert decision.provider_id == "local-spare"
    assert decision.fallback_from == "hosted-chat"


def test_no_available_candidate_is_denied() -> None:
    table = _table(["local-primary", "local-spare"])

    decision = table.resolve(
        _context(), provider_available=_down("local-primary", "local-spare")
    )

    assert decision.reason_code == "no_eligible_fallback"
    assert not decision.allowed


def test_single_provider_route_with_its_primary_down_is_denied() -> None:
    decision = _table(["local-primary"]).resolve(
        _context(), provider_available=_down("local-primary")
    )

    assert decision.reason_code == "no_eligible_fallback"


def test_raw_text_fallback_stays_in_process() -> None:
    table = _table(
        ["loopback-chat", "local-primary"],
        data_class="raw_text",
        allow_raw_text=True,
    )

    decision = table.resolve(
        _context(data_class="raw_text", tripwire_passed=False),
        provider_available=_down("loopback-chat"),
    )

    assert decision.reason_code == "fallback_selected"
    assert decision.provider_id == "local-primary"


def test_data_class_denial_on_the_primary_wins_over_fallback() -> None:
    table = _table(["hosted-chat", "private-chat"])

    decision = table.resolve(
        _context(tripwire_passed=False), provider_available=_down("hosted-chat")
    )

    assert decision.reason_code == "tripwire_not_passed"
    assert decision.fallback_from is None


def test_failing_availability_check_counts_as_unavailable() -> None:
    def broken(provider_id: str) -> bool:
        if provider_id == "local-primary":
            raise RuntimeError("health probe failed")
        return True

    table = _table(["local-primary", "local-spare"])

    decision = table.resolve(_context(), provider_available=broken)

    assert decision.provider_id == "local-spare"
    assert decision.reason_code == "fallback_selected"


def test_non_true_availability_counts_as_unavailable() -> None:
    table = _table(["local-primary", "local-spare"])

    decision = table.resolve(_context(), provider_available=lambda _: "yes")

    assert decision.reason_code == "no_eligible_fallback"


def test_fallback_decisions_stay_value_free() -> None:
    table = _table(["hosted-chat", "private-chat"])

    decision = table.resolve(
        _context(model=SENTINEL), provider_available=_down("hosted-chat")
    )

    rendered = repr(decision) + json.dumps(decision.to_safe_dict())
    for value in (SENTINEL, PUBLIC_URL, PRIVATE_URL):
        assert value not in rendered


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _manager(clock: _Clock) -> ResilienceManager:
    return ResilienceManager(
        config=ServiceResilienceConfig(
            max_attempts=1, failure_threshold=2, recovery_timeout_seconds=30.0
        ),
        clock=clock,
        sleep=lambda _: None,
    )


def test_service_circuit_breaker_drives_fallback() -> None:
    clock = _Clock()
    manager = _manager(clock)
    table = _table(["local-primary", "hosted-chat", "local-spare"])
    available = circuit_availability(manager)

    def failing() -> None:
        raise RuntimeError("backend unavailable")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            manager.execute(provider_circuit_key("local-primary"), failing)

    opened = table.resolve(_context(), provider_available=available)
    assert opened.reason_code == "fallback_selected"
    assert opened.provider_id == "local-spare"

    clock.now += 31.0
    recovered = table.resolve(_context(), provider_available=available)
    assert recovered.reason_code == "route_matched"
    assert recovered.provider_id == "local-primary"
    # Reading availability never reserves the half-open probe.
    manager.check_available(provider_circuit_key("local-primary"))


def test_open_local_circuit_never_selects_public_fallback() -> None:
    clock = _Clock()
    manager = _manager(clock)
    for _ in range(2):
        manager.record_failure(provider_circuit_key("local-primary"))

    decision = _table(["local-primary", "hosted-chat"]).resolve(
        _context(), provider_available=circuit_availability(manager)
    )

    assert decision.reason_code == "no_eligible_fallback"


def test_availability_reads_do_not_create_breakers() -> None:
    manager = _manager(_Clock())

    assert circuit_availability(manager)("local-primary") is True
    assert manager.snapshots() == {}
    assert provider_circuit_key("local-primary") == (
        "model_router.provider:local-primary"
    )


def test_half_open_probe_in_flight_counts_as_unavailable() -> None:
    clock = _Clock()
    manager = _manager(clock)
    key = provider_circuit_key("local-primary")
    for _ in range(2):
        manager.record_failure(key)
    clock.now += 31.0
    manager.check_available(key)

    assert manager.is_available(key) is False
    manager.record_success(key)
    assert manager.is_available(key) is True


def test_disabled_resilience_reports_every_provider_available() -> None:
    manager = ResilienceManager(config=ServiceResilienceConfig(enabled=False))

    assert manager.is_available(provider_circuit_key("local-primary")) is True


_EGRESS = list(EgressClass)


@pytest.mark.parametrize(
    ("primary", "candidate"),
    list(itertools.product(_EGRESS, _EGRESS)),
    ids=[f"{p.value}-{c.value}" for p, c in itertools.product(_EGRESS, _EGRESS)],
)
def test_is_broader_egress_follows_the_class_order(
    primary: EgressClass, candidate: EgressClass
) -> None:
    broader = _EGRESS.index(candidate) > _EGRESS.index(primary)

    assert is_broader_egress(candidate, primary) is broader
    eligible = fallback_eligible(
        primary, candidate, DataClass.VALUE_FREE, tripwire_passed=True
    )
    assert eligible is (not broader)


def test_fallback_eligible_applies_the_data_class_matrix() -> None:
    assert not fallback_eligible(
        EgressClass.PUBLIC_INTERNET, EgressClass.PUBLIC_INTERNET, DataClass.RAW_TEXT
    )
    assert not fallback_eligible(
        EgressClass.PUBLIC_INTERNET,
        EgressClass.PRIVATE_NETWORK,
        DataClass.REDACTED_TEXT,
    )
    assert fallback_eligible(
        EgressClass.PUBLIC_INTERNET,
        EgressClass.PRIVATE_NETWORK,
        DataClass.REDACTED_TEXT,
        tripwire_passed=True,
    )
    assert not fallback_eligible(
        EgressClass.LOOPBACK, EgressClass.LOOPBACK, DataClass.RAW_TEXT
    )
    assert fallback_eligible(
        EgressClass.LOOPBACK,
        EgressClass.LOOPBACK,
        DataClass.RAW_TEXT,
        allow_raw_text=True,
    )
