"""Offline and local-only mode denies every non-local model route."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from openmed.core.offline import OFFLINE_ENV_VAR
from openmed.service.model_router import (
    OFFLINE_EGRESS_CLASSES,
    ROUTE_DECISION_REASON_CODES,
    EgressClass,
    RouteContext,
    RouteOutcome,
    RouteTable,
    offline_denial,
)

PUBLIC_URL = "https://hosted.example.invalid/v1"
PRIVATE_URL = "http://10.0.0.8:9000/v1"
LOOPBACK_URL = "http://127.0.0.1:8081/v1"
PROVIDERS = [
    {
        "provider_id": "local-summarizer",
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
PROVIDER_EGRESS = {
    "local-summarizer": "local_only",
    "loopback-chat": "loopback",
    "private-chat": "private_network",
    "hosted-chat": "public_internet",
}


def _table(providers: list[str], **overrides: Any) -> RouteTable:
    route: dict[str, Any] = {
        "route_id": "proxy-chat",
        "surface": "proxy",
        "tasks": ["chat"],
        "models": ["*"],
        "providers": providers,
        "data_class": "value_free",
    }
    route.update(overrides)
    return RouteTable.from_mapping({"providers": PROVIDERS, "routes": [route]})


def _context(**overrides: Any) -> RouteContext:
    values: dict[str, Any] = {
        "surface": "proxy",
        "task": "chat",
        "model": "notes-model",
        "data_class": "value_free",
        "tripwire_passed": True,
    }
    values.update(overrides)
    return RouteContext(**values)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OFFLINE_ENV_VAR, "1")


def test_offline_mode_is_a_registered_reason_code() -> None:
    assert "offline_mode" in ROUTE_DECISION_REASON_CODES
    assert OFFLINE_EGRESS_CLASSES == frozenset(
        {EgressClass.LOCAL_ONLY, EgressClass.LOOPBACK}
    )


@pytest.mark.usefixtures("offline")
def test_public_internet_route_is_denied_with_offline_mode() -> None:
    table = _table(["hosted-chat"])

    decision = table.resolve(_context())

    assert decision.outcome is RouteOutcome.DENY
    assert decision.reason_code == "offline_mode"
    assert decision.route_id == "proxy-chat"
    assert decision.provider_id is None
    assert decision.egress_class is None
    assert PUBLIC_URL not in repr(decision) + json.dumps(decision.to_safe_dict())


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize(
    ("provider_id", "allowed"),
    [
        ("local-summarizer", True),
        ("loopback-chat", True),
        ("private-chat", False),
        ("hosted-chat", False),
    ],
    ids=["local_only", "loopback", "private_network", "public_internet"],
)
def test_only_local_and_loopback_providers_stay_eligible(
    provider_id: str, allowed: bool
) -> None:
    decision = _table([provider_id]).resolve(_context())

    assert decision.allowed is allowed
    if allowed:
        assert decision.reason_code == "route_matched"
        assert decision.egress_class.value == PROVIDER_EGRESS[provider_id]
    else:
        assert decision.reason_code == "offline_mode"


@pytest.mark.usefixtures("offline")
def test_local_only_routes_still_resolve_offline() -> None:
    table = _table(["local-summarizer"], data_class="raw_text")

    decision = table.resolve(_context(data_class="raw_text", tripwire_passed=False))

    assert decision.allowed
    assert decision.reason_code == "route_matched"
    assert decision.provider_id == "local-summarizer"


def test_the_same_public_route_is_allowed_online() -> None:
    decision = _table(["hosted-chat"]).resolve(_context())

    assert decision.reason_code == "route_matched"
    assert decision.provider_id == "hosted-chat"


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize(
    "overrides",
    [
        {"data_class": "value_free"},
        {"data_class": "redacted_text", "tripwire_passed": True},
        {"data_class": "redacted_text", "tripwire_passed": False},
    ],
    ids=["value-free", "redacted-tripwire", "redacted-no-tripwire"],
)
def test_no_allow_rule_overrides_offline_mode(overrides: dict[str, Any]) -> None:
    table = _table(
        ["hosted-chat", "private-chat"],
        data_class="redacted_text",
    )

    decision = table.resolve(_context(**overrides))

    assert decision.reason_code == "offline_mode"
    assert not decision.allowed


@pytest.mark.usefixtures("offline")
def test_offline_mode_is_checked_before_the_data_class_matrix() -> None:
    table = _table(["hosted-chat"], data_class="redacted_text")

    decision = table.resolve(
        _context(data_class="redacted_text", tripwire_passed=False)
    )

    assert decision.reason_code == "offline_mode"


@pytest.mark.usefixtures("offline")
def test_offline_mode_does_not_reroute_a_remote_primary() -> None:
    table = _table(["hosted-chat", "local-spare"], data_class="redacted_text")

    decision = table.resolve(_context(data_class="redacted_text"))

    assert decision.reason_code == "offline_mode"
    assert decision.provider_id is None


@pytest.mark.usefixtures("offline")
def test_offline_fallback_stays_local() -> None:
    table = _table(["loopback-chat", "local-spare"])

    decision = table.resolve(
        _context(),
        provider_available=lambda provider_id: provider_id != "loopback-chat",
    )

    assert decision.reason_code == "fallback_selected"
    assert decision.provider_id == "local-spare"


def test_config_local_only_turns_the_mode_on() -> None:
    table = _table(["hosted-chat"])

    on = table.resolve(_context(), config=SimpleNamespace(local_only=True))
    off = table.resolve(_context(), config=SimpleNamespace(local_only=False))

    assert on.reason_code == "offline_mode"
    assert off.reason_code == "route_matched"


@pytest.mark.usefixtures("offline")
def test_config_cannot_turn_environment_offline_mode_off() -> None:
    decision = _table(["hosted-chat"]).resolve(
        _context(), config=SimpleNamespace(local_only=False)
    )

    assert decision.reason_code == "offline_mode"


@pytest.mark.parametrize("value", ["0", "false", "off", ""])
def test_false_environment_values_leave_the_mode_off(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(OFFLINE_ENV_VAR, value)

    assert _table(["hosted-chat"]).resolve(_context()).allowed


def test_an_unreadable_config_fails_closed() -> None:
    class Exploding:
        @property
        def local_only(self) -> bool:
            raise RuntimeError("config unavailable")

    decision = _table(["hosted-chat"]).resolve(_context(), config=Exploding())

    assert decision.reason_code == "offline_mode"


@pytest.mark.usefixtures("offline")
def test_offline_mode_is_read_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    table = _table(["hosted-chat"])

    assert table.resolve(_context()).reason_code == "offline_mode"
    monkeypatch.delenv(OFFLINE_ENV_VAR)
    assert table.resolve(_context()).reason_code == "route_matched"


def test_offline_denial_helper() -> None:
    for egress in EgressClass:
        expected = None if egress in OFFLINE_EGRESS_CLASSES else "offline_mode"
        assert offline_denial(egress, True) == expected
        assert offline_denial(egress, False) is None
