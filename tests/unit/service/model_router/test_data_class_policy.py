"""The data-class matrix: raw text stays in process, remote needs redaction."""

from __future__ import annotations

import itertools
import json
from typing import Any, Optional

import pytest

from openmed.service.model_router import (
    DATA_CLASS_DENIAL_CODES,
    ROUTE_DECISION_REASON_CODES,
    ROUTE_POLICY_VIOLATION_CODES,
    ROUTE_TABLE_REASON_CODES,
    DataClass,
    EgressClass,
    ModelRoute,
    ModelRouteError,
    RouteContext,
    RouteTable,
    data_class_denial,
    route_policy_violation,
)

SENTINEL = "SENTINEL-Jane-Roe-MRN-000123"

PROVIDERS = [
    {
        "provider_id": "in-process",
        "api_shape": "openmed_local",
        "egress_class": "local_only",
    },
    {
        "provider_id": "loopback-chat",
        "api_shape": "openai_chat",
        "egress_class": "loopback",
        "endpoint": "http://127.0.0.1:8081/v1/chat/completions",
    },
    {
        "provider_id": "lan-chat",
        "api_shape": "openai_chat",
        "egress_class": "private_network",
        "endpoint": "https://10.0.0.5:8443/v1/chat/completions",
    },
    {
        "provider_id": "hosted-chat",
        "api_shape": "messages",
        "egress_class": "public_internet",
        "endpoint": "https://llm.example.com/v1/messages",
        "credential_file": "/srv/openmed/secrets/synthetic-provider-key",
    },
]
PROVIDER_BY_EGRESS = {
    EgressClass.LOCAL_ONLY: "in-process",
    EgressClass.LOOPBACK: "loopback-chat",
    EgressClass.PRIVATE_NETWORK: "lan-chat",
    EgressClass.PUBLIC_INTERNET: "hosted-chat",
}


def _route(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "route_id": "chat",
        "surface": "gateway",
        "tasks": ["chat"],
        "models": ["*"],
        "providers": ["hosted-chat"],
        "data_class": "redacted_text",
    }
    values.update(overrides)
    return values


def _table(*routes: dict[str, Any]) -> RouteTable:
    return RouteTable.from_mapping({"providers": PROVIDERS, "routes": list(routes)})


def _context(data_class: str, *, tripwire_passed: Any = False) -> RouteContext:
    return RouteContext(
        surface="gateway",
        task="chat",
        model="chat-model",
        data_class=data_class,
        tripwire_passed=tripwire_passed,
    )


def _expected(
    data_class: DataClass,
    egress: EgressClass,
    allow_raw_text: bool,
    tripwire_passed: bool,
) -> Optional[str]:
    if data_class is DataClass.VALUE_FREE:
        return None
    if data_class is DataClass.RAW_TEXT:
        if egress is EgressClass.LOCAL_ONLY:
            return None
        if egress is EgressClass.LOOPBACK and allow_raw_text:
            return None
        return "raw_text_not_permitted"
    if egress in (EgressClass.LOCAL_ONLY, EgressClass.LOOPBACK):
        return None
    return None if tripwire_passed else "tripwire_not_passed"


MATRIX = list(itertools.product(DataClass, EgressClass, (False, True), (False, True)))


@pytest.mark.parametrize(
    ("data_class", "egress", "allow_raw_text", "tripwire_passed"),
    MATRIX,
    ids=[f"{d.value}-{e.value}-raw{int(a)}-trip{int(t)}" for d, e, a, t in MATRIX],
)
def test_matrix_is_fixed(
    data_class: DataClass,
    egress: EgressClass,
    allow_raw_text: bool,
    tripwire_passed: bool,
) -> None:
    assert data_class_denial(
        data_class,
        egress,
        allow_raw_text=allow_raw_text,
        tripwire_passed=tripwire_passed,
    ) == _expected(data_class, egress, allow_raw_text, tripwire_passed)


def test_matrix_codes_are_registered() -> None:
    assert DATA_CLASS_DENIAL_CODES <= ROUTE_DECISION_REASON_CODES
    assert ROUTE_POLICY_VIOLATION_CODES <= ROUTE_TABLE_REASON_CODES


def test_raw_text_to_a_public_provider_is_denied() -> None:
    assert (
        data_class_denial(
            "raw_text",
            "public_internet",
            allow_raw_text=True,
            tripwire_passed=True,
        )
        == "raw_text_not_permitted"
    )
    table = _table(_route(providers=["hosted-chat"]))

    decision = table.resolve(_context("raw_text", tripwire_passed=True))

    assert not decision.allowed
    assert decision.reason_code == "data_class_not_allowed"


@pytest.mark.parametrize("remote", ["hosted-chat", "lan-chat"])
@pytest.mark.parametrize(
    "route",
    [
        {"data_class": "raw_text"},
        {"data_class": "raw_text", "allow_raw_text": True},
    ],
    ids=["raw-route", "raw-route-with-opt-in"],
)
def test_a_table_letting_raw_text_reach_a_remote_provider_fails_to_load(
    remote: str, route: dict[str, Any]
) -> None:
    for providers in ([remote], ["in-process", remote]):
        with pytest.raises(ModelRouteError) as excinfo:
            _table(_route(providers=providers, **route))
        assert excinfo.value.reason_code == "raw_text_to_remote_provider"
        assert remote not in str(excinfo.value)


def test_allow_raw_text_on_a_route_without_raw_text_fails_to_load() -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        _table(_route(providers=["hosted-chat"], allow_raw_text=True))

    assert excinfo.value.reason_code == "raw_text_flag_mismatch"


def test_raw_text_to_loopback_needs_the_route_opt_in() -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        _table(_route(providers=["loopback-chat"], data_class="raw_text"))
    assert excinfo.value.reason_code == "allow_raw_text_required"

    table = _table(
        _route(
            providers=["loopback-chat"],
            data_class="raw_text",
            allow_raw_text=True,
        )
    )
    decision = table.resolve(_context("raw_text"))

    assert decision.allowed
    assert decision.provider_id == "loopback-chat"
    assert decision.egress_class is EgressClass.LOOPBACK
    assert (
        data_class_denial("raw_text", "loopback", allow_raw_text=False)
        == "raw_text_not_permitted"
    )


def test_raw_text_reaches_in_process_providers_without_an_opt_in() -> None:
    table = _table(_route(providers=["in-process"], data_class="raw_text"))

    decision = table.resolve(_context("raw_text"))

    assert decision.allowed
    assert decision.egress_class is EgressClass.LOCAL_ONLY


@pytest.mark.parametrize("remote", ["hosted-chat", "lan-chat"])
def test_redacted_text_reaches_a_remote_provider_only_after_the_tripwire(
    remote: str,
) -> None:
    table = _table(_route(providers=[remote]))

    for tripwire_passed in (False, None, "true", 1):
        denied = table.resolve(
            _context("redacted_text", tripwire_passed=tripwire_passed)
        )
        assert denied.reason_code == "tripwire_not_passed"
        assert denied.route_id == "chat"
        assert denied.provider_id is None

    allowed = table.resolve(_context("redacted_text", tripwire_passed=True))
    assert allowed.allowed
    assert allowed.provider_id == remote


@pytest.mark.parametrize("local", ["in-process", "loopback-chat"])
def test_redacted_text_to_local_providers_needs_no_tripwire(local: str) -> None:
    table = _table(_route(providers=[local]))

    assert table.resolve(_context("redacted_text")).allowed


@pytest.mark.parametrize("provider", sorted(PROVIDER_BY_EGRESS.values()))
def test_value_free_data_reaches_every_egress_class(provider: str) -> None:
    table = _table(_route(providers=[provider], data_class="value_free"))

    assert table.resolve(_context("value_free")).allowed


@pytest.mark.parametrize(
    ("data_class", "allow_raw_text", "egress", "expected"),
    [
        ("redacted_text", False, ["public_internet"], None),
        ("value_free", False, ["public_internet"], None),
        ("raw_text", False, ["local_only"], None),
        ("raw_text", True, ["local_only", "loopback"], None),
        ("raw_text", False, ["local_only", "loopback"], "allow_raw_text_required"),
        (
            "raw_text",
            True,
            ["loopback", "private_network"],
            "raw_text_to_remote_provider",
        ),
        ("redacted_text", True, ["loopback"], "raw_text_flag_mismatch"),
    ],
)
def test_route_policy_violation(
    data_class: str,
    allow_raw_text: bool,
    egress: list[str],
    expected: Optional[str],
) -> None:
    assert route_policy_violation(data_class, allow_raw_text, egress) == expected


def test_allow_raw_text_must_be_a_boolean() -> None:
    route = _route(
        providers=["loopback-chat"], data_class="raw_text", allow_raw_text="yes"
    )
    with pytest.raises(ModelRouteError) as excinfo:
        ModelRoute.from_mapping(route)
    assert excinfo.value.reason_code == "invalid_route"

    with pytest.raises(ModelRouteError) as excinfo:
        _table(route)
    assert excinfo.value.reason_code == "invalid_type"
    assert excinfo.value.pointer == "/routes/0/allow_raw_text"


def test_matrix_denials_carry_no_request_text() -> None:
    table = _table(_route(providers=["hosted-chat"]))
    context = RouteContext(
        surface="gateway",
        task="chat",
        model=SENTINEL,
        data_class="redacted_text",
        tripwire_passed=False,
    )

    decision = table.resolve(context)

    assert decision.reason_code == "tripwire_not_passed"
    rendered = repr(decision) + json.dumps(decision.to_safe_dict())
    assert SENTINEL not in rendered

    decision = table.resolve(_context("redacted_text"))
    rendered = repr(decision) + json.dumps(decision.to_safe_dict())
    assert decision.reason_code == "tripwire_not_passed"
    assert "llm.example.com" not in rendered
    assert "chat-model" not in rendered
