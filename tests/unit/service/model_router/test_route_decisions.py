"""Deny-by-default route decisions for model calls."""

from __future__ import annotations

import copy
import json
import pickle
from typing import Any

import pytest

from openmed.core.errors import ConfigurationError, OpenMedError
from openmed.service.model_router import (
    ROUTE_DECISION_REASON_CODES,
    ROUTE_TABLE_REASON_CODES,
    DataClass,
    EgressClass,
    ModelRoute,
    ModelRouteError,
    ProviderRegistry,
    RouteContext,
    RouteDecision,
    RouteOutcome,
    RouteSurface,
    RouteTable,
)

PUBLIC_URL = "https://llm.example.com/v1/chat/completions"
CREDENTIAL_PATH = "/srv/openmed/secrets/synthetic-provider-key"
SENTINEL = "SENTINEL-Jane-Roe-MRN-000123"

LOCAL = {
    "provider_id": "local-summarizer",
    "api_shape": "openmed_local",
    "egress_class": "local_only",
}
REMOTE = {
    "provider_id": "hosted-chat",
    "api_shape": "openai_chat",
    "egress_class": "public_internet",
    "endpoint": PUBLIC_URL,
    "credential_file": CREDENTIAL_PATH,
}
LOOPBACK = {
    "provider_id": "loopback-chat",
    "api_shape": "openai_chat",
    "egress_class": "loopback",
    "endpoint": "http://127.0.0.1:8081/v1/chat/completions",
}


def _route(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "route_id": "proxy-summaries",
        "surface": "proxy",
        "tasks": ["summarize"],
        "models": ["summarizer"],
        "providers": ["local-summarizer"],
        "data_class": "redacted_text",
    }
    values.update(overrides)
    return values


def _table(*routes: dict[str, Any], providers: Any = None) -> RouteTable:
    return RouteTable.from_mapping(
        {
            "providers": (
                [LOCAL, REMOTE, LOOPBACK] if providers is None else providers
            ),
            "routes": list(routes),
        }
    )


def _context(**overrides: Any) -> RouteContext:
    values: dict[str, Any] = {
        "surface": "proxy",
        "task": "summarize",
        "model": "summarizer",
        "data_class": "redacted_text",
    }
    values.update(overrides)
    return RouteContext(**values)


def _rendered(decision: RouteDecision) -> str:
    return "\n".join(
        (
            repr(decision),
            str(decision),
            json.dumps(decision.to_safe_dict(), sort_keys=True),
        )
    )


@pytest.mark.parametrize("surface", [surface.value for surface in RouteSurface])
@pytest.mark.parametrize("data_class", [value.value for value in DataClass])
def test_empty_table_denies_every_request(surface: str, data_class: str) -> None:
    for table in (
        RouteTable(ProviderRegistry([])),
        RouteTable.from_mapping({}),
        RouteTable.from_mapping({"providers": [LOCAL, REMOTE], "routes": []}),
    ):
        decision = table.resolve(
            _context(surface=surface, data_class=data_class, model="any-model")
        )

        assert decision.outcome is RouteOutcome.DENY
        assert decision.allowed is False
        assert decision.reason_code == "no_route"
        assert decision.provider_id is None
        assert decision.egress_class is None
        assert decision.route_id is None
        assert decision.table_digest == table.digest


def test_there_is_no_implicit_default_route() -> None:
    table = _table(_route())

    for context in (
        _context(surface="gateway"),
        _context(task="classify"),
        _context(model="another-model"),
    ):
        decision = table.resolve(context)
        assert decision.reason_code == "no_route"
        assert not decision.allowed


def test_matching_route_allows_its_first_provider() -> None:
    table = _table(_route(providers=["local-summarizer", "loopback-chat"]))

    decision = table.resolve(_context())

    assert decision == RouteDecision(
        outcome=RouteOutcome.ALLOW,
        reason_code="route_matched",
        table_digest=table.digest,
        route_id="proxy-summaries",
        provider_id="local-summarizer",
        egress_class=EgressClass.LOCAL_ONLY,
    )
    assert decision.allowed
    assert table.provider(decision.provider_id).provider_id == "local-summarizer"


def test_first_matching_rule_wins() -> None:
    table = _table(
        _route(route_id="first", providers=["loopback-chat"]),
        _route(route_id="second", providers=["local-summarizer"]),
        _route(route_id="wildcard", models=["*"], providers=["hosted-chat"]),
    )

    decision = table.resolve(_context())
    assert decision.route_id == "first"
    assert decision.provider_id == "loopback-chat"
    assert decision.egress_class is EgressClass.LOOPBACK

    other = table.resolve(_context(model="other-model", tripwire_passed=True))
    assert other.route_id == "wildcard"
    assert other.provider_id == "hosted-chat"
    assert other.egress_class is EgressClass.PUBLIC_INTERNET


def test_same_context_always_yields_the_same_decision() -> None:
    mapping = {
        "providers": [LOCAL, REMOTE],
        "routes": [_route(), _route(route_id="chat", tasks=["chat"], models=["*"])],
    }
    first = RouteTable.from_mapping(mapping)
    second = RouteTable.from_mapping(copy.deepcopy(mapping))
    contexts = [
        _context(),
        _context(task="chat", model="m1"),
        _context(surface="mcp"),
        _context(data_class="raw_text"),
    ]

    assert first.digest == second.digest
    decisions = [first.resolve(context) for context in contexts]
    for _ in range(3):
        assert [first.resolve(context) for context in contexts] == decisions
        assert [second.resolve(context) for context in contexts] == decisions
    assert len({hash(decision) for decision in decisions}) == len(decisions)


def test_digest_tracks_routes_order_and_endpoints_but_not_provider_order() -> None:
    base = _table(_route(), _route(route_id="b", tasks=["chat"]))
    reordered_providers = _table(
        _route(),
        _route(route_id="b", tasks=["chat"]),
        providers=[LOOPBACK, REMOTE, LOCAL],
    )
    reordered_routes = _table(_route(route_id="b", tasks=["chat"]), _route())
    moved_endpoint = _table(
        _route(),
        _route(route_id="b", tasks=["chat"]),
        providers=[LOCAL, {**REMOTE, "endpoint": "https://llm2.example.com/v1"}],
    )

    assert base.digest == reordered_providers.digest
    assert base.digest != reordered_routes.digest
    assert base.digest != moved_endpoint.digest
    assert base.digest.startswith("sha256:")


def test_request_more_sensitive_than_every_route_is_denied() -> None:
    table = _table(_route())

    decision = table.resolve(_context(data_class="raw_text"))

    assert decision.reason_code == "data_class_not_allowed"
    assert decision.route_id == "proxy-summaries"
    assert decision.provider_id is None
    assert table.resolve(_context(data_class="value_free")).allowed


def test_context_without_a_data_class_counts_as_raw_text() -> None:
    table = _table(_route())

    context = RouteContext(surface="proxy", task="summarize", model="summarizer")

    assert context.data_class is DataClass.RAW_TEXT
    assert table.resolve(context).reason_code == "data_class_not_allowed"


def test_a_later_route_that_accepts_the_data_class_wins() -> None:
    table = _table(
        _route(route_id="redacted-remote", providers=["hosted-chat"]),
        _route(
            route_id="raw-local",
            providers=["local-summarizer"],
            data_class="raw_text",
        ),
    )

    raw = table.resolve(_context(data_class="raw_text"))
    redacted = table.resolve(_context(data_class="redacted_text", tripwire_passed=True))

    assert (raw.route_id, raw.provider_id) == ("raw-local", "local-summarizer")
    assert (redacted.route_id, redacted.provider_id) == (
        "redacted-remote",
        "hosted-chat",
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"surface": "fax"},
        {"surface": None},
        {"surface": ["proxy"]},
        {"data_class": "phi"},
        {"data_class": 3},
        {"task": "Summarize"},
        {"task": None},
        {"task": "x" * 64},
        {"model": ""},
        {"model": "two words"},
        {"model": 7},
        {"model": "m" * 200},
    ],
    ids=lambda overrides: "-".join(
        f"{k}:{type(v).__name__}" for k, v in overrides.items()
    ),
)
def test_malformed_context_is_denied_without_raising(
    overrides: dict[str, Any],
) -> None:
    table = _table(_route(models=["*"]))

    decision = table.resolve(_context(**overrides))

    assert decision.reason_code == "invalid_context"
    assert decision.outcome is RouteOutcome.DENY


def test_non_context_input_is_denied() -> None:
    table = _table(_route())

    for value in (None, {"surface": "proxy"}, SENTINEL):
        decision = table.resolve(value)  # type: ignore[arg-type]
        assert decision.reason_code == "invalid_context"
        assert SENTINEL not in _rendered(decision)


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": SENTINEL + " please summarize the note"},
        {"model": SENTINEL},
        {"task": SENTINEL},
        {"surface": SENTINEL},
        {"data_class": SENTINEL},
    ],
    ids=["model-text", "model-alias", "task", "surface", "data-class"],
)
def test_decisions_contain_no_request_text(overrides: dict[str, Any]) -> None:
    table = _table(
        _route(models=["*"], providers=["hosted-chat"]),
        _route(route_id="chat", tasks=["chat"], models=["*"]),
    )
    context = _context(**overrides)

    decision = table.resolve(context)

    assert SENTINEL not in _rendered(decision)


def test_allowed_decision_with_sentinel_alias_carries_no_alias() -> None:
    alias = "SENTINEL-alias-0042"
    table = _table(_route(models=["*"], providers=["hosted-chat"]))

    decision = table.resolve(_context(model=alias, tripwire_passed=True))

    assert decision.allowed
    assert alias not in _rendered(decision)
    assert PUBLIC_URL not in _rendered(decision)
    assert set(decision.to_safe_dict()) == {
        "outcome",
        "reason_code",
        "route_id",
        "provider_id",
        "egress_class",
        "table_digest",
    }


def test_context_repr_hides_model_and_task() -> None:
    context = _context(model=SENTINEL, task=SENTINEL)

    assert SENTINEL not in repr(context)


def test_table_safe_dict_shows_no_url_or_credential_path() -> None:
    table = _table(_route(providers=["hosted-chat", "local-summarizer"]))

    rendered = json.dumps(table.to_safe_dict(), sort_keys=True) + repr(table)

    assert PUBLIC_URL not in rendered
    assert "llm.example.com" not in rendered
    assert CREDENTIAL_PATH not in rendered
    assert table.to_safe_dict()["digest"] == table.digest
    assert table.to_safe_dict()["routes"] == [
        {
            "route_id": "proxy-summaries",
            "surface": "proxy",
            "tasks": ["summarize"],
            "models": ["summarizer"],
            "providers": ["hosted-chat", "local-summarizer"],
            "data_class": "redacted_text",
            "allow_raw_text": False,
        }
    ]


def test_route_naming_an_undeclared_provider_is_refused_at_load() -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        _table(_route(providers=["missing-provider"]))

    assert excinfo.value.reason_code == "provider_not_declared"
    assert "missing-provider" not in str(excinfo.value)
    assert excinfo.value.details == {
        "reason_code": "provider_not_declared",
        "pointer": "/routes/0/providers/0",
    }


@pytest.mark.parametrize(
    ("route", "reason"),
    [
        (_route(route_id="Bad Id"), "invalid_route_id"),
        (_route(surface="fax"), "unknown_surface"),
        (_route(data_class="phi"), "unknown_data_class"),
        (
            {k: v for k, v in _route().items() if k != "data_class"},
            "missing_data_class",
        ),
        ({k: v for k, v in _route().items() if k != "tasks"}, "invalid_route"),
        ({**_route(), "fallback": True}, "invalid_route"),
        (_route(tasks=[]), "route_without_tasks"),
        (_route(tasks=["Summarize"]), "invalid_task"),
        (_route(tasks=["summarize", "summarize"]), "duplicate_route_task"),
        (_route(tasks="summarize"), "invalid_route"),
        (_route(models=[]), "route_without_models"),
        (_route(models=["two words"]), "invalid_model_alias"),
        (_route(models=["*", "summarizer"]), "invalid_model_alias"),
        (_route(models=["a", "a"]), "duplicate_route_model"),
        (_route(providers=[]), "route_without_providers"),
        (_route(providers=[3]), "invalid_route"),
        (
            _route(providers=["local-summarizer", "local-summarizer"]),
            "duplicate_route_provider",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_invalid_routes_are_refused_with_a_reason_code(
    route: dict[str, Any], reason: str
) -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        ModelRoute.from_mapping(route)

    assert excinfo.value.reason_code == reason
    assert reason in ROUTE_TABLE_REASON_CODES
    with pytest.raises(ModelRouteError) as table_error:
        _table(route)
    assert table_error.value.pointer.startswith("/routes/0")


def test_table_level_errors() -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        _table(_route(), _route())
    assert excinfo.value.reason_code == "duplicate_route"

    assert excinfo.value.pointer == "/routes/1/route_id"

    for mapping, reason, pointer in (
        (
            {"providers": [], "routes": [], "default": "hosted-chat"},
            "unknown_field",
            "/default",
        ),
        ({"routes": {"a": 1}}, "invalid_type", "/routes"),
        ([], "invalid_type", ""),
    ):
        with pytest.raises(ModelRouteError) as excinfo:
            RouteTable.from_mapping(mapping)  # type: ignore[arg-type]
        assert (excinfo.value.reason_code, excinfo.value.pointer) == (
            reason,
            pointer,
        )

    with pytest.raises(ModelRouteError) as excinfo:
        RouteTable(registry={})  # type: ignore[arg-type]
    assert excinfo.value.reason_code == "invalid_route_table"

    with pytest.raises(ModelRouteError) as excinfo:
        RouteTable(ProviderRegistry([]), routes=[_route()])  # type: ignore[list-item]
    assert excinfo.value.reason_code == "invalid_route"

    with pytest.raises(ModelRouteError) as provider_error:
        _table(_route(), providers=[{**REMOTE, "egress_class": "loopback"}])
    assert provider_error.value.reason_code == "egress_class_mismatch"
    assert provider_error.value.pointer == "/providers/0/egress_class"
    assert "llm.example.com" not in str(provider_error.value)


def test_route_errors_are_value_free_configuration_errors() -> None:
    error = ModelRouteError("not-a-code " + SENTINEL)

    assert isinstance(error, ConfigurationError)
    assert isinstance(error, OpenMedError)
    assert isinstance(error, ValueError)
    assert error.reason_code == "invalid_route_table"
    assert SENTINEL not in str(error)
    restored = pickle.loads(pickle.dumps(ModelRouteError("duplicate_route")))
    assert restored.reason_code == "duplicate_route"


def test_route_objects_are_frozen_and_normalized() -> None:
    route = ModelRoute(
        route_id="mcp-extract",
        surface="mcp",
        tasks=["extract"],
        models=("extractor",),
        providers=["local-summarizer"],
        data_class="raw_text",
    )

    assert route.surface is RouteSurface.MCP
    assert route.data_class is DataClass.RAW_TEXT
    assert route.tasks == ("extract",)
    assert route.providers == ("local-summarizer",)
    with pytest.raises(AttributeError):
        route.route_id = "other"  # type: ignore[misc]


def test_reason_code_catalog_covers_every_decision() -> None:
    table = _table(_route())
    observed = {
        table.resolve(_context()).reason_code,
        table.resolve(_context(surface="gateway")).reason_code,
        table.resolve(_context(data_class="raw_text")).reason_code,
        table.resolve(_context(surface="nope")).reason_code,
    }

    assert observed <= ROUTE_DECISION_REASON_CODES
    assert observed == {
        "route_matched",
        "no_route",
        "data_class_not_allowed",
        "invalid_context",
    }


class _SpyTransport:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, provider_id: str, payload: str) -> str:
        self.calls.append(provider_id)
        return "ok"


def _governed_call(
    table: RouteTable, context: RouteContext, transport: _SpyTransport, text: str
) -> dict[str, Any]:
    decision = table.resolve(context)
    if not decision.allowed:
        return {"error": decision.reason_code, "route": decision.to_safe_dict()}
    assert decision.provider_id is not None
    transport(decision.provider_id, text)
    return {"route": decision.to_safe_dict()}


def test_caller_gated_by_decisions_never_reaches_a_transport_on_deny() -> None:
    transport = _SpyTransport()
    table = _table(_route())

    denied = _governed_call(
        table, _context(model="unrouted"), transport, "[NAME_1] synthetic note"
    )
    allowed = _governed_call(table, _context(), transport, "[NAME_1] synthetic note")

    assert denied["error"] == "no_route"
    assert transport.calls == ["local-summarizer"]
    assert allowed["route"]["provider_id"] == "local-summarizer"
    assert "synthetic note" not in json.dumps([denied, allowed])
