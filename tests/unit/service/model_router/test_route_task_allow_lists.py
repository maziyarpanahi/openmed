"""Task allow-lists on model routes."""

from __future__ import annotations

import json
from typing import Any

import pytest

from openmed.core.schemas import load_schema
from openmed.service.model_router import (
    ROUTE_DECISION_REASON_CODES,
    SURFACE_DEFAULT_TASKS,
    TASK_HEADER,
    ModelRoute,
    ModelRouteError,
    RouteContext,
    RouteSurface,
    RouteTable,
    RouteTask,
    request_task,
)

SENTINEL = "SENTINEL-Jane-Roe-MRN-000123"
PROVIDERS = [
    {
        "provider_id": "local-summarizer",
        "api_shape": "openmed_local",
        "egress_class": "local_only",
    },
    {
        "provider_id": "local-extractor",
        "api_shape": "openmed_local",
        "egress_class": "local_only",
    },
]


def _route(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "route_id": "proxy-summaries",
        "surface": "proxy",
        "tasks": ["summarize"],
        "models": ["notes-model"],
        "providers": ["local-summarizer"],
        "data_class": "raw_text",
    }
    values.update(overrides)
    return values


def _table(*routes: dict[str, Any]) -> RouteTable:
    return RouteTable.from_mapping({"providers": PROVIDERS, "routes": list(routes)})


def _context(task: Any, **overrides: Any) -> RouteContext:
    values: dict[str, Any] = {
        "surface": "proxy",
        "task": task,
        "model": "notes-model",
        "data_class": "raw_text",
    }
    values.update(overrides)
    return RouteContext(**values)


def test_task_vocabulary_is_closed() -> None:
    assert [task.value for task in RouteTask] == [
        "chat",
        "summarize",
        "extract",
        "classify",
        "deidentify",
        "code_lookup",
    ]
    schema = load_schema("model_route_table")
    route_tasks = schema["$defs"]["route"]["properties"]["tasks"]
    assert route_tasks["items"]["enum"] == [task.value for task in RouteTask]
    assert "tasks" in schema["$defs"]["route"]["required"]
    assert "task_not_allowed" in ROUTE_DECISION_REASON_CODES


def test_unlisted_task_is_denied_with_task_not_allowed() -> None:
    table = _table(_route())

    decision = table.resolve(_context("chat"))

    assert not decision.allowed
    assert decision.reason_code == "task_not_allowed"
    assert decision.route_id == "proxy-summaries"
    assert decision.provider_id is None
    assert table.resolve(_context("summarize")).allowed


def test_listed_tasks_pick_their_route() -> None:
    table = _table(
        _route(),
        _route(
            route_id="proxy-extraction",
            tasks=["extract", "classify"],
            providers=["local-extractor"],
        ),
    )

    assert table.resolve(_context("summarize")).provider_id == "local-summarizer"
    assert table.resolve(_context("extract")).provider_id == "local-extractor"
    assert table.resolve(_context(RouteTask.CLASSIFY)).provider_id == (
        "local-extractor"
    )
    denied = table.resolve(_context("deidentify"))
    assert (denied.reason_code, denied.route_id) == (
        "task_not_allowed",
        "proxy-summaries",
    )


@pytest.mark.parametrize(
    "task",
    [SENTINEL, "Summarize", "translate", "", None, 7, "summarize "],
    ids=["sentinel", "case", "unknown", "empty", "none", "int", "padded"],
)
def test_unknown_task_is_denied_and_not_echoed(task: Any) -> None:
    table = _table(_route(tasks=[task.value for task in RouteTask]))

    decision = table.resolve(_context(task))

    assert decision.reason_code == "task_not_allowed"
    assert decision.route_id is None
    rendered = repr(decision) + json.dumps(decision.to_safe_dict())
    if isinstance(task, str) and task:
        assert task not in rendered
    assert SENTINEL not in repr(_context(task))


def test_unknown_task_on_an_unrouted_surface_is_still_task_not_allowed() -> None:
    decision = _table().resolve(_context(SENTINEL))

    assert decision.reason_code == "task_not_allowed"


def test_a_route_without_declared_tasks_fails_validation() -> None:
    route = {key: value for key, value in _route().items() if key != "tasks"}

    with pytest.raises(ModelRouteError) as excinfo:
        _table(route)
    assert (excinfo.value.reason_code, excinfo.value.pointer) == (
        "missing_field",
        "/routes/0/tasks",
    )

    with pytest.raises(ModelRouteError) as excinfo:
        _table(_route(tasks=[]))
    assert excinfo.value.pointer == "/routes/0/tasks"

    with pytest.raises(ModelRouteError) as excinfo:
        ModelRoute.from_mapping(route)
    assert excinfo.value.reason_code == "invalid_route"

    with pytest.raises(ModelRouteError) as excinfo:
        ModelRoute.from_mapping(_route(tasks=[]))
    assert excinfo.value.reason_code == "route_without_tasks"


def test_a_route_with_an_unknown_task_fails_validation() -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        _table(_route(tasks=["summarize", "translate"]))
    assert (excinfo.value.reason_code, excinfo.value.pointer) == (
        "invalid_value",
        "/routes/0/tasks/1",
    )
    assert "translate" not in str(excinfo.value)

    with pytest.raises(ModelRouteError) as excinfo:
        ModelRoute.from_mapping(_route(tasks=["translate"]))
    assert excinfo.value.reason_code == "invalid_task"


def test_route_accepts_task_enum_members() -> None:
    route = ModelRoute.from_mapping(_route(tasks=[RouteTask.SUMMARIZE]))

    assert route.tasks == ("summarize",)


def test_task_comes_from_the_header_or_the_surface_default() -> None:
    assert TASK_HEADER == "x-openmed-task"
    assert request_task("proxy", {"X-OpenMed-Task": " summarize "}) == "summarize"
    assert request_task("proxy", {"x-openmed-task": SENTINEL}) == SENTINEL
    assert request_task(RouteSurface.GATEWAY, {"accept": "json"}) == "chat"
    assert request_task("decisions") == "classify"
    assert request_task("fax") is None
    assert {
        surface.value: task.value for surface, task in SURFACE_DEFAULT_TASKS.items()
    } == {
        "proxy": "chat",
        "gateway": "chat",
        "mcp": "chat",
        "decisions": "classify",
    }
    assert set(SURFACE_DEFAULT_TASKS) == set(RouteSurface)


def test_header_task_feeds_resolution() -> None:
    table = _table(_route())

    allowed = table.resolve(
        _context(request_task("proxy", {"X-OpenMed-Task": "summarize"}))
    )
    defaulted = table.resolve(_context(request_task("proxy", {})))
    unknown = table.resolve(_context(request_task("proxy", {TASK_HEADER: SENTINEL})))

    assert allowed.allowed
    assert defaulted.reason_code == "task_not_allowed"
    assert unknown.reason_code == "task_not_allowed"
    assert SENTINEL not in json.dumps(unknown.to_safe_dict())


def test_data_class_refusal_outranks_task_refusal() -> None:
    table = _table(
        _route(route_id="chat-only", tasks=["chat"]),
        _route(route_id="summaries-redacted", data_class="redacted_text"),
    )

    decision = table.resolve(_context("summarize"))

    assert (decision.reason_code, decision.route_id) == (
        "data_class_not_allowed",
        "summaries-redacted",
    )
