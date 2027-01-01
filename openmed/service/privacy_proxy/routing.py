"""Model-router seam for the privacy proxy.

Every chat-completion request is resolved to a route decision on the
``proxy`` surface before any transport is called. The decision uses the
request's ``model`` field as the model alias, the task named by the
``x-openmed-task`` header (``chat`` without it) and the ``redacted_text`` data
class, because the proxy forwards only the redacted payload. A request that
reaches routing has passed the outbound tripwire on every redacted text leaf,
so remote providers may receive it. A routed provider must speak a
chat-completions API shape (``openai_chat`` or ``openmed_local``).

A proxy created with an injected transport and no route table keeps working:
the transport becomes the ``local_only`` provider ``injected-transport`` that
serves every task and model alias.

With an audit sink, every decision, including a denial, is appended to it as
a value-free ``model_route.decision`` event (see
:mod:`openmed.service.model_router.evidence`).
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final, Optional

from ..model_router.bindings import (
    INJECTED_TRANSPORT_PROVIDER_ID,
    RouteBinding,
    injected_transport_table,
)
from ..model_router.providers import ApiShape
from ..model_router.routes import (
    SURFACE_DEFAULT_TASKS,
    DataClass,
    RouteContext,
    RouteSurface,
    RouteTable,
)

if TYPE_CHECKING:
    from ..resilience import ResilienceManager

PROXY_TASK: Final = SURFACE_DEFAULT_TASKS[RouteSurface.PROXY].value
"""Task a chat-completion request is resolved with when it names none."""

CHAT_COMPLETIONS_API_SHAPES: Final = frozenset(
    {ApiShape.OPENAI_CHAT, ApiShape.OPENMED_LOCAL}
)
"""Provider API shapes that accept a chat-completions payload."""

MESSAGES_API_SHAPES: Final = frozenset({ApiShape.MESSAGES, ApiShape.OPENMED_LOCAL})
"""Provider API shapes that accept a Messages payload."""


def proxy_route_context(
    model: Any,
    *,
    task: Any = PROXY_TASK,
    tripwire_passed: bool = False,
) -> RouteContext:
    """Return the route context of one chat-completion request.

    Args:
        model: The request's ``model`` field.
        task: Task the request names, usually from
            :func:`~openmed.service.model_router.routes.request_task`.
        tripwire_passed: Whether the outbound tripwire found nothing in the
            redacted payload.

    Returns:
        A ``proxy`` context carrying redacted text.
    """

    return RouteContext(
        surface=RouteSurface.PROXY,
        task=task,
        model=model,
        data_class=DataClass.REDACTED_TEXT,
        tripwire_passed=tripwire_passed,
    )


def proxy_route_binding(
    route_table: RouteTable,
    upstreams: Optional[Mapping[str, Any]] = None,
    *,
    resilience: Optional["ResilienceManager"] = None,
    audit_sink: Any = None,
) -> RouteBinding:
    """Bind a route table to the proxy's upstream transports.

    Args:
        route_table: Table that decides every request.
        upstreams: Transport for each provider id; every key must be a
            declared provider.
        resilience: Optional resilience manager whose breakers decide
            fallback and record every upstream call.
        audit_sink: Optional audit chain or sink that records every decision.

    Returns:
        The binding the proxy resolves requests with.

    Raises:
        ModelProviderError: With ``provider_not_declared`` for an upstream
            keyed by an undeclared provider id.
    """

    return RouteBinding(
        route_table, upstreams, resilience=resilience, audit_sink=audit_sink
    )


def injected_transport_binding(
    transport: Any, *, audit_sink: Any = None
) -> RouteBinding:
    """Bind an injected transport as the proxy's ``local_only`` provider.

    Args:
        transport: The in-process transport.
        audit_sink: Optional audit chain or sink that records every decision.

    Returns:
        A binding whose single route serves every task and model alias.
    """

    return RouteBinding(
        _injected_table(),
        {INJECTED_TRANSPORT_PROVIDER_ID: transport},
        audit_sink=audit_sink,
    )


@functools.lru_cache(maxsize=1)
def _injected_table() -> RouteTable:
    return injected_transport_table(RouteSurface.PROXY)


__all__ = [
    "CHAT_COMPLETIONS_API_SHAPES",
    "MESSAGES_API_SHAPES",
    "PROXY_TASK",
    "injected_transport_binding",
    "proxy_route_binding",
    "proxy_route_context",
]
