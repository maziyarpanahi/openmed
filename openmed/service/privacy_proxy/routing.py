"""Model-router seam for the privacy proxy.

Every chat-completion request is resolved to a route decision on the
``proxy`` surface before any transport is called. The decision uses the
request's ``model`` field as the model alias, the ``chat`` task and the
``redacted_text`` data class, because the proxy forwards only the redacted
payload. A routed provider must speak a chat-completions API shape
(``openai_chat`` or ``openmed_local``).

A proxy created with an injected transport and no route table keeps working:
the transport becomes the ``local_only`` provider ``injected-transport`` that
serves every model alias.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, Final, Optional

from ..model_router.bindings import (
    INJECTED_TRANSPORT_PROVIDER_ID,
    RouteBinding,
    injected_transport_table,
)
from ..model_router.providers import ApiShape
from ..model_router.routes import DataClass, RouteContext, RouteSurface, RouteTable

PROXY_TASK: Final = "chat"
"""Task every chat-completion request is resolved with."""

CHAT_COMPLETIONS_API_SHAPES: Final = frozenset(
    {ApiShape.OPENAI_CHAT, ApiShape.OPENMED_LOCAL}
)
"""Provider API shapes that accept a chat-completions payload."""


def proxy_route_context(model: Any) -> RouteContext:
    """Return the route context of one chat-completion request.

    Args:
        model: The request's ``model`` field.

    Returns:
        A ``proxy`` context for the ``chat`` task carrying redacted text.
    """

    return RouteContext(
        surface=RouteSurface.PROXY,
        task=PROXY_TASK,
        model=model,
        data_class=DataClass.REDACTED_TEXT,
    )


def proxy_route_binding(
    route_table: RouteTable,
    upstreams: Optional[Mapping[str, Any]] = None,
) -> RouteBinding:
    """Bind a route table to the proxy's upstream transports.

    Args:
        route_table: Table that decides every request.
        upstreams: Transport for each provider id; every key must be a
            declared provider.

    Returns:
        The binding the proxy resolves requests with.

    Raises:
        ModelProviderError: With ``provider_not_declared`` for an upstream
            keyed by an undeclared provider id.
    """

    return RouteBinding(route_table, upstreams)


def injected_transport_binding(transport: Any) -> RouteBinding:
    """Bind an injected transport as the proxy's ``local_only`` provider.

    Args:
        transport: The in-process transport.

    Returns:
        A binding whose single wildcard route serves every model alias.
    """

    return RouteBinding(_injected_table(), {INJECTED_TRANSPORT_PROVIDER_ID: transport})


@functools.lru_cache(maxsize=1)
def _injected_table() -> RouteTable:
    return injected_transport_table(RouteSurface.PROXY, PROXY_TASK)


__all__ = [
    "CHAT_COMPLETIONS_API_SHAPES",
    "PROXY_TASK",
    "injected_transport_binding",
    "proxy_route_binding",
    "proxy_route_context",
]
