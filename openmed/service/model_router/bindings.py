"""Bind route decisions to the transports that carry model calls.

A surface that calls a model resolves every call to a
:class:`~openmed.service.model_router.routes.RouteDecision` before it calls
any transport. :class:`RouteBinding` pairs a :class:`RouteTable` with the
transport bound to each provider id. :meth:`RouteBinding.select` returns the
decision and the transport for an allowed call, and raises
:class:`ModelRouteDenied` otherwise, so the surface refuses the call before
anything is sent.

:func:`injected_transport_table` keeps in-process transports (tests and
embedded runtimes) on the same path: the injected callable becomes the
``local_only`` provider ``injected-transport`` with one wildcard route on the
caller's surface.

Denials carry a reason code and the value-free decision only: no model alias,
task string, prompt, endpoint or credential.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Optional

from openmed.core.errors import PolicyError
from openmed.service.model_router.providers import (
    PROVIDER_REASON_CODES,
    ApiShape,
    EgressClass,
    ModelProviderError,
    ProviderRegistry,
    ProviderSpec,
)
from openmed.service.model_router.routes import (
    MODEL_WILDCARD,
    ROUTE_DECISION_REASON_CODES,
    DataClass,
    ModelRoute,
    RouteContext,
    RouteDecision,
    RouteSurface,
    RouteTable,
)

INJECTED_TRANSPORT_PROVIDER_ID: Final = "injected-transport"
"""Provider id of a transport injected in process."""

BINDING_REASON_CODES: Final = frozenset(
    {"api_shape_unsupported", "provider_transport_missing"}
)
"""Reason codes a binding adds when a route allows a call it cannot serve."""

MODEL_ROUTE_DENIED_REASON_CODES: Final = (
    ROUTE_DECISION_REASON_CODES | BINDING_REASON_CODES | PROVIDER_REASON_CODES
)
"""Every reason code a :class:`ModelRouteDenied` can carry.

Provider reason codes cover a provider derived from configuration, such as a
legacy endpoint variable, that cannot be declared.
"""

TransportFactory = Callable[[ProviderSpec], Optional[Any]]


class ModelRouteDenied(PolicyError):
    """Raised when a model call is refused before any transport is called.

    The message and details carry only the reason code and the value-free
    route decision; model aliases, tasks, prompts and endpoints are never
    attached.

    Args:
        reason_code: A route decision reason code, one of
            :data:`BINDING_REASON_CODES`, or a provider reason code. Any other
            value is reported as ``no_route``.
        decision: The decision that refused the call, or that allowed a call
            no transport can serve.

    Attributes:
        reason_code: The controlled reason code.
        decision: The route decision, when one was made.
    """

    def __init__(
        self,
        reason_code: str,
        decision: Optional[RouteDecision] = None,
    ) -> None:
        safe_reason = (
            reason_code
            if reason_code in MODEL_ROUTE_DENIED_REASON_CODES
            else "no_route"
        )
        super().__init__(
            f"Model route denied: {safe_reason}",
            details={"reason_code": safe_reason},
        )
        self.reason_code = safe_reason
        self.decision = decision

    def __reduce__(self) -> tuple[Any, tuple[str, Optional[RouteDecision]]]:
        return (type(self), (self.reason_code, self.decision))

    def to_safe_details(self) -> dict[str, Any]:
        """Return the reason code, provider id and egress class only.

        Returns:
            ``reason_code``, ``provider_id`` and ``egress_class``; the last two
            are ``None`` when no provider was selected.
        """

        decision = self.decision
        egress_class = decision.egress_class if decision is not None else None
        return {
            "reason_code": self.reason_code,
            "provider_id": decision.provider_id if decision is not None else None,
            "egress_class": egress_class.value if egress_class is not None else None,
        }


@dataclass(frozen=True)
class RoutedTransport:
    """An allowed route decision and the transport that serves it.

    Attributes:
        decision: The ``allow`` decision.
        transport: Transport bound to ``decision.provider_id``. Never shown in
            ``repr``.
    """

    decision: RouteDecision
    transport: Any = field(repr=False)


class RouteBinding:
    """A route table plus the transport bound to each declared provider.

    Args:
        table: Route table that decides every call.
        transports: Transport for each provider id. Every key must name a
            declared provider.
        transport_factory: Optional fallback that builds a transport for a
            provider without one in ``transports``; it returns ``None`` when
            it cannot serve the provider.

    Raises:
        ModelProviderError: With ``provider_not_declared`` when ``transports``
            names a provider the table does not declare.
    """

    def __init__(
        self,
        table: RouteTable,
        transports: Optional[Mapping[str, Any]] = None,
        *,
        transport_factory: Optional[TransportFactory] = None,
    ) -> None:
        bound = dict(transports or {})
        for provider_id in bound:
            table.provider(provider_id)
        self._table = table
        self._transports = bound
        self._transport_factory = transport_factory

    def __repr__(self) -> str:
        return (
            f"RouteBinding(table_digest={self._table.digest!r}, "
            f"bound_providers={len(self._transports)})"
        )

    @property
    def table(self) -> RouteTable:
        """Return the route table."""

        return self._table

    def select(
        self,
        context: RouteContext,
        *,
        api_shapes: Optional[Iterable[ApiShape]] = None,
    ) -> RoutedTransport:
        """Resolve one call and return the transport that may serve it.

        Args:
            context: What the caller knows about the call.
            api_shapes: API shapes the caller can send. When set, an allowed
                provider with another shape is refused with
                ``api_shape_unsupported``.

        Returns:
            The ``allow`` decision and its transport.

        Raises:
            ModelRouteDenied: With the decision's reason code on deny, with
                ``api_shape_unsupported`` when the provider speaks another API
                shape, or with ``provider_transport_missing`` when no
                transport is bound to the provider.
        """

        decision = self._table.resolve(context)
        if not decision.allowed or decision.provider_id is None:
            raise ModelRouteDenied(decision.reason_code, decision)
        try:
            provider = self._table.provider(decision.provider_id)
        except ModelProviderError:
            raise ModelRouteDenied("provider_not_declared", decision) from None
        if api_shapes is not None and provider.api_shape not in frozenset(api_shapes):
            raise ModelRouteDenied("api_shape_unsupported", decision)
        transport = self._transports.get(provider.provider_id)
        if transport is None and self._transport_factory is not None:
            transport = self._transport_factory(provider)
        if transport is None:
            raise ModelRouteDenied("provider_transport_missing", decision)
        return RoutedTransport(decision=decision, transport=transport)


def injected_transport_table(
    surface: RouteSurface | str,
    task: str,
    *,
    data_class: DataClass | str = DataClass.REDACTED_TEXT,
) -> RouteTable:
    """Return the table that routes every call to an injected transport.

    The injected transport runs in process, so it is declared as the
    ``local_only`` provider ``injected-transport`` with the ``openmed_local``
    API shape. One route, also named ``injected-transport``, serves every
    model alias for ``task`` on ``surface``.

    Args:
        surface: Surface whose calls the transport serves.
        task: Task the surface asks for.
        data_class: Most sensitive data class the route accepts.

    Returns:
        The single-provider table.

    Raises:
        ModelRouteError: If the surface, task or data class is invalid.
    """

    provider = ProviderSpec(
        provider_id=INJECTED_TRANSPORT_PROVIDER_ID,
        api_shape=ApiShape.OPENMED_LOCAL,
        egress_class=EgressClass.LOCAL_ONLY,
    )
    return single_provider_table(
        provider,
        route_id=INJECTED_TRANSPORT_PROVIDER_ID,
        surface=surface,
        task=task,
        data_class=data_class,
    )


def single_provider_table(
    provider: ProviderSpec,
    *,
    route_id: str,
    surface: RouteSurface | str,
    task: str,
    data_class: DataClass | str = DataClass.REDACTED_TEXT,
) -> RouteTable:
    """Return a table with one provider and one wildcard route to it.

    Configurations that predate route tables translate to this shape.

    Args:
        provider: The only declared provider.
        route_id: Id of the only route.
        surface: Surface the route serves.
        task: Task the route serves.
        data_class: Most sensitive data class the route accepts.

    Returns:
        A table whose route serves every model alias for ``task`` on
        ``surface``.

    Raises:
        ModelRouteError: If the route id, surface, task or data class is
            invalid.
    """

    route = ModelRoute(
        route_id=route_id,
        surface=surface,
        tasks=(task,),
        models=(MODEL_WILDCARD,),
        providers=(provider.provider_id,),
        data_class=data_class,
    )
    return RouteTable(ProviderRegistry([provider]), [route])


__all__ = [
    "BINDING_REASON_CODES",
    "INJECTED_TRANSPORT_PROVIDER_ID",
    "MODEL_ROUTE_DENIED_REASON_CODES",
    "ModelRouteDenied",
    "RouteBinding",
    "RoutedTransport",
    "injected_transport_table",
    "single_provider_table",
]
