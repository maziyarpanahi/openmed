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
``local_only`` provider ``injected-transport`` with one route on the caller's
surface that serves every task and model alias.

Given the service's :class:`~openmed.service.resilience.ResilienceManager`, a
binding reads provider health from its circuit breaker when it resolves
(:func:`~openmed.service.model_router.fallback.circuit_availability`), so an
open primary fails over without widening the egress class, and every call to
the chosen provider is checked against and recorded in the same breaker under
:func:`~openmed.service.model_router.fallback.provider_circuit_key`.

Denials carry a reason code and the value-free decision only: no model alias,
task string, prompt, endpoint or credential.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Optional

from openmed.core.errors import PolicyError
from openmed.service.model_router.fallback import (
    circuit_availability,
    provider_circuit_key,
)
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
    RouteTask,
)

if TYPE_CHECKING:
    from openmed.service.resilience import ResilienceManager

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
        resilience: The resilience manager whose breaker records calls to the
            provider, or ``None`` when calls are not recorded.
    """

    decision: RouteDecision
    transport: Any = field(repr=False)
    resilience: Optional["ResilienceManager"] = field(
        default=None, repr=False, compare=False
    )

    def run(self, operation: Callable[[], Any]) -> Any:
        """Run one call to the provider through its circuit breaker.

        The call passes the provider's breaker
        (:meth:`~openmed.service.resilience.ResilienceManager.check_available`
        under :func:`provider_circuit_key`), and its outcome is recorded with
        the manager's retryability policy; an awaitable result is recorded
        once it completes. The call is never retried here, so a request is
        not sent to a provider twice and an outer retry is not multiplied.
        Without a resilience manager the operation runs as is.

        Args:
            operation: Zero-argument callable that makes the provider call.

        Returns:
            The operation's result.

        Raises:
            CircuitBreakerOpenError: When the provider's circuit opened after
                the decision was made.
        """

        resilience = self.resilience
        provider_id = self.decision.provider_id
        if resilience is None or provider_id is None:
            return operation()
        key = provider_circuit_key(provider_id)
        resilience.check_available(key)
        try:
            result = operation()
        except Exception as exc:
            resilience.record_error(key, exc)
            raise
        if inspect.isawaitable(result):
            return _settle(result, resilience, key)
        resilience.record_success(key)
        return result

    def guarded_transport(self) -> Any:
        """Return a transport that runs every call through :meth:`run`.

        Returns:
            The bound transport itself without a resilience manager;
            otherwise a :class:`CircuitGuardedTransport` that forwards calls
            and audit metadata to it.
        """

        if self.resilience is None:
            return self.transport
        return CircuitGuardedTransport(self)


class CircuitGuardedTransport:
    """A transport-shaped callable that sends each call through a breaker.

    Args:
        routed: The routed transport whose :meth:`RoutedTransport.run`
            carries each call.
    """

    def __init__(self, routed: RoutedTransport) -> None:
        self._routed = routed

    def __repr__(self) -> str:
        provider_id = self._routed.decision.provider_id
        return f"CircuitGuardedTransport(provider_id={provider_id!r})"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        transport = self._routed.transport
        return self._routed.run(lambda: transport(*args, **kwargs))

    def audit_metadata(self) -> dict[str, Any]:
        """Return the wrapped transport's value-free audit metadata."""

        transport = self._routed.transport
        metadata = getattr(transport, "audit_metadata", None)
        if callable(metadata):
            value = metadata()
            if isinstance(value, Mapping):
                return dict(value)
        return {"type": transport.__class__.__name__}


async def _settle(
    pending: Awaitable[Any], resilience: "ResilienceManager", key: str
) -> Any:
    try:
        value = await pending
    except Exception as exc:
        resilience.record_error(key, exc)
        raise
    resilience.record_success(key)
    return value


class RouteBinding:
    """A route table plus the transport bound to each declared provider.

    Args:
        table: Route table that decides every call.
        transports: Transport for each provider id. Every key must name a
            declared provider.
        transport_factory: Optional fallback that builds a transport for a
            provider without one in ``transports``; it returns ``None`` when
            it cannot serve the provider.
        resilience: Optional service resilience manager. When set, resolution
            reads provider health from its breakers and the selected
            transport runs through the provider's breaker.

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
        resilience: Optional["ResilienceManager"] = None,
    ) -> None:
        bound = dict(transports or {})
        for provider_id in bound:
            table.provider(provider_id)
        self._table = table
        self._transports = bound
        self._transport_factory = transport_factory
        self._resilience = resilience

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
        config: Any = None,
    ) -> RoutedTransport:
        """Resolve one call and return the transport that may serve it.

        Args:
            context: What the caller knows about the call.
            api_shapes: API shapes the caller can send. When set, an allowed
                provider with another shape is refused with
                ``api_shape_unsupported``.
            config: Optional OpenMed config passed to
                :meth:`RouteTable.resolve`; its ``local_only`` flag turns
                offline mode on.

        Returns:
            The ``allow`` decision and its transport.

        Raises:
            ModelRouteDenied: With the decision's reason code on deny, with
                ``api_shape_unsupported`` when the provider speaks another API
                shape, or with ``provider_transport_missing`` when no
                transport is bound to the provider.
        """

        resilience = self._resilience
        decision = self._table.resolve(
            context,
            provider_available=(
                circuit_availability(resilience) if resilience is not None else None
            ),
            config=config,
        )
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
        return RoutedTransport(
            decision=decision, transport=transport, resilience=resilience
        )


def injected_transport_table(
    surface: RouteSurface | str,
    *,
    data_class: DataClass | str = DataClass.REDACTED_TEXT,
) -> RouteTable:
    """Return the table that routes every call to an injected transport.

    The injected transport runs in process, so it is declared as the
    ``local_only`` provider ``injected-transport`` with the ``openmed_local``
    API shape. One route, also named ``injected-transport``, serves every
    task and model alias on ``surface``.

    Args:
        surface: Surface whose calls the transport serves.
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
        data_class=data_class,
    )


def single_provider_table(
    provider: ProviderSpec,
    *,
    route_id: str,
    surface: RouteSurface | str,
    data_class: DataClass | str = DataClass.REDACTED_TEXT,
) -> RouteTable:
    """Return a table with one provider and one route to it.

    Configurations that predate route tables translate to this shape.

    Args:
        provider: The only declared provider.
        route_id: Id of the only route.
        surface: Surface the route serves.
        data_class: Most sensitive data class the route accepts.

    Returns:
        A table whose route serves every task and model alias on
        ``surface``.

    Raises:
        ModelRouteError: If the route id, surface or data class is invalid.
    """

    route = ModelRoute(
        route_id=route_id,
        surface=surface,
        tasks=tuple(task.value for task in RouteTask),
        models=(MODEL_WILDCARD,),
        providers=(provider.provider_id,),
        data_class=data_class,
    )
    return RouteTable(ProviderRegistry([provider]), [route])


__all__ = [
    "BINDING_REASON_CODES",
    "CircuitGuardedTransport",
    "INJECTED_TRANSPORT_PROVIDER_ID",
    "MODEL_ROUTE_DENIED_REASON_CODES",
    "ModelRouteDenied",
    "RouteBinding",
    "RoutedTransport",
    "injected_transport_table",
    "single_provider_table",
]
