"""Model-router seam for privacy-gateway calls.

``POST /privacy-gateway/complete`` resolves a route decision before the
privacy gateway calls any transport. The decision uses the ``gateway``
surface, the ``chat`` task, the fixed model alias ``privacy-gateway`` (the
request names a detector model, not an upstream model) and the
``redacted_text`` data class, because the gateway forwards only redacted
text.

The transport comes from the first configuration that is set:

1. A route table. The decision picks the provider; its transport is the one
   bound to the provider id, or an :class:`HttpExternalLLMTransport` built for
   an ``openmed_local`` provider with an endpoint and no credential file.
2. An injected transport, which becomes the ``local_only`` provider
   ``injected-transport``.
3. ``OPENMED_SERVICE_PRIVACY_GATEWAY_ENDPOINT``, which becomes the
   ``public_internet`` provider ``legacy-privacy-gateway``. That is the most
   restrictive assumption about a single endpoint, and its route accepts only
   redacted text.

With none of them, the gateway stays unconfigured. Denials carry reason codes
only: no endpoint, model alias or request text.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, Optional

from .model_router.bindings import (
    INJECTED_TRANSPORT_PROVIDER_ID,
    ModelRouteDenied,
    RouteBinding,
    RoutedTransport,
    injected_transport_table,
    single_provider_table,
)
from .model_router.providers import (
    ApiShape,
    EgressClass,
    ModelProviderError,
    ProviderSpec,
)
from .model_router.routes import (
    DataClass,
    ModelRouteError,
    RouteContext,
    RouteSurface,
    RouteTable,
)
from .privacy_gateway import (
    SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR,
    HttpExternalLLMTransport,
    PrivacyGatewayConfigurationError,
)

GATEWAY_TASK: Final = "chat"
"""Task a ``POST /privacy-gateway/complete`` call is resolved with."""

GATEWAY_MODEL_ALIAS: Final = "privacy-gateway"
"""Model alias privacy-gateway calls are resolved with."""

LEGACY_GATEWAY_PROVIDER_ID: Final = "legacy-privacy-gateway"
"""Provider id of the endpoint named by the legacy endpoint variable."""


def gateway_route_context(
    surface: RouteSurface | str = RouteSurface.GATEWAY,
    task: str = GATEWAY_TASK,
) -> RouteContext:
    """Return the route context of one privacy-gateway call.

    Args:
        surface: Surface the call enters through.
        task: Task the call asks for.

    Returns:
        A context with the ``privacy-gateway`` alias carrying redacted text.
    """

    return RouteContext(
        surface=surface,
        task=task,
        model=GATEWAY_MODEL_ALIAS,
        data_class=DataClass.REDACTED_TEXT,
    )


def legacy_endpoint_table(
    endpoint: str,
    *,
    surface: RouteSurface | str = RouteSurface.GATEWAY,
    task: str = GATEWAY_TASK,
) -> RouteTable:
    """Translate one legacy endpoint into a ``public_internet`` provider route.

    Args:
        endpoint: The endpoint the legacy variable names.
        surface: Surface the route serves.
        task: Task the route serves.

    Returns:
        A table whose provider ``legacy-privacy-gateway`` speaks the
        ``openmed_local`` gateway body and whose route accepts redacted text
        for every model alias.

    Raises:
        ModelProviderError: If the endpoint is not a permitted URL.
    """

    provider = ProviderSpec(
        provider_id=LEGACY_GATEWAY_PROVIDER_ID,
        api_shape=ApiShape.OPENMED_LOCAL,
        egress_class=EgressClass.PUBLIC_INTERNET,
        endpoint=endpoint,
    )
    return single_provider_table(
        provider,
        route_id=LEGACY_GATEWAY_PROVIDER_ID,
        surface=surface,
        task=task,
        data_class=DataClass.REDACTED_TEXT,
    )


def http_transport_factory(provider: ProviderSpec) -> Optional[Any]:
    """Build the HTTP gateway transport for a provider that can use it.

    Args:
        provider: A declared provider.

    Returns:
        An :class:`HttpExternalLLMTransport` for an ``openmed_local`` provider
        with an endpoint and no credential file, otherwise ``None``.
    """

    if (
        provider.api_shape is ApiShape.OPENMED_LOCAL
        and provider.endpoint is not None
        and provider.credential_file is None
    ):
        return HttpExternalLLMTransport(endpoint=provider.endpoint)
    return None


def gateway_route_binding(
    *,
    surface: RouteSurface | str = RouteSurface.GATEWAY,
    task: str = GATEWAY_TASK,
    route_table: Optional[RouteTable] = None,
    transports: Optional[Mapping[str, Any]] = None,
    injected_transport: Optional[Any] = None,
) -> Optional[RouteBinding]:
    """Return the binding privacy-gateway calls resolve with.

    Args:
        surface: Surface the calls enter through.
        task: Task the calls ask for.
        route_table: Operator route table; takes precedence.
        transports: Transport for each provider id in ``route_table``.
        injected_transport: In-process transport used without a table.

    Returns:
        The binding, or ``None`` when no table, injected transport or legacy
        endpoint variable is configured.

    Raises:
        ModelRouteDenied: With ``provider_not_declared`` when ``transports``
            names an undeclared provider, or with the provider reason code
            when the legacy endpoint cannot be declared.
    """

    try:
        if route_table is not None:
            return RouteBinding(
                route_table,
                transports,
                transport_factory=http_transport_factory,
            )
        if injected_transport is not None:
            return RouteBinding(
                injected_transport_table(surface, task),
                {INJECTED_TRANSPORT_PROVIDER_ID: injected_transport},
            )
        try:
            legacy = HttpExternalLLMTransport.from_env()
        except PrivacyGatewayConfigurationError:
            return None
        return RouteBinding(
            legacy_endpoint_table(legacy.endpoint, surface=surface, task=task),
            {LEGACY_GATEWAY_PROVIDER_ID: legacy},
        )
    except (ModelProviderError, ModelRouteError) as exc:
        raise ModelRouteDenied(exc.reason_code) from None


def resolve_privacy_gateway_route(
    *,
    route_table: Optional[RouteTable] = None,
    transports: Optional[Mapping[str, Any]] = None,
    injected_transport: Optional[Any] = None,
) -> RoutedTransport:
    """Resolve the REST privacy-gateway call to a decision and its transport.

    Args:
        route_table: Operator route table; takes precedence.
        transports: Transport for each provider id in ``route_table``.
        injected_transport: In-process transport used without a table.

    Returns:
        The ``allow`` decision and the transport that serves it.

    Raises:
        PrivacyGatewayConfigurationError: Before any transport call, with
            ``missing_external_endpoint`` when nothing is configured, or with
            the router's reason code (for example ``no_route``) when the call
            is denied.
    """

    try:
        binding = gateway_route_binding(
            route_table=route_table,
            transports=transports,
            injected_transport=injected_transport,
        )
        if binding is None:
            raise PrivacyGatewayConfigurationError(
                f"{SERVICE_PRIVACY_GATEWAY_ENDPOINT_ENV_VAR} is not configured"
            )
        return binding.select(gateway_route_context())
    except ModelRouteDenied as exc:
        error = PrivacyGatewayConfigurationError("Privacy gateway route denied")
        error.reason_code = exc.reason_code
        raise error from None


__all__ = [
    "GATEWAY_MODEL_ALIAS",
    "GATEWAY_TASK",
    "LEGACY_GATEWAY_PROVIDER_ID",
    "gateway_route_binding",
    "gateway_route_context",
    "http_transport_factory",
    "legacy_endpoint_table",
    "resolve_privacy_gateway_route",
]
