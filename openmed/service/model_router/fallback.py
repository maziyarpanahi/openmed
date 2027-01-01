"""Provider health for route fallback, backed by the service circuit breaker.

A route lists its providers in order. The first one serves the call; when its
circuit is open, :meth:`openmed.service.model_router.RouteTable.resolve`
falls back to the next listed provider whose egress class is no broader than
the primary's and that passes the data-class matrix. A fallback never widens
where data goes: a ``local_only`` primary never fails over to a ``loopback``,
``private_network`` or ``public_internet`` provider.

Provider health comes from the service's own
:class:`~openmed.service.resilience.ResilienceManager`, one breaker per
provider under :func:`provider_circuit_key`. Callers run each provider call
through ``manager.execute(provider_circuit_key(provider_id), call)`` so
failures open the breaker, and pass :func:`circuit_availability` of the same
manager to ``resolve``. Availability is read without reserving the half-open
recovery probe.

Example:
    >>> from openmed.service.resilience import ResilienceManager
    >>> manager = ResilienceManager()
    >>> available = circuit_availability(manager)
    >>> available("local-summarizer")
    True
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from openmed.service.resilience import ResilienceManager

PROVIDER_CIRCUIT_PREFIX: Final = "model_router.provider:"
"""Prefix of the circuit-breaker key for each provider."""

FALLBACK_REASONS: Final = frozenset({"primary_circuit_open"})
"""Values of ``RouteDecision.fallback_reason``."""

ProviderAvailability = Callable[[str], bool]
"""Callable that reports whether a provider id can take a call right now."""


def provider_circuit_key(provider_id: str) -> str:
    """Return the circuit-breaker key for one provider.

    Args:
        provider_id: Declared provider id.

    Returns:
        ``model_router.provider:<provider_id>``.
    """

    return PROVIDER_CIRCUIT_PREFIX + provider_id


def circuit_availability(manager: ResilienceManager) -> ProviderAvailability:
    """Return a provider-availability callable over a resilience manager.

    Args:
        manager: The service resilience manager whose breakers record provider
            calls under :func:`provider_circuit_key`.

    Returns:
        A callable for ``RouteTable.resolve(..., provider_available=...)``.
        It reads breaker state through
        :meth:`~openmed.service.resilience.ResilienceManager.is_available`
        and never reserves a recovery probe.
    """

    def available(provider_id: str) -> bool:
        return manager.is_available(provider_circuit_key(provider_id))

    return available


__all__ = [
    "FALLBACK_REASONS",
    "PROVIDER_CIRCUIT_PREFIX",
    "ProviderAvailability",
    "circuit_availability",
    "provider_circuit_key",
]
