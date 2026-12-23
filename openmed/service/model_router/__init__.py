"""Model router: provider declarations and deny-by-default route decisions.

* :mod:`openmed.service.model_router.providers` declares providers with a
  checked data-egress class.
* :mod:`openmed.service.model_router.routes` maps a call's surface, task and
  model alias to one declared provider and returns a value-free
  :class:`RouteDecision`.
"""

from __future__ import annotations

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
    ROUTE_TABLE_REASON_CODES,
    DataClass,
    ModelRoute,
    ModelRouteError,
    RouteContext,
    RouteDecision,
    RouteOutcome,
    RouteSurface,
    RouteTable,
)

__all__ = [
    "MODEL_WILDCARD",
    "PROVIDER_REASON_CODES",
    "ROUTE_DECISION_REASON_CODES",
    "ROUTE_TABLE_REASON_CODES",
    "ApiShape",
    "DataClass",
    "EgressClass",
    "ModelProviderError",
    "ModelRoute",
    "ModelRouteError",
    "ProviderRegistry",
    "ProviderSpec",
    "RouteContext",
    "RouteDecision",
    "RouteOutcome",
    "RouteSurface",
    "RouteTable",
]
