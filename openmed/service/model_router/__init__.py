"""Model router: provider declarations and deny-by-default route decisions.

* :mod:`openmed.service.model_router.providers` declares providers with a
  checked data-egress class.
* :mod:`openmed.service.model_router.routes` maps a call's surface, task and
  model alias to one declared provider and returns a value-free
  :class:`RouteDecision`.
* :mod:`openmed.service.model_router.policy` fixes which data class may reach
  which egress class.
"""

from __future__ import annotations

from openmed.service.model_router.policy import (
    DATA_CLASS_DENIAL_CODES,
    REMOTE_EGRESS_CLASSES,
    ROUTE_POLICY_VIOLATION_CODES,
    data_class_denial,
    route_policy_violation,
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
    "DATA_CLASS_DENIAL_CODES",
    "MODEL_WILDCARD",
    "PROVIDER_REASON_CODES",
    "REMOTE_EGRESS_CLASSES",
    "ROUTE_DECISION_REASON_CODES",
    "ROUTE_POLICY_VIOLATION_CODES",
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
    "data_class_denial",
    "route_policy_violation",
]
