"""Model router: provider declarations and deny-by-default route decisions.

* :mod:`openmed.service.model_router.providers` declares providers with a
  checked data-egress class.
* :mod:`openmed.service.model_router.routes` maps a call's surface, task and
  model alias to one declared provider and returns a value-free
  :class:`RouteDecision`.
* :mod:`openmed.service.model_router.shadow` shadows a route's challenger on
  sampled redacted calls and records a value-free comparison, never returning
  the challenger's output.
* :mod:`openmed.service.model_router.versions` stores route tables as
  content-addressed versions and promotes or rolls back an atomic pointer.
* :mod:`openmed.service.model_router.budgets` caps requests, input characters
  and upstream-reported tokens per route and window, denying with
  ``budget_exceeded`` before a provider is called.
"""

from __future__ import annotations

from openmed.service.model_router.budgets import (
    BUDGET_EVENT_KINDS,
    BudgetDimension,
    BudgetEvent,
    BudgetUsage,
    RouteBudgetLedger,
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
    ChallengerSpec,
    DataClass,
    ModelRoute,
    ModelRouteError,
    RouteBudget,
    RouteContext,
    RouteDecision,
    RouteOutcome,
    RouteSurface,
    RouteTable,
)
from openmed.service.model_router.shadow import (
    OBSERVATION_ERROR_CODES,
    SHADOW_ELIGIBILITY_CODES,
    SHADOW_EVENT_TYPE,
    ShadowComparison,
    ShadowObservation,
    ShadowRunner,
    observe_text,
    sample_point,
)
from openmed.service.model_router.versions import (
    ROUTE_VERSION_REASON_CODES,
    TRANSITION_EVENT_TYPE,
    RoutePointer,
    RouteTableStore,
    RouteTableTransition,
    RouteTableVersion,
    RouteTransitionAction,
    RouteVersionError,
    canonical_table_bytes,
    version_digest,
)

__all__ = [
    "BUDGET_EVENT_KINDS",
    "MODEL_WILDCARD",
    "OBSERVATION_ERROR_CODES",
    "PROVIDER_REASON_CODES",
    "ROUTE_DECISION_REASON_CODES",
    "ROUTE_TABLE_REASON_CODES",
    "ROUTE_VERSION_REASON_CODES",
    "SHADOW_ELIGIBILITY_CODES",
    "SHADOW_EVENT_TYPE",
    "TRANSITION_EVENT_TYPE",
    "ApiShape",
    "BudgetDimension",
    "BudgetEvent",
    "BudgetUsage",
    "ChallengerSpec",
    "DataClass",
    "EgressClass",
    "ModelProviderError",
    "ModelRoute",
    "ModelRouteError",
    "ProviderRegistry",
    "ProviderSpec",
    "RouteBudget",
    "RouteBudgetLedger",
    "RouteContext",
    "RouteDecision",
    "RouteOutcome",
    "RoutePointer",
    "RouteSurface",
    "RouteTable",
    "RouteTableStore",
    "RouteTableTransition",
    "RouteTableVersion",
    "RouteTransitionAction",
    "RouteVersionError",
    "ShadowComparison",
    "ShadowObservation",
    "ShadowRunner",
    "canonical_table_bytes",
    "observe_text",
    "sample_point",
    "version_digest",
]
