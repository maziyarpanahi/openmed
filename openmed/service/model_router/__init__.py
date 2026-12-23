"""Model router: provider declarations and deny-by-default route decisions.

* :mod:`openmed.service.model_router.providers` declares providers with a
  checked data-egress class.
* :mod:`openmed.service.model_router.routes` maps a call's surface, task and
  model alias to one declared provider and returns a value-free
  :class:`RouteDecision`.
* :mod:`openmed.service.model_router.policy` fixes which data class may reach
  which egress class.
* :mod:`openmed.service.model_router.fallback` reads provider health from the
  service circuit breaker; a fallback never widens the egress class.
* :mod:`openmed.service.model_router.schema` defines the route-table file
  format as a registered JSON Schema with JSON-pointer errors.
* :mod:`openmed.service.model_router.shadow` shadows a route's challenger on
  sampled redacted calls and records a value-free comparison, never returning
  the challenger's output.
"""

from __future__ import annotations

from openmed.service.model_router.fallback import (
    FALLBACK_REASONS,
    ProviderAvailability,
    circuit_availability,
    provider_circuit_key,
)
from openmed.service.model_router.policy import (
    DATA_CLASS_DENIAL_CODES,
    OFFLINE_EGRESS_CLASSES,
    REMOTE_EGRESS_CLASSES,
    ROUTE_POLICY_VIOLATION_CODES,
    data_class_denial,
    fallback_eligible,
    is_broader_egress,
    offline_denial,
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
    MAX_ROUTE_TABLE_BYTES,
    MODEL_WILDCARD,
    ROUTE_DECISION_REASON_CODES,
    ROUTE_TABLE_REASON_CODES,
    SURFACE_DEFAULT_TASKS,
    TASK_HEADER,
    ChallengerSpec,
    DataClass,
    ModelRoute,
    ModelRouteError,
    RouteContext,
    RouteDecision,
    RouteOutcome,
    RouteSurface,
    RouteTable,
    RouteTask,
    request_task,
)
from openmed.service.model_router.schema import (
    ROUTE_TABLE_SCHEMA_ID,
    SCHEMA_ERROR_CODES,
    route_table_schema,
    route_table_schema_error,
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

__all__ = [
    "DATA_CLASS_DENIAL_CODES",
    "FALLBACK_REASONS",
    "MAX_ROUTE_TABLE_BYTES",
    "MODEL_WILDCARD",
    "OBSERVATION_ERROR_CODES",
    "OFFLINE_EGRESS_CLASSES",
    "PROVIDER_REASON_CODES",
    "REMOTE_EGRESS_CLASSES",
    "ROUTE_DECISION_REASON_CODES",
    "ROUTE_POLICY_VIOLATION_CODES",
    "ROUTE_TABLE_REASON_CODES",
    "ROUTE_TABLE_SCHEMA_ID",
    "SCHEMA_ERROR_CODES",
    "SHADOW_ELIGIBILITY_CODES",
    "SHADOW_EVENT_TYPE",
    "SURFACE_DEFAULT_TASKS",
    "TASK_HEADER",
    "ApiShape",
    "ChallengerSpec",
    "DataClass",
    "EgressClass",
    "ModelProviderError",
    "ModelRoute",
    "ModelRouteError",
    "ProviderAvailability",
    "ProviderRegistry",
    "ProviderSpec",
    "RouteContext",
    "RouteDecision",
    "RouteOutcome",
    "RouteSurface",
    "RouteTable",
    "RouteTask",
    "ShadowComparison",
    "ShadowObservation",
    "ShadowRunner",
    "circuit_availability",
    "data_class_denial",
    "fallback_eligible",
    "is_broader_egress",
    "observe_text",
    "offline_denial",
    "provider_circuit_key",
    "request_task",
    "route_policy_violation",
    "route_table_schema",
    "route_table_schema_error",
    "sample_point",
]
