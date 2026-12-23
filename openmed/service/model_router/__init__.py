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
* :mod:`openmed.service.model_router.versions` stores route tables as
  content-addressed versions and promotes or rolls back an atomic pointer.
* :mod:`openmed.service.model_router.budgets` caps requests, input characters
  and upstream-reported tokens per route and window, denying with
  ``budget_exceeded`` before a provider is called.
* :mod:`openmed.service.model_router.decision_providers` declares decision
  servers as providers with a derived egress class and routes every decision
  call before the server is contacted.
* :mod:`openmed.service.model_router.evidence` records every route decision as
  a value-free ``model_route.decision`` audit event and adds a ``route``
  section to policy receipts.
"""

from __future__ import annotations

from openmed.service.model_router.budgets import (
    BUDGET_EVENT_KINDS,
    BudgetDimension,
    BudgetEvent,
    BudgetUsage,
    RouteBudgetLedger,
)
from openmed.service.model_router.decision_providers import (
    DECISION_PROVIDER_KIND,
    DECISION_ROUTE_DENIAL_CODES,
    DECISION_ROUTE_DENIED_CODE,
    DecisionProvider,
    DecisionProviderError,
    DecisionProviderSpec,
    DecisionRouteDeniedError,
    RoutedDecisionBackend,
    RoutedQuestionSetDecisionBackend,
    load_decision_provider,
    local_decision_provider,
    route_decision_backend,
    routed_service_backend,
)
from openmed.service.model_router.evidence import (
    ROUTE_AUDIT_UNAVAILABLE,
    ROUTE_DECISION_EVENT_TYPE,
    ROUTE_RECEIPT_PREFIX,
    RouteEvidence,
    RouteEvidenceError,
    receipt_route_section,
    record_route_decision,
    route_decision_event,
    with_route_section,
)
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
    RouteBudget,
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
    "DATA_CLASS_DENIAL_CODES",
    "DECISION_PROVIDER_KIND",
    "DECISION_ROUTE_DENIAL_CODES",
    "DECISION_ROUTE_DENIED_CODE",
    "FALLBACK_REASONS",
    "MAX_ROUTE_TABLE_BYTES",
    "MODEL_WILDCARD",
    "OBSERVATION_ERROR_CODES",
    "OFFLINE_EGRESS_CLASSES",
    "PROVIDER_REASON_CODES",
    "REMOTE_EGRESS_CLASSES",
    "ROUTE_AUDIT_UNAVAILABLE",
    "ROUTE_DECISION_EVENT_TYPE",
    "ROUTE_DECISION_REASON_CODES",
    "ROUTE_POLICY_VIOLATION_CODES",
    "ROUTE_RECEIPT_PREFIX",
    "ROUTE_TABLE_REASON_CODES",
    "ROUTE_TABLE_SCHEMA_ID",
    "ROUTE_VERSION_REASON_CODES",
    "SCHEMA_ERROR_CODES",
    "SHADOW_ELIGIBILITY_CODES",
    "SHADOW_EVENT_TYPE",
    "SURFACE_DEFAULT_TASKS",
    "TASK_HEADER",
    "TRANSITION_EVENT_TYPE",
    "ApiShape",
    "BudgetDimension",
    "BudgetEvent",
    "BudgetUsage",
    "ChallengerSpec",
    "DataClass",
    "DecisionProvider",
    "DecisionProviderError",
    "DecisionProviderSpec",
    "DecisionRouteDeniedError",
    "EgressClass",
    "ModelProviderError",
    "ModelRoute",
    "ModelRouteError",
    "ProviderAvailability",
    "ProviderRegistry",
    "ProviderSpec",
    "RouteBudget",
    "RouteBudgetLedger",
    "RouteContext",
    "RouteDecision",
    "RouteEvidence",
    "RouteEvidenceError",
    "RouteOutcome",
    "RoutePointer",
    "RouteSurface",
    "RouteTable",
    "RouteTableStore",
    "RouteTableTransition",
    "RouteTableVersion",
    "RouteTask",
    "RouteTransitionAction",
    "RouteVersionError",
    "RoutedDecisionBackend",
    "RoutedQuestionSetDecisionBackend",
    "ShadowComparison",
    "ShadowObservation",
    "ShadowRunner",
    "canonical_table_bytes",
    "circuit_availability",
    "data_class_denial",
    "fallback_eligible",
    "is_broader_egress",
    "load_decision_provider",
    "local_decision_provider",
    "observe_text",
    "offline_denial",
    "provider_circuit_key",
    "receipt_route_section",
    "record_route_decision",
    "request_task",
    "route_decision_backend",
    "route_decision_event",
    "route_policy_violation",
    "route_table_schema",
    "route_table_schema_error",
    "routed_service_backend",
    "sample_point",
    "version_digest",
    "with_route_section",
]
