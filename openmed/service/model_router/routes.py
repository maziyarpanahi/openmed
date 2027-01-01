"""Route decisions for model calls, denying by default.

A :class:`RouteTable` maps a call's surface, task and model alias to an
ordered provider list. Every route also states the most sensitive data class
it accepts. :meth:`RouteTable.resolve` turns one :class:`RouteContext` into a
:class:`RouteDecision` that allows the call to one declared provider or denies
it with a stable reason code.

There is no implicit default route. An empty table, an unknown surface, a
malformed context or a context no route matches is denied, and resolution
never raises: callers receive a deny decision rather than an exception that
could carry request text.

Routes are checked in table order and the first route that applies wins. A
route applies when its surface equals the context surface, its ``models``
list holds the model alias (or the explicit wildcard ``"*"``), its ``tasks``
list holds the task, and the request's data class is no more sensitive than
the route's ``data_class``. The first provider of the winning route serves the
call when the data-class matrix in :mod:`openmed.service.model_router.policy`
lets it receive the request: raw text only reaches in-process providers (or
opted-in loopback ones), and remote providers only receive redacted text whose
tripwire passed. The same table and the same context always produce the same
decision.

Decisions are value-free: they carry the outcome, a reason code, the route
id, the provider id, its egress class and a digest of the table. They never
carry the model alias, task string, prompt or response.

Example:
    >>> table = RouteTable.from_mapping(
    ...     {
    ...         "providers": [
    ...             {
    ...                 "provider_id": "local-summarizer",
    ...                 "api_shape": "openmed_local",
    ...                 "egress_class": "local_only",
    ...             }
    ...         ],
    ...         "routes": [
    ...             {
    ...                 "route_id": "proxy-summaries",
    ...                 "surface": "proxy",
    ...                 "tasks": ["summarize"],
    ...                 "models": ["summarizer"],
    ...                 "providers": ["local-summarizer"],
    ...                 "data_class": "redacted_text",
    ...             }
    ...         ],
    ...     }
    ... )
    >>> decision = table.resolve(
    ...     RouteContext(
    ...         surface="proxy",
    ...         task="summarize",
    ...         model="summarizer",
    ...         data_class="redacted_text",
    ...     )
    ... )
    >>> decision.allowed, decision.provider_id, decision.reason_code
    (True, 'local-summarizer', 'route_matched')
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Optional

from openmed.core.errors import ConfigurationError
from openmed.service.model_router.policy import (
    DATA_CLASS_DENIAL_CODES,
    ROUTE_POLICY_VIOLATION_CODES,
    DataClass,
    data_class_denial,
    route_policy_violation,
)
from openmed.service.model_router.providers import (
    EgressClass,
    ModelProviderError,
    ProviderRegistry,
    ProviderSpec,
)


class RouteSurface(str, Enum):
    """OpenMed surface a model call enters through."""

    PROXY = "proxy"
    GATEWAY = "gateway"
    MCP = "mcp"
    DECISIONS = "decisions"


class RouteOutcome(str, Enum):
    """Outcome of one route decision."""

    ALLOW = "allow"
    DENY = "deny"


ROUTE_DECISION_REASON_CODES: Final = (
    frozenset(
        {
            "data_class_not_allowed",
            "invalid_context",
            "no_route",
            "provider_not_declared",
            "route_matched",
        }
    )
    | DATA_CLASS_DENIAL_CODES
)
"""Reason codes a :class:`RouteDecision` can carry."""

ROUTE_TABLE_REASON_CODES: Final = (
    frozenset(
        {
            "duplicate_route",
            "duplicate_route_model",
            "duplicate_route_provider",
            "duplicate_route_task",
            "invalid_model_alias",
            "invalid_route",
            "invalid_route_id",
            "invalid_route_table",
            "invalid_task",
            "missing_data_class",
            "provider_not_declared",
            "route_without_models",
            "route_without_providers",
            "route_without_tasks",
            "unknown_data_class",
            "unknown_surface",
        }
    )
    | ROUTE_POLICY_VIOLATION_CODES
)
"""Reason codes a :class:`ModelRouteError` can carry when a table is refused."""

MODEL_WILDCARD: Final = "*"
"""Model alias that makes a route match every valid alias."""

_ROUTE_ID_RE: Final = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_TASK_RE: Final = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_MODEL_ALIAS_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$")
_TABLE_FIELDS: Final = frozenset({"providers", "routes"})
_REQUIRED_ROUTE_FIELDS: Final = frozenset(
    {"route_id", "surface", "tasks", "models", "providers", "data_class"}
)
_ROUTE_FIELDS: Final = _REQUIRED_ROUTE_FIELDS | {"allow_raw_text"}
_TABLE_DIGEST_DOMAIN: Final = b"openmed.model_router.route_table.v1\0"
_DATA_CLASS_ORDER: Final = {value: rank for rank, value in enumerate(DataClass)}


class ModelRouteError(ConfigurationError):
    """Raised when a route table is refused at load.

    The message and details carry only a controlled reason code; route ids,
    provider ids, model aliases and endpoints are never attached.

    Args:
        reason_code: One of :data:`ROUTE_TABLE_REASON_CODES`. Any other value
            is reported as ``invalid_route_table``.
    """

    def __init__(self, reason_code: str) -> None:
        safe_reason = (
            reason_code
            if reason_code in ROUTE_TABLE_REASON_CODES
            else "invalid_route_table"
        )
        super().__init__(
            f"Model route table refused: {safe_reason}",
            details={"reason_code": safe_reason},
        )
        self.reason_code = safe_reason

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (type(self), (self.reason_code,))


@dataclass(frozen=True)
class ModelRoute:
    """One route: where calls for a surface, task and model alias may go.

    Attributes:
        route_id: Stable lower-case id shown in decisions.
        surface: Surface the route serves.
        tasks: Tasks the route serves; at least one, no duplicates.
        models: Model aliases the route serves; at least one, no duplicates.
            ``"*"`` matches every valid alias and must be the only entry.
        providers: Ordered provider ids. The first one serves the call; the
            rest are fallback candidates. At least one, no duplicates.
        data_class: Most sensitive data class the route accepts. Requests
            carrying a more sensitive class do not match the route.
        allow_raw_text: Opt-in that lets a ``raw_text`` route list
            ``loopback`` providers. It never admits ``private_network`` or
            ``public_internet`` providers; see
            :mod:`openmed.service.model_router.policy`.

    Raises:
        ModelRouteError: If a field is invalid.
    """

    route_id: str
    surface: RouteSurface
    tasks: tuple[str, ...]
    models: tuple[str, ...]
    providers: tuple[str, ...]
    data_class: DataClass
    allow_raw_text: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.route_id, str)
            or _ROUTE_ID_RE.fullmatch(self.route_id) is None
        ):
            raise ModelRouteError("invalid_route_id")
        if not isinstance(self.allow_raw_text, bool):
            raise ModelRouteError("invalid_route")
        object.__setattr__(
            self, "surface", _enum(RouteSurface, self.surface, "unknown_surface")
        )
        object.__setattr__(
            self,
            "data_class",
            _enum(DataClass, self.data_class, "unknown_data_class"),
        )
        tasks = _string_tuple(self.tasks, "route_without_tasks", "invalid_task")
        if any(_TASK_RE.fullmatch(task) is None for task in tasks):
            raise ModelRouteError("invalid_task")
        if len(set(tasks)) != len(tasks):
            raise ModelRouteError("duplicate_route_task")
        models = _string_tuple(
            self.models, "route_without_models", "invalid_model_alias"
        )
        if any(
            model != MODEL_WILDCARD and _MODEL_ALIAS_RE.fullmatch(model) is None
            for model in models
        ):
            raise ModelRouteError("invalid_model_alias")
        if MODEL_WILDCARD in models and len(models) != 1:
            raise ModelRouteError("invalid_model_alias")
        if len(set(models)) != len(models):
            raise ModelRouteError("duplicate_route_model")
        providers = _string_tuple(
            self.providers, "route_without_providers", "invalid_route"
        )
        if len(set(providers)) != len(providers):
            raise ModelRouteError("duplicate_route_provider")
        object.__setattr__(self, "tasks", tasks)
        object.__setattr__(self, "models", models)
        object.__setattr__(self, "providers", providers)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ModelRoute":
        """Build a route from its JSON object form.

        Args:
            value: Mapping with ``route_id``, ``surface``, ``tasks``,
                ``models``, ``providers`` and ``data_class``, and optionally
                ``allow_raw_text``. Unknown fields are refused.

        Returns:
            The validated route.

        Raises:
            ModelRouteError: If the mapping has unknown or missing fields or
                an invalid value.
        """

        if not isinstance(value, Mapping) or not set(value) <= _ROUTE_FIELDS:
            raise ModelRouteError("invalid_route")
        if "data_class" not in value:
            raise ModelRouteError("missing_data_class")
        if not _REQUIRED_ROUTE_FIELDS <= set(value):
            raise ModelRouteError("invalid_route")
        return cls(
            route_id=value["route_id"],
            surface=value["surface"],
            tasks=value["tasks"],
            models=value["models"],
            providers=value["providers"],
            data_class=value["data_class"],
            allow_raw_text=value.get("allow_raw_text", False),
        )

    def serves(self, surface: RouteSurface, task: str, model: str) -> bool:
        """Return whether the route serves this surface, task and alias.

        Args:
            surface: Validated surface of the call.
            task: Validated task of the call.
            model: Validated model alias of the call.

        Returns:
            ``True`` when all three match; the data class is checked
            separately.
        """

        return (
            surface is self.surface
            and task in self.tasks
            and (self.models == (MODEL_WILDCARD,) or model in self.models)
        )

    def accepts(self, data_class: DataClass) -> bool:
        """Return whether the route accepts a request of ``data_class``."""

        return _DATA_CLASS_ORDER[data_class] <= _DATA_CLASS_ORDER[self.data_class]

    def to_safe_dict(self) -> dict[str, Any]:
        """Return the route as a JSON-ready mapping.

        Every field is operator configuration, not request content.

        Returns:
            ``route_id``, ``surface``, ``tasks``, ``models``, ``providers``,
            ``data_class`` and ``allow_raw_text``.
        """

        return {
            "route_id": self.route_id,
            "surface": self.surface.value,
            "tasks": list(self.tasks),
            "models": list(self.models),
            "providers": list(self.providers),
            "data_class": self.data_class.value,
            "allow_raw_text": self.allow_raw_text,
        }


@dataclass(frozen=True)
class RouteContext:
    """What a caller knows about one model call before it is made.

    Construction never validates or raises: model aliases and tasks may come
    straight from a client request, so :meth:`RouteTable.resolve` checks them
    and denies with ``invalid_context`` instead. The model alias and task are
    kept out of ``repr``.

    Attributes:
        surface: Surface the call enters through, a :class:`RouteSurface`
            value.
        task: Task the caller asks for, for example ``"summarize"``.
        model: Model alias the caller names.
        data_class: Data class of the content the provider would receive.
            Defaults to ``raw_text``, the most sensitive class, so a caller
            that does not say what it sends is treated as sending raw text.
        tripwire_passed: Whether the outbound tripwire ran on the redacted
            content and found nothing. ``private_network`` and
            ``public_internet`` providers receive ``redacted_text`` only when
            this is the literal ``True``.
    """

    surface: Any
    task: Any = field(repr=False)
    model: Any = field(repr=False)
    data_class: Any = DataClass.RAW_TEXT
    tripwire_passed: Any = False


@dataclass(frozen=True)
class RouteDecision:
    """The value-free result of resolving one :class:`RouteContext`.

    Attributes:
        outcome: ``allow`` or ``deny``.
        reason_code: One of :data:`ROUTE_DECISION_REASON_CODES`.
        table_digest: Digest of the route table that decided.
        route_id: Route that allowed the call, or that the call was denied
            on; ``None`` when no route was involved.
        provider_id: Provider that serves an allowed call; ``None`` on deny.
        egress_class: Egress class of ``provider_id``; ``None`` on deny.
    """

    outcome: RouteOutcome
    reason_code: str
    table_digest: str
    route_id: Optional[str] = None
    provider_id: Optional[str] = None
    egress_class: Optional[EgressClass] = None

    @property
    def allowed(self) -> bool:
        """Return whether the call may go to :attr:`provider_id`."""

        return self.outcome is RouteOutcome.ALLOW

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a JSON-ready view with no request or response content.

        Returns:
            ``outcome``, ``reason_code``, ``route_id``, ``provider_id``,
            ``egress_class`` and ``table_digest``.
        """

        return {
            "outcome": self.outcome.value,
            "reason_code": self.reason_code,
            "route_id": self.route_id,
            "provider_id": self.provider_id,
            "egress_class": (
                self.egress_class.value if self.egress_class is not None else None
            ),
            "table_digest": self.table_digest,
        }


class RouteTable:
    """Declared providers plus ordered routes, resolved deny-by-default.

    Args:
        registry: Declared providers. Every provider a route names must be in
            it.
        routes: Routes in priority order; route ids must be unique.

    Raises:
        ModelRouteError: With ``duplicate_route`` for a repeated route id,
            ``provider_not_declared`` when a route names an undeclared
            provider, or a data-class matrix code (for example
            ``raw_text_to_remote_provider``) when a route could send raw text
            where the matrix forbids it.
    """

    def __init__(
        self,
        registry: ProviderRegistry,
        routes: Iterable[ModelRoute] = (),
    ) -> None:
        if not isinstance(registry, ProviderRegistry):
            raise ModelRouteError("invalid_route_table")
        checked: list[ModelRoute] = []
        seen: set[str] = set()
        for route in routes:
            if not isinstance(route, ModelRoute):
                raise ModelRouteError("invalid_route")
            if route.route_id in seen:
                raise ModelRouteError("duplicate_route")
            seen.add(route.route_id)
            egress_classes = []
            for provider_id in route.providers:
                try:
                    egress_classes.append(registry.get(provider_id).egress_class)
                except ModelProviderError:
                    raise ModelRouteError("provider_not_declared") from None
            violation = route_policy_violation(
                route.data_class, route.allow_raw_text, egress_classes
            )
            if violation is not None:
                raise ModelRouteError(violation)
            checked.append(route)
        self._registry = registry
        self._routes = tuple(checked)
        self._digest = _table_digest(registry, self._routes)

    def __repr__(self) -> str:
        return (
            f"RouteTable(digest={self._digest!r}, "
            f"providers={len(self._registry.providers)}, "
            f"routes={len(self._routes)})"
        )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RouteTable":
        """Build a table from its JSON object form.

        Args:
            value: Mapping with a ``providers`` list (see
                :meth:`ProviderRegistry.from_declarations`) and a ``routes``
                list (see :meth:`ModelRoute.from_mapping`). Unknown top-level
                fields are refused. Both lists may be empty; an empty table
                denies every call.

        Returns:
            The validated table.

        Raises:
            ModelRouteError: If the table or a route is refused.
            ModelProviderError: If a provider declaration is refused.
        """

        if not isinstance(value, Mapping) or not set(value) <= _TABLE_FIELDS:
            raise ModelRouteError("invalid_route_table")
        providers = value.get("providers", [])
        routes = value.get("routes", [])
        if not _is_list(providers) or not _is_list(routes):
            raise ModelRouteError("invalid_route_table")
        registry = ProviderRegistry.from_declarations(providers)
        return cls(registry, [ModelRoute.from_mapping(route) for route in routes])

    @property
    def registry(self) -> ProviderRegistry:
        """Return the declared providers."""

        return self._registry

    @property
    def routes(self) -> tuple[ModelRoute, ...]:
        """Return the routes in priority order."""

        return self._routes

    @property
    def digest(self) -> str:
        """Return the table digest carried by every decision.

        The digest covers each provider's safe view (id, API shape, egress
        class, endpoint origin digest, whether a credential file is set) and
        each route in order. It changes when a route, the route order or a
        provider endpoint changes; it does not cover the credential file
        path.
        """

        return self._digest

    def provider(self, provider_id: str) -> ProviderSpec:
        """Return a declared provider, for example the one a decision names.

        Args:
            provider_id: Provider id, usually ``RouteDecision.provider_id``.

        Returns:
            The provider declaration.

        Raises:
            ModelProviderError: With ``provider_not_declared`` for any id that
                was not declared.
        """

        return self._registry.get(provider_id)

    def resolve(self, context: RouteContext) -> RouteDecision:
        """Resolve one call to an allow or deny decision.

        Resolution never raises and is deterministic for the same table and
        context.

        Args:
            context: What the caller knows about the call.

        Returns:
            ``allow`` with ``route_matched`` and the first provider of the
            first route that applies; otherwise ``deny`` with
            ``invalid_context`` for a malformed context,
            ``data_class_not_allowed`` when a route serves the surface, task
            and alias but none accepts the data class,
            ``raw_text_not_permitted`` or ``tripwire_not_passed`` when the
            data-class matrix forbids the provider, or ``no_route``.
        """

        if not isinstance(context, RouteContext):
            return self._deny("invalid_context")
        surface = _coerce(RouteSurface, context.surface)
        data_class = _coerce(DataClass, context.data_class)
        task = context.task
        model = context.model
        if (
            surface is None
            or data_class is None
            or not isinstance(task, str)
            or _TASK_RE.fullmatch(task) is None
            or not isinstance(model, str)
            or _MODEL_ALIAS_RE.fullmatch(model) is None
        ):
            return self._deny("invalid_context")

        refused_route: Optional[str] = None
        for route in self._routes:
            if not route.serves(surface, task, model):
                continue
            if not route.accepts(data_class):
                if refused_route is None:
                    refused_route = route.route_id
                continue
            return self._allow(route, data_class, context.tripwire_passed)
        if refused_route is not None:
            return self._deny("data_class_not_allowed", route_id=refused_route)
        return self._deny("no_route")

    def to_safe_dict(self) -> dict[str, Any]:
        """Return the effective providers and routes without URLs or paths.

        Returns:
            ``digest``, ``providers`` (safe views sorted by id) and ``routes``
            (safe views in priority order).
        """

        return {
            "digest": self._digest,
            "providers": [
                provider.to_safe_dict() for provider in self._registry.providers
            ],
            "routes": [route.to_safe_dict() for route in self._routes],
        }

    def _allow(
        self, route: ModelRoute, data_class: DataClass, tripwire_passed: Any
    ) -> RouteDecision:
        provider_id = route.providers[0]
        try:
            provider = self._registry.get(provider_id)
        except ModelProviderError:
            return self._deny("provider_not_declared", route_id=route.route_id)
        denial = data_class_denial(
            data_class,
            provider.egress_class,
            allow_raw_text=route.allow_raw_text,
            tripwire_passed=tripwire_passed is True,
        )
        if denial is not None:
            return self._deny(denial, route_id=route.route_id)
        return RouteDecision(
            outcome=RouteOutcome.ALLOW,
            reason_code="route_matched",
            table_digest=self._digest,
            route_id=route.route_id,
            provider_id=provider.provider_id,
            egress_class=provider.egress_class,
        )

    def _deny(
        self, reason_code: str, *, route_id: Optional[str] = None
    ) -> RouteDecision:
        return RouteDecision(
            outcome=RouteOutcome.DENY,
            reason_code=reason_code,
            table_digest=self._digest,
            route_id=route_id,
        )


def _enum(enum_type: type[Enum], value: Any, reason_code: str) -> Any:
    member = _coerce(enum_type, value)
    if member is None:
        raise ModelRouteError(reason_code)
    return member


def _coerce(enum_type: type[Enum], value: Any) -> Any:
    try:
        return enum_type(value)
    except (TypeError, ValueError):
        return None


def _is_list(value: Any) -> bool:
    return isinstance(value, (list, tuple))


def _string_tuple(value: Any, empty_reason: str, item_reason: str) -> tuple[str, ...]:
    if not _is_list(value):
        raise ModelRouteError("invalid_route")
    items = tuple(value)
    if not items:
        raise ModelRouteError(empty_reason)
    if not all(isinstance(item, str) for item in items):
        raise ModelRouteError(item_reason)
    return items


def _table_digest(registry: ProviderRegistry, routes: tuple[ModelRoute, ...]) -> str:
    canonical = json.dumps(
        {
            "providers": registry.to_safe_dict()["providers"],
            "routes": [route.to_safe_dict() for route in routes],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(_TABLE_DIGEST_DOMAIN + canonical.encode("utf-8"))
    return "sha256:" + digest.hexdigest()


__all__ = [
    "MODEL_WILDCARD",
    "ROUTE_DECISION_REASON_CODES",
    "ROUTE_TABLE_REASON_CODES",
    "DataClass",
    "ModelRoute",
    "ModelRouteError",
    "RouteContext",
    "RouteDecision",
    "RouteOutcome",
    "RouteSurface",
    "RouteTable",
]
