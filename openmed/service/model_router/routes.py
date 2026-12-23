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
allow-list holds the task (a :class:`RouteTask`), and the request's data class
is no more sensitive than the route's ``data_class``. The first provider of
the winning route serves the call when the data-class matrix in
:mod:`openmed.service.model_router.policy` lets it receive the request: raw
text only reaches in-process providers (or opted-in loopback ones), and remote
providers only receive redacted text whose tripwire passed. The same table and
the same context always produce the same decision.

Decisions are value-free: they carry the outcome, a reason code, the route
id, the provider id, its egress class and a digest of the table. They never
carry the model alias, task string, prompt or response.

A route may name a shadow :class:`ChallengerSpec`: a declared provider whose
egress class is no broader than the route's first provider, with an
operator-set sample fraction that defaults to 0. Resolution ignores it;
:mod:`openmed.service.model_router.shadow` uses it after the champion has
answered.

A route may also carry a :class:`RouteBudget` that caps requests, redacted
input characters and upstream-reported tokens per window. Resolution ignores
it too; :mod:`openmed.service.model_router.budgets` admits or denies allowed
decisions against it with ``budget_exceeded`` before a provider is called.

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
import math
import os
import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, Optional, Union

from openmed.core.errors import ConfigurationError
from openmed.core.offline import is_local_only
from openmed.service.model_router.fallback import ProviderAvailability
from openmed.service.model_router.policy import (
    DATA_CLASS_DENIAL_CODES,
    REMOTE_EGRESS_CLASSES,
    ROUTE_POLICY_VIOLATION_CODES,
    DataClass,
    data_class_denial,
    fallback_eligible,
    offline_denial,
    route_policy_violation,
)
from openmed.service.model_router.providers import (
    PROVIDER_REASON_CODES,
    EgressClass,
    ModelProviderError,
    ProviderRegistry,
    ProviderSpec,
)
from openmed.service.model_router.schema import (
    SCHEMA_ERROR_CODES,
    route_table_schema_error,
)


class RouteSurface(str, Enum):
    """OpenMed surface a model call enters through."""

    PROXY = "proxy"
    GATEWAY = "gateway"
    MCP = "mcp"
    DECISIONS = "decisions"


class RouteTask(str, Enum):
    """Closed vocabulary of purposes a model call may serve.

    Every route lists the tasks it allows. A call for a task outside this
    vocabulary, or for a task its route does not list, is denied with
    ``task_not_allowed``.
    """

    CHAT = "chat"
    SUMMARIZE = "summarize"
    EXTRACT = "extract"
    CLASSIFY = "classify"
    DEIDENTIFY = "deidentify"
    CODE_LOOKUP = "code_lookup"


TASK_HEADER: Final = "x-openmed-task"
"""Request header that names the task of a model call."""

SURFACE_DEFAULT_TASKS: Final = MappingProxyType(
    {
        RouteSurface.PROXY: RouteTask.CHAT,
        RouteSurface.GATEWAY: RouteTask.CHAT,
        RouteSurface.MCP: RouteTask.CHAT,
        RouteSurface.DECISIONS: RouteTask.CLASSIFY,
    }
)
"""Task assumed for a surface when the request does not name one."""


class RouteOutcome(str, Enum):
    """Outcome of one route decision."""

    ALLOW = "allow"
    DENY = "deny"


ROUTE_DECISION_REASON_CODES: Final = (
    frozenset(
        {
            "budget_exceeded",
            "data_class_not_allowed",
            "fallback_selected",
            "invalid_context",
            "no_eligible_fallback",
            "no_route",
            "offline_mode",
            "provider_not_declared",
            "route_matched",
            "task_not_allowed",
        }
    )
    | DATA_CLASS_DENIAL_CODES
)
"""Reason codes a :class:`RouteDecision` can carry."""

ROUTE_TABLE_REASON_CODES: Final = (
    frozenset(
        {
            "challenger_egress_broader",
            "challenger_is_champion",
            "duplicate_route",
            "duplicate_route_model",
            "duplicate_route_provider",
            "duplicate_route_task",
            "invalid_budget",
            "invalid_challenger",
            "invalid_model_alias",
            "invalid_route",
            "invalid_route_id",
            "invalid_route_table",
            "invalid_sample_fraction",
            "invalid_task",
            "missing_data_class",
            "provider_not_declared",
            "route_without_models",
            "route_without_providers",
            "route_without_tasks",
            "unknown_data_class",
            "unknown_surface",
            "route_table_too_large",
            "route_table_unreadable",
            "invalid_json",
            "invalid_toml",
            "unsupported_route_table_format",
        }
    )
    | ROUTE_POLICY_VIOLATION_CODES
    | SCHEMA_ERROR_CODES
    | PROVIDER_REASON_CODES
)
"""Reason codes a :class:`ModelRouteError` can carry when a table is refused.

They include the schema codes of
:data:`openmed.service.model_router.schema.SCHEMA_ERROR_CODES` and the provider
codes of :data:`openmed.service.model_router.providers.PROVIDER_REASON_CODES`
for providers declared in a table.
"""

MAX_ROUTE_TABLE_BYTES: Final = 1_048_576
"""Largest route-table file :meth:`RouteTable.from_file` reads."""

MODEL_WILDCARD: Final = "*"
"""Model alias that makes a route match every valid alias."""

_ROUTE_ID_RE: Final = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_TASKS: Final = frozenset(task.value for task in RouteTask)
_MODEL_ALIAS_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$")
_REQUIRED_ROUTE_FIELDS: Final = frozenset(
    {"route_id", "surface", "tasks", "models", "providers", "data_class"}
)
_ROUTE_FIELDS: Final = _REQUIRED_ROUTE_FIELDS | {
    "allow_raw_text",
    "challenger",
    "budget",
}
_CHALLENGER_FIELDS: Final = frozenset({"provider_id", "sample_fraction"})
_BUDGET_LIMITS: Final = ("max_requests", "max_input_chars", "max_tokens")
_BUDGET_FIELDS: Final = frozenset({"window_seconds", *_BUDGET_LIMITS})
_EGRESS_ORDER: Final = {value: rank for rank, value in enumerate(EgressClass)}
_TABLE_DIGEST_DOMAIN: Final = b"openmed.model_router.route_table.v1\0"
_DATA_CLASS_ORDER: Final = {value: rank for rank, value in enumerate(DataClass)}
_PRIMARY_CIRCUIT_OPEN: Final = "primary_circuit_open"
_POINTER_RE: Final = re.compile(r"^(?:/[A-Za-z0-9_.~-]*)*$")
_PROVIDER_ERROR_FIELDS: Final = {
    "credential_file": ("invalid_credential_file", "local_only_has_credential"),
    "egress_class": (
        "egress_class_mismatch",
        "egress_class_not_permitted",
        "unknown_egress_class",
    ),
    "contains_phi": ("phi_requires_loopback",),
    "endpoint": (
        "endpoint_address_not_permitted",
        "invalid_endpoint",
        "local_only_has_endpoint",
        "missing_endpoint",
    ),
    "provider_id": ("invalid_provider_id",),
    "api_shape": ("unknown_api_shape",),
}
_ROUTE_ERROR_FIELDS: Final = {
    "route_id": ("invalid_route_id",),
    "surface": ("unknown_surface",),
    "data_class": ("missing_data_class", "unknown_data_class"),
    "tasks": ("duplicate_route_task", "invalid_task", "route_without_tasks"),
    "models": ("duplicate_route_model", "invalid_model_alias", "route_without_models"),
    "providers": ("duplicate_route_provider", "route_without_providers"),
    "challenger": ("invalid_challenger", "invalid_sample_fraction"),
    "budget": ("invalid_budget",),
}


class ModelRouteError(ConfigurationError):
    """Raised when a route table is refused at load.

    The message and details carry only a controlled reason code and, when
    known, the JSON pointer of the offending field (for example
    ``/providers/1/egress_class``). Values such as route ids, provider ids,
    model aliases, endpoints and file paths are never attached.

    Args:
        reason_code: One of :data:`ROUTE_TABLE_REASON_CODES`. Any other value
            is reported as ``invalid_route_table``.
        pointer: RFC 6901 JSON pointer of the offending field, ``""`` for the
            document root, or ``None`` when no field applies. A pointer with
            characters outside plain keys and indices is dropped.

    Attributes:
        reason_code: The controlled reason code.
        pointer: The JSON pointer, or ``None``.
    """

    def __init__(self, reason_code: str, *, pointer: Optional[str] = None) -> None:
        safe_reason = (
            reason_code
            if reason_code in ROUTE_TABLE_REASON_CODES
            else "invalid_route_table"
        )
        safe_pointer = (
            pointer
            if isinstance(pointer, str) and _POINTER_RE.fullmatch(pointer)
            else None
        )
        where = ""
        if safe_pointer is not None:
            where = f" at {safe_pointer}" if safe_pointer else " at the document root"
        super().__init__(
            f"Model route table refused: {safe_reason}{where}",
            details={"reason_code": safe_reason, "pointer": safe_pointer},
        )
        self.reason_code = safe_reason
        self.pointer = safe_pointer

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (_rebuild_route_error, (type(self), self.reason_code, self.pointer))


def _rebuild_route_error(
    cls: type[ModelRouteError], reason_code: str, pointer: Optional[str]
) -> ModelRouteError:
    return cls(reason_code, pointer=pointer)


@dataclass(frozen=True)
class ChallengerSpec:
    """A shadow challenger for one route.

    The challenger receives a copy of a sampled call after the route's first
    provider (the champion) has answered. Its output is compared value-free
    and discarded; see :mod:`openmed.service.model_router.shadow`.

    Attributes:
        provider_id: Declared provider that shadows the champion. Its egress
            class must be no broader than the champion's, and it must not be
            the champion itself; :class:`RouteTable` checks both at load.
        sample_fraction: Fraction of eligible calls to shadow, from ``0`` to
            ``1``. The default ``0`` never calls the challenger.

    Raises:
        ModelRouteError: With ``invalid_challenger`` for a malformed provider
            id or ``invalid_sample_fraction`` for a fraction that is not a
            finite number between 0 and 1.
    """

    provider_id: str
    sample_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.provider_id, str) or not self.provider_id:
            raise ModelRouteError("invalid_challenger")
        fraction = self.sample_fraction
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction)
            or not 0 <= fraction <= 1
        ):
            raise ModelRouteError("invalid_sample_fraction")
        object.__setattr__(self, "sample_fraction", float(fraction))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ChallengerSpec":
        """Build a challenger from its JSON object form.

        Args:
            value: Mapping with ``provider_id`` and optionally
                ``sample_fraction``. Unknown fields are refused.

        Returns:
            The validated challenger.

        Raises:
            ModelRouteError: If the mapping is malformed.
        """

        if (
            not isinstance(value, Mapping)
            or not set(value) <= _CHALLENGER_FIELDS
            or "provider_id" not in value
        ):
            raise ModelRouteError("invalid_challenger")
        return cls(
            provider_id=value["provider_id"],
            sample_fraction=value.get("sample_fraction", 0.0),
        )

    def to_safe_dict(self) -> dict[str, Any]:
        """Return the challenger as a JSON-ready mapping of operator settings.

        Returns:
            ``provider_id`` and ``sample_fraction``.
        """

        return {
            "provider_id": self.provider_id,
            "sample_fraction": self.sample_fraction,
        }


@dataclass(frozen=True)
class RouteBudget:
    """Per-route caps for one fixed window.

    :class:`~openmed.service.model_router.budgets.RouteBudgetLedger` counts
    each route's usage in windows of ``window_seconds`` on an injected clock
    and denies a call with ``budget_exceeded`` before the provider is called.

    Attributes:
        window_seconds: Window length in seconds; a positive finite number.
        max_requests: Most admitted requests per window, or ``None``.
        max_input_chars: Most redacted input characters per window, or
            ``None``.
        max_tokens: Most upstream-reported tokens per window, or ``None``.
            Tokens are known only after a call, so the route closes once the
            recorded tokens reach the cap.

    Raises:
        ModelRouteError: With ``invalid_budget`` when the window is not a
            positive finite number, a cap is not a positive integer, or no
            cap is set.
    """

    window_seconds: float
    max_requests: Optional[int] = None
    max_input_chars: Optional[int] = None
    max_tokens: Optional[int] = None

    def __post_init__(self) -> None:
        window = self.window_seconds
        if (
            isinstance(window, bool)
            or not isinstance(window, (int, float))
            or not math.isfinite(window)
            or window <= 0
        ):
            raise ModelRouteError("invalid_budget")
        limits = [getattr(self, name) for name in _BUDGET_LIMITS]
        if all(limit is None for limit in limits):
            raise ModelRouteError("invalid_budget")
        for limit in limits:
            if limit is not None and (
                isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
            ):
                raise ModelRouteError("invalid_budget")
        object.__setattr__(self, "window_seconds", float(window))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RouteBudget":
        """Build a budget from its JSON object form.

        Args:
            value: Mapping with ``window_seconds`` and at least one of
                ``max_requests``, ``max_input_chars`` and ``max_tokens``.
                Unknown fields are refused.

        Returns:
            The validated budget.

        Raises:
            ModelRouteError: With ``invalid_budget`` for a malformed mapping.
        """

        if (
            not isinstance(value, Mapping)
            or not set(value) <= _BUDGET_FIELDS
            or "window_seconds" not in value
        ):
            raise ModelRouteError("invalid_budget")
        return cls(
            window_seconds=value["window_seconds"],
            max_requests=value.get("max_requests"),
            max_input_chars=value.get("max_input_chars"),
            max_tokens=value.get("max_tokens"),
        )

    def to_safe_dict(self) -> dict[str, Any]:
        """Return the budget as a JSON-ready mapping of operator settings.

        Returns:
            ``window_seconds`` and every cap; an unset cap is ``None``.
        """

        return {
            "window_seconds": self.window_seconds,
            "max_requests": self.max_requests,
            "max_input_chars": self.max_input_chars,
            "max_tokens": self.max_tokens,
        }


@dataclass(frozen=True)
class ModelRoute:
    """One route: where calls for a surface, task and model alias may go.

    Attributes:
        route_id: Stable lower-case id shown in decisions.
        surface: Surface the route serves.
        tasks: Tasks the route allows, from :class:`RouteTask`; at least
            one, no duplicates. A route without declared tasks is refused.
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
        challenger: Optional shadow challenger; ``None`` (the default) means
            the route is never shadowed.
        budget: Optional per-window caps; ``None`` (the default) means the
            route has no budget.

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
    challenger: Optional[ChallengerSpec] = None
    budget: Optional[RouteBudget] = None

    def __post_init__(self) -> None:
        if self.challenger is not None and not isinstance(
            self.challenger, ChallengerSpec
        ):
            raise ModelRouteError("invalid_challenger")
        if self.budget is not None and not isinstance(self.budget, RouteBudget):
            raise ModelRouteError("invalid_budget")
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
        tasks = tuple(
            task.value if isinstance(task, RouteTask) else task
            for task in _string_tuple(self.tasks, "route_without_tasks", "invalid_task")
        )
        if any(task not in _TASKS for task in tasks):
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
                ``allow_raw_text``, a ``challenger`` object (see
                :meth:`ChallengerSpec.from_mapping`) and a ``budget`` object
                (see :meth:`RouteBudget.from_mapping`). Unknown fields are
                refused.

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
        challenger = value.get("challenger")
        budget = value.get("budget")
        return cls(
            route_id=value["route_id"],
            surface=value["surface"],
            tasks=value["tasks"],
            models=value["models"],
            providers=value["providers"],
            data_class=value["data_class"],
            allow_raw_text=value.get("allow_raw_text", False),
            challenger=(
                None if challenger is None else ChallengerSpec.from_mapping(challenger)
            ),
            budget=None if budget is None else RouteBudget.from_mapping(budget),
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

        return task in self.tasks and self.serves_model(surface, model)

    def serves_model(self, surface: RouteSurface, model: str) -> bool:
        """Return whether the route serves this surface and model alias.

        Args:
            surface: Validated surface of the call.
            model: Validated model alias of the call.

        Returns:
            ``True`` when both match, whatever the task.
        """

        return surface is self.surface and (
            self.models == (MODEL_WILDCARD,) or model in self.models
        )

    def accepts(self, data_class: DataClass) -> bool:
        """Return whether the route accepts a request of ``data_class``."""

        return _DATA_CLASS_ORDER[data_class] <= _DATA_CLASS_ORDER[self.data_class]

    def to_safe_dict(self) -> dict[str, Any]:
        """Return the route as a JSON-ready mapping.

        Every field is operator configuration, not request content.

        Returns:
            ``route_id``, ``surface``, ``tasks``, ``models``, ``providers``,
            ``data_class`` and ``allow_raw_text``, plus ``challenger`` and
            ``budget`` when the route has them. A route without either keeps
            the same view, and so the same table digest, as before these
            options existed.
        """

        view: dict[str, Any] = {
            "route_id": self.route_id,
            "surface": self.surface.value,
            "tasks": list(self.tasks),
            "models": list(self.models),
            "providers": list(self.providers),
            "data_class": self.data_class.value,
            "allow_raw_text": self.allow_raw_text,
        }
        if self.challenger is not None:
            view["challenger"] = self.challenger.to_safe_dict()
        if self.budget is not None:
            view["budget"] = self.budget.to_safe_dict()
        return view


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
        task: Task the caller asks for, a :class:`RouteTask` value such as
            ``"summarize"``; see :func:`request_task`.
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
        fallback_reason: Why the route's primary provider was passed over
            (``primary_circuit_open``), on a ``fallback_selected`` allow or a
            ``no_eligible_fallback`` deny; otherwise ``None``.
        fallback_from: Id of the primary provider that was passed over, or
            ``None``.
    """

    outcome: RouteOutcome
    reason_code: str
    table_digest: str
    route_id: Optional[str] = None
    provider_id: Optional[str] = None
    egress_class: Optional[EgressClass] = None
    fallback_reason: Optional[str] = None
    fallback_from: Optional[str] = None

    @property
    def allowed(self) -> bool:
        """Return whether the call may go to :attr:`provider_id`."""

        return self.outcome is RouteOutcome.ALLOW

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a JSON-ready view with no request or response content.

        Returns:
            ``outcome``, ``reason_code``, ``route_id``, ``provider_id``,
            ``egress_class``, ``fallback_reason``, ``fallback_from`` and
            ``table_digest``.
        """

        return {
            "outcome": self.outcome.value,
            "reason_code": self.reason_code,
            "route_id": self.route_id,
            "provider_id": self.provider_id,
            "egress_class": (
                self.egress_class.value if self.egress_class is not None else None
            ),
            "fallback_reason": self.fallback_reason,
            "fallback_from": self.fallback_from,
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
            where the matrix forbids it. The pointer names the route field,
            for example ``/routes/2/providers/1``. A challenger is refused
            with ``provider_not_declared`` when undeclared,
            ``challenger_is_champion`` when it is the route's first provider,
            or ``challenger_egress_broader`` when its egress class is broader
            than that provider's (pointer ``/routes/<n>/challenger/provider_id``).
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
        for index, route in enumerate(routes):
            if not isinstance(route, ModelRoute):
                raise ModelRouteError("invalid_route", pointer=f"/routes/{index}")
            if route.route_id in seen:
                raise ModelRouteError(
                    "duplicate_route", pointer=f"/routes/{index}/route_id"
                )
            seen.add(route.route_id)
            egress_classes = []
            for position, provider_id in enumerate(route.providers):
                try:
                    egress_classes.append(registry.get(provider_id).egress_class)
                except ModelProviderError:
                    raise ModelRouteError(
                        "provider_not_declared",
                        pointer=f"/routes/{index}/providers/{position}",
                    ) from None
            violation = route_policy_violation(
                route.data_class, route.allow_raw_text, egress_classes
            )
            if violation is not None:
                raise ModelRouteError(
                    violation,
                    pointer=_violation_pointer(index, violation, egress_classes),
                )
            if route.challenger is not None:
                _check_challenger(registry, route, route.challenger, index)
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
        """Build a table from its document form (parsed TOML or JSON).

        The document is first checked against the bundled route-table JSON
        Schema (see :mod:`openmed.service.model_router.schema`), then against
        the semantic rules: unique ids, declared providers, egress classes
        that match their endpoints and the data-class matrix.

        Args:
            value: Mapping with an optional ``schema_version`` (``1``), a
                ``providers`` list (see :meth:`ProviderSpec.from_mapping`)
                and a ``routes`` list (see :meth:`ModelRoute.from_mapping`).
                Unknown fields are refused. Both lists may be empty; an empty
                table denies every call.

        Returns:
            The validated table.

        Raises:
            ModelRouteError: With a reason code and the JSON pointer of the
                offending field when the document is refused, including when
                a provider declaration is refused.
        """

        problem = route_table_schema_error(value)
        if problem is not None:
            reason, pointer = problem
            raise ModelRouteError(reason, pointer=pointer)
        specs: list[ProviderSpec] = []
        declared: set[str] = set()
        for index, declaration in enumerate(value.get("providers", [])):
            try:
                spec = ProviderSpec.from_mapping(declaration)
            except ModelProviderError as error:
                raise ModelRouteError(
                    error.reason_code,
                    pointer=_field_pointer(
                        f"/providers/{index}",
                        error.reason_code,
                        _PROVIDER_ERROR_FIELDS,
                    ),
                ) from None
            if spec.provider_id in declared:
                raise ModelRouteError(
                    "duplicate_provider", pointer=f"/providers/{index}/provider_id"
                )
            declared.add(spec.provider_id)
            specs.append(spec)
        routes: list[ModelRoute] = []
        for index, route in enumerate(value.get("routes", [])):
            try:
                routes.append(ModelRoute.from_mapping(route))
            except ModelRouteError as error:
                raise ModelRouteError(
                    error.reason_code,
                    pointer=_field_pointer(
                        f"/routes/{index}", error.reason_code, _ROUTE_ERROR_FIELDS
                    ),
                ) from None
        return cls(ProviderRegistry(specs), routes)

    @classmethod
    def from_toml(cls, text: str) -> "RouteTable":
        """Build a table from route-table TOML.

        Args:
            text: TOML document; see :meth:`from_mapping` for its fields.

        Returns:
            The validated table.

        Raises:
            ModelRouteError: With ``invalid_toml`` when the text is not TOML,
                or any :meth:`from_mapping` refusal.
        """

        try:
            document = tomllib.loads(text)
        except (tomllib.TOMLDecodeError, TypeError):
            raise ModelRouteError("invalid_toml") from None
        return cls.from_mapping(document)

    @classmethod
    def from_file(cls, path: Union[str, os.PathLike[str]]) -> "RouteTable":
        """Load a route table from a ``.toml`` or ``.json`` file.

        The file is read locally, at most :data:`MAX_ROUTE_TABLE_BYTES`, and
        validated like :meth:`from_mapping`. Errors never carry the path or
        file content.

        Args:
            path: Route-table file. The suffix selects the parser.

        Returns:
            The validated table.

        Raises:
            ModelRouteError: With ``unsupported_route_table_format`` for
                another suffix, ``route_table_unreadable`` when the file
                cannot be read as UTF-8, ``route_table_too_large``,
                ``invalid_toml`` or ``invalid_json``, or any
                :meth:`from_mapping` refusal.
        """

        suffix = os.path.splitext(os.fspath(path))[1].lower()
        if suffix not in {".toml", ".json"}:
            raise ModelRouteError("unsupported_route_table_format")
        try:
            with open(path, "rb") as handle:
                payload = handle.read(MAX_ROUTE_TABLE_BYTES + 1)
        except OSError:
            raise ModelRouteError("route_table_unreadable") from None
        if len(payload) > MAX_ROUTE_TABLE_BYTES:
            raise ModelRouteError("route_table_too_large")
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError:
            raise ModelRouteError("route_table_unreadable") from None
        if suffix == ".toml":
            return cls.from_toml(text)
        try:
            document = json.loads(text)
        except ValueError:
            raise ModelRouteError("invalid_json") from None
        return cls.from_mapping(document)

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

    def route(self, route_id: Optional[str]) -> Optional[ModelRoute]:
        """Return the route with ``route_id``, for example a decision's route.

        Args:
            route_id: Route id, usually ``RouteDecision.route_id``.

        Returns:
            The route, or ``None`` when the table has no such route.
        """

        for route in self._routes:
            if route.route_id == route_id:
                return route
        return None

    def resolve(
        self,
        context: RouteContext,
        *,
        provider_available: Optional[ProviderAvailability] = None,
        config: Any = None,
    ) -> RouteDecision:
        """Resolve one call to an allow or deny decision.

        Resolution never raises and is deterministic for the same table,
        context, provider availability and offline mode.

        Offline and local-only mode comes first: when
        :func:`openmed.core.offline.is_local_only` is true (``OPENMED_OFFLINE``
        or ``config.local_only``), a winning route whose primary provider is
        not ``local_only`` or ``loopback`` is denied with ``offline_mode``
        before the data-class matrix or fallback are considered, and only
        ``local_only`` or ``loopback`` fallbacks are eligible. No route or
        allow rule overrides the mode.

        When the winning route's primary provider passes the data-class
        matrix but is unavailable, the next listed provider that is
        available, has an egress class no broader than the primary's and
        passes the matrix serves the call instead (``fallback_selected``).
        When none qualifies, the call is denied with ``no_eligible_fallback``.
        A fallback never widens where data goes.

        Args:
            context: What the caller knows about the call.
            provider_available: Reports whether a provider id can take a call,
                usually :func:`openmed.service.model_router.circuit_availability`
                over the service resilience manager. ``None`` treats every
                provider as available. A callable that raises counts the
                provider as unavailable.
            config: Optional OpenMed config; its ``local_only`` flag turns
                offline mode on. ``OPENMED_OFFLINE`` turns it on whatever the
                config says, and nothing passed here turns it off.

        Returns:
            ``allow`` with ``route_matched`` and the first provider of the
            first route that applies; otherwise ``deny`` with
            ``invalid_context`` for a malformed surface, data class or alias,
            ``offline_mode`` when offline mode forbids the route's provider,
            ``task_not_allowed`` for a task outside :class:`RouteTask` or one
            that no route serving the surface and alias lists,
            ``data_class_not_allowed`` when a route serves the surface, task
            and alias but none accepts the data class,
            ``raw_text_not_permitted`` or ``tripwire_not_passed`` when the
            data-class matrix forbids the provider, ``no_eligible_fallback``
            when the primary is unavailable and no fallback qualifies, or
            ``no_route``. An allowed fallback carries ``fallback_selected``.
            The task string is never echoed.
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
            or not isinstance(model, str)
            or _MODEL_ALIAS_RE.fullmatch(model) is None
        ):
            return self._deny("invalid_context")
        if isinstance(task, RouteTask):
            task = task.value
        if not isinstance(task, str) or task not in _TASKS:
            return self._deny("task_not_allowed")

        refused_route: Optional[str] = None
        unlisted_route: Optional[str] = None
        for route in self._routes:
            if not route.serves_model(surface, model):
                continue
            if task not in route.tasks:
                if unlisted_route is None:
                    unlisted_route = route.route_id
                continue
            if not route.accepts(data_class):
                if refused_route is None:
                    refused_route = route.route_id
                continue
            return self._allow(
                route,
                data_class,
                context.tripwire_passed,
                provider_available,
                _offline(config),
            )
        if refused_route is not None:
            return self._deny("data_class_not_allowed", route_id=refused_route)
        if unlisted_route is not None:
            return self._deny("task_not_allowed", route_id=unlisted_route)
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
        self,
        route: ModelRoute,
        data_class: DataClass,
        tripwire_passed: Any,
        provider_available: Optional[ProviderAvailability],
        local_only: bool,
    ) -> RouteDecision:
        tripwire = tripwire_passed is True
        try:
            primary = self._registry.get(route.providers[0])
        except ModelProviderError:
            return self._deny("provider_not_declared", route_id=route.route_id)
        if offline_denial(primary.egress_class, local_only) is not None:
            return self._deny("offline_mode", route_id=route.route_id)
        denial = data_class_denial(
            data_class,
            primary.egress_class,
            allow_raw_text=route.allow_raw_text,
            tripwire_passed=tripwire,
        )
        if denial is not None:
            return self._deny(denial, route_id=route.route_id)
        if _is_available(provider_available, primary.provider_id):
            return self._grant(route, primary, "route_matched")
        for provider_id in route.providers[1:]:
            try:
                candidate = self._registry.get(provider_id)
            except ModelProviderError:
                continue
            if (
                offline_denial(candidate.egress_class, local_only) is None
                and fallback_eligible(
                    primary.egress_class,
                    candidate.egress_class,
                    data_class,
                    allow_raw_text=route.allow_raw_text,
                    tripwire_passed=tripwire,
                )
                and _is_available(provider_available, candidate.provider_id)
            ):
                return self._grant(
                    route,
                    candidate,
                    "fallback_selected",
                    fallback_from=primary.provider_id,
                )
        return self._deny(
            "no_eligible_fallback",
            route_id=route.route_id,
            fallback_from=primary.provider_id,
        )

    def _grant(
        self,
        route: ModelRoute,
        provider: ProviderSpec,
        reason_code: str,
        *,
        fallback_from: Optional[str] = None,
    ) -> RouteDecision:
        return RouteDecision(
            outcome=RouteOutcome.ALLOW,
            reason_code=reason_code,
            table_digest=self._digest,
            route_id=route.route_id,
            provider_id=provider.provider_id,
            egress_class=provider.egress_class,
            fallback_reason=(
                _PRIMARY_CIRCUIT_OPEN if fallback_from is not None else None
            ),
            fallback_from=fallback_from,
        )

    def _deny(
        self,
        reason_code: str,
        *,
        route_id: Optional[str] = None,
        fallback_from: Optional[str] = None,
    ) -> RouteDecision:
        return RouteDecision(
            outcome=RouteOutcome.DENY,
            reason_code=reason_code,
            table_digest=self._digest,
            route_id=route_id,
            fallback_reason=(
                _PRIMARY_CIRCUIT_OPEN if fallback_from is not None else None
            ),
            fallback_from=fallback_from,
        )


def _offline(config: Any) -> bool:
    try:
        return is_local_only(config)
    except Exception:  # noqa: BLE001 - an unreadable config fails closed
        return True


def _is_available(
    provider_available: Optional[ProviderAvailability], provider_id: str
) -> bool:
    if provider_available is None:
        return True
    try:
        return provider_available(provider_id) is True
    except Exception:  # noqa: BLE001 - a failing health check is unavailable
        return False


def request_task(
    surface: Any, headers: Optional[Mapping[str, Any]] = None
) -> Optional[str]:
    """Return the task a request asks for: its header, else the surface default.

    The ``x-openmed-task`` header is matched case-insensitively and returned
    as sent, stripped of surrounding whitespace, without validation:
    :meth:`RouteTable.resolve` denies a task outside :class:`RouteTask` with
    ``task_not_allowed`` and never echoes it.

    Args:
        surface: Surface of the request, a :class:`RouteSurface` value.
        headers: Request headers, or ``None``.

    Returns:
        The header value when present, otherwise the surface's entry in
        :data:`SURFACE_DEFAULT_TASKS`, or ``None`` for an unknown surface
        without a header.
    """

    for name, value in (headers or {}).items():
        if isinstance(name, str) and name.lower() == TASK_HEADER:
            return value.strip() if isinstance(value, str) else value
    member = _coerce(RouteSurface, surface)
    if member is None:
        return None
    return SURFACE_DEFAULT_TASKS[member].value


def _check_challenger(
    registry: ProviderRegistry,
    route: ModelRoute,
    challenger: ChallengerSpec,
    index: int,
) -> None:
    pointer = f"/routes/{index}/challenger/provider_id"
    champion = registry.get(route.providers[0])
    try:
        candidate = registry.get(challenger.provider_id)
    except ModelProviderError:
        raise ModelRouteError("provider_not_declared", pointer=pointer) from None
    if candidate.provider_id == champion.provider_id:
        raise ModelRouteError("challenger_is_champion", pointer=pointer)
    # The data-class matrix only narrows as the egress class widens, so a
    # challenger no broader than the champion may receive whatever the
    # champion may receive.
    if _EGRESS_ORDER[candidate.egress_class] > _EGRESS_ORDER[champion.egress_class]:
        raise ModelRouteError("challenger_egress_broader", pointer=pointer)


def _field_pointer(
    base: str, reason_code: str, fields: Mapping[str, tuple[str, ...]]
) -> str:
    for name, reasons in fields.items():
        if reason_code in reasons:
            return f"{base}/{name}"
    return base


def _violation_pointer(
    index: int, violation: str, egress_classes: list[EgressClass]
) -> str:
    base = f"/routes/{index}"
    if violation == "raw_text_to_remote_provider":
        for position, egress in enumerate(egress_classes):
            if egress in REMOTE_EGRESS_CLASSES:
                return f"{base}/providers/{position}"
    if violation in {"allow_raw_text_required", "raw_text_flag_mismatch"}:
        return base + "/allow_raw_text"
    return base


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
    "MAX_ROUTE_TABLE_BYTES",
    "MODEL_WILDCARD",
    "ROUTE_DECISION_REASON_CODES",
    "ROUTE_TABLE_REASON_CODES",
    "ChallengerSpec",
    "DataClass",
    "ModelRoute",
    "ModelRouteError",
    "RouteBudget",
    "RouteContext",
    "RouteDecision",
    "RouteOutcome",
    "RouteSurface",
    "RouteTable",
    "RouteTask",
    "SURFACE_DEFAULT_TASKS",
    "TASK_HEADER",
    "request_task",
]
