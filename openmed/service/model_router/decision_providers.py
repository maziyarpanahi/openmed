"""Register decision-server backends as model-router providers.

A decision server used to be the one model call that bypassed route decisions:
:class:`~openmed.structured.decision_server.DecisionServerBackend` decides its
own reach, nothing recorded its egress class, and ``contains_phi=False`` was an
unchecked caller claim.

This module makes a decision server a declared provider:

* :class:`DecisionProviderSpec` is a :class:`ProviderSpec` of kind
  ``decision_server`` with the ``system_one`` or ``openai_decisions`` API
  shape, an endpoint or Unix-socket reference and the model id, revision and
  license fields the backend requires. Its egress class is ``loopback`` or
  ``private_network``; ``public_internet`` is refused.
* :func:`load_decision_provider` builds the backend and derives its egress
  class from :attr:`DecisionServerBackend.scope` (``loopback`` and
  ``unix_socket`` map to ``loopback``, ``private_network`` to
  ``private_network``). A load whose resolved class differs from the declared
  one is refused with ``egress_class_mismatch``.
  :func:`local_decision_provider` registers an in-process backend as
  ``local_only``.
* :class:`RoutedDecisionBackend` resolves a route decision before every call,
  with surface ``decisions``, task ``classify`` and data class ``raw_text``
  when the provider may receive PHI, otherwise ``redacted_text`` after an
  independent safety-sweep tripwire over the input, instructions and options
  (``RouteContext.tripwire_passed`` is set only when the sweep finds
  nothing). The data-class matrix then applies as for any provider: a
  ``raw_text`` route may list a ``loopback`` decision server only with
  ``allow_raw_text``, and offline mode denies a ``private_network`` one.
  A denial raises :class:`DecisionRouteDeniedError`, whose ``decision_code``
  is ``decision_route_denied``, so
  :func:`~openmed.structured.decision.decide` returns a typed ``failure`` and
  the server is never contacted. The backend's own endpoint policy stays the
  floor: a route can only narrow it.

Errors, logs and denials carry reason codes, provider ids, route ids, egress
classes and digests only; never endpoints, socket paths, credentials or
request text.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Optional
from urllib.parse import urlsplit

from openmed.service.egress import EgressDestinationError, parse_destination
from openmed.service.model_router.evidence import (
    ROUTE_AUDIT_UNAVAILABLE,
    RouteEvidenceError,
    record_route_decision,
)
from openmed.service.model_router.providers import (
    _FIELDS as _PROVIDER_FIELDS,
)
from openmed.service.model_router.providers import (
    _PROVIDER_ID_RE,
    ApiShape,
    EgressClass,
    ModelProviderError,
    ProviderSpec,
    _check_credential_file,
    _endpoint_egress_class,
    _enum,
)
from openmed.service.model_router.routes import (
    ROUTE_DECISION_REASON_CODES,
    DataClass,
    RouteContext,
    RouteDecision,
    RouteOutcome,
    RouteSurface,
    RouteTable,
)
from openmed.structured.decision import (
    DecisionBackend,
    DecisionBackendOutput,
    DecisionError,
    DecisionQuestionSetBackend,
    DecisionRequest,
)

if TYPE_CHECKING:
    from openmed.mcp.upstream_endpoint_policy import AddressResolver

DECISION_PROVIDER_KIND: Final = "decision_server"
"""``kind`` value of a decision-server provider declaration."""

DECISION_API_SHAPES: Final = frozenset({ApiShape.SYSTEM_ONE, ApiShape.OPENAI_DECISIONS})
"""API shapes a decision-server provider may declare."""

DECISION_ROUTE_SURFACE: Final = RouteSurface.DECISIONS
"""Route surface every decision call resolves on."""

DECISION_ROUTE_TASK: Final = "classify"
"""Route task every decision call resolves with."""

DECISION_ROUTE_DENIED_CODE: Final = "decision_route_denied"
"""``decision_code`` of :class:`DecisionRouteDeniedError`."""

DECISION_ROUTE_DENIAL_CODES: Final = frozenset(
    (ROUTE_DECISION_REASON_CODES - {"route_matched", "fallback_selected"})
    | {
        "egress_class_mismatch",
        "invalid_request",
        "provider_not_routed",
        ROUTE_AUDIT_UNAVAILABLE,
        "safety_sweep_tripped",
        "unswept_media",
    }
)
"""Reason codes a :class:`DecisionRouteDeniedError` can carry."""

_LOGGER = logging.getLogger(__name__)
_DECISION_FIELDS: Final = _PROVIDER_FIELDS | {
    "kind",
    "unix_socket",
    "path",
    "model_id",
    "revision",
    "license_id",
    "license_sha256",
    "served_model",
    "contains_phi",
}
_REQUIRED_DECISION_FIELDS: Final = frozenset(
    {
        "kind",
        "provider_id",
        "api_shape",
        "egress_class",
        "model_id",
        "revision",
        "license_id",
    }
)
_MAX_TEXT_FIELD_LENGTH: Final = 256
_MAX_SOCKET_PATH_LENGTH: Final = 4096
_SOCKET_DIGEST_DOMAIN: Final = b"openmed.model_router.unix_socket.v1\0"
_ENDPOINT_REASON_RE: Final = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
# Endpoint-policy refusals that mean the endpoint resolved outside the
# declared class.
_RESOLUTION_MISMATCH_REASONS: Final = frozenset(
    {"loopback_only_violation", "phi_requires_loopback", "private_only_violation"}
)
# Scope values of DecisionServerBackend, mapped to egress classes.
_SCOPE_EGRESS: Final = {
    "loopback": EgressClass.LOOPBACK,
    "unix_socket": EgressClass.LOOPBACK,
    "private_network": EgressClass.PRIVATE_NETWORK,
}

Tripwire = Callable[[str], Any]
"""Returns a non-empty result when the text still looks like it holds PHI."""


class DecisionProviderError(ModelProviderError):
    """Raised when a decision-server provider is declared or loaded wrongly.

    Attributes:
        reason_code: Controlled provider reason code.
        endpoint_reason_code: For ``decision_endpoint_refused``, the static
            endpoint-policy reason (for example ``offline_mode``); otherwise
            ``None``.
    """

    def __init__(
        self, reason_code: str, endpoint_reason_code: Optional[str] = None
    ) -> None:
        super().__init__(reason_code)
        safe_endpoint_reason = (
            endpoint_reason_code
            if isinstance(endpoint_reason_code, str)
            and _ENDPOINT_REASON_RE.fullmatch(endpoint_reason_code) is not None
            else None
        )
        if endpoint_reason_code is not None and safe_endpoint_reason is None:
            safe_endpoint_reason = "endpoint_rejected"
        self.endpoint_reason_code = safe_endpoint_reason
        if safe_endpoint_reason is not None:
            self.details["endpoint_reason_code"] = safe_endpoint_reason

    def __reduce__(self) -> tuple[Any, tuple[str, Optional[str]]]:
        return (type(self), (self.reason_code, self.endpoint_reason_code))


class DecisionRouteDeniedError(DecisionError):
    """Raised before a decision call that its route table does not allow.

    :func:`~openmed.structured.decision.decide` reports it as a ``failure``
    with the code ``decision_route_denied``. The message and attributes hold
    controlled codes and ids only.

    Attributes:
        reason_code: One of :data:`DECISION_ROUTE_DENIAL_CODES`.
        provider_id: The provider that was not called.
        route_id: The route that refused the call, when one did.
        table_digest: Digest of the route table that decided.
    """

    decision_code: Final = DECISION_ROUTE_DENIED_CODE

    def __init__(
        self,
        reason_code: str,
        *,
        provider_id: Optional[str] = None,
        route_id: Optional[str] = None,
        table_digest: Optional[str] = None,
    ) -> None:
        safe_reason = (
            reason_code if reason_code in DECISION_ROUTE_DENIAL_CODES else "no_route"
        )
        super().__init__(f"Decision route denied: {safe_reason}")
        self.reason_code = safe_reason
        self.provider_id = provider_id
        self.route_id = route_id
        self.table_digest = table_digest

    def to_dict(self) -> dict[str, Optional[str]]:
        """Return the denial as a JSON-ready mapping of codes and ids."""

        return {
            "code": DECISION_ROUTE_DENIED_CODE,
            "reason_code": self.reason_code,
            "provider_id": self.provider_id,
            "route_id": self.route_id,
            "table_digest": self.table_digest,
        }

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _rebuild_denial,
            (self.reason_code, self.provider_id, self.route_id, self.table_digest),
        )


def _rebuild_denial(
    reason_code: str,
    provider_id: Optional[str],
    route_id: Optional[str],
    table_digest: Optional[str],
) -> DecisionRouteDeniedError:
    return DecisionRouteDeniedError(
        reason_code,
        provider_id=provider_id,
        route_id=route_id,
        table_digest=table_digest,
    )


@dataclass(frozen=True)
class DecisionProviderSpec(ProviderSpec):
    """A decision-model server declared as a model-router provider.

    The egress class is checked without DNS when declared: a Unix socket,
    ``localhost`` and loopback literals are ``loopback``; private literals and
    other hostnames are ``private_network``, which
    :func:`load_decision_provider` confirms by resolving the hostname.

    Attributes:
        provider_id: Stable lower-case id that routes refer to.
        api_shape: ``system_one`` or ``openai_decisions``.
        egress_class: ``loopback`` or ``private_network``.
        endpoint: ``http`` or ``https`` URL of the server, or ``None`` with
            ``unix_socket``. Never shown in ``repr``.
        credential_file: Path of a file holding the server's bearer key, or
            ``None``. Read only by :func:`load_decision_provider`.
        model_id: Declared model identifier.
        revision: Declared immutable model revision.
        license_id: Operator-declared license of the served revision.
        license_sha256: Optional SHA-256 of that revision's license file.
        unix_socket: Absolute path of the server's Unix socket, or ``None``
            with ``endpoint``. Never shown in ``repr``.
        path: Request path for a Unix-socket server; the protocol's default
            route when ``None``.
        served_model: Name the server knows the model by, when it differs.
        contains_phi: Whether requests may contain PHI. ``True`` by default,
            which requires ``loopback``.

    Raises:
        ModelProviderError: With ``egress_class_not_permitted`` for
            ``public_internet``, ``egress_class_mismatch`` when the endpoint
            cannot have the declared class, ``phi_requires_loopback`` for a
            ``private_network`` provider that may receive PHI, and
            ``invalid_decision_provider``, ``invalid_endpoint`` or
            ``missing_endpoint`` for malformed fields.
    """

    model_id: str = ""
    revision: str = ""
    license_id: str = ""
    license_sha256: Optional[str] = None
    unix_socket: Optional[str] = field(default=None, repr=False)
    path: Optional[str] = field(default=None, repr=False)
    served_model: Optional[str] = None
    contains_phi: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.provider_id, str)
            or _PROVIDER_ID_RE.fullmatch(self.provider_id) is None
        ):
            raise ModelProviderError("invalid_provider_id")
        api_shape = _enum(ApiShape, self.api_shape, "unknown_api_shape")
        if api_shape not in DECISION_API_SHAPES:
            raise ModelProviderError("invalid_decision_provider")
        object.__setattr__(self, "api_shape", api_shape)
        egress_class = _enum(EgressClass, self.egress_class, "unknown_egress_class")
        if egress_class is EgressClass.PUBLIC_INTERNET:
            raise ModelProviderError("egress_class_not_permitted")
        if egress_class is EgressClass.LOCAL_ONLY:
            raise ModelProviderError("egress_class_mismatch")
        object.__setattr__(self, "egress_class", egress_class)
        _check_credential_file(self.credential_file)
        for name in ("model_id", "revision", "license_id"):
            _check_text(getattr(self, name), required=True)
        for name in ("license_sha256", "served_model"):
            _check_text(getattr(self, name), required=False)
        if not isinstance(self.contains_phi, bool):
            raise ModelProviderError("invalid_decision_provider")
        if self.endpoint is None and self.unix_socket is None:
            raise ModelProviderError("missing_endpoint")
        if self.endpoint is not None and self.unix_socket is not None:
            raise ModelProviderError("invalid_decision_provider")
        if self.unix_socket is not None:
            _check_socket_path(self.unix_socket)
            _check_text(self.path, required=False)
            observed = EgressClass.LOOPBACK
        else:
            if self.path is not None:
                raise ModelProviderError("invalid_decision_provider")
            observed = _decision_endpoint_egress_class(self.endpoint)
        if observed is not egress_class:
            raise ModelProviderError("egress_class_mismatch")
        if self.contains_phi and egress_class is not EgressClass.LOOPBACK:
            raise ModelProviderError("phi_requires_loopback")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DecisionProviderSpec":
        """Build a decision-server provider from its JSON object form.

        Args:
            value: Mapping with ``"kind": "decision_server"``,
                ``provider_id``, ``api_shape``, ``egress_class``,
                ``model_id``, ``revision`` and ``license_id``, exactly one of
                ``endpoint`` and ``unix_socket``, and optionally
                ``credential_file``, ``path``, ``license_sha256``,
                ``served_model`` and ``contains_phi``. Unknown fields are
                refused.

        Returns:
            The validated provider.

        Raises:
            ModelProviderError: If the mapping has unknown or missing fields
                or an invalid declaration.
        """

        if not isinstance(value, Mapping) or not set(value) <= _DECISION_FIELDS:
            raise ModelProviderError("invalid_provider")
        if value.get("kind") != DECISION_PROVIDER_KIND:
            raise ModelProviderError("invalid_provider")
        if "egress_class" not in value:
            raise ModelProviderError("unknown_egress_class")
        if not _REQUIRED_DECISION_FIELDS <= set(value):
            raise ModelProviderError("invalid_decision_provider")
        return cls(
            provider_id=value["provider_id"],
            api_shape=value["api_shape"],
            egress_class=value["egress_class"],
            endpoint=value.get("endpoint"),
            credential_file=value.get("credential_file"),
            model_id=value["model_id"],
            revision=value["revision"],
            license_id=value["license_id"],
            license_sha256=value.get("license_sha256"),
            unix_socket=value.get("unix_socket"),
            path=value.get("path"),
            served_model=value.get("served_model"),
            contains_phi=value.get("contains_phi", True),
        )

    @property
    def kind(self) -> str:
        """Return ``decision_server``."""

        return DECISION_PROVIDER_KIND

    @property
    def endpoint_digest(self) -> Optional[str]:
        """Return the digest of the endpoint origin or of the socket path."""

        if self.unix_socket is not None:
            digest = hashlib.sha256(
                _SOCKET_DIGEST_DOMAIN + self.unix_socket.encode("utf-8")
            ).hexdigest()
            return "sha256:" + digest
        return super().endpoint_digest

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a value-free view: no URL, socket path or credential path.

        Returns:
            The :class:`ProviderSpec` view plus ``kind``, ``transport``
            (``tcp`` or ``unix_socket``), ``model_id``, ``revision``,
            ``license_id`` and ``contains_phi``.
        """

        return {
            **super().to_safe_dict(),
            "kind": DECISION_PROVIDER_KIND,
            "transport": "unix_socket" if self.unix_socket is not None else "tcp",
            "model_id": self.model_id,
            "revision": self.revision,
            "license_id": self.license_id,
            "contains_phi": self.contains_phi,
        }


@dataclass(frozen=True)
class DecisionProvider:
    """A loaded decision backend bound to its provider id and egress class.

    Attributes:
        provider_id: Provider id routes refer to.
        api_shape: API shape the backend speaks.
        egress_class: Egress class derived from the backend, never claimed.
        contains_phi: Whether requests may contain PHI; decides the data
            class routed calls resolve with.
        backend: The decision backend.
    """

    provider_id: str
    api_shape: ApiShape
    egress_class: EgressClass
    contains_phi: bool
    backend: DecisionBackend = field(repr=False)


def load_decision_provider(
    spec: DecisionProviderSpec,
    *,
    resolver: Optional["AddressResolver"] = None,
    bearer_token: Optional[str] = None,
) -> DecisionProvider:
    """Build a declared decision server's backend and check its egress class.

    A ``private_network`` declaration approves exactly its own endpoint origin
    for the backend's private-network policy. The backend then resolves the
    endpoint, and its scope must map to the declared egress class.

    Args:
        spec: The declaration.
        resolver: Hostname resolver for the endpoint policy; the system
            resolver by default. Inject a deterministic resolver in tests.
        bearer_token: Bearer key for the server. When ``None`` and the
            declaration names a ``credential_file``, the key is read from it.

    Returns:
        The provider binding.

    Raises:
        TypeError: If ``spec`` is not a :class:`DecisionProviderSpec`.
        DecisionProviderError: With ``egress_class_mismatch`` when the
            endpoint resolves outside the declared class,
            ``decision_endpoint_refused`` (and the endpoint-policy reason)
            when the backend refuses the endpoint, ``invalid_credential_file``
            when the key file cannot be read, or ``invalid_decision_provider``
            for an identity the backend refuses.
    """

    from openmed.mcp.upstream_endpoint_policy import resolve_hostname
    from openmed.structured.decision_server import (
        DecisionServerBackend,
        DecisionServerEndpointError,
    )

    if not isinstance(spec, DecisionProviderSpec):
        raise TypeError("spec must be a DecisionProviderSpec")
    token = bearer_token
    if token is None and spec.credential_file is not None:
        token = _read_credential(spec.credential_file)
    options: dict[str, Any] = {
        "protocol": spec.api_shape.value,
        "model_id": spec.model_id,
        "revision": spec.revision,
        "license_id": spec.license_id,
        "license_sha256": spec.license_sha256,
        "served_model": spec.served_model,
        "contains_phi": spec.contains_phi,
        "resolver": resolve_hostname if resolver is None else resolver,
        "bearer_token": token,
    }
    if spec.unix_socket is not None:
        options["unix_socket"] = spec.unix_socket
        options["path"] = spec.path
    else:
        options["endpoint"] = spec.endpoint
        if spec.egress_class is EgressClass.PRIVATE_NETWORK:
            options["allowed_private_origins"] = (_origin(spec.endpoint),)
    try:
        backend = DecisionServerBackend(**options)
    except DecisionServerEndpointError as error:
        if error.reason_code in _RESOLUTION_MISMATCH_REASONS:
            raise DecisionProviderError("egress_class_mismatch") from None
        raise DecisionProviderError(
            "decision_endpoint_refused", error.reason_code
        ) from None
    except (DecisionError, TypeError, ValueError):
        raise DecisionProviderError("invalid_decision_provider") from None
    derived = _SCOPE_EGRESS.get(backend.scope.value)
    if derived is not spec.egress_class:
        raise DecisionProviderError("egress_class_mismatch")
    return DecisionProvider(
        provider_id=spec.provider_id,
        api_shape=spec.api_shape,
        egress_class=derived,
        contains_phi=spec.contains_phi,
        backend=backend,
    )


def local_decision_provider(
    provider_id: str, backend: DecisionBackend
) -> DecisionProvider:
    """Register an in-process decision backend as a ``local_only`` provider.

    Declare it in the route table as ``{"provider_id": ..., "api_shape":
    "openmed_local", "egress_class": "local_only"}``. An in-process backend
    receives the caller's text as is, so routed calls resolve with the
    ``raw_text`` data class.

    Args:
        provider_id: Provider id routes refer to.
        backend: An in-process backend, for example
            :data:`~openmed.structured.decision.DETERMINISTIC_DECISION_BACKEND`.

    Returns:
        The provider binding.

    Raises:
        ModelProviderError: With ``invalid_provider_id`` for a malformed id,
            ``egress_class_mismatch`` for a decision-server backend (which
            opens sockets; load it with :func:`load_decision_provider`) and
            ``invalid_provider`` for a routed backend or an object that is not
            a decision backend.
    """

    from openmed.structured.decision_server import DecisionServerBackend

    if (
        not isinstance(provider_id, str)
        or _PROVIDER_ID_RE.fullmatch(provider_id) is None
    ):
        raise ModelProviderError("invalid_provider_id")
    if isinstance(backend, DecisionServerBackend):
        raise ModelProviderError("egress_class_mismatch")
    if isinstance(backend, RoutedDecisionBackend) or not isinstance(
        backend, DecisionBackend
    ):
        raise ModelProviderError("invalid_provider")
    return DecisionProvider(
        provider_id=provider_id,
        api_shape=ApiShape.OPENMED_LOCAL,
        egress_class=EgressClass.LOCAL_ONLY,
        contains_phi=True,
        backend=backend,
    )


class RoutedDecisionBackend:
    """A decision backend that asks its route table before every call.

    Build one with :func:`route_decision_backend`, which returns the
    question-set variant when the wrapped backend scores question sets in one
    call. Identity and supported media types are the wrapped backend's.

    Args:
        provider: The provider binding to call when a route allows it.
        table: The route table that decides.
        model: Model alias calls resolve with; the backend's ``model_id`` by
            default.
        tripwire: Independent PHI tripwire for providers that must not
            receive PHI; the service's safety sweep by default.
        provider_available: Passed to :meth:`RouteTable.resolve` so an
            unavailable primary can fail over; every provider is available
            by default.
        config: Passed to :meth:`RouteTable.resolve`; its ``local_only``
            flag turns offline mode on.
        audit_sink: Optional audit chain or sink that receives one value-free
            ``model_route.decision`` event per call, allowed or refused (see
            :func:`~openmed.service.model_router.evidence.record_route_decision`).
            An allowed call whose event cannot be recorded is refused with
            ``route_audit_unavailable``.

    Raises:
        TypeError: If an argument has the wrong type.
    """

    def __init__(
        self,
        provider: DecisionProvider,
        table: RouteTable,
        *,
        model: Optional[str] = None,
        tripwire: Optional[Tripwire] = None,
        provider_available: Optional[Callable[[str], bool]] = None,
        config: Any = None,
        audit_sink: Any = None,
    ) -> None:
        if not isinstance(provider, DecisionProvider):
            raise TypeError("provider must be a DecisionProvider")
        if not isinstance(table, RouteTable):
            raise TypeError("table must be a RouteTable")
        if tripwire is not None and not callable(tripwire):
            raise TypeError("tripwire must be callable")
        if tripwire is None:
            from openmed.service.privacy_gateway import safety_sweep_tripwire

            tripwire = safety_sweep_tripwire
        self._provider = provider
        self._table = table
        self._model = (
            getattr(provider.backend.identity, "model_id", None)
            if model is None
            else model
        )
        self._tripwire = tripwire
        self._provider_available = provider_available
        self._config = config
        self._audit_sink = audit_sink
        self.identity = provider.backend.identity

    @property
    def provider(self) -> DecisionProvider:
        """Return the provider binding."""

        return self._provider

    @property
    def table(self) -> RouteTable:
        """Return the route table that decides."""

        return self._table

    @property
    def supported_media_types(self) -> frozenset[str]:
        """Return the wrapped backend's supported media types."""

        return frozenset(getattr(self._provider.backend, "supported_media_types", ()))

    def check(self, request: DecisionRequest) -> RouteDecision:
        """Resolve the route decision for one request, or refuse it.

        Args:
            request: The decision request about to be scored.

        Returns:
            The ``allow`` decision naming this provider.

        Raises:
            DecisionRouteDeniedError: When the request may not reach the
                provider. Nothing is sent.
        """

        provider = self._provider
        if not isinstance(request, DecisionRequest):
            raise self._denial("invalid_request")
        try:
            declared = self._table.provider(provider.provider_id)
        except ModelProviderError:
            raise self._denial("provider_not_declared")
        if declared.egress_class is not provider.egress_class:
            raise self._denial("egress_class_mismatch")
        tripwire_passed = False
        if provider.contains_phi:
            data_class = DataClass.RAW_TEXT
        else:
            if request.media:
                # Media cannot be swept for text identifiers.
                raise self._denial("unswept_media")
            if self._trips(request):
                raise self._denial("safety_sweep_tripped")
            data_class = DataClass.REDACTED_TEXT
            tripwire_passed = True
        context = RouteContext(
            surface=DECISION_ROUTE_SURFACE,
            task=DECISION_ROUTE_TASK,
            model=self._model,
            data_class=data_class,
            tripwire_passed=tripwire_passed,
        )
        decision = self._table.resolve(
            context,
            provider_available=self._provider_available,
            config=self._config,
        )
        if not decision.allowed:
            raise self._denial(
                decision.reason_code,
                route_id=decision.route_id,
                decision=decision,
                context=context,
            )
        if decision.provider_id != provider.provider_id:
            raise self._denial(
                "provider_not_routed",
                route_id=decision.route_id,
                decision=decision,
                context=context,
            )
        try:
            record_route_decision(self._audit_sink, decision, context=context)
        except RouteEvidenceError:
            raise self._denial(
                ROUTE_AUDIT_UNAVAILABLE, route_id=decision.route_id, record=False
            ) from None
        return decision

    def score(self, request: DecisionRequest) -> DecisionBackendOutput:
        """Check the route, then score one request on the wrapped backend.

        Raises:
            DecisionRouteDeniedError: When the route table refuses the call.
        """

        self.check(request)
        return self._provider.backend.score(request)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(provider_id={self._provider.provider_id!r}, "
            f"egress_class={self._provider.egress_class.value!r}, "
            f"table_digest={self._table.digest!r})"
        )

    def _trips(self, request: DecisionRequest) -> bool:
        for text in _request_texts(request):
            try:
                if self._tripwire(text):
                    return True
            except Exception:
                # Fail closed: an unusable tripwire never lets text through.
                return True
        return False

    def _denial(
        self,
        reason_code: str,
        *,
        route_id: Optional[str] = None,
        decision: Optional[RouteDecision] = None,
        context: Optional[RouteContext] = None,
        record: bool = True,
    ) -> DecisionRouteDeniedError:
        error = DecisionRouteDeniedError(
            reason_code,
            provider_id=self._provider.provider_id,
            route_id=route_id,
            table_digest=self._table.digest,
        )
        if record and self._audit_sink is not None:
            self._record_refusal(error, decision, context)
        _LOGGER.info(
            "decision route denied (reason_code=%s, provider_id=%s, route_id=%s)",
            error.reason_code,
            error.provider_id,
            error.route_id,
        )
        return error

    def _record_refusal(
        self,
        error: DecisionRouteDeniedError,
        decision: Optional[RouteDecision],
        context: Optional[RouteContext],
    ) -> None:
        """Record a refused call; a recording failure never changes the refusal."""

        if decision is None:
            # Refused before the table was asked (request checks, egress
            # mismatch, safety sweep): record a deny with that reason.
            decision = RouteDecision(
                outcome=RouteOutcome.DENY,
                reason_code=error.reason_code,
                table_digest=self._table.digest,
            )
            refusal = None
        else:
            refusal = error.reason_code if decision.allowed else None
        if context is None:
            context = RouteContext(
                surface=DECISION_ROUTE_SURFACE,
                task=DECISION_ROUTE_TASK,
                model=None,
                data_class=None,
            )
        try:
            record_route_decision(
                self._audit_sink, decision, context=context, refusal_code=refusal
            )
        except RouteEvidenceError:
            pass


class RoutedQuestionSetDecisionBackend(RoutedDecisionBackend):
    """A routed backend whose wrapped backend scores question sets at once."""

    def score_questions(
        self, request: DecisionRequest
    ) -> Mapping[str, DecisionBackendOutput]:
        """Check the route, then score a question set in one call.

        Raises:
            DecisionRouteDeniedError: When the route table refuses the call.
        """

        self.check(request)
        backend = self._provider.backend
        return backend.score_questions(request)  # type: ignore[attr-defined]


def route_decision_backend(
    provider: DecisionProvider,
    table: RouteTable,
    *,
    model: Optional[str] = None,
    tripwire: Optional[Tripwire] = None,
    provider_available: Optional[Callable[[str], bool]] = None,
    config: Any = None,
    audit_sink: Any = None,
) -> RoutedDecisionBackend:
    """Wrap a provider's backend so every call is routed first.

    Args:
        provider: The provider binding.
        table: The route table that decides.
        model: Model alias calls resolve with; the backend's ``model_id`` by
            default.
        tripwire: PHI tripwire; the service's safety sweep by default.
        provider_available: Provider availability for fail-over; see
            :meth:`RouteTable.resolve`.
        config: OpenMed config for offline mode; see
            :meth:`RouteTable.resolve`.
        audit_sink: Optional audit chain or sink that records every routing
            decision as a ``model_route.decision`` event.

    Returns:
        A :class:`RoutedQuestionSetDecisionBackend` when the wrapped backend
        implements ``score_questions``, otherwise a
        :class:`RoutedDecisionBackend`.
    """

    if not isinstance(provider, DecisionProvider):
        raise TypeError("provider must be a DecisionProvider")
    variant = (
        RoutedQuestionSetDecisionBackend
        if isinstance(provider.backend, DecisionQuestionSetBackend)
        else RoutedDecisionBackend
    )
    return variant(
        provider,
        table,
        model=model,
        tripwire=tripwire,
        provider_available=provider_available,
        config=config,
        audit_sink=audit_sink,
    )


def routed_service_backend(
    backend: DecisionBackend,
    table: Optional[RouteTable],
    *,
    provider_id: Optional[str] = None,
    audit_sink: Any = None,
) -> DecisionBackend:
    """Return the backend a service surface should call.

    Without a route table the backend is returned unchanged. A backend that is
    already routed is returned unchanged too. Otherwise the backend is bound
    to ``provider_id``: a decision-server backend keeps the egress class its
    scope proves, and any other backend is ``local_only``.

    Args:
        backend: The configured decision backend.
        table: The service route table, or ``None``.
        provider_id: Provider id the table declares for the backend; the
            backend's ``identity.backend_id`` by default.
        audit_sink: Optional audit chain or sink that records every routing
            decision as a ``model_route.decision`` event.

    Returns:
        The backend to call.

    Raises:
        ModelProviderError: With ``invalid_provider_id`` when no valid
            provider id is available.
    """

    from openmed.structured.decision_server import DecisionServerBackend

    if table is None or isinstance(backend, RoutedDecisionBackend):
        return backend
    pid = (
        provider_id
        if provider_id is not None
        else getattr(getattr(backend, "identity", None), "backend_id", None)
    )
    if isinstance(backend, DecisionServerBackend):
        if not isinstance(pid, str) or _PROVIDER_ID_RE.fullmatch(pid) is None:
            raise ModelProviderError("invalid_provider_id")
        provider = DecisionProvider(
            provider_id=pid,
            api_shape=ApiShape(backend.protocol.value),
            egress_class=_SCOPE_EGRESS[backend.scope.value],
            contains_phi=backend.contains_phi,
            backend=backend,
        )
    else:
        provider = local_decision_provider(pid, backend)  # type: ignore[arg-type]
    return route_decision_backend(provider, table, audit_sink=audit_sink)


def _request_texts(request: DecisionRequest) -> Iterator[str]:
    yield request.input_text
    yield from _question_texts(
        request.instructions, request.options, request.option_descriptions
    )
    yield from request.levels
    for question in request.questions:
        yield question.question_id
        yield from _question_texts(
            question.instructions, question.options, question.option_descriptions
        )
        yield from question.levels


def _question_texts(
    instructions: Optional[str],
    options: tuple[str, ...],
    descriptions: Optional[tuple[Optional[str], ...]],
) -> Iterator[str]:
    if instructions is not None:
        yield instructions
    yield from options
    for description in descriptions or ():
        if description is not None:
            yield description


def _decision_endpoint_egress_class(endpoint: Any) -> EgressClass:
    try:
        destination = parse_destination(endpoint)
    except EgressDestinationError:
        raise ModelProviderError("invalid_endpoint") from None
    if destination.scheme not in {"http", "https"}:
        raise ModelProviderError("invalid_endpoint")
    if destination.address is None and destination.host != "localhost":
        # The backend accepts a hostname only as an approved private origin
        # whose every answer is private; the load confirms it.
        return EgressClass.PRIVATE_NETWORK
    return _endpoint_egress_class(endpoint)


def _origin(endpoint: Any) -> str:
    parts = urlsplit(str(endpoint))
    return f"{parts.scheme}://{parts.netloc}"


def _check_text(value: Any, *, required: bool) -> None:
    if value is None and not required:
        return
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > _MAX_TEXT_FIELD_LENGTH
        or any(ord(char) < 0x20 for char in value)
    ):
        raise ModelProviderError("invalid_decision_provider")


def _check_socket_path(value: Any) -> None:
    if (
        not isinstance(value, str)
        or not os.path.isabs(value)
        or "\0" in value
        or len(value) > _MAX_SOCKET_PATH_LENGTH
    ):
        raise ModelProviderError("invalid_endpoint")


def _read_credential(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as handle:
            token = handle.read().strip()
    except (OSError, UnicodeDecodeError):
        raise DecisionProviderError("invalid_credential_file") from None
    if not token:
        raise DecisionProviderError("invalid_credential_file")
    return token


__all__ = [
    "DECISION_API_SHAPES",
    "DECISION_PROVIDER_KIND",
    "DECISION_ROUTE_DENIAL_CODES",
    "DECISION_ROUTE_DENIED_CODE",
    "DECISION_ROUTE_SURFACE",
    "DECISION_ROUTE_TASK",
    "DecisionProvider",
    "DecisionProviderError",
    "DecisionProviderSpec",
    "DecisionRouteDeniedError",
    "RoutedDecisionBackend",
    "RoutedQuestionSetDecisionBackend",
    "Tripwire",
    "load_decision_provider",
    "local_decision_provider",
    "route_decision_backend",
    "routed_service_backend",
]
