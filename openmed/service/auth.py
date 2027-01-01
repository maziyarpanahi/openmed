"""Authentication middleware for the OpenMed REST service."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from fastapi import Request
from starlette.responses import Response
from starlette.routing import Match

from openmed.core.config import PROFILE_ENV_VAR
from openmed.core.errors import LegacyRootedError

from .runtime import (
    DEFAULT_SERVICE_THROTTLE_MAX_TRACKED_KEYS,
    TrustedProxyConfig,
    parse_service_trusted_proxy_config,
)

# Preserve 4.3 import paths while the service reads validated settings.
from .runtime import (
    SERVICE_THROTTLE_MAX_TRACKED_KEYS_ENV_VAR as SERVICE_THROTTLE_MAX_TRACKED_KEYS_ENV_VAR,
)
from .runtime import (
    parse_service_throttle_max_tracked_keys as parse_service_throttle_max_tracked_keys,
)
from .secret_files import is_production_profile, resolve_secret
from .secret_files import read_secret_setting as read_secret_setting
from .security_profile import (
    SECURITY_PROFILE_ENV_VAR,
    ResolvedSecurityProfile,
    resolve_security_profile,
)
from .settings import (
    SOURCE_SECRET_FILE,
    ServiceSettings,
    parse_setting_value,
    plain_value,
)
from .throttle import TokenBucketRateLimiter, client_identity, format_retry_after

SERVICE_AUTH_ENABLED_ENV_VAR = "OPENMED_SERVICE_AUTH_ENABLED"
SERVICE_AUTH_DENY_BY_DEFAULT_ENV_VAR = "OPENMED_SERVICE_AUTH_DENY_BY_DEFAULT"
SERVICE_AUTH_API_KEYS_ENV_VAR = "OPENMED_SERVICE_AUTH_API_KEYS"
SERVICE_AUTH_API_KEYS_FILE_ENV_VAR = "OPENMED_SERVICE_AUTH_API_KEYS_FILE"
SERVICE_AUTH_JWKS_ENV_VAR = "OPENMED_SERVICE_AUTH_JWKS"
SERVICE_AUTH_JWKS_FILE_ENV_VAR = "OPENMED_SERVICE_AUTH_JWKS_FILE"
SERVICE_AUTH_JWT_ISSUER_ENV_VAR = "OPENMED_SERVICE_AUTH_JWT_ISSUER"
SERVICE_AUTH_JWT_AUDIENCE_ENV_VAR = "OPENMED_SERVICE_AUTH_JWT_AUDIENCE"
SERVICE_AUTH_JWT_LEEWAY_ENV_VAR = "OPENMED_SERVICE_AUTH_JWT_LEEWAY_SECONDS"
SERVICE_AUTH_JWT_MAX_LIFETIME_ENV_VAR = "OPENMED_SERVICE_AUTH_JWT_MAX_LIFETIME_SECONDS"
SERVICE_AUTH_ROUTE_SCOPES_ENV_VAR = "OPENMED_SERVICE_AUTH_ROUTE_SCOPES"
SERVICE_AUTH_FAILURE_RPS_ENV_VAR = "OPENMED_SERVICE_AUTH_FAILURE_RATE_LIMIT_RPS"
SERVICE_AUTH_FAILURE_BURST_ENV_VAR = "OPENMED_SERVICE_AUTH_FAILURE_RATE_LIMIT_BURST"
SERVICE_AUTH_FAILURE_KEY_ENV_VAR = "OPENMED_SERVICE_AUTH_FAILURE_RATE_LIMIT_KEY"
SERVICE_OPENAPI_ENABLED_ENV_VAR = "OPENMED_SERVICE_OPENAPI_ENABLED"
DEVELOPMENT_PROFILE = "dev"

DEFAULT_AUTH_FAILURE_RATE_LIMIT_RPS = 5.0
DEFAULT_AUTH_FAILURE_RATE_LIMIT_BURST = 10
# Upper bound for API-key and JWKS secret files.
MAX_AUTH_SECRET_FILE_BYTES = 1024 * 1024
DEFAULT_AUTH_EXEMPT_PATHS = frozenset(
    {
        "/health",
        "/livez",
        "/readyz",
        "/metrics",
    }
)
# Live API docs are public only in the development profile; see
# ``parse_api_docs_config``.
DEVELOPMENT_DOCS_EXEMPT_PATHS = frozenset({"/openapi.json", "/docs", "/redoc"})
SERVICE_METADATA_PATH = "/service/metadata"


@dataclass(frozen=True)
class RoutePolicy:
    """One route's authorization and request-admission contract."""

    scopes: tuple[str, ...]
    admission: str


ROUTE_POLICIES = {
    ("POST", "/experimental/multimodal/preflight"): RoutePolicy(
        ("pii:read",), "control"
    ),
    ("GET", "/models/loaded"): RoutePolicy(("models:read",), "control"),
    # Same callers as /models/loaded: the descriptor lists the served models.
    ("GET", "/v1/capabilities"): RoutePolicy(("models:read",), "control"),
    ("POST", "/models/unload"): RoutePolicy(("models:write",), "control"),
    ("POST", "/analyze"): RoutePolicy(("analyze:write",), "model"),
    ("POST", "/pii/extract"): RoutePolicy(("pii:read",), "model"),
    ("POST", "/pii/extract/stream"): RoutePolicy(("pii:read",), "model"),
    ("POST", "/pii/deidentify"): RoutePolicy(("pii:write",), "model"),
    ("POST", "/pii/deidentify/stream"): RoutePolicy(("pii:write",), "model"),
    ("POST", "/privacy-gateway/complete"): RoutePolicy(("pii:write",), "model"),
    ("POST", "/openhim/deidentify"): RoutePolicy(("pii:write",), "model"),
    ("POST", "/omop/load"): RoutePolicy(("omop:write",), "heavy"),
    ("POST", "/profile"): RoutePolicy(("profile:write",), "heavy"),
    ("POST", "/cohort/resolve"): RoutePolicy(("cohort:read",), "heavy"),
    ("GET", "/v1/journey/resources"): RoutePolicy(("journey:read",), "heavy"),
    ("GET", "/v1/compatibility"): RoutePolicy(("compatibility:read",), "control"),
    ("POST", "/v1/decisions"): RoutePolicy(("decisions:write",), "model"),
    ("POST", "/v1/systemone"): RoutePolicy(("decisions:write", "pii:write"), "model"),
    ("POST", "/brief"): RoutePolicy(("brief:write",), "model"),
    ("POST", "/ground"): RoutePolicy(("ground:write",), "model"),
    ("POST", "/v1/workflows/preflight"): RoutePolicy(("workflow:read",), "control"),
    ("POST", "/v1/workflows/preview"): RoutePolicy(("workflow:read",), "control"),
    ("POST", "/v1/workflows/status"): RoutePolicy(("workflow:read",), "control"),
    ("POST", "/v1/workflows/review-receipts"): RoutePolicy(
        ("workflow:review",), "control"
    ),
    ("POST", "/v1/workflows/cancel"): RoutePolicy(("workflow:cancel",), "control"),
    ("POST", "/jobs"): RoutePolicy(("jobs:write",), "model"),
    ("GET", "/jobs/{job_id}"): RoutePolicy(("jobs:read",), "control"),
    # Any authenticated principal may read version and profile metadata.
    ("GET", SERVICE_METADATA_PATH): RoutePolicy((), "control"),
    # GraphQL authorizes the selected operation's fields before execution.
    ("GET", "/graphql"): RoutePolicy((), "model"),
    ("POST", "/graphql"): RoutePolicy((), "model"),
    ("WEBSOCKET", "/graphql"): RoutePolicy((), "control"),
}
for _path in (
    *DEFAULT_AUTH_EXEMPT_PATHS,
    *DEVELOPMENT_DOCS_EXEMPT_PATHS,
    "/docs/oauth2-redirect",
    "/openhim/heartbeat",
):
    for _method in ("GET", "HEAD"):
        ROUTE_POLICIES[(_method, _path)] = RoutePolicy((), "probe")
for _path in (
    "/fhir/bulk/exports",
    "/fhir/bulk/imports",
    "/fhir/smart-backend/ingestions",
):
    ROUTE_POLICIES[("POST", _path)] = RoutePolicy(("bulk:write",), "heavy")
    ROUTE_POLICIES[("DELETE", _path + "/{job_id}")] = RoutePolicy(
        ("bulk:write",), "control"
    )
    for _suffix in (
        "/{job_id}",
        "/{job_id}/manifest",
        "/{job_id}/report",
        "/{job_id}/summary",
    ):
        ROUTE_POLICIES[("GET", _path + _suffix)] = RoutePolicy(
            ("bulk:read",), "control"
        )
DEFAULT_ROUTE_SCOPES = {key: policy.scopes for key, policy in ROUTE_POLICIES.items()}


def _policy_routes(app: Any) -> Any:
    """Use effective route contexts when FastAPI stores included routers lazily."""
    from fastapi import routing

    iterator = getattr(routing, "iter_route_contexts", None)
    return iterator(app.routes) if callable(iterator) else iter(app.routes)


def _policy_path(route: Any) -> str:
    """Read the effective template, including included WebSocket prefixes."""
    path = getattr(route, "path", None)
    if not path:
        # Some FastAPI contexts keep WebSocket paths on their compiled
        # Starlette route; the original route would lose include-time prefixes.
        path = getattr(getattr(route, "starlette_route", None), "path", None)
    return path if type(path) is str else ""


def route_key_for_request(request: Request) -> tuple[str, str]:
    """Resolve a route template with the application's own router matcher."""
    partial = None
    for route in _policy_routes(request.app):
        match, _ = route.matches(request.scope)
        if match == Match.FULL:
            return request.method.upper(), _policy_path(route)
        if match == Match.PARTIAL and partial is None:
            partial = _policy_path(route)
    return request.method.upper(), partial or ""


def request_needs_admission(request: Request) -> bool:
    """Return whether the matched route needs heavy/model admission controls."""
    policy = ROUTE_POLICIES.get(route_key_for_request(request))
    return policy is not None and policy.admission in {"model", "heavy"}


def validate_route_policies(app: Any) -> None:
    """Fail closed when a registered HTTP or WebSocket route is undeclared."""
    for route in _policy_routes(app):
        path = _policy_path(route)
        if not path:
            raise ValueError("Service route has no declared security policy")
        for method in getattr(route, "methods", None) or ("WEBSOCKET",):
            if (method, path) not in ROUTE_POLICIES:
                raise ValueError("Service route has no declared security policy")


_BOOLEAN_TRUE_VALUES = {"1", "true", "yes", "on", "enabled"}
_BOOLEAN_FALSE_VALUES = {"0", "false", "no", "off", "disabled"}
_SUPPORTED_JWT_ALGORITHMS = {"HS256", "RS256"}
_SHA256_DIGEST_INFO_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")

ErrorResponseFactory = Callable[..., Response]
CallNext = Callable[[Request], Awaitable[Response]]


@dataclass(frozen=True)
class APIKeyCredential:
    """Static API-key credential configured by hash."""

    key_id: str
    key_hash: str
    principal: str
    scopes: tuple[str, ...] = ()


@dataclass(frozen=True)
class AuthPrincipal:
    """Authenticated caller attached to request context."""

    subject: str
    credential_type: str
    scopes: tuple[str, ...] = ()
    key_id: Optional[str] = None
    claims: Mapping[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class ServiceAuthConfig:
    """Authentication settings for the REST service."""

    enabled: bool = False
    deny_by_default: bool = True
    api_keys: tuple[APIKeyCredential, ...] = ()
    jwks: tuple[Mapping[str, Any], ...] = ()
    jwt_issuer: Optional[str] = None
    jwt_audiences: tuple[str, ...] = ()
    jwt_leeway_seconds: float = 0.0
    jwt_max_lifetime_seconds: Optional[float] = field(default=None, kw_only=True)
    route_scopes: Mapping[tuple[str, str], tuple[str, ...]] = field(
        default_factory=lambda: dict(DEFAULT_ROUTE_SCOPES)
    )
    exempt_paths: frozenset[str] = DEFAULT_AUTH_EXEMPT_PATHS
    failure_rate_limit_rps: float = DEFAULT_AUTH_FAILURE_RATE_LIMIT_RPS
    failure_rate_limit_burst: int = DEFAULT_AUTH_FAILURE_RATE_LIMIT_BURST
    failure_rate_limit_key_by: str = "x-forwarded-for"
    failure_rate_limit_max_tracked_keys: int = DEFAULT_SERVICE_THROTTLE_MAX_TRACKED_KEYS
    proxies: TrustedProxyConfig = TrustedProxyConfig()

    @property
    def failure_rate_limit_enabled(self) -> bool:
        """Return whether failed auth attempts are rate limited."""
        return self.failure_rate_limit_rps > 0 and self.failure_rate_limit_burst > 0


class AuthError(ValueError, LegacyRootedError):
    """Authentication failure safe to expose through the API envelope."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        challenge: str,
    ) -> None:
        self.code = code
        self.message = message
        self.challenge = challenge
        super().__init__(message)


def hash_api_key(api_key: str) -> str:
    """Return the supported SHA-256 hash representation for an API key."""
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


PRINCIPAL_DIGEST_MIN_KEY_BYTES = 32


def principal_digest(principal: AuthPrincipal, *, key: bytes) -> str:
    """Return a keyed, opaque digest of one authenticated principal.

    The digest binds the credential type and subject so audit records can
    correlate decisions for the same caller without storing the raw identity.
    The deployment key prevents dictionary reversal of low-entropy subjects.

    Args:
        principal: Authenticated principal attached by the auth or mTLS layer.
        key: Secret digest key of at least 32 bytes.

    Returns:
        A ``hmac-sha256:<hex>`` digest that never contains the subject.

    Raises:
        ValueError: If the key is too short or the principal is malformed.
    """
    if type(key) is not bytes or len(key) < PRINCIPAL_DIGEST_MIN_KEY_BYTES:
        raise ValueError("principal digest key must be at least 32 bytes")
    if not isinstance(principal.subject, str) or not isinstance(
        principal.credential_type, str
    ):
        raise ValueError("principal digest requires a typed principal")
    material = json.dumps(
        [principal.credential_type, principal.subject],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii")
    return "hmac-sha256:" + hmac.new(key, material, hashlib.sha256).hexdigest()


def parse_service_auth_config(
    settings: Optional[ServiceSettings] = None,
) -> ServiceAuthConfig:
    """Build authentication settings from validated service settings.

    Credentials come from the inline values or the mounted secret files that
    the settings loader resolved; the loader already rejected enabling
    authentication without an API-key, JWKS or client-certificate source.

    Args:
        settings: Validated service settings; loaded with
            :meth:`ServiceSettings.load` when omitted.

    Returns:
        The authentication settings.

    Raises:
        ServiceSettingsError: If the settings cannot be loaded.
        ValueError: If a credential or route-scope document is malformed. The
            message names the setting, never the value.
    """
    settings = ServiceSettings.load() if settings is None else settings
    auth = settings.auth
    route_scopes = _route_scopes(plain_value(auth.route_scopes))
    failure_key_by = auth.failure_rate_limit_key
    failure_max_tracked_keys = settings.runtime.throttle_max_tracked_keys
    proxies = parse_service_trusted_proxy_config(settings)

    if not auth.enabled:
        return ServiceAuthConfig(
            enabled=False,
            deny_by_default=auth.deny_by_default,
            route_scopes=route_scopes,
            failure_rate_limit_key_by=failure_key_by,
            failure_rate_limit_max_tracked_keys=failure_max_tracked_keys,
            proxies=proxies,
        )

    return ServiceAuthConfig(
        enabled=True,
        deny_by_default=auth.deny_by_default,
        api_keys=_api_key_credentials(
            plain_value(settings.secret(SERVICE_AUTH_API_KEYS_ENV_VAR))
        ),
        jwks=_configured_jwks(settings),
        jwt_issuer=_optional_string(auth.jwt_issuer),
        # Audiences split on commas and whitespace, as in 4.x.
        jwt_audiences=_normalize_scopes(" ".join(auth.jwt_audience)),
        jwt_leeway_seconds=auth.jwt_leeway_seconds,
        jwt_max_lifetime_seconds=(
            auth.jwt_max_lifetime_seconds
            if settings.is_set(SERVICE_AUTH_JWT_MAX_LIFETIME_ENV_VAR)
            or _security_profile(settings).is_production
            else None
        ),
        route_scopes=route_scopes,
        failure_rate_limit_rps=auth.failure_rate_limit_rps,
        failure_rate_limit_burst=auth.failure_rate_limit_burst,
        failure_rate_limit_key_by=failure_key_by,
        failure_rate_limit_max_tracked_keys=failure_max_tracked_keys,
        proxies=proxies,
    )


def _configured_jwks(settings: ServiceSettings) -> tuple[Mapping[str, Any], ...]:
    payload = plain_value(settings.secret(SERVICE_AUTH_JWKS_ENV_VAR))
    if payload is None:
        return ()
    from_file = settings.source(SERVICE_AUTH_JWKS_ENV_VAR) == SOURCE_SECRET_FILE
    env_var = SERVICE_AUTH_JWKS_FILE_ENV_VAR if from_file else SERVICE_AUTH_JWKS_ENV_VAR
    return tuple(_extract_jwks_keys(payload, env_var=env_var))


def _security_profile(settings: ServiceSettings) -> ResolvedSecurityProfile:
    # Resolve from the loaded snapshot, never from the live environment.
    environ: dict[str, str] = {}
    if settings.profile is not None:
        environ[PROFILE_ENV_VAR] = settings.profile
    if settings.has_value(SECURITY_PROFILE_ENV_VAR):
        environ[SECURITY_PROFILE_ENV_VAR] = settings.value(SECURITY_PROFILE_ENV_VAR)
    return resolve_security_profile(environ)


@dataclass(frozen=True)
class APIDocsConfig:
    """Live API documentation routes for the REST service.

    A ``None`` URL means FastAPI does not register that route, so it returns
    ``404``. ``public`` marks the development-only mode in which the docs
    routes are exempt from authentication.
    """

    openapi_url: Optional[str] = None
    docs_url: Optional[str] = None
    redoc_url: Optional[str] = None
    public: bool = False


def is_development_profile(profile: Optional[str]) -> bool:
    """Return whether ``profile`` is the explicit development profile.

    Args:
        profile: Active ``OPENMED_PROFILE`` value; unset means ``prod``.

    Returns:
        True only for the ``dev`` profile.
    """
    return profile == DEVELOPMENT_PROFILE


def parse_api_docs_config(
    settings: Optional[ServiceSettings] = None,
) -> APIDocsConfig:
    """Build live API documentation exposure from validated service settings.

    The development profile keeps Swagger UI, ReDoc, and ``/openapi.json``
    public. Every other profile, including an unset profile, disables them.
    Outside development, ``OPENMED_SERVICE_OPENAPI_ENABLED=true`` serves only
    ``/openapi.json`` behind authentication; the HTML docs UIs load assets from
    a public CDN and stay disabled.

    Args:
        settings: Validated service settings; loaded with
            :meth:`ServiceSettings.load` when omitted.

    Returns:
        The docs routes to register and whether they skip authentication.

    Raises:
        ServiceSettingsError: If the settings cannot be loaded, for example
            because ``OPENMED_SERVICE_OPENAPI_ENABLED`` is not a boolean.
    """
    settings = ServiceSettings.load() if settings is None else settings
    development = is_development_profile(
        "prod" if settings.profile is None else settings.profile
    )
    enabled = (
        settings.auth.openapi_enabled
        if settings.has_value(SERVICE_OPENAPI_ENABLED_ENV_VAR)
        else development
    )
    if not enabled:
        return APIDocsConfig()
    if development:
        return APIDocsConfig(
            openapi_url="/openapi.json",
            docs_url="/docs",
            redoc_url="/redoc",
            public=True,
        )
    return APIDocsConfig(openapi_url="/openapi.json")


def parse_bool(raw_value: Optional[str], *, env_var: str, default: bool) -> bool:
    """Parse a service boolean environment value."""
    if raw_value is None:
        return default
    normalized = raw_value.strip().lower()
    if not normalized:
        return default
    if normalized in _BOOLEAN_TRUE_VALUES:
        return True
    if normalized in _BOOLEAN_FALSE_VALUES:
        return False
    raise ValueError(f"{env_var} must be a boolean value like 'true' or 'false'")


def parse_non_negative_float(
    raw_value: Optional[str],
    *,
    env_var: str,
    default: float,
) -> float:
    """Parse a non-negative float environment value."""
    if raw_value is None or not raw_value.strip():
        return default
    try:
        parsed = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{env_var} must be a non-negative number") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{env_var} must be greater than or equal to 0")
    return parsed


def parse_non_negative_int(
    raw_value: Optional[str],
    *,
    env_var: str,
    default: int,
) -> int:
    """Parse a non-negative integer environment value."""
    if raw_value is None or not raw_value.strip():
        return default
    try:
        parsed = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{env_var} must be a non-negative integer") from exc
    if parsed < 0:
        raise ValueError(f"{env_var} must be greater than or equal to 0")
    return parsed


def parse_api_key_credentials(raw_value: Optional[str]) -> tuple[APIKeyCredential, ...]:
    """Parse hashed static API-key credentials from JSON."""
    if raw_value is None or not raw_value.strip():
        return ()
    return _api_key_credentials(
        _load_json(raw_value, env_var=SERVICE_AUTH_API_KEYS_ENV_VAR)
    )


def _api_key_credentials(payload: Any) -> tuple[APIKeyCredential, ...]:
    if payload is None:
        return ()
    if isinstance(payload, Mapping):
        credentials = payload.get("keys", ())
    else:
        credentials = payload
    if not isinstance(credentials, Sequence) or isinstance(credentials, (str, bytes)):
        raise ValueError(f"{SERVICE_AUTH_API_KEYS_ENV_VAR} must be a JSON list")

    parsed: list[APIKeyCredential] = []
    for index, item in enumerate(credentials):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"{SERVICE_AUTH_API_KEYS_ENV_VAR}[{index}] must be a JSON object"
            )
        key_hash = _normalize_api_key_hash(
            item.get("key_hash") or item.get("sha256") or item.get("hash")
        )
        key_id = str(item.get("id") or item.get("key_id") or f"key-{index + 1}")
        principal = str(item.get("principal") or item.get("subject") or key_id)
        parsed.append(
            APIKeyCredential(
                key_id=key_id,
                key_hash=key_hash,
                principal=principal,
                scopes=_normalize_scopes(item.get("scopes") or item.get("scope")),
            )
        )
    return tuple(parsed)


def parse_jwks(
    inline_jwks: Optional[str],
    jwks_file: Optional[str] = None,
) -> tuple[Mapping[str, Any], ...]:
    """Parse JWT verification keys from inline JSON or a JWKS file.

    Args:
        inline_jwks: Value of ``OPENMED_SERVICE_AUTH_JWKS``.
        jwks_file: Value of ``OPENMED_SERVICE_AUTH_JWKS_FILE``. It is read with
            the shared secret-file rules and is mutually exclusive with
            ``inline_jwks``.

    Returns:
        The configured verification keys.

    Raises:
        SecretSourceError: Both sources are set or the file cannot be used.
        ValueError: The JWKS JSON is invalid.
    """
    from_file = jwks_file is not None and bool(jwks_file.strip())
    raw_value = resolve_secret(
        SERVICE_AUTH_JWKS_ENV_VAR,
        inline=inline_jwks,
        file_path=jwks_file,
        max_bytes=MAX_AUTH_SECRET_FILE_BYTES,
        enforce_permissions=is_production_profile(),
    )
    if raw_value is None or not raw_value.strip():
        return ()
    env_var = SERVICE_AUTH_JWKS_FILE_ENV_VAR if from_file else SERVICE_AUTH_JWKS_ENV_VAR
    payload = _load_json(raw_value, env_var=env_var)
    return tuple(_extract_jwks_keys(payload, env_var=env_var))


def parse_audiences(raw_value: Optional[str]) -> tuple[str, ...]:
    """Parse comma-separated JWT audiences."""
    return _normalize_scopes(raw_value)


def parse_route_scopes(
    raw_value: Optional[str],
) -> Mapping[tuple[str, str], tuple[str, ...]]:
    """Parse route scope overrides from JSON."""
    if raw_value is None or not raw_value.strip():
        return dict(DEFAULT_ROUTE_SCOPES)
    return _route_scopes(
        _load_json(raw_value, env_var=SERVICE_AUTH_ROUTE_SCOPES_ENV_VAR)
    )


def _route_scopes(payload: Any) -> Mapping[tuple[str, str], tuple[str, ...]]:
    route_scopes = dict(DEFAULT_ROUTE_SCOPES)
    if payload is None:
        return route_scopes
    if not isinstance(payload, Mapping):
        raise ValueError(f"{SERVICE_AUTH_ROUTE_SCOPES_ENV_VAR} must be a JSON object")

    for route, scopes in payload.items():
        method, path = _parse_route_key(str(route))
        if (method, path) not in ROUTE_POLICIES:
            raise ValueError("Unknown service route scope override")
        route_scopes[(method, path)] = _normalize_scopes(scopes)
    return route_scopes


def parse_failure_rate_limit_key(raw_value: Optional[str]) -> str:
    """Parse the client identity source for auth failure rate limits.

    The default, ``x-forwarded-for``, resolves the client exactly like the
    request throttle: through ``OPENMED_SERVICE_TRUSTED_PROXIES`` when they
    are configured, otherwise by the direct peer. The value is one of
    ``global``, ``x-forwarded-for`` or ``peer``; the 4.x aliases are rejected.

    Raises:
        ServiceSettingsError: If the value is not one of those names.
    """
    return parse_setting_value(SERVICE_AUTH_FAILURE_KEY_ENV_VAR, raw_value)


def authenticate_api_key(
    api_key: str,
    credentials: Sequence[APIKeyCredential],
) -> AuthPrincipal:
    """Authenticate one raw API key against configured hashes."""
    key_hash = hash_api_key(api_key)
    for credential in credentials:
        if hmac.compare_digest(key_hash, credential.key_hash):
            return AuthPrincipal(
                subject=credential.principal,
                credential_type="api_key",
                scopes=credential.scopes,
                key_id=credential.key_id,
            )
    raise invalid_credentials()


def authenticate_jwt(
    token: str,
    config: ServiceAuthConfig,
    *,
    now: Optional[float] = None,
) -> AuthPrincipal:
    """Authenticate a JWT bearer token against configured JWKS keys."""
    if not config.jwks:
        raise invalid_credentials()

    header, payload, signature, signing_input = _decode_jwt(token)
    alg = header.get("alg")
    if alg not in _SUPPORTED_JWT_ALGORITHMS:
        raise invalid_credentials()

    jwk = _select_jwk(config.jwks, header, alg=str(alg))
    if alg == "HS256":
        _verify_hs256(jwk, signing_input, signature)
    elif alg == "RS256":
        _verify_rs256(jwk, signing_input, signature)
    else:
        raise invalid_credentials()

    validate_jwt_claims(payload, config, now=time.time() if now is None else now)
    subject = payload.get("sub") or payload.get("client_id") or "jwt"
    return AuthPrincipal(
        subject=str(subject),
        credential_type="jwt",
        scopes=_jwt_scopes(payload),
        key_id=_optional_string(header.get("kid")),
        claims=payload,
    )


class ServiceAuth:
    """FastAPI middleware dispatcher for service authentication."""

    def __init__(
        self,
        config: ServiceAuthConfig,
        *,
        error_response: ErrorResponseFactory,
    ) -> None:
        self.config = config
        self._error_response = error_response
        self._failure_limiter = TokenBucketRateLimiter(
            requests_per_second=config.failure_rate_limit_rps,
            burst_size=config.failure_rate_limit_burst,
            max_keys=config.failure_rate_limit_max_tracked_keys,
        )

    @property
    def enabled(self) -> bool:
        """Return whether authentication is active."""
        return self.config.enabled

    async def dispatch(self, request: Request, call_next: CallNext) -> Response:
        """Authenticate and authorize one HTTP request."""
        if not self.enabled:
            return await call_next(request)

        required_scopes = self._required_scopes(request)
        if required_scopes is None:
            return await call_next(request)

        try:
            principal = self._authenticate_request(request)
        except AuthError as exc:
            return await self._authentication_failure(request, exc)

        request.state.auth_principal = principal
        request.scope["openmed.auth"] = principal
        if not scopes_satisfy(principal.scopes, required_scopes):
            return self._forbidden(required_scopes)
        return await call_next(request)

    def _required_scopes(self, request: Request) -> Optional[tuple[str, ...]]:
        path = request.url.path
        if path in self.config.exempt_paths:
            return None
        route_key = route_key_for_request(request)
        if route_key in self.config.route_scopes:
            return self.config.route_scopes[route_key]
        if self.config.deny_by_default:
            return ()
        return None

    def _authenticate_request(self, request: Request) -> AuthPrincipal:
        api_key = request.headers.get("x-api-key")
        if api_key:
            return authenticate_api_key(api_key, self.config.api_keys)

        authorization = request.headers.get("authorization")
        if not authorization:
            mtls_principal = request.scope.get("openmed.auth")
            if isinstance(mtls_principal, AuthPrincipal):
                return mtls_principal
            raise missing_credentials()

        scheme, _, value = authorization.strip().partition(" ")
        if not value:
            raise missing_credentials()
        scheme = scheme.lower()
        if scheme == "bearer":
            return authenticate_jwt(value.strip(), self.config)
        if scheme in {"apikey", "api-key"}:
            return authenticate_api_key(value.strip(), self.config.api_keys)
        raise invalid_credentials()

    async def _authentication_failure(
        self,
        request: Request,
        exc: AuthError,
    ) -> Response:
        if self.config.failure_rate_limit_enabled:
            key = client_identity(
                request,
                self.config.failure_rate_limit_key_by,
                self.config.proxies,
            )
            decision = await self._failure_limiter.consume(key)
            if not decision.allowed:
                response = self._error_response(
                    429,
                    "auth_rate_limited",
                    "Too many failed authentication attempts",
                    details={"retry_after_seconds": decision.retry_after_seconds},
                )
                response.headers["Retry-After"] = format_retry_after(
                    decision.retry_after_seconds
                )
                return response

        response = self._error_response(
            401,
            exc.code,
            exc.message,
            details=None,
        )
        response.headers["WWW-Authenticate"] = exc.challenge
        return response

    def _forbidden(self, required_scopes: Sequence[str]) -> Response:
        challenge = 'Bearer error="insufficient_scope"'
        if required_scopes:
            challenge += f', scope="{" ".join(required_scopes)}"'
        response = self._error_response(
            403,
            "forbidden",
            "Authenticated principal does not have the required scope",
            details={"required_scopes": list(required_scopes)},
        )
        response.headers["WWW-Authenticate"] = challenge
        return response


def missing_credentials() -> AuthError:
    """Return a missing-credentials auth error."""
    return AuthError(
        code="authentication_required",
        message="Authentication credentials were not provided",
        challenge="Bearer, ApiKey",
    )


def invalid_credentials() -> AuthError:
    """Return an invalid-credentials auth error."""
    return AuthError(
        code="invalid_credentials",
        message="Authentication credentials are invalid",
        challenge='Bearer error="invalid_token", ApiKey',
    )


def scopes_satisfy(granted: Sequence[str], required: Sequence[str]) -> bool:
    """Return whether granted scopes satisfy every required scope."""
    if not required:
        return True
    granted_set = set(granted)
    if "*" in granted_set:
        return True
    for scope in required:
        if scope in granted_set:
            continue
        namespace = scope.split(":", 1)[0]
        if f"{namespace}:*" in granted_set:
            continue
        return False
    return True


def _normalize_api_key_hash(raw_value: Any) -> str:
    if raw_value is None:
        raise ValueError("API key credential requires key_hash")
    value = str(raw_value).strip().lower()
    if value.startswith("sha256:"):
        digest = value.removeprefix("sha256:")
    else:
        digest = value
        value = f"sha256:{digest}"
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("API key hash must be a SHA-256 hex digest")
    return value


def _normalize_scopes(raw_value: Any) -> tuple[str, ...]:
    if raw_value is None:
        return ()
    if isinstance(raw_value, str):
        items = raw_value.replace(",", " ").split()
    elif isinstance(raw_value, Sequence):
        items = [str(item) for item in raw_value]
    else:
        raise ValueError("Scopes must be a string or list")

    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        scope = item.strip()
        if not scope or scope in seen:
            continue
        normalized.append(scope)
        seen.add(scope)
    return tuple(normalized)


def _optional_string(raw_value: Any) -> Optional[str]:
    if raw_value is None:
        return None
    value = str(raw_value).strip()
    return value or None


def _load_json(raw_value: str, *, env_var: str) -> Any:
    try:
        return json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{env_var} must contain valid JSON") from exc


def _extract_jwks_keys(payload: Any, *, env_var: str) -> list[Mapping[str, Any]]:
    if isinstance(payload, Mapping):
        keys = payload.get("keys", ())
    else:
        keys = payload
    if not isinstance(keys, Sequence) or isinstance(keys, (str, bytes)):
        raise ValueError(f"{env_var} must be a JWKS object or JSON key list")

    parsed: list[Mapping[str, Any]] = []
    for index, key in enumerate(keys):
        if not isinstance(key, Mapping):
            raise ValueError(f"{env_var} key {index} must be a JSON object")
        parsed.append(dict(key))
    return parsed


def _parse_route_key(route: str) -> tuple[str, str]:
    method, separator, path = route.strip().partition(" ")
    if not separator:
        raise ValueError(
            f"{SERVICE_AUTH_ROUTE_SCOPES_ENV_VAR} route keys must look like "
            "'POST /analyze'"
        )
    method = method.upper()
    path = path.strip()
    if not method or not path.startswith("/"):
        raise ValueError(
            f"{SERVICE_AUTH_ROUTE_SCOPES_ENV_VAR} route keys must include "
            "an HTTP method and absolute path"
        )
    return method, path


def _decode_jwt(
    token: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any], bytes, bytes]:
    parts = token.split(".")
    if len(parts) != 3:
        raise invalid_credentials()

    header_segment, payload_segment, signature_segment = parts
    header = _decode_json_segment(header_segment)
    payload = _decode_json_segment(payload_segment)
    signature = _b64url_decode(signature_segment)
    signing_input = f"{header_segment}.{payload_segment}".encode("ascii")
    return header, payload, signature, signing_input


def _decode_json_segment(segment: str) -> Mapping[str, Any]:
    payload = None
    try:
        payload = json.loads(
            _b64url_decode(segment).decode("utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, ValueError):
        pass
    if not isinstance(payload, Mapping):
        raise invalid_credentials()
    return payload


def _reject_json_constant(_: str) -> None:
    raise invalid_credentials()


def _b64url_decode(value: str) -> bytes:
    try:
        padding = "=" * (-len(value) % 4)
        return base64.urlsafe_b64decode((value + padding).encode("ascii"))
    except (binascii.Error, UnicodeEncodeError):
        raise invalid_credentials() from None


def _select_jwk(
    keys: Sequence[Mapping[str, Any]],
    header: Mapping[str, Any],
    *,
    alg: str,
) -> Mapping[str, Any]:
    kid = _optional_string(header.get("kid"))
    candidates = []
    for key in keys:
        if kid is not None and _optional_string(key.get("kid")) != kid:
            continue
        if _jwk_matches_algorithm(key, alg):
            candidates.append(key)

    if len(candidates) != 1:
        raise invalid_credentials()
    return candidates[0]


def _jwk_matches_algorithm(key: Mapping[str, Any], alg: str) -> bool:
    key_alg = _optional_string(key.get("alg"))
    if key_alg is not None and key_alg != alg:
        return False
    kty = _optional_string(key.get("kty"))
    if alg == "HS256":
        return kty == "oct"
    if alg == "RS256":
        return kty == "RSA"
    return False


def _verify_hs256(
    jwk: Mapping[str, Any], signing_input: bytes, signature: bytes
) -> None:
    encoded_secret = _optional_string(jwk.get("k"))
    if encoded_secret is None:
        raise invalid_credentials()
    secret = _b64url_decode(encoded_secret)
    expected = hmac.new(secret, signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        raise invalid_credentials()


def _verify_rs256(
    jwk: Mapping[str, Any], signing_input: bytes, signature: bytes
) -> None:
    modulus = _jwk_int(jwk, "n")
    exponent = _jwk_int(jwk, "e")
    key_size = (modulus.bit_length() + 7) // 8
    if key_size <= 0 or len(signature) != key_size:
        raise invalid_credentials()

    signature_int = int.from_bytes(signature, "big")
    encoded = pow(signature_int, exponent, modulus).to_bytes(key_size, "big")
    digest = hashlib.sha256(signing_input).digest()
    if not _verify_pkcs1v15_sha256(encoded, digest):
        raise invalid_credentials()


def _jwk_int(jwk: Mapping[str, Any], name: str) -> int:
    encoded = _optional_string(jwk.get(name))
    if encoded is None:
        raise invalid_credentials()
    value = int.from_bytes(_b64url_decode(encoded), "big")
    if value <= 0:
        raise invalid_credentials()
    return value


def _verify_pkcs1v15_sha256(encoded: bytes, digest: bytes) -> bool:
    if not encoded.startswith(b"\x00\x01"):
        return False
    separator_index = encoded.find(b"\x00", 2)
    if separator_index < 10:
        return False
    padding = encoded[2:separator_index]
    if not padding or any(byte != 0xFF for byte in padding):
        return False
    expected = _SHA256_DIGEST_INFO_PREFIX + digest
    return hmac.compare_digest(encoded[separator_index + 1 :], expected)


def validate_jwt_claims(
    payload: Mapping[str, Any],
    config: ServiceAuthConfig,
    *,
    now: float,
) -> None:
    """Validate finite JWT NumericDates and configured issuer/audience bounds."""
    numeric_now = None
    if type(now) in {int, float}:
        try:
            numeric_now = float(now)
        except (OverflowError, ValueError):
            pass
    if numeric_now is None or not math.isfinite(numeric_now):
        raise invalid_credentials()
    now = numeric_now
    exp = _numeric_claim(payload, "exp", required=True)
    if exp is None:
        raise invalid_credentials()
    if now >= exp + config.jwt_leeway_seconds:
        raise invalid_credentials()

    nbf = _numeric_claim(payload, "nbf", required=False)
    if nbf is not None and now + config.jwt_leeway_seconds < nbf:
        raise invalid_credentials()

    iat = _numeric_claim(payload, "iat", required=False)
    if iat is not None and now + config.jwt_leeway_seconds < iat:
        raise invalid_credentials()
    if config.jwt_max_lifetime_seconds is not None and (
        iat is None or exp < iat or exp - iat > config.jwt_max_lifetime_seconds
    ):
        raise invalid_credentials()

    if config.jwt_issuer is not None and payload.get("iss") != config.jwt_issuer:
        raise invalid_credentials()

    if config.jwt_audiences:
        token_audiences = _claim_audiences(payload.get("aud"))
        if not token_audiences.intersection(config.jwt_audiences):
            raise invalid_credentials()


def _numeric_claim(
    payload: Mapping[str, Any],
    name: str,
    *,
    required: bool,
) -> Optional[float]:
    if name not in payload:
        if required:
            raise invalid_credentials()
        return None
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise invalid_credentials()
    numeric = None
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError):
        pass
    if numeric is None or not math.isfinite(numeric):
        raise invalid_credentials()
    return numeric


def _claim_audiences(raw_value: Any) -> set[str]:
    if raw_value is None:
        return set()
    if isinstance(raw_value, str):
        return {raw_value}
    if isinstance(raw_value, Sequence):
        return {str(item) for item in raw_value}
    return set()


def _jwt_scopes(payload: Mapping[str, Any]) -> tuple[str, ...]:
    for claim_name in ("scope", "scp", "scopes"):
        value = payload.get(claim_name)
        if value:
            return _normalize_scopes(value)
    return ()
