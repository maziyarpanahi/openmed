"""Security middleware configuration for the OpenMed REST service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from starlette.datastructures import Headers
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from .settings import ServiceSettings

SERVICE_CORS_ORIGINS_ENV_VAR = "OPENMED_SERVICE_CORS_ORIGINS"
SERVICE_TRUSTED_HOSTS_ENV_VAR = "OPENMED_SERVICE_TRUSTED_HOSTS"
DEFAULT_TRUSTED_HOSTS = ("localhost", "127.0.0.1", "[::1]")
SERVICE_CORS_METHODS = ("GET", "POST")
SERVICE_CORS_HEADERS = (
    "Accept",
    "Accept-Language",
    "Content-Language",
    "Content-Type",
    "X-Request-ID",
    "X-OpenMed-Priority",
)
SERVICE_CORS_AUTH_HEADERS = ("Authorization", "X-API-Key")
SERVICE_CORS_EXPOSE_HEADERS = ("X-Request-ID", "Retry-After")


@dataclass(frozen=True)
class ServiceSecurityConfig:
    """CORS and trusted-host allowlists for the REST service."""

    cors_origins: Tuple[str, ...] = ()
    trusted_hosts: Tuple[str, ...] = DEFAULT_TRUSTED_HOSTS


def _parse_csv_allowlist(raw_value: Optional[str]) -> Tuple[str, ...]:
    if raw_value is None:
        return ()

    values = []
    seen = set()
    for item in raw_value.split(","):
        value = item.strip()
        if not value or value in seen:
            continue
        values.append(value)
        seen.add(value)
    return tuple(values)


def parse_cors_origins(raw_value: Optional[str]) -> Tuple[str, ...]:
    """Parse exact CORS origins from a comma-separated environment value."""
    origins = _parse_csv_allowlist(raw_value)
    if any("*" in origin for origin in origins):
        raise ValueError(
            f"{SERVICE_CORS_ORIGINS_ENV_VAR} must contain exact origins, not wildcards"
        )
    return origins


def parse_trusted_hosts(
    raw_value: Optional[str],
    *,
    env_var: str = SERVICE_TRUSTED_HOSTS_ENV_VAR,
) -> Tuple[str, ...]:
    """Parse trusted hosts or return the loopback-only default allowlist.

    Args:
        raw_value: Comma-separated host names, or ``None`` for the default.
        env_var: Setting name used in the configuration error message.

    Returns:
        The de-duplicated allowlist, or the loopback default when empty.

    Raises:
        ValueError: If the allowlist contains the global ``*`` host.
    """
    hosts = _parse_csv_allowlist(raw_value)
    if not hosts:
        return DEFAULT_TRUSTED_HOSTS
    if "*" in hosts:
        raise ValueError(f"{env_var} must not contain the global '*' host")
    return hosts


def service_cors_allow_headers(*, auth_enabled: bool) -> Tuple[str, ...]:
    """Return the request headers a CORS preflight may approve.

    Args:
        auth_enabled: Whether service authentication is active. Credential
            headers are only approved when the service will read them.

    Returns:
        Explicit header names; wildcards are never returned.
    """
    if auth_enabled:
        return SERVICE_CORS_HEADERS + SERVICE_CORS_AUTH_HEADERS
    return SERVICE_CORS_HEADERS


def parse_service_security_config(
    settings: Optional[ServiceSettings] = None,
) -> ServiceSecurityConfig:
    """Build the CORS and trusted-host allowlists from validated settings.

    Args:
        settings: Loaded service settings; defaults to
            ``ServiceSettings.load()``.

    Returns:
        Exact CORS origins from ``OPENMED_SERVICE_CORS_ORIGINS`` and trusted
        hosts from ``OPENMED_SERVICE_TRUSTED_HOSTS``, or the loopback default.

    Raises:
        ServiceSettingsError: If ``settings`` is omitted and a service setting
            is invalid.
        ValueError: If an allowlist holds a wildcard origin or the global
            ``*`` host.
    """
    if settings is None:
        settings = ServiceSettings.load()
    origins = settings.value(SERVICE_CORS_ORIGINS_ENV_VAR)
    hosts = settings.value(SERVICE_TRUSTED_HOSTS_ENV_VAR)
    return ServiceSecurityConfig(
        cors_origins=parse_cors_origins(",".join(origins)),
        trusted_hosts=parse_trusted_hosts(",".join(hosts)),
    )


class ErrorEnvelopeTrustedHostMiddleware(TrustedHostMiddleware):
    """Trusted-host middleware that returns the service JSON error envelope."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.allow_any or scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        host = _host_without_port(headers.get("host", ""))
        is_valid_host = any(
            host == pattern or (pattern.startswith("*.") and host.endswith(pattern[1:]))
            for pattern in self.allowed_hosts
        )
        if is_valid_host:
            await self.app(scope, receive, send)
            return

        message = "Invalid host header"
        response = JSONResponse(
            status_code=400,
            content={
                "error": {
                    "code": "bad_request",
                    "message": message,
                    "details": {"reason": message},
                }
            },
        )
        await response(scope, receive, send)


def _host_without_port(host_header: str) -> str:
    if host_header.startswith("["):
        closing_bracket = host_header.find("]")
        if closing_bracket != -1:
            return host_header[: closing_bracket + 1]
    return host_header.split(":", 1)[0]
