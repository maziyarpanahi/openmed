"""Build and serve the privacy proxy from a validated configuration file.

:func:`prepare_privacy_proxy` turns a :class:`PrivacyProxyConfig` into a
FastAPI app and a value-free report without opening a socket.
:func:`serve_privacy_proxy` then hands the app to a runner, Uvicorn by
default. ``openmed proxy check`` and ``openmed proxy serve`` are thin wrappers
around these two functions.

A listener that is not loopback-only is refused before any app is built
unless inbound authentication is enabled. Enabled API shapes that this build
does not serve are refused, and the routes of shapes left out of
``api.shapes`` are removed. No upstream transport is configured from the file
yet, so completion requests fail closed with ``503`` until one is injected.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Optional

from openmed.core.errors import MissingExtraError

from ..security_profile import is_loopback_host
from .app import (
    CHAT_COMPLETIONS_COMPATIBILITY_PATH,
    CHAT_COMPLETIONS_PATH,
    ChatTransport,
    EntityExtractor,
    create_app,
)
from .settings import (
    API_SHAPE_ANTHROPIC_MESSAGES,
    API_SHAPE_OPENAI_CHAT_COMPLETIONS,
    PrivacyProxyConfig,
    PrivacyProxyConfigError,
    PrivacyProxyConfigFinding,
)

API_SHAPE_ROUTES: Final[Mapping[str, tuple[str, ...]]] = {
    API_SHAPE_OPENAI_CHAT_COMPLETIONS: (
        CHAT_COMPLETIONS_PATH,
        CHAT_COMPLETIONS_COMPATIBILITY_PATH,
    ),
    API_SHAPE_ANTHROPIC_MESSAGES: ("/v1/messages", "/messages"),
}
"""Routes each API shape owns. A shape is served when any route exists."""

PRIVACY_PROXY_WARNING_CODES: Final = frozenset({"route_table_not_enforced"})
"""Codes of non-fatal findings: the key is valid but this build ignores it."""

ProxyRunner = Callable[..., Any]
"""Callable that serves ``app`` and accepts ``host`` and ``port`` keywords."""


@dataclass(frozen=True)
class PreparedPrivacyProxy:
    """An app built from a configuration file, ready to serve.

    Attributes:
        app: The configured FastAPI application.
        config: The validated configuration.
        routes: Completion routes the app serves.
        api_key_count: Number of configured API-key credentials.
        jwks_key_count: Number of configured JWT verification keys.
        warnings: Valid keys this build does not act on.
    """

    app: Any = field(repr=False)
    config: PrivacyProxyConfig
    routes: tuple[str, ...]
    api_key_count: int = 0
    jwks_key_count: int = 0
    warnings: tuple[PrivacyProxyConfigFinding, ...] = ()

    @property
    def transport_configured(self) -> bool:
        """Return whether an upstream transport was injected."""
        return self.app.state.privacy_proxy_transport is not None

    def report(self) -> dict[str, Any]:
        """Return the value-free effective configuration and readiness.

        Returns:
            A JSON-ready mapping with the effective configuration, listener
            exposure, credential counts, served routes, conversation vault
            counts and warnings. It never holds a credential, a path,
            a conversation id or request content.
        """
        listen = self.config.listen
        return {
            "valid": True,
            "config": self.config.to_dict(),
            "listener": {
                "address": _listen_address(listen.host, listen.port),
                "loopback": is_loopback_host(listen.host),
            },
            "auth": {
                "enabled": self.config.auth_enabled,
                "api_key_count": self.api_key_count,
                "jwks_key_count": self.jwks_key_count,
            },
            "routes": list(self.routes),
            "conversation_vault": self._vault_report(),
            "transport_configured": self.transport_configured,
            "findings": [],
            "warnings": [warning.to_dict() for warning in self.warnings],
        }

    def _vault_report(self) -> dict[str, Any]:
        vault = self.app.state.privacy_proxy.conversation_vault
        if vault is None:
            return {"enabled": False}
        return {
            "enabled": True,
            "store": "file" if vault.persistent else "memory",
            **vault.stats(),
        }


def exposure_findings(
    config: PrivacyProxyConfig,
) -> tuple[PrivacyProxyConfigFinding, ...]:
    """Return a finding when the listener is exposed without authentication.

    Args:
        config: Validated configuration.

    Returns:
        ``non_loopback_bind_requires_auth`` at ``/listen/host`` when the host
        is not loopback-only and authentication is off; otherwise empty.
    """
    if is_loopback_host(config.listen.host) or config.auth_enabled:
        return ()
    return (
        PrivacyProxyConfigFinding("/listen/host", "non_loopback_bind_requires_auth"),
    )


def prepare_privacy_proxy(
    config: PrivacyProxyConfig,
    *,
    transport: Optional[ChatTransport] = None,
    extractor: Optional[EntityExtractor] = None,
    tripwire_extractor: Optional[EntityExtractor] = None,
) -> PreparedPrivacyProxy:
    """Build the app a configuration describes, without opening a socket.

    The exposure rule is checked first, so an exposed listener without
    authentication is refused before credential files are read.

    Args:
        config: Validated configuration.
        transport: Upstream transport. ``None`` keeps completion routes
            failing closed with ``503``.
        extractor: PHI extractor; defaults to the local OpenMed model.
        tripwire_extractor: Residual-PHI check; defaults to the safety sweep.

    Returns:
        The prepared app and its value-free report.

    Raises:
        PrivacyProxyConfigError: The listener is exposed without
            authentication, a credential file cannot be used, an enabled API
            shape is not served by this build, or the app rejects the
            resolved settings.
    """
    exposure = exposure_findings(config)
    if exposure:
        raise PrivacyProxyConfigError(exposure)
    kwargs = config.create_app_kwargs()
    auth_config = kwargs["auth_config"]
    try:
        app = create_app(
            transport=transport,
            extractor=extractor,
            tripwire_extractor=tripwire_extractor,
            **kwargs,
        )
    except PrivacyProxyConfigError:
        raise
    except (TypeError, ValueError):
        app = None
    if app is None:
        raise PrivacyProxyConfigError(
            [PrivacyProxyConfigFinding("", "app_configuration_invalid")]
        )
    routes = _apply_api_shapes(app, config.api_shapes)
    return PreparedPrivacyProxy(
        app=app,
        config=config,
        routes=routes,
        api_key_count=len(auth_config.api_keys) if auth_config.enabled else 0,
        jwks_key_count=len(auth_config.jwks) if auth_config.enabled else 0,
        warnings=_unsupported_key_warnings(config),
    )


def serve_privacy_proxy(
    config: PrivacyProxyConfig,
    *,
    runner: Optional[ProxyRunner] = None,
    transport: Optional[ChatTransport] = None,
) -> PreparedPrivacyProxy:
    """Prepare the proxy and serve it on the configured listener.

    Args:
        config: Validated configuration.
        runner: Serves the app; called as ``runner(app, host=..., port=...)``.
            Defaults to :func:`run_uvicorn`.
        transport: Upstream transport. ``None`` keeps completion routes
            failing closed with ``503``.

    Returns:
        The prepared proxy, after the runner returns.

    Raises:
        PrivacyProxyConfigError: See :func:`prepare_privacy_proxy`. Raised
            before the runner is called.
        MissingExtraError: The default runner needs ``openmed[service]``.
    """
    prepared = prepare_privacy_proxy(config, transport=transport)
    active_runner = runner if runner is not None else run_uvicorn
    active_runner(prepared.app, host=config.listen.host, port=config.listen.port)
    return prepared


def run_uvicorn(app: Any, *, host: str, port: int) -> None:
    """Serve ``app`` with Uvicorn and the reference launcher's safeguards.

    Access lines go through the structured, value-free formatter, the
    ``server`` header is off, and connection bounds come from
    ``OPENMED_SERVICE_LIMIT_CONCURRENCY``, ``OPENMED_SERVICE_TIMEOUT_KEEP_ALIVE``
    and ``OPENMED_SERVICE_TIMEOUT_GRACEFUL_SHUTDOWN``.

    Args:
        app: The application to serve.
        host: Bind address.
        port: TCP port.

    Raises:
        MissingExtraError: Uvicorn is not installed.
    """
    try:
        import uvicorn
    except ImportError as exc:
        raise MissingExtraError(
            "Serving the privacy proxy needs Uvicorn. Install OpenMed with the "
            'service extra: pip install "openmed[service]".',
            package="uvicorn",
            feature="openmed proxy serve",
            extra="service",
        ) from exc

    from ..logging import _launcher_log_config
    from ..request_limits import server_connection_limits_from_settings

    uvicorn.run(
        app,
        host=host,
        port=port,
        access_log=False,
        log_config=_launcher_log_config(),
        server_header=False,
        **server_connection_limits_from_settings().uvicorn_options(),
    )


def _apply_api_shapes(app: Any, shapes: tuple[str, ...]) -> tuple[str, ...]:
    """Drop routes of disabled shapes and refuse enabled shapes not served."""
    present = {getattr(route, "path", None) for route in app.router.routes}
    missing = [
        PrivacyProxyConfigFinding(f"/api/shapes/{index}", "api_shape_unavailable")
        for index, shape in enumerate(shapes)
        if not present.intersection(API_SHAPE_ROUTES[shape])
    ]
    if missing:
        raise PrivacyProxyConfigError(missing)
    disabled = {
        path
        for shape, paths in API_SHAPE_ROUTES.items()
        if shape not in shapes
        for path in paths
    }
    app.router.routes[:] = [
        route
        for route in app.router.routes
        if getattr(route, "path", None) not in disabled
    ]
    return tuple(
        path for shape in shapes for path in API_SHAPE_ROUTES[shape] if path in present
    )


def _unsupported_key_warnings(
    config: PrivacyProxyConfig,
) -> tuple[PrivacyProxyConfigFinding, ...]:
    warnings: list[PrivacyProxyConfigFinding] = []
    if config.route_table is not None:
        warnings.append(
            PrivacyProxyConfigFinding("/routes/table", "route_table_not_enforced")
        )
    return tuple(warnings)


def _listen_address(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


__all__ = [
    "API_SHAPE_ROUTES",
    "PRIVACY_PROXY_WARNING_CODES",
    "PreparedPrivacyProxy",
    "ProxyRunner",
    "exposure_findings",
    "prepare_privacy_proxy",
    "run_uvicorn",
    "serve_privacy_proxy",
]
