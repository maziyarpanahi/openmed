"""Inbound security settings and the configuration file of the privacy proxy.

The proxy reuses the service trusted-host, request-body and authentication
contracts instead of keeping a parallel security stack.  Listener-specific
values use ``OPENMED_PRIVACY_PROXY_*`` settings; credentials reuse the shared
``OPENMED_SERVICE_AUTH_*`` settings and stay disabled unless configured.
Configuration errors name the setting only and never echo its value.

:func:`load_privacy_proxy_config` reads a TOML file described by the packaged
``privacy_proxy_config.schema.json``.  A value in the file overrides the
matching environment setting, which overrides the default, and every value
flows through the same validators as the environment settings.  Secrets are
accepted only as file references.  Errors carry a JSON pointer and a fixed
code, never the offending value.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import Any, Final, Optional

from openmed.core.errors import LegacyRootedError
from openmed.guard.operational_limits import OperationalLimits

from ..auth import (
    DEFAULT_ROUTE_SCOPES,
    MAX_AUTH_SECRET_FILE_BYTES,
    SERVICE_AUTH_ENABLED_ENV_VAR,
    APIKeyCredential,
    ServiceAuthConfig,
    parse_api_key_credentials,
    parse_bool,
    parse_jwks,
    parse_service_auth_config,
)
from ..limits import DEFAULT_MAX_TEXT_LENGTH
from ..metrics import parse_metrics_enabled
from ..privacy_gateway import (
    DEFAULT_PRIVACY_GATEWAY_MIN_CONFIDENCE,
    DEFAULT_PRIVACY_GATEWAY_POLICY,
    PrivacyGatewayPolicy,
)
from ..request_limits import _request_limits_from_env
from ..secret_files import (
    SECRET_FILE_UNREADABLE,
    SECRET_SOURCE_ERROR_CODES,
    SecretSourceError,
    is_production_profile,
    read_secret_file,
)
from ..security_headers import parse_trusted_hosts
from ..security_profile import resolve_security_profile
from .vault import CONVERSATION_PATH, ConversationVault, ConversationVaultError

PRIVACY_PROXY_TRUSTED_HOSTS_ENV_VAR: Final = "OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS"
PRIVACY_PROXY_MAX_REQUEST_BYTES_ENV_VAR: Final = (
    "OPENMED_PRIVACY_PROXY_MAX_REQUEST_BYTES"
)
PRIVACY_PROXY_MAX_MESSAGES_ENV_VAR: Final = "OPENMED_PRIVACY_PROXY_MAX_MESSAGES"
PRIVACY_PROXY_MAX_TEXT_CHARS_ENV_VAR: Final = "OPENMED_PRIVACY_PROXY_MAX_TEXT_CHARS"
PRIVACY_PROXY_MAX_STREAM_SECONDS_ENV_VAR: Final = (
    "OPENMED_PRIVACY_PROXY_MAX_STREAM_SECONDS"
)
PRIVACY_PROXY_METRICS_ENABLED_ENV_VAR: Final = "OPENMED_PRIVACY_PROXY_METRICS_ENABLED"

DEFAULT_MAX_MESSAGES: Final = 256
DEFAULT_MAX_TEXT_CHARS: Final = DEFAULT_MAX_TEXT_LENGTH
DEFAULT_MAX_STREAM_SECONDS: Final = 300.0
_MAX_MESSAGES_CEILING: Final = 100_000
_MAX_TEXT_CHARS_CEILING: Final = 64 * 1024 * 1024
_MAX_STREAM_SECONDS_CEILING: Final = 86_400.0

# Proxy routes redact, call the transport and restore, which matches the
# REST privacy-gateway route, so they share its scope.
# Clearing a conversation drops restoration state, so it shares that scope.
PRIVACY_PROXY_ROUTE_SCOPES: Final[Mapping[tuple[str, str], tuple[str, ...]]] = {
    ("POST", "/v1/chat/completions"): ("pii:write",),
    ("POST", "/chat/completions"): ("pii:write",),
    ("POST", "/v1/responses"): ("pii:write",),
    ("POST", "/responses"): ("pii:write",),
    ("POST", "/v1/embeddings"): ("pii:write",),
    ("POST", "/embeddings"): ("pii:write",),
    ("POST", "/v1/decisions"): DEFAULT_ROUTE_SCOPES[("POST", "/v1/decisions")],
    ("POST", "/decisions"): DEFAULT_ROUTE_SCOPES[("POST", "/v1/decisions")],
    ("POST", "/v1/messages"): ("pii:write",),
    ("POST", "/messages"): ("pii:write",),
    # Listing the advertised ids reads metadata only. Authentication still
    # applies when it is enabled, but no data scope is required.
    ("GET", "/v1/models"): (),
    ("DELETE", CONVERSATION_PATH): ("pii:write",),
}


@dataclass(frozen=True)
class PrivacyProxyLimits:
    """Work bounds checked before redaction or any transport call.

    Attributes:
        max_messages: Maximum number of chat messages in one request.
        max_text_chars: Maximum total characters across every text value the
            proxy would send to the local extractor.
        max_stream_seconds: Maximum wall-clock seconds one streaming response
            may take before it ends with a controlled timeout event.
    """

    max_messages: int = DEFAULT_MAX_MESSAGES
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS
    max_stream_seconds: float = DEFAULT_MAX_STREAM_SECONDS

    def __post_init__(self) -> None:
        for value, ceiling in (
            (self.max_messages, _MAX_MESSAGES_CEILING),
            (self.max_text_chars, _MAX_TEXT_CHARS_CEILING),
        ):
            if type(value) is not int or not 1 <= value <= ceiling:
                raise ValueError("privacy proxy limit is outside the safe range")
        seconds = self.max_stream_seconds
        if (
            type(seconds) not in {int, float}
            or not math.isfinite(seconds)
            or not 0 < seconds <= _MAX_STREAM_SECONDS_CEILING
        ):
            raise ValueError("privacy proxy stream limit is outside the safe range")
        object.__setattr__(self, "max_stream_seconds", float(seconds))


def privacy_proxy_limits_from_env() -> PrivacyProxyLimits:
    """Load privacy-proxy work bounds from the process environment.

    Returns:
        Limits with any configured overrides applied.

    Raises:
        ValueError: If a configured value is not a positive number within the
            safe range. The message names the setting, never its value.
    """
    return PrivacyProxyLimits(
        max_messages=_positive_int_from_env(
            PRIVACY_PROXY_MAX_MESSAGES_ENV_VAR,
            default=DEFAULT_MAX_MESSAGES,
            ceiling=_MAX_MESSAGES_CEILING,
        ),
        max_text_chars=_positive_int_from_env(
            PRIVACY_PROXY_MAX_TEXT_CHARS_ENV_VAR,
            default=DEFAULT_MAX_TEXT_CHARS,
            ceiling=_MAX_TEXT_CHARS_CEILING,
        ),
        max_stream_seconds=_positive_float_from_env(
            PRIVACY_PROXY_MAX_STREAM_SECONDS_ENV_VAR,
            default=DEFAULT_MAX_STREAM_SECONDS,
            ceiling=_MAX_STREAM_SECONDS_CEILING,
        ),
    )


def privacy_proxy_request_limits_from_env() -> OperationalLimits:
    """Load the proxy request-byte limit through the shared service parser."""
    return _request_limits_from_env(PRIVACY_PROXY_MAX_REQUEST_BYTES_ENV_VAR)


def privacy_proxy_metrics_enabled_from_env() -> bool:
    """Return whether the proxy's Prometheus ``/metrics`` route is enabled.

    Returns:
        ``True`` only when ``OPENMED_PRIVACY_PROXY_METRICS_ENABLED`` holds a
        true boolean value. Unset or empty keeps metrics off.

    Raises:
        ValueError: If the value is not a recognized boolean. The message
            names the setting, never its value.
    """
    try:
        return parse_metrics_enabled(os.getenv(PRIVACY_PROXY_METRICS_ENABLED_ENV_VAR))
    except ValueError:
        raise ValueError(
            f"{PRIVACY_PROXY_METRICS_ENABLED_ENV_VAR} must be a boolean value"
        ) from None


def resolve_trusted_hosts(hosts: Optional[Sequence[str]] = None) -> tuple[str, ...]:
    """Return the proxy trusted-host allowlist.

    Args:
        hosts: Explicit host names. ``None`` reads
            ``OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS`` and falls back to the
            loopback-only service default.

    Returns:
        The de-duplicated allowlist.

    Raises:
        ValueError: If the allowlist is explicitly empty or contains the
            global ``*`` host.
    """
    if hosts is None:
        return parse_trusted_hosts(
            os.getenv(PRIVACY_PROXY_TRUSTED_HOSTS_ENV_VAR),
            env_var=PRIVACY_PROXY_TRUSTED_HOSTS_ENV_VAR,
        )
    if isinstance(hosts, str):
        hosts = (hosts,)
    normalized = tuple(dict.fromkeys(host.strip() for host in hosts if host.strip()))
    if not normalized or "*" in normalized:
        raise ValueError(
            f"trusted_hosts ({PRIVACY_PROXY_TRUSTED_HOSTS_ENV_VAR}) must list "
            "explicit hosts without the global '*' host"
        )
    return normalized


def resolve_auth_config(
    config: Optional[ServiceAuthConfig] = None,
) -> ServiceAuthConfig:
    """Return the shared service auth contract with proxy route scopes.

    Args:
        config: Explicit authentication settings. ``None`` reads the shared
            ``OPENMED_SERVICE_AUTH_*`` settings, which keep auth disabled
            unless ``OPENMED_SERVICE_AUTH_ENABLED`` is set.

    Returns:
        Settings whose route scopes declare every proxy route, so they
        require credentials even when deny-by-default is turned off. Scopes
        already present in ``config`` are kept.
    """
    active = config if config is not None else parse_service_auth_config()
    route_scopes = dict(active.route_scopes)
    for route, scopes in PRIVACY_PROXY_ROUTE_SCOPES.items():
        route_scopes.setdefault(route, scopes)
    return replace(active, route_scopes=route_scopes)


# ---------------------------------------------------------------------------
# Configuration file
# ---------------------------------------------------------------------------

PRIVACY_PROXY_CONFIG_SCHEMA_ID: Final = (
    "https://openmed.life/schemas/privacy_proxy_config.schema.json"
)
PRIVACY_PROXY_CONFIG_SCHEMA_PATH: Final = (
    "openmed/core/schemas/json/privacy_proxy_config.schema.json"
)
PRIVACY_PROXY_CONFIG_SCHEMA_VERSION: Final = 1
MAX_PRIVACY_PROXY_CONFIG_BYTES: Final = 1024 * 1024
# Same value as ``app.DEFAULT_REDACTION_MODEL``; a unit test keeps them equal.
DEFAULT_REDACTION_MODEL: Final = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"
DEFAULT_LISTEN_HOST: Final = "127.0.0.1"
DEFAULT_LISTEN_PORT: Final = 8787
API_SHAPE_OPENAI_CHAT_COMPLETIONS: Final = "openai_chat_completions"
API_SHAPE_ANTHROPIC_MESSAGES: Final = "anthropic_messages"
API_SHAPES: Final = (API_SHAPE_OPENAI_CHAT_COMPLETIONS, API_SHAPE_ANTHROPIC_MESSAGES)
DEFAULT_API_SHAPES: Final = (API_SHAPE_OPENAI_CHAT_COMPLETIONS,)
DEFAULT_CONVERSATION_TTL_SECONDS: Final = 3600
DEFAULT_CONVERSATION_MAX_CONVERSATIONS: Final = 1024
DEFAULT_CONVERSATION_MAX_ENTRIES: Final = 4096
CONVERSATION_VAULT_STORES: Final = ("memory", "file")

# Codes carried by :class:`PrivacyProxyConfigFinding`. Secret-file failures
# reuse the shared ``secret_file_*`` codes. ``api_shape_unavailable``,
# ``app_configuration_invalid`` and ``non_loopback_bind_requires_auth`` come
# from preparing the app in ``privacy_proxy.serve``; the ``conversation_vault_*``
# codes come from opening the conversation vault.
PRIVACY_PROXY_CONFIG_ERROR_CODES: Final = frozenset(
    {
        "api_shape_unavailable",
        "app_configuration_invalid",
        "auth_credentials_empty",
        "auth_credentials_required",
        "config_file_too_large",
        "config_file_unreadable",
        "config_not_utf8",
        "conversation_vault_integrity",
        "conversation_vault_key_too_short",
        "conversation_vault_unreadable",
        "credential_file_invalid",
        "environment_setting_invalid",
        "inline_secret",
        "invalid_format",
        "invalid_items",
        "invalid_toml",
        "invalid_type",
        "invalid_value",
        "missing_required",
        "non_finite_number",
        "non_loopback_bind_requires_auth",
        "not_allowed",
        "out_of_range",
        "unknown_key",
        "unsupported_schema_version",
        *SECRET_SOURCE_ERROR_CODES,
    }
)

_VALIDATOR_CODES: Final[Mapping[str, str]] = {
    "type": "invalid_type",
    "enum": "not_allowed",
    "const": "not_allowed",
    "not": "not_allowed",
    "minimum": "out_of_range",
    "maximum": "out_of_range",
    "exclusiveMinimum": "out_of_range",
    "exclusiveMaximum": "out_of_range",
    "minLength": "invalid_format",
    "maxLength": "invalid_format",
    "pattern": "invalid_format",
    "format": "invalid_format",
    "minItems": "invalid_items",
    "maxItems": "invalid_items",
    "uniqueItems": "invalid_items",
}
# A key whose last word names a credential holds a secret value unless the
# key ends in ``_file``.  ``max_tokens`` style counters do not match.
_SECRET_KEY_RE: Final = re.compile(
    r"(?:^|_)(?:api_?keys?|keys?|token|passwords?|passwd|secrets?|"
    r"credentials?|authorization|bearer|dsn)$"
)
_TOML_POSITION_RE: Final = re.compile(r"\(at line (\d+), column (\d+)\)")
_POINTER_SEGMENT_LIMIT: Final = 64
_MESSAGE_FINDING_LIMIT: Final = 5
_PATH_KIND_SECRET: Final = "secret_file"
_PATH_KIND_FILE: Final = "file"
# Matches the production default of ``OPENMED_SERVICE_AUTH_JWT_MAX_LIFETIME_SECONDS``.
_DEFAULT_JWT_MAX_LIFETIME_SECONDS: Final = 3600.0


@dataclass(frozen=True)
class PrivacyProxyConfigFinding:
    """One value-free configuration problem.

    Attributes:
        pointer: RFC 6901 JSON pointer of the offending key; ``""`` for the
            document root.
        code: Fixed code from :data:`PRIVACY_PROXY_CONFIG_ERROR_CODES`.
        line: TOML line number, only for ``invalid_toml``.
    """

    pointer: str
    code: str
    line: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        """Return the finding as a JSON-ready mapping."""
        payload: dict[str, Any] = {"pointer": self.pointer, "code": self.code}
        if self.line is not None:
            payload["line"] = self.line
        return payload


class PrivacyProxyConfigError(ValueError, LegacyRootedError):
    """A privacy-proxy configuration file was rejected.

    The message lists the JSON pointer and code of up to five findings and
    counts the rest. It never contains a configured value, a file path or
    file content.

    Attributes:
        findings: Every problem found, sorted by pointer and code.
        pointer: JSON pointer of the first finding.
        reason: Code of the first finding.
    """

    code = "privacy_proxy_config_invalid"

    def __init__(self, findings: Sequence[PrivacyProxyConfigFinding]) -> None:
        ordered = tuple(
            sorted(set(findings), key=lambda item: (item.pointer, item.code))
        ) or (PrivacyProxyConfigFinding("", "invalid_value"),)
        self.findings = ordered
        self.pointer = ordered[0].pointer
        self.reason = ordered[0].code
        shown = "; ".join(
            f"{item.pointer or '/'}: {item.code}"
            for item in ordered[:_MESSAGE_FINDING_LIMIT]
        )
        extra = len(ordered) - _MESSAGE_FINDING_LIMIT
        suffix = f" (+{extra} more)" if extra > 0 else ""
        super().__init__(f"privacy proxy config {shown}{suffix}")


@dataclass(frozen=True)
class PrivacyProxyListenConfig:
    """Listener address and Host-header allowlist.

    Attributes:
        host: Bind address.
        port: TCP port.
        trusted_hosts: Resolved Host-header allowlist.
    """

    host: str = DEFAULT_LISTEN_HOST
    port: int = DEFAULT_LISTEN_PORT
    trusted_hosts: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrivacyProxyAuthSettings:
    """Authentication declared in the ``[auth]`` table of the file.

    Attributes:
        enabled: Whether completion routes require credentials.
        deny_by_default: Whether routes without a declared scope also do.
        api_keys_file: File with the hashed API-key credential JSON.
        jwks_file: File with the JWT verification key set.
        jwt_issuer: Expected JWT issuer.
        jwt_audiences: Accepted JWT audiences.
    """

    enabled: bool = False
    deny_by_default: bool = True
    api_keys_file: Optional[Path] = field(default=None, repr=False)
    jwks_file: Optional[Path] = field(default=None, repr=False)
    jwt_issuer: Optional[str] = field(default=None, repr=False)
    jwt_audiences: tuple[str, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class ConversationVaultSettings:
    """Settings of the opt-in conversation vault.

    Attributes:
        enabled: Whether placeholders stay stable across conversation turns.
        ttl_seconds: Seconds a conversation stays restorable after its last
            turn.
        max_conversations: Most conversations kept at once.
        max_entries: Most placeholders kept for one conversation.
        store: ``memory`` or ``file``.
        path: Encrypted vault file for the file store.
        key_file: File holding the vault key for the file store.
    """

    enabled: bool = False
    ttl_seconds: int = DEFAULT_CONVERSATION_TTL_SECONDS
    max_conversations: int = DEFAULT_CONVERSATION_MAX_CONVERSATIONS
    max_entries: int = DEFAULT_CONVERSATION_MAX_ENTRIES
    store: str = "memory"
    path: Optional[Path] = field(default=None, repr=False)
    key_file: Optional[Path] = field(default=None, repr=False)


@dataclass(frozen=True)
class PrivacyProxyConfig:
    """Validated privacy-proxy configuration.

    Paths are kept for the code that opens them and never appear in
    :meth:`to_dict`, ``repr`` or error messages.

    Attributes:
        listen: Listener settings.
        api_shapes: Enabled client API shapes.
        redaction_model: Hub id of the local redaction model.
        policy: Privacy-gateway policy, including the detector confidence
            floor.
        limits: Message, text and streaming bounds.
        operational_limits: Request-byte bound.
        auth: Authentication from the ``[auth]`` table, or ``None`` when the
            file has none and the ``OPENMED_SERVICE_AUTH_*`` settings apply.
        auth_enabled: Whether authentication is enabled, from the file or the
            environment.
        conversation_vault: Conversation vault settings.
        route_table: Route-table file for the model router.
        sources: Where each environment-backed value came from, keyed by
            JSON pointer: ``file``, ``environment`` or ``default``.
        config_sha256: SHA-256 of the file bytes, or of the canonical JSON
            document for in-memory configurations.
    """

    listen: PrivacyProxyListenConfig
    api_shapes: tuple[str, ...]
    redaction_model: str
    policy: PrivacyGatewayPolicy
    limits: PrivacyProxyLimits
    operational_limits: OperationalLimits
    auth: Optional[PrivacyProxyAuthSettings]
    auth_enabled: bool
    conversation_vault: ConversationVaultSettings
    route_table: Optional[Path] = field(default=None, repr=False)
    sources: Mapping[str, str] = field(default_factory=dict)
    config_sha256: str = ""

    def resolve_auth_config(self) -> ServiceAuthConfig:
        """Return the effective authentication settings.

        Credential files named in the ``[auth]`` table are read here, with
        the shared secret-file rules (size bound, UTF-8, and owner-only
        permissions under the production profile). Without an ``[auth]``
        table the ``OPENMED_SERVICE_AUTH_*`` settings apply.

        Returns:
            Settings that declare the proxy route scopes.

        Raises:
            PrivacyProxyConfigError: A credential file cannot be used, or
                enabled authentication ends up with no credential. Findings
                name the key and a fixed code.
            ValueError: An ``OPENMED_SERVICE_AUTH_*`` setting is invalid.
        """
        if self.auth is None:
            return resolve_auth_config(None)
        return resolve_auth_config(_auth_config_from_settings(self.auth))

    def create_conversation_vault(
        self, *, clock: Optional[Callable[[], float]] = None
    ) -> Optional[ConversationVault]:
        """Open the conversation vault the ``[conversation_vault]`` table asks for.

        The key file is read with the shared secret-file rules. The file
        store is read and every sealed entry's tag checked; nothing is
        written until a conversation changes.

        Args:
            clock: Optional wall-clock source, for tests.

        Returns:
            The vault, or ``None`` when the table leaves it disabled.

        Raises:
            PrivacyProxyConfigError: The key file cannot be used or holds
                fewer than 32 bytes, or the vault file cannot be read or fails
                its integrity check with this key.
        """
        settings = self.conversation_vault
        if not settings.enabled:
            return None
        key = None
        if settings.key_file is not None:
            key = _read_credential_file(
                settings.key_file, "/conversation_vault/key_file"
            ).encode("utf-8")
        pointer = "/conversation_vault/path"
        try:
            return ConversationVault(
                key=key,
                ttl_seconds=settings.ttl_seconds,
                max_conversations=settings.max_conversations,
                max_entries=settings.max_entries,
                path=settings.path if settings.store == "file" else None,
                **({"clock": clock} if clock is not None else {}),
            )
        except ConversationVaultError as exc:
            reason = exc.reason_code
            if reason == "conversation_vault_key_too_short":
                pointer = "/conversation_vault/key_file"
        raise PrivacyProxyConfigError([PrivacyProxyConfigFinding(pointer, reason)])

    def create_app_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments for :func:`create_app`.

        Returns:
            ``trusted_hosts``, ``operational_limits``, ``limits``,
            ``auth_config``, ``redaction_model``, ``policy`` and
            ``conversation_vault``. A transport and an extractor are not part
            of the file.

        Raises:
            PrivacyProxyConfigError: See :meth:`resolve_auth_config` and
                :meth:`create_conversation_vault`.
        """
        return {
            "trusted_hosts": self.listen.trusted_hosts,
            "operational_limits": self.operational_limits,
            "limits": self.limits,
            "auth_config": self.resolve_auth_config(),
            "redaction_model": self.redaction_model,
            "policy": self.policy,
            "conversation_vault": self.create_conversation_vault(),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the value-free effective configuration.

        File references appear as ``{"kind", "sha256"}`` digests of the
        configured path string, so two files can be compared without
        printing their location. Credentials are never read here.

        Returns:
            A JSON-ready mapping.
        """
        auth: dict[str, Any] = {"enabled": self.auth_enabled}
        if self.auth is not None:
            auth.update(
                {
                    "deny_by_default": self.auth.deny_by_default,
                    "api_keys_file": _path_reference(
                        self.auth.api_keys_file, _PATH_KIND_SECRET
                    ),
                    "jwks_file": _path_reference(
                        self.auth.jwks_file, _PATH_KIND_SECRET
                    ),
                    "jwt_issuer_set": self.auth.jwt_issuer is not None,
                    "jwt_audience_count": len(self.auth.jwt_audiences),
                }
            )
        vault = self.conversation_vault
        return {
            "schema_version": PRIVACY_PROXY_CONFIG_SCHEMA_VERSION,
            "config_sha256": self.config_sha256,
            "listen": {
                "host": self.listen.host,
                "port": self.listen.port,
                "trusted_hosts": list(self.listen.trusted_hosts),
            },
            "api": {"shapes": list(self.api_shapes)},
            "redaction": {
                "model": self.redaction_model,
                "confidence_floor": float(self.policy.detector_confidence_floor),
            },
            "policy": {
                "name": self.policy.name,
                "min_confidence": float(self.policy.min_confidence),
                "disallowed_entity_categories": sorted(
                    self.policy.disallowed_entity_categories
                ),
            },
            "limits": {
                "max_request_bytes": self.operational_limits.max_request_bytes,
                "max_messages": self.limits.max_messages,
                "max_text_chars": self.limits.max_text_chars,
                "max_stream_seconds": self.limits.max_stream_seconds,
            },
            "auth": auth,
            "conversation_vault": {
                "enabled": vault.enabled,
                "ttl_seconds": vault.ttl_seconds,
                "max_conversations": vault.max_conversations,
                "max_entries": vault.max_entries,
                "store": vault.store,
                "path": _path_reference(vault.path, _PATH_KIND_FILE),
                "key_file": _path_reference(vault.key_file, _PATH_KIND_SECRET),
            },
            "routes": {"table": _path_reference(self.route_table, _PATH_KIND_FILE)},
            "sources": dict(sorted(self.sources.items())),
        }


def load_privacy_proxy_config_schema() -> dict[str, Any]:
    """Return a copy of the packaged privacy-proxy configuration schema."""
    return copy.deepcopy(_config_schema())


def validate_privacy_proxy_config(
    document: Mapping[str, Any],
) -> tuple[PrivacyProxyConfigFinding, ...]:
    """Validate a parsed configuration document without building it.

    Args:
        document: The TOML document as a mapping.

    Returns:
        Value-free findings sorted by pointer and code; empty when valid.
    """
    findings: set[PrivacyProxyConfigFinding] = set()
    secret_pointers = _scan_document(document, (), findings)
    for error in _config_validator().iter_errors(document):
        for finding in _findings_from_schema_error(error):
            # An inline secret is already reported under its own code.
            if finding.code == "unknown_key" and finding.pointer in secret_pointers:
                continue
            findings.add(finding)
    auth = document.get("auth") if isinstance(document, Mapping) else None
    if (
        isinstance(auth, Mapping)
        and auth.get("enabled") is True
        and "api_keys_file" not in auth
        and "jwks_file" not in auth
    ):
        findings.add(PrivacyProxyConfigFinding("/auth", "auth_credentials_required"))
    return tuple(sorted(findings, key=lambda item: (item.pointer, item.code)))


def parse_privacy_proxy_config(
    document: Mapping[str, Any],
    *,
    base_dir: Optional[Path] = None,
    config_sha256: Optional[str] = None,
) -> PrivacyProxyConfig:
    """Validate a parsed configuration document and build the configuration.

    Args:
        document: The TOML document as a mapping.
        base_dir: Directory that relative file references resolve against.
            Defaults to the current working directory.
        config_sha256: Digest recorded as ``config_sha256``. Defaults to the
            SHA-256 of the canonical JSON form of ``document``.

    Returns:
        The validated configuration.

    Raises:
        PrivacyProxyConfigError: The document breaks the schema, holds an
            inline secret, or a fallback environment setting is invalid.
    """
    if not isinstance(document, Mapping):
        raise PrivacyProxyConfigError([PrivacyProxyConfigFinding("", "invalid_type")])
    findings = validate_privacy_proxy_config(document)
    if findings:
        raise PrivacyProxyConfigError(findings)
    digest = (
        config_sha256
        or hashlib.sha256(
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    )
    return _build_config(document, base_dir=base_dir, config_sha256=digest)


def load_privacy_proxy_config(path: str | os.PathLike[str]) -> PrivacyProxyConfig:
    """Read, validate and build a privacy-proxy configuration file.

    The file must be UTF-8 TOML of at most
    :data:`MAX_PRIVACY_PROXY_CONFIG_BYTES`. Relative file references resolve
    against the file's directory. Credential files are not opened here; see
    :meth:`PrivacyProxyConfig.resolve_auth_config`.

    Args:
        path: Configuration file.

    Returns:
        The validated configuration.

    Raises:
        PrivacyProxyConfigError: The file cannot be read or parsed, or its
            content is invalid. Findings carry a JSON pointer and a fixed
            code; messages never echo values, paths or file content.
    """
    config_path = Path(path)
    raw = _read_config_bytes(config_path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise PrivacyProxyConfigError(
            [PrivacyProxyConfigFinding("", "config_not_utf8")]
        ) from None
    document = _parse_toml(text)
    return parse_privacy_proxy_config(
        document,
        base_dir=Path(os.path.abspath(config_path)).parent,
        config_sha256=hashlib.sha256(raw).hexdigest(),
    )


@functools.lru_cache(maxsize=1)
def _config_schema() -> dict[str, Any]:
    resource = resources.files("openmed.core.schemas.json").joinpath(
        PRIVACY_PROXY_CONFIG_SCHEMA_PATH.rsplit("/", 1)[1]
    )
    return json.loads(resource.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def _config_validator() -> Any:
    from jsonschema import Draft202012Validator

    return Draft202012Validator(_config_schema())


def _read_config_bytes(path: Path) -> bytes:
    unreadable = PrivacyProxyConfigFinding("", "config_file_unreadable")
    too_large = PrivacyProxyConfigFinding("", "config_file_too_large")
    # Errors are raised outside ``except`` blocks so no OSError, which
    # carries the path, is chained to the failure.
    data: Optional[bytes] = None
    try:
        # A directory or FIFO is refused instead of blocking the read.
        if path.is_file():
            with path.open("rb") as handle:
                data = handle.read(MAX_PRIVACY_PROXY_CONFIG_BYTES + 1)
    except (OSError, ValueError):
        data = None
    if data is None:
        raise PrivacyProxyConfigError([unreadable])
    if len(data) > MAX_PRIVACY_PROXY_CONFIG_BYTES:
        raise PrivacyProxyConfigError([too_large])
    return data


def _parse_toml(text: str) -> dict[str, Any]:
    import tomllib

    line: Optional[int] = None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        match = _TOML_POSITION_RE.search(str(exc))
        line = int(match.group(1)) if match else None
    raise PrivacyProxyConfigError(
        [PrivacyProxyConfigFinding("", "invalid_toml", line=line)]
    )


def _scan_document(
    value: Any,
    path: tuple[Any, ...],
    findings: set[PrivacyProxyConfigFinding],
) -> set[str]:
    """Report inline secrets and non-finite numbers; return secret pointers."""
    secret_pointers: set[str] = set()
    pending: list[tuple[Any, tuple[Any, ...]]] = [(value, path)]
    while pending:
        current, current_path = pending.pop()
        if isinstance(current, Mapping):
            for key, child in current.items():
                child_path = (*current_path, key)
                name = str(key).lower()
                if not name.endswith("_file") and _SECRET_KEY_RE.search(name):
                    pointer = _json_pointer(child_path)
                    secret_pointers.add(pointer)
                    findings.add(PrivacyProxyConfigFinding(pointer, "inline_secret"))
                    continue
                pending.append((child, child_path))
        elif isinstance(current, list):
            pending.extend(
                (child, (*current_path, index)) for index, child in enumerate(current)
            )
        elif isinstance(current, float) and not math.isfinite(current):
            findings.add(
                PrivacyProxyConfigFinding(
                    _json_pointer(current_path), "non_finite_number"
                )
            )
    return secret_pointers


def _findings_from_schema_error(error: Any) -> list[PrivacyProxyConfigFinding]:
    """Map one ``jsonschema`` error to findings without its value-bearing text."""
    path = tuple(error.absolute_path)
    validator = str(error.validator)
    instance = error.instance
    if validator == "additionalProperties" and isinstance(instance, Mapping):
        schema = error.schema if isinstance(error.schema, Mapping) else {}
        allowed = set(schema.get("properties", {}))
        return [
            PrivacyProxyConfigFinding(_json_pointer((*path, key)), "unknown_key")
            for key in instance
            if key not in allowed
        ]
    if validator == "required" and isinstance(instance, Mapping):
        return [
            PrivacyProxyConfigFinding(_json_pointer((*path, name)), "missing_required")
            for name in error.validator_value
            if name not in instance
        ]
    if path == ("schema_version",):
        return [
            PrivacyProxyConfigFinding("/schema_version", "unsupported_schema_version")
        ]
    code = _VALIDATOR_CODES.get(validator, "invalid_value")
    return [PrivacyProxyConfigFinding(_json_pointer(path), code)]


def _json_pointer(path: Sequence[Any]) -> str:
    """Return an RFC 6901 pointer with bounded, printable segments."""
    segments = []
    for part in path:
        text = str(part)
        if len(text) > _POINTER_SEGMENT_LIMIT:
            text = text[:_POINTER_SEGMENT_LIMIT]
        text = "".join(char if char.isprintable() else "?" for char in text)
        segments.append(text.replace("~", "~0").replace("/", "~1"))
    return "".join(f"/{segment}" for segment in segments)


def _build_config(
    document: Mapping[str, Any],
    *,
    base_dir: Optional[Path],
    config_sha256: str,
) -> PrivacyProxyConfig:
    sources: dict[str, str] = {}
    listen = _table(document, "listen")
    api = _table(document, "api")
    redaction = _table(document, "redaction")
    policy = _table(document, "policy")
    limits = _table(document, "limits")
    vault = _table(document, "conversation_vault")
    routes = _table(document, "routes")

    file_hosts = listen.get("trusted_hosts")
    sources["/listen/trusted_hosts"] = _source(
        file_hosts is not None, PRIVACY_PROXY_TRUSTED_HOSTS_ENV_VAR
    )
    trusted_hosts = _from_settings(
        "/listen/trusted_hosts",
        lambda: resolve_trusted_hosts(file_hosts),
        code="not_allowed" if file_hosts is not None else "environment_setting_invalid",
    )

    limit_values: dict[str, Any] = {}
    for key, env_var, default, ceiling, reader in (
        (
            "max_messages",
            PRIVACY_PROXY_MAX_MESSAGES_ENV_VAR,
            DEFAULT_MAX_MESSAGES,
            _MAX_MESSAGES_CEILING,
            _positive_int_from_env,
        ),
        (
            "max_text_chars",
            PRIVACY_PROXY_MAX_TEXT_CHARS_ENV_VAR,
            DEFAULT_MAX_TEXT_CHARS,
            _MAX_TEXT_CHARS_CEILING,
            _positive_int_from_env,
        ),
        (
            "max_stream_seconds",
            PRIVACY_PROXY_MAX_STREAM_SECONDS_ENV_VAR,
            DEFAULT_MAX_STREAM_SECONDS,
            _MAX_STREAM_SECONDS_CEILING,
            _positive_float_from_env,
        ),
    ):
        pointer = f"/limits/{key}"
        sources[pointer] = _source(key in limits, env_var)
        if key in limits:
            limit_values[key] = limits[key]
        else:
            limit_values[key] = _from_settings(
                pointer,
                functools.partial(reader, env_var, default=default, ceiling=ceiling),
            )
    proxy_limits = _from_settings(
        "/limits", lambda: PrivacyProxyLimits(**limit_values), code="out_of_range"
    )

    sources["/limits/max_request_bytes"] = _source(
        "max_request_bytes" in limits, PRIVACY_PROXY_MAX_REQUEST_BYTES_ENV_VAR
    )
    if "max_request_bytes" in limits:
        operational_limits = _from_settings(
            "/limits/max_request_bytes",
            lambda: OperationalLimits(max_request_bytes=limits["max_request_bytes"]),
            code="out_of_range",
        )
    else:
        operational_limits = _from_settings(
            "/limits/max_request_bytes", privacy_proxy_request_limits_from_env
        )

    auth_table = document.get("auth")
    auth: Optional[PrivacyProxyAuthSettings] = None
    if isinstance(auth_table, Mapping):
        sources["/auth"] = "file"
        auth = PrivacyProxyAuthSettings(
            enabled=bool(auth_table.get("enabled", False)),
            deny_by_default=bool(auth_table.get("deny_by_default", True)),
            api_keys_file=_file_reference(auth_table.get("api_keys_file"), base_dir),
            jwks_file=_file_reference(auth_table.get("jwks_file"), base_dir),
            jwt_issuer=auth_table.get("jwt_issuer"),
            jwt_audiences=tuple(auth_table.get("jwt_audiences", ())),
        )
        auth_enabled = auth.enabled
    else:
        sources["/auth"] = _source(False, SERVICE_AUTH_ENABLED_ENV_VAR)
        auth_enabled = _from_settings(
            "/auth/enabled",
            lambda: parse_bool(
                os.getenv(SERVICE_AUTH_ENABLED_ENV_VAR),
                env_var=SERVICE_AUTH_ENABLED_ENV_VAR,
                default=False,
            ),
        )

    gateway_policy = PrivacyGatewayPolicy(
        name=str(policy.get("name", DEFAULT_PRIVACY_GATEWAY_POLICY)),
        min_confidence=float(
            policy.get("min_confidence", DEFAULT_PRIVACY_GATEWAY_MIN_CONFIDENCE)
        ),
        detector_confidence_floor=float(redaction.get("confidence_floor", 0.0)),
        disallowed_entity_categories=frozenset(
            policy.get("disallowed_entity_categories", ())
        ),
    )
    return PrivacyProxyConfig(
        listen=PrivacyProxyListenConfig(
            host=str(listen.get("host", DEFAULT_LISTEN_HOST)),
            port=int(listen.get("port", DEFAULT_LISTEN_PORT)),
            trusted_hosts=trusted_hosts,
        ),
        api_shapes=tuple(api.get("shapes", DEFAULT_API_SHAPES)),
        redaction_model=str(redaction.get("model", DEFAULT_REDACTION_MODEL)),
        policy=gateway_policy,
        limits=proxy_limits,
        operational_limits=operational_limits,
        auth=auth,
        auth_enabled=auth_enabled,
        conversation_vault=ConversationVaultSettings(
            enabled=bool(vault.get("enabled", False)),
            ttl_seconds=int(vault.get("ttl_seconds", DEFAULT_CONVERSATION_TTL_SECONDS)),
            max_conversations=int(
                vault.get("max_conversations", DEFAULT_CONVERSATION_MAX_CONVERSATIONS)
            ),
            max_entries=int(vault.get("max_entries", DEFAULT_CONVERSATION_MAX_ENTRIES)),
            store=str(vault.get("store", "memory")),
            path=_file_reference(vault.get("path"), base_dir),
            key_file=_file_reference(vault.get("key_file"), base_dir),
        ),
        route_table=_file_reference(routes.get("table"), base_dir),
        sources=sources,
        config_sha256=config_sha256,
    )


def _table(document: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = document.get(key)
    return value if isinstance(value, Mapping) else {}


def _source(in_file: bool, env_var: str) -> str:
    if in_file:
        return "file"
    raw = os.getenv(env_var)
    return "environment" if raw is not None and raw.strip() else "default"


def _from_settings(
    pointer: str,
    build: Callable[[], Any],
    *,
    code: str = "environment_setting_invalid",
) -> Any:
    """Run a shared settings validator and report a failure by pointer only.

    The validators' own messages name environment variables, so they are
    replaced, and the original exception is not chained.
    """
    try:
        return build()
    except (TypeError, ValueError):
        pass
    raise PrivacyProxyConfigError([PrivacyProxyConfigFinding(pointer, code)])


def _file_reference(value: Any, base_dir: Optional[Path]) -> Optional[Path]:
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = (base_dir or Path.cwd()) / path
    return path


def _path_reference(path: Optional[Path], kind: str) -> Optional[dict[str, str]]:
    if path is None:
        return None
    digest = hashlib.sha256(os.fsencode(path)).hexdigest()
    return {"kind": kind, "sha256": digest[:16]}


def _auth_config_from_settings(settings: PrivacyProxyAuthSettings) -> ServiceAuthConfig:
    """Build service auth settings from the ``[auth]`` table."""
    if not settings.enabled:
        return ServiceAuthConfig(
            enabled=False, deny_by_default=settings.deny_by_default
        )
    api_keys: tuple[APIKeyCredential, ...] = ()
    jwks: tuple[Mapping[str, Any], ...] = ()
    if settings.api_keys_file is not None:
        text = _read_credential_file(settings.api_keys_file, "/auth/api_keys_file")
        api_keys = _from_settings(
            "/auth/api_keys_file",
            lambda: parse_api_key_credentials(text),
            code="credential_file_invalid",
        )
    if settings.jwks_file is not None:
        text = _read_credential_file(settings.jwks_file, "/auth/jwks_file")
        # The file content is passed as the inline value: the file was
        # already read under the secret-file rules above.
        jwks_text = text
        jwks = _from_settings(
            "/auth/jwks_file",
            lambda: parse_jwks(jwks_text),
            code="credential_file_invalid",
        )
    if not api_keys and not jwks:
        raise PrivacyProxyConfigError(
            [PrivacyProxyConfigFinding("/auth", "auth_credentials_empty")]
        )
    return ServiceAuthConfig(
        enabled=True,
        deny_by_default=settings.deny_by_default,
        api_keys=api_keys,
        jwks=jwks,
        jwt_issuer=settings.jwt_issuer,
        jwt_audiences=settings.jwt_audiences,
        jwt_max_lifetime_seconds=(
            _DEFAULT_JWT_MAX_LIFETIME_SECONDS
            if resolve_security_profile().is_production
            else None
        ),
    )


def _read_credential_file(path: Path, pointer: str) -> str:
    code = SECRET_FILE_UNREADABLE
    try:
        return read_secret_file(
            os.fspath(path),
            setting=pointer,
            max_bytes=MAX_AUTH_SECRET_FILE_BYTES,
            enforce_permissions=is_production_profile(),
        )
    except SecretSourceError as exc:
        code = exc.code
    raise PrivacyProxyConfigError([PrivacyProxyConfigFinding(pointer, code)])


def _positive_int_from_env(env_var: str, *, default: int, ceiling: int) -> int:
    raw = os.getenv(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{env_var} must be a positive integer") from None
    if not 1 <= value <= ceiling:
        raise ValueError(f"{env_var} must be between 1 and {ceiling}")
    return value


def _positive_float_from_env(
    env_var: str,
    *,
    default: float,
    ceiling: float,
) -> float:
    raw = os.getenv(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{env_var} must be a positive number of seconds") from None
    if not math.isfinite(value) or not 0 < value <= ceiling:
        raise ValueError(f"{env_var} must be greater than 0 and at most {ceiling:g}")
    return value


__all__ = [
    "API_SHAPES",
    "API_SHAPE_ANTHROPIC_MESSAGES",
    "API_SHAPE_OPENAI_CHAT_COMPLETIONS",
    "CONVERSATION_VAULT_STORES",
    "ConversationVaultSettings",
    "DEFAULT_API_SHAPES",
    "DEFAULT_LISTEN_HOST",
    "DEFAULT_LISTEN_PORT",
    "DEFAULT_MAX_MESSAGES",
    "DEFAULT_MAX_STREAM_SECONDS",
    "DEFAULT_MAX_TEXT_CHARS",
    "DEFAULT_REDACTION_MODEL",
    "MAX_PRIVACY_PROXY_CONFIG_BYTES",
    "PRIVACY_PROXY_CONFIG_ERROR_CODES",
    "PRIVACY_PROXY_CONFIG_SCHEMA_ID",
    "PRIVACY_PROXY_CONFIG_SCHEMA_PATH",
    "PRIVACY_PROXY_CONFIG_SCHEMA_VERSION",
    "PRIVACY_PROXY_MAX_MESSAGES_ENV_VAR",
    "PRIVACY_PROXY_MAX_REQUEST_BYTES_ENV_VAR",
    "PRIVACY_PROXY_MAX_STREAM_SECONDS_ENV_VAR",
    "PRIVACY_PROXY_MAX_TEXT_CHARS_ENV_VAR",
    "PRIVACY_PROXY_METRICS_ENABLED_ENV_VAR",
    "PRIVACY_PROXY_ROUTE_SCOPES",
    "PRIVACY_PROXY_TRUSTED_HOSTS_ENV_VAR",
    "PrivacyProxyAuthSettings",
    "PrivacyProxyConfig",
    "PrivacyProxyConfigError",
    "PrivacyProxyConfigFinding",
    "PrivacyProxyLimits",
    "PrivacyProxyListenConfig",
    "load_privacy_proxy_config",
    "load_privacy_proxy_config_schema",
    "parse_privacy_proxy_config",
    "privacy_proxy_limits_from_env",
    "privacy_proxy_metrics_enabled_from_env",
    "privacy_proxy_request_limits_from_env",
    "resolve_auth_config",
    "resolve_trusted_hosts",
    "validate_privacy_proxy_config",
]
