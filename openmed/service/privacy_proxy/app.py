"""OpenAI-compatible local endpoint with request-scoped PHI redaction.

The proxy accepts the common ``/v1/chat/completions`` request shape, redacts
text locally, and passes only the redacted JSON document to an injected
transport.  Tool-call identifiers are preserved while JSON-encoded arguments
are redacted leaf by leaf and remain parseable.  Placeholder mappings stay in
the request call stack and are never included in transport metadata,
responses, or logs.  A second route without the ``/v1`` prefix is provided for
clients whose base URL already contains the version path.
``POST /v1/responses`` accepts the OpenAI Responses shape through
:mod:`openmed.service.privacy_proxy.responses_api`, ``POST /v1/embeddings``
redacts embedding inputs through
:mod:`openmed.service.privacy_proxy.embeddings_api`, ``POST /v1/decisions``
screens OpenAI-compatible Decisions requests through
:mod:`openmed.service.privacy_proxy.decisions`, and ``POST /v1/messages``
accepts the Messages shape through :mod:`openmed.service.privacy_proxy.messages`.

With a :class:`~openmed.service.privacy_proxy.vault.ConversationVault`, a
request that sends ``x-openmed-conversation-id`` takes its placeholders from
that conversation instead: the same identifier keeps one placeholder across
turns, and placeholders issued in earlier turns of the conversation are
restored. ``DELETE /v1/openmed/conversations/{conversation_id}`` clears one
conversation.

The factory applies the shared service inbound controls before a request body
is parsed: a loopback-only trusted-host allowlist, opt-in API-key or JWT
authentication, and the operational request-byte bound.  Message count, total
text characters and streaming duration are bounded before redaction or any
transport call, with controlled ``privacy_proxy_*`` error codes.

Every successful chat completion carries a value-free policy receipt (see
:mod:`openmed.service.privacy_proxy.receipts`): a top-level
``openmed_receipt`` object on JSON responses, and a final chunk with empty
``choices`` immediately before ``data: [DONE]`` on streams. The
``x-openmed-receipt-id`` header names the receipt. With a receipt signing key
the receipt is signed and verifies offline with
:func:`openmed.core.schemas.verify_policy_receipt`.

Errors on a client-SDK route use the error shape that SDK parses: the OpenAI
shape on the chat-completions, Responses, embeddings and Decisions routes and
the Messages shape on ``/v1/messages``.  Both carry the OpenMed reason under
``openmed_reason``, keep the status code, and never include request text.

An opt-in ``/metrics`` route exports request outcomes and placeholder counts
with closed-vocabulary labels only; it is absent unless enabled.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Optional, cast

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from openmed.core.errors import LegacyRootedError
from openmed.guard.operational_limits import OperationalLimits

from ..auth import ServiceAuth, ServiceAuthConfig
from ..metrics import PROMETHEUS_CONTENT_TYPE
from ..model_router.bindings import ModelRouteDenied, RoutedTransport
from ..model_router.evidence import RouteEvidence
from ..model_router.providers import ApiShape
from ..model_router.routes import RouteSurface, RouteTable, request_task
from ..privacy_gateway import (
    DEFAULT_PRIVACY_GATEWAY_MIN_CONFIDENCE,
    PrivacyGatewayError,
    PrivacyGatewayPolicy,
    PrivacyGatewayTransportResponse,
    PrivacyTripwireViolation,
    coerce_gateway_entities,
    entity_counts,
    redact_text,
    reidentify_placeholders,
    safety_sweep_tripwire,
    sha256_text,
    validate_gateway_entities,
)
from ..receipts import receipt_issued_at, receipt_signing_keyring_from_env
from ..request_id import is_valid_request_id
from ..request_limits import BoundedRequestBodyMiddleware
from ..security_headers import ErrorEnvelopeTrustedHostMiddleware
from ..signing_keys import SigningKey, SigningKeyError, SigningKeyResolver
from .inbound import (
    DEFAULT_MAX_MAPPING_BYTES,
    DEFAULT_MAX_PLACEHOLDERS,
    InboundPlaceholderRestorer,
    InboundRestorationError,
    InboundRestorationPolicy,
    InboundRestorationState,
)
from .metrics import PrivacyProxyMetrics
from .models import DEFAULT_MODEL, resolve_models
from .outbound import (
    _TEXT_CONTENT_TYPES,
    UnsupportedContentTypeError,
    _normalize_content_type,
)
from .receipts import (
    PROXY_RECEIPT_ID_HEADER,
    PROXY_RECEIPT_MEMBER,
    ProxyRedactionSummary,
    merge_entity_counts,
    new_receipt_id,
    proxy_policy_receipt,
    receipt_stream_chunk,
)
from .routing import (
    CHAT_COMPLETIONS_API_SHAPES,
    MESSAGES_API_SHAPES,
    PROXY_TASK,
    injected_transport_binding,
    proxy_route_binding,
    proxy_route_context,
)
from .settings import (
    PrivacyProxyLimits,
    privacy_proxy_limits_from_env,
    privacy_proxy_metrics_enabled_from_env,
    privacy_proxy_request_limits_from_env,
    resolve_auth_config,
    resolve_trusted_hosts,
)
from .vault import (
    CONVERSATION_ID_HEADER,
    CONVERSATION_PATH,
    ConversationScope,
    ConversationVault,
    ConversationVaultError,
)

if TYPE_CHECKING:
    from ..resilience import ResilienceManager

DEFAULT_REDACTION_MODEL = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"
CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
CHAT_COMPLETIONS_COMPATIBILITY_PATH = "/chat/completions"
CHAT_COMPLETIONS_API = "chat.completions"
RESPONSES_API = "responses"
EMBEDDINGS_API = "embeddings"
DECISIONS_API = "decisions"
_MESSAGES_API = "messages"
_ERROR_MESSAGE = "Privacy proxy request failed"
_REASON_CODE_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
# Error ``type`` values each SDK maps to its typed exceptions; any other 4xx is
# ``invalid_request_error`` and any other 5xx is the shape's server error.
_OPENAI_ERROR_TYPES = {
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    429: "rate_limit_error",
}
_MESSAGES_ERROR_TYPES = {
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    504: "timeout_error",
}
# Paths of the API-shaped routes registered below, answered in the OpenAI
# error shape like the chat-completions routes.
_OPENAI_SHAPED_ROUTE_PATHS = (
    "/v1/responses",
    "/responses",
    "/v1/embeddings",
    "/embeddings",
    "/v1/decisions",
    "/decisions",
)
_REQUEST_ID_HEADER = "x-request-id"
_MODEL_CREATED_AT = "1970-01-01T00:00:00Z"
_PLACEHOLDER_PREFIX = "<<OPENMED_PHI_"
_PLACEHOLDER_PATTERN = re.compile(r"<<OPENMED_PHI_[A-Z0-9_]+_[0-9A-F]{8}_[0-9]{6,}>>")
# Top-level request settings forwarded like ``model``: never redacted, and
# validated as short lowercase tokens so free text cannot ride along.
_UNREDACTED_TOP_LEVEL_KEYS = frozenset({"reasoning_effort"})
_SETTING_TOKEN = re.compile(r"[a-z][a-z0-9_]{0,31}")
REASONING_FIELDS_RESTORE = "restore"
REASONING_FIELDS_DROP = "drop"
REASONING_FIELDS_MODES = (REASONING_FIELDS_RESTORE, REASONING_FIELDS_DROP)
# Unsigned reasoning text some OpenAI-compatible servers return next to
# ``content``.  Unlike a signed Messages ``thinking`` block it can be restored.
_REASONING_KEYS = ("reasoning_content", "reasoning")
_DONE = object()

# Chat-completions content-part types the proxy can redact. Any other part
# (``image_url``, ``input_audio``, ``file`` or an unrecognized type) carries
# data the text detector cannot inspect, so the whole request is refused.
# Restrict outbound text types to the common chat and Messages subset.
# Responses-only parts must not become accepted on either route.
_CHAT_CONTENT_PART_TYPES = _TEXT_CONTENT_TYPES.intersection({"text"})
_ASSISTANT_CONTENT_PART_TYPES = _CHAT_CONTENT_PART_TYPES | {"refusal"}
# An accepted part must hold its payload as a string under its own type name
# (``text`` or ``refusal``) and may not also carry a media payload key.
_MEDIA_CONTENT_PART_KEYS = frozenset(
    {"image_url", "input_audio", "file", "image", "document", "source"}
)
# Only these fixed names are echoed in a refusal; any other type value is
# caller input and is reported as ``unknown`` (a string) or ``invalid``.
_REPORTABLE_CONTENT_PART_TYPES = frozenset(
    {"refusal", "image_url", "input_audio", "file", "image", "document"}
)
_UNKNOWN_CONTENT_PART_TYPE = "unknown"
_INVALID_CONTENT_PART_TYPE = "invalid"

EntityExtractor = Callable[..., Any]
ChatTransport = Callable[..., Any]
_PlaceholderAssigner = Callable[[str, str], str]
# Bytes of restoration mapping allowed per vault entry in a conversation turn.
_CONVERSATION_MAPPING_BYTES_PER_ENTRY = 1024


class PrivacyProxyError(RuntimeError, LegacyRootedError):
    """Base class for safe, PHI-free proxy errors."""

    status_code = 502
    error_code = "privacy_proxy_error"
    reason_code = "privacy_proxy_error"

    def __init__(
        self,
        message: str = "Privacy proxy request failed",
        *,
        reason_code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        if reason_code is not None:
            self.reason_code = reason_code


class PrivacyProxyRequestError(PrivacyProxyError):
    """Raised when a compatibility request is not valid."""

    status_code = 400
    error_code = "privacy_proxy_invalid_request"
    reason_code = "invalid_request"


class _UnsupportedRequestMediaTypeError(PrivacyProxyRequestError):
    """Raised when the chat request lacks a single supported media type."""

    status_code = 415
    reason_code = "unsupported_content_type"


class _UnsupportedContentPartError(PrivacyProxyRequestError):
    """Raised when a message carries a content part that cannot be redacted.

    ``part_type`` is a fixed name or marker, never the caller's raw value, and
    ``message_index`` is the zero-based position in ``messages``.
    """

    reason_code = "unsupported_content_part"

    def __init__(self, *, part_type: str, message_index: int) -> None:
        super().__init__()
        self.part_type = part_type
        self.message_index = message_index


class PrivacyProxyConfigurationError(PrivacyProxyError):
    """Raised when no transport is configured or the model router denies a call.

    The reason is ``missing_transport`` or the router's reason code, such as
    ``no_route``. Also raised, with the reason ``receipt_key_unavailable``,
    when a receipt signing keyring is configured but its active key cannot be
    resolved.
    """

    status_code = 503
    error_code = "privacy_proxy_not_configured"
    reason_code = "missing_transport"


class PrivacyProxyRedactionError(PrivacyProxyError):
    """Raised when local redaction or its outbound tripwire fails."""

    status_code = 400
    error_code = "privacy_proxy_redaction_failed"
    reason_code = "redaction_failed"


class PrivacyProxyTransportError(PrivacyProxyError):
    """Raised when the injected transport cannot produce a response."""

    status_code = 502
    error_code = "privacy_proxy_transport_failed"
    reason_code = "transport_failed"


class PrivacyProxyResponseError(PrivacyProxyError):
    """Raised when a transport response cannot be restored safely."""

    status_code = 502
    error_code = "privacy_proxy_response_rejected"
    reason_code = "response_rejected"


class PrivacyProxyLimitError(PrivacyProxyError):
    """Raised when a request exceeds a message or text bound before redaction."""

    status_code = 413
    error_code = "privacy_proxy_limit_exceeded"
    reason_code = "limit_exceeded"


class PrivacyProxyTimeoutError(PrivacyProxyError):
    """Raised when a streaming response exceeds its wall-clock bound."""

    status_code = 504
    error_code = "privacy_proxy_timeout"
    reason_code = "stream_duration_exceeded"


class _MissingTransport:
    """Fail-closed transport used by the import-safe module-level app."""

    def __call__(self, *_: Any, **__: Any) -> Any:
        raise PrivacyProxyConfigurationError()


@dataclass(frozen=True)
class RedactedChatRequest:
    """Request-scoped redacted payload and in-memory restoration state.

    ``receipt_id`` names the policy receipt the response will carry, and
    ``entity_counts`` holds the redacted entities by category; both are
    value-free. ``route`` holds the route decision once the request has been
    routed, so the receipt can name the provider and route table.
    """

    payload: Mapping[str, Any]
    request_id: str
    completion_id: str
    created: int
    model: str
    stream: bool
    placeholder_map: Mapping[str, str] = field(repr=False)
    receipt_id: str = field(default_factory=new_receipt_id)
    entity_counts: Mapping[str, int] = field(default_factory=dict)
    route: Optional[RouteEvidence] = None
    api: str = CHAT_COMPLETIONS_API
    api: str = "chat.completions"
    thinking_block_count: int = 0
    restoration_policy: Optional[InboundRestorationPolicy] = field(
        default=None, repr=False, compare=False
    )


class _IncrementalRestorer:
    """Restore text chunks while retaining a placeholder split across chunks."""

    def __init__(
        self,
        placeholder_map: Mapping[str, str],
        seen_placeholders: set[str],
    ) -> None:
        self._placeholder_map = placeholder_map
        self._seen_placeholders = seen_placeholders
        self._buffer = ""

    def feed(self, text: str) -> str:
        """Return the safe portion of a non-final stream chunk."""
        self._buffer += text
        candidate_start = self._buffer.rfind(_PLACEHOLDER_PREFIX)
        if candidate_start >= 0 and ">>" not in self._buffer[candidate_start:]:
            safe = self._buffer[:candidate_start]
            self._buffer = self._buffer[candidate_start:]
            return _restore_stream_text(
                safe,
                self._placeholder_map,
                self._seen_placeholders,
            )

        hold = _placeholder_prefix_suffix_length(self._buffer)
        if hold:
            safe = self._buffer[:-hold]
            self._buffer = self._buffer[-hold:]
        else:
            safe = self._buffer
            self._buffer = ""
        return _restore_stream_text(
            safe,
            self._placeholder_map,
            self._seen_placeholders,
        )

    def finish(self) -> str:
        """Restore the final buffered text and reject unknown placeholders."""
        safe = _restore_stream_text(
            self._buffer,
            self._placeholder_map,
            self._seen_placeholders,
        )
        self._buffer = ""
        return safe


class _StreamState:
    """Mutable state used only while one streaming response is encoded."""

    def __init__(
        self,
        prepared: RedactedChatRequest,
        *,
        drop_reasoning: bool = False,
    ) -> None:
        self.prepared = prepared
        self.drop_reasoning = drop_reasoning
        self.seen_placeholders: set[str] = set()
        self.raw_restorer = _IncrementalRestorer(
            prepared.placeholder_map,
            self.seen_placeholders,
        )
        self.mapping_restorers: dict[tuple[str, ...], _IncrementalRestorer] = {}
        self.tool_call_restorers: dict[tuple[Any, Any], _IncrementalRestorer] = {}
        self.role_sent = False
        self.finish_sent = False
        self.done_sent = False
        self.emitted = False


# Request fields that carry the tool/response contract the model must follow
# (JSON Schema descriptions, enums, consts), not conversation content. They
# must never be rewritten by the detector (that silently changes the schema),
# and an identifier found inside them fails the request closed (#5124).
_TOOL_CONFIG_FIELDS = ("tools", "tool_choice", "functions", "response_format")


class PrivacyProxy:
    """Redact chat requests, route them, call the upstream and restore locally.

    Every request is resolved to a model-router decision before any transport
    is called. With ``route_table``, the decision picks the provider and its
    transport from ``upstreams``. With only ``transport``, the injected
    transport serves every task and model alias as the ``local_only`` provider
    ``injected-transport``.

    Args:
        transport: Injected in-process transport. Mutually exclusive with
            ``route_table``.
        extractor: PHI extractor used to redact request text.
        tripwire_extractor: Residual-PHI check run on redacted text.
        policy: Privacy-gateway policy applied to detected entities.
        redaction_model: Model name passed to the default extractor.
        limits: Message, text and streaming bounds.
        route_table: Model-router table that decides every request.
        upstreams: Transport for each provider id in ``route_table``.
        resilience: Optional resilience manager. With ``route_table``, its
            circuit breakers decide fallback between a route's providers and
            record every upstream call.
        audit_sink: Optional audit chain or sink (for example
            ``CoreAuditSink(chain)``) that receives one value-free
            ``model_route.decision`` event for every routing decision,
            including denials.

    Raises:
        ValueError: If ``transport`` and ``route_table`` are both set, or
            ``upstreams`` or ``resilience`` is set without ``route_table``.
        ModelProviderError: If ``upstreams`` names an undeclared provider.
    """

    def __init__(
        self,
        *,
        transport: Optional[ChatTransport] = None,
        extractor: Optional[EntityExtractor] = None,
        tripwire_extractor: Optional[EntityExtractor] = None,
        policy: Optional[PrivacyGatewayPolicy] = None,
        redaction_model: str = DEFAULT_REDACTION_MODEL,
        limits: Optional[PrivacyProxyLimits] = None,
        reasoning_fields: str = REASONING_FIELDS_RESTORE,
        route_table: Optional[RouteTable] = None,
        upstreams: Optional[Mapping[str, ChatTransport]] = None,
        resilience: Optional[ResilienceManager] = None,
        receipt_id_factory: Callable[[], str] = new_receipt_id,
        audit_sink: Any = None,
        conversation_vault: Optional[ConversationVault] = None,
    ) -> None:
        if route_table is not None and transport is not None:
            raise ValueError("privacy proxy takes a transport or a route table")
        if upstreams is not None and route_table is None:
            raise ValueError("privacy proxy upstreams require a route table")
        if resilience is not None and route_table is None:
            raise ValueError("privacy proxy resilience requires a route table")
        self.route_table = route_table
        self.audit_sink = audit_sink
        self._route_binding = (
            proxy_route_binding(
                route_table,
                upstreams,
                resilience=resilience,
                audit_sink=audit_sink,
            )
            if route_table is not None
            else None
        )
        if reasoning_fields not in REASONING_FIELDS_MODES:
            raise ValueError("reasoning_fields must be 'restore' or 'drop'")
        self.reasoning_fields = reasoning_fields
        self.transport: ChatTransport = transport or _MissingTransport()
        self.extractor = extractor or _default_extractor
        self.tripwire_extractor = tripwire_extractor or safety_sweep_tripwire
        self.policy = policy or PrivacyGatewayPolicy(
            min_confidence=DEFAULT_PRIVACY_GATEWAY_MIN_CONFIDENCE
        )
        self.redaction_model = redaction_model
        self.limits = limits or PrivacyProxyLimits()
        self.receipt_id_factory = receipt_id_factory
        self.conversation_vault = conversation_vault

    @property
    def configured(self) -> bool:
        """Return whether a route table or a non-default transport exists."""
        return self.route_table is not None or not isinstance(
            self.transport, _MissingTransport
        )

    def _config_contains_identifier(self, value: Any) -> bool:
        """Run the detector in check-only mode over ``value``.

        Returns True if any string leaf holds an identifier, without
        rewriting anything. Used to fail tool/response-format config closed
        instead of redacting (and thereby corrupting) its JSON Schema.

        Note: this runs the detector on every string leaf of the config, so a
        very large tool schema adds proportional per-request detection cost;
        it short-circuits as soon as the first identifier is found.
        """
        found = False

        def _check(text: str, path: tuple[str, ...]) -> str:
            nonlocal found
            if text and not found:
                detected = _call_detector(
                    self.extractor,
                    text,
                    model_name=self.redaction_model,
                    confidence_threshold=self.policy.detector_confidence_floor,
                    use_smart_merging=True,
                    lang="en",
                    normalize_accents=None,
                )
                if coerce_gateway_entities(detected, text):
                    found = True
            return text

        _walk_json_strings(value, _check)
        return found

    def prepare(
        self,
        payload: Mapping[str, Any],
        *,
        request_id_header: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> RedactedChatRequest:
        """Validate and redact one JSON chat-completion request.

        Args:
            payload: The decoded chat-completion request.
            request_id_header: Optional ``x-request-id`` value.
            conversation_id: Optional ``x-openmed-conversation-id`` value.
                With a conversation vault, placeholders come from that
                conversation and the restoration map holds every placeholder
                issued in it.

        Returns:
            The redacted request and its in-memory restoration state.

        Raises:
            PrivacyProxyRequestError: A refused content part exposes only its
                safe part type and message index. The request is invalid, the
                conversation id is malformed, or a conversation id was sent
                without a conversation vault.
            PrivacyProxyLimitError: A request bound or the conversation's
                entry cap is exceeded.
            PrivacyProxyRedactionError: Redaction or its tripwire failed.
            PrivacyProxyError: The conversation vault could not be used.
        """
        normalized = _validate_request_payload(payload)
        if self.reasoning_fields == REASONING_FIELDS_DROP:
            normalized["messages"] = [
                _without_reasoning(message)
                if isinstance(message, Mapping) and message.get("role") == "assistant"
                else message
                for message in normalized["messages"]
            ]
        _enforce_request_limits(normalized, self.limits)
        _validate_request_id_header(request_id_header)
        # Classify parts before the body is serialized for the request ID, so
        # a refused part never reaches that step (or its UTF-8 encoding).
        _refuse_unsupported_content_parts(normalized["messages"])
        request_id = _stable_request_id(normalized, request_id_header)
        # Tool/response-format config is contract, not content: scan it in
        # check-only mode and fail closed rather than rewrite it (#5124).
        for _field in _TOOL_CONFIG_FIELDS:
            if _field in normalized and self._config_contains_identifier(
                normalized[_field]
            ):
                raise PrivacyProxyRequestError(
                    reason_code="tool_definition_contains_identifier"
                )
        scope = self._open_conversation(conversation_id)
        placeholder_map: dict[str, str] = {}
        counts: dict[str, int] = {}

        def _redact(value: str, path: tuple[str, ...]) -> str:
            return self._redact_value(
                value,
                path=path,
                request_id=request_id,
                placeholder_map=placeholder_map,
                counts=counts,
                assign=scope.placeholder if scope is not None else None,
            )

        # Redact conversation content only; tool/response-format config is
        # left byte-identical so the model still sees the exact schema (#5124).
        redacted_payload = _walk_json_strings(
            {
                k: v
                for k, v in normalized.items()
                if k not in _TOOL_CONFIG_FIELDS and k not in _UNREDACTED_TOP_LEVEL_KEYS
            },
            _redact,
        )
        for _field in (*_TOOL_CONFIG_FIELDS, *_UNREDACTED_TOP_LEVEL_KEYS):
            if _field in normalized:
                redacted_payload[_field] = normalized[_field]
        restoration_policy = None
        if scope is not None:
            try:
                scope.flush()
                placeholder_map = scope.mapping()
            except ConversationVaultError as exc:
                raise _conversation_error(exc) from None
            restoration_policy = _conversation_restoration_policy(
                scope.vault.max_entries
            )
        model = str(normalized.get("model", DEFAULT_MODEL))
        completion_digest = sha256_text(f"{request_id}:{model}")
        return RedactedChatRequest(
            payload=redacted_payload,
            request_id=request_id,
            completion_id=f"chatcmpl-{completion_digest[:24]}",
            created=int(completion_digest[:8], 16),
            model=model,
            stream=bool(normalized.get("stream", False)),
            placeholder_map=placeholder_map,
            receipt_id=self.receipt_id_factory(),
            restoration_policy=restoration_policy,
            entity_counts=dict(counts),
        )

    def receipt_summary(self, prepared: RedactedChatRequest) -> ProxyRedactionSummary:
        """Return the value-free redaction summary of a prepared request."""
        return ProxyRedactionSummary(
            receipt_id=prepared.receipt_id,
            policy=self.policy,
            redaction_model=self.redaction_model,
            entity_counts=dict(prepared.entity_counts),
            placeholder_count=len(prepared.placeholder_map),
            route=prepared.route,
        )

    def route(
        self,
        prepared: RedactedChatRequest,
        *,
        transport: Optional[ChatTransport] = None,
        task: Any = PROXY_TASK,
        api_shapes: Iterable[ApiShape] = CHAT_COMPLETIONS_API_SHAPES,
    ) -> RoutedTransport:
        """Resolve one prepared request to a route decision and its transport.

        :meth:`prepare` runs the outbound tripwire on every redacted text leaf
        and refuses the request when it finds anything, so the decision is
        resolved with ``tripwire_passed=True``. With an audit sink, the
        decision is recorded before this method returns or raises; attach
        ``routed.evidence`` to the request (``dataclasses.replace(prepared,
        route=routed.evidence)``) so its receipt names the route.

        Args:
            prepared: The redacted request.
            transport: Injected transport to use instead of ``self.transport``
                when no route table is configured.
            task: Task the request names, usually ``request_task("proxy",
                headers)``; ``chat`` by default.
            api_shapes: API shapes the route may call; an allowed provider
                that speaks another shape is refused with
                ``api_shape_unsupported``. ``openai_chat`` and
                ``openmed_local`` by default; the Decisions route passes
                ``openai_decisions``.

        Returns:
            The ``allow`` decision and the transport that serves it.

        Raises:
            PrivacyProxyConfigurationError: Before any transport call, with
                ``missing_transport`` when nothing is configured, or with the
                router's reason code (for example ``no_route``) when the
                request is denied. The error carries no request content.
        """
        if self._route_binding is not None:
            binding = self._route_binding
        else:
            active_transport = transport or self.transport
            if isinstance(active_transport, _MissingTransport):
                raise PrivacyProxyConfigurationError()
            binding = injected_transport_binding(
                active_transport, audit_sink=self.audit_sink
            )
        try:
            return binding.select(
                proxy_route_context(prepared.model, task=task, tripwire_passed=True),
                api_shapes=api_shapes,
                request_id=prepared.request_id,
            )
        except ModelRouteDenied as exc:
            raise PrivacyProxyConfigurationError(reason_code=exc.reason_code) from None

    def _open_conversation(
        self, conversation_id: Optional[str]
    ) -> Optional[ConversationScope]:
        if conversation_id is None:
            return None
        if self.conversation_vault is None:
            raise PrivacyProxyRequestError(reason_code="conversation_vault_disabled")
        try:
            return self.conversation_vault.open(conversation_id)
        except ConversationVaultError as exc:
            raise _conversation_error(exc) from None

    async def call(
        self,
        prepared: RedactedChatRequest,
        *,
        transport: Optional[ChatTransport] = None,
        routed: Optional[RoutedTransport] = None,
    ) -> Any:
        """Call the routed transport with only the redacted request.

        Args:
            prepared: The redacted request.
            transport: Injected transport, used when no route table is
                configured.
            routed: A decision already made by :meth:`route`; when omitted,
                the request is routed here first.

        Returns:
            The transport result.

        Raises:
            PrivacyProxyConfigurationError: When routing refuses the request.
            PrivacyProxyTransportError: When the transport fails.
        """
        if routed is None:
            routed = self.route(prepared, transport=transport)
        active_transport = routed.transport
        try:
            result = routed.run(lambda: _invoke_transport(active_transport, prepared))
            if inspect.isawaitable(result):
                result = await result
            return result
        except PrivacyProxyError:
            raise
        except Exception:
            raise PrivacyProxyTransportError() from None

    def restore_completion(
        self,
        response: Any,
        prepared: RedactedChatRequest,
        *,
        signing_key: Optional[SigningKey] = None,
    ) -> dict[str, Any]:
        """Restore a non-streaming transport response into OpenAI shape.

        The result carries the request's policy receipt as a top-level
        ``openmed_receipt`` object. With ``signing_key`` the receipt is signed
        and binds keyed digests of the redacted request and the transport
        response; without it the receipt is unsigned.

        Args:
            response: The transport response.
            prepared: The prepared request.
            signing_key: Active receipt signing key, if configured.

        Returns:
            An OpenAI-shaped ``chat.completion`` mapping.

        Raises:
            PrivacyProxyResponseError: If the response cannot be restored.
        """
        completion = self._restored_completion(response, prepared)
        value = (
            response.text
            if isinstance(response, PrivacyGatewayTransportResponse)
            else response
        )
        content = {"redacted_request": _canonical_json(prepared.payload)}
        response_text = _response_digest_text(value)
        if response_text is not None:
            content["transport_response"] = response_text
        receipt = proxy_policy_receipt(
            self.receipt_summary(prepared),
            restored_placeholders=len(_placeholder_tokens(value)),
            stream=False,
            issued_at=receipt_issued_at(time.time()),
            signing_key=signing_key,
            content=content,
        )
        completion[PROXY_RECEIPT_MEMBER] = receipt.to_dict()
        return completion

    def _restored_completion(
        self,
        response: Any,
        prepared: RedactedChatRequest,
    ) -> dict[str, Any]:
        """Restore a non-streaming response without attaching a receipt."""
        if self.reasoning_fields == REASONING_FIELDS_DROP:
            response = _drop_choice_reasoning(response)
        restored = self.restore_value(response, prepared)
        if isinstance(restored, Mapping) and _has_choices(restored):
            result = dict(restored)
            result.pop(PROXY_RECEIPT_MEMBER, None)
            result.setdefault("id", prepared.completion_id)
            result.setdefault("object", "chat.completion")
            result.setdefault("created", prepared.created)
            result.setdefault("model", prepared.model)
            return result
        try:
            content = _transport_content(restored)
        except PrivacyProxyError:
            raise
        except Exception:
            raise PrivacyProxyResponseError() from None
        return _completion_response(
            content,
            completion_id=prepared.completion_id,
            created=prepared.created,
            model=prepared.model,
        )

    def restore_value(self, response: Any, prepared: RedactedChatRequest) -> Any:
        """Restore placeholders in a non-streaming transport response tree."""
        try:
            value = (
                response.text
                if isinstance(response, PrivacyGatewayTransportResponse)
                else response
            )
            state = InboundRestorationState(
                prepared.request_id,
                prepared.placeholder_map,
                policy=prepared.restoration_policy,
            )
            with InboundPlaceholderRestorer(
                state, policy=prepared.restoration_policy
            ) as restorer:
                restored = restorer.restore(value)
                if isinstance(value, Mapping) and isinstance(restored, Mapping):
                    restored = _restore_tool_arguments(restored, value, restorer)
                return restored
        except InboundRestorationError as exc:
            raise PrivacyProxyResponseError(
                reason_code=getattr(exc, "reason_code", "response_rejected")
            ) from None
        except PrivacyProxyError:
            raise
        except Exception:
            raise PrivacyProxyResponseError() from None

    async def stream_events(
        self,
        response: Any,
        prepared: RedactedChatRequest,
        *,
        signing_key: Optional[SigningKey] = None,
    ) -> AsyncIterable[dict[str, Any] | object]:
        """Yield restored OpenAI-compatible chunks and a final ``[DONE]`` marker.

        The last chunk before ``[DONE]`` carries the request's policy receipt
        under ``openmed_receipt`` with an empty ``choices`` list. It is sent
        exactly once, also when the transport ends without a finish reason.
        ``[DONE]`` markers from the transport are not forwarded early: the
        proxy sends a single one after the receipt. A stream that fails sends
        an error event instead, with no receipt and no ``[DONE]``.

        Args:
            response: The transport response or chunk iterable.
            prepared: The prepared request.
            signing_key: Active receipt signing key, if configured; it signs
                the receipt and binds a keyed digest of the redacted request.

        Yields:
            Chunk mappings, then the ``[DONE]`` sentinel.

        Raises:
            PrivacyProxyResponseError: If a chunk cannot be restored.
            PrivacyProxyTimeoutError: If the stream bound passes.
        """
        async for event in self._stream_state_events(
            response,
            _StreamState(
                prepared, drop_reasoning=self.reasoning_fields == REASONING_FIELDS_DROP
            ),
            signing_key=signing_key,
        ):
            yield event

    async def _stream_state_events(
        self,
        response: Any,
        state: _StreamState,
        *,
        signing_key: Optional[SigningKey] = None,
    ) -> AsyncIterable[dict[str, Any] | object]:
        prepared = state.prepared
        try:
            async for item in _bounded_items(
                _iterate_response(response),
                self.limits.max_stream_seconds,
            ):
                for event in _stream_item_events(item, state):
                    if event is _DONE:
                        continue
                    state.emitted = True
                    if _event_finishes(cast(dict[str, Any], event)):
                        state.finish_sent = True
                    yield _without_receipt_member(cast(dict[str, Any], event))

            tail = state.raw_restorer.finish()
            if tail:
                yield _raw_stream_chunk(tail, state)
            for path, restorer in state.mapping_restorers.items():
                tail = restorer.finish()
                if tail:
                    yield _restorer_tail_chunk(path, tail, state)
            for choice_index in dict.fromkeys(k[0] for k in state.tool_call_restorers):
                tool_calls = _finish_tool_call_arguments(state, choice_index)
                if tool_calls:
                    yield _tool_call_stream_chunk(choice_index, tool_calls, state)
            if not state.finish_sent:
                state.finish_sent = True
                yield _finish_stream_chunk(state)
            receipt = proxy_policy_receipt(
                self.receipt_summary(prepared),
                restored_placeholders=len(state.seen_placeholders),
                stream=True,
                issued_at=receipt_issued_at(time.time()),
                signing_key=signing_key,
                content={"redacted_request": _canonical_json(prepared.payload)},
            )
            yield receipt_stream_chunk(
                receipt,
                completion_id=prepared.completion_id,
                created=prepared.created,
                model=prepared.model,
            )
            state.done_sent = True
            yield _DONE
        except PrivacyProxyError:
            raise
        except Exception:
            raise PrivacyProxyResponseError() from None

    def _redact_value(
        self,
        text: str,
        *,
        path: tuple[str, ...],
        request_id: str,
        placeholder_map: dict[str, str],
        counts: Optional[dict[str, int]] = None,
        assign: Optional[_PlaceholderAssigner] = None,
    ) -> str:
        """Redact one text leaf and merge its mapping into this request.

        ``assign`` returns the placeholder for a ``(category, surface)`` pair;
        conversation turns pass the vault's. Without it, placeholders are
        derived from the request id and the leaf's JSON path.
        """
        if not text:
            return text
        safe_path = ".".join(path) or "root"
        field_request_id = f"{request_id}:{sha256_text(safe_path)[:8]}"
        try:
            detected = _call_detector(
                self.extractor,
                text,
                model_name=self.redaction_model,
                confidence_threshold=self.policy.detector_confidence_floor,
                use_smart_merging=True,
                lang="en",
                normalize_accents=None,
            )
            entities = coerce_gateway_entities(detected, text)
            self.policy.enforce(entities)
            if assign is None:
                session = redact_text(text, entities, request_id=field_request_id)
                redacted_text = session.redacted_text
                leaf_map = session.placeholder_map
            else:
                redacted_text, leaf_map = _assign_placeholders(text, entities, assign)
            residual = _call_detector(
                self.tripwire_extractor,
                redacted_text,
                model_name=self.redaction_model,
                confidence_threshold=0.0,
                use_smart_merging=True,
                lang="en",
                normalize_accents=None,
            )
            residual_entities = coerce_gateway_entities(
                residual,
                redacted_text,
            )
            if residual_entities:
                raise PrivacyTripwireViolation(
                    "Outbound tripwire detected residual PHI",
                    reason_code="outbound_tripwire_detected",
                )
        except PrivacyGatewayError as exc:
            raise PrivacyProxyRedactionError(
                reason_code=getattr(exc, "reason_code", "redaction_failed")
            ) from None
        except ConversationVaultError as exc:
            raise _conversation_error(exc) from None
        except Exception:
            raise PrivacyProxyRedactionError() from None

        for placeholder, original in leaf_map.items():
            # A conversation reuses a placeholder for a repeated identifier.
            if placeholder_map.get(placeholder, original) != original or (
                assign is None and placeholder in placeholder_map
            ):
                raise PrivacyProxyRedactionError(reason_code="placeholder_collision")
            placeholder_map[placeholder] = original
        if counts is not None:
            merged = merge_entity_counts(counts, entity_counts(entities))
            counts.clear()
            counts.update(merged)
        return redacted_text


def create_app(
    *,
    transport: Optional[ChatTransport] = None,
    extractor: Optional[EntityExtractor] = None,
    tripwire_extractor: Optional[EntityExtractor] = None,
    policy: Optional[PrivacyGatewayPolicy] = None,
    redaction_model: str = DEFAULT_REDACTION_MODEL,
    models: Optional[Sequence[str]] = None,
    trusted_hosts: Optional[Sequence[str]] = None,
    operational_limits: Optional[OperationalLimits] = None,
    limits: Optional[PrivacyProxyLimits] = None,
    auth_config: Optional[ServiceAuthConfig] = None,
    route_table: Optional[RouteTable] = None,
    upstreams: Optional[Mapping[str, ChatTransport]] = None,
    resilience: Optional[ResilienceManager] = None,
    receipt_signing_keyring: Optional[SigningKeyResolver] = None,
    audit_sink: Any = None,
    metrics_enabled: Optional[bool] = None,
    reasoning_fields: str = REASONING_FIELDS_RESTORE,
    conversation_vault: Optional[ConversationVault] = None,
) -> FastAPI:
    """Create an import-safe local privacy-proxy FastAPI application.

    ``transport`` receives a copied, JSON-compatible request mapping and may
    be synchronous or asynchronous.  For streaming requests it may return a
    synchronous or asynchronous iterable of text chunks or OpenAI-style
    response chunks.  Omitting it leaves the app healthy but makes completion
    requests fail closed without attempting any network call.  A transport
    that accepts a ``metadata`` keyword finds the API shape of the request in
    ``metadata["api"]``: ``chat.completions``, ``responses``, ``embeddings``
    or ``decisions``.

    Every completion request is resolved to a model-router decision on the
    ``proxy`` surface before any transport is called.  With ``route_table``,
    the decision picks the provider and its transport from ``upstreams``; a
    denied request returns ``503 privacy_proxy_not_configured`` with the
    router's reason code and calls nothing.  The task comes from the
    ``x-openmed-task`` header, ``chat`` when it is absent.  With only
    ``transport``, the transport serves every task and model alias as the
    ``local_only`` provider ``injected-transport``.

    Untrusted ``Host`` headers, missing or invalid credentials (when auth is
    enabled) and oversized bodies are rejected in that order, before the body
    is parsed.  Each security argument left as ``None`` is read from the
    environment with a safe default.

    Args:
        transport: Injected local inference transport.
        extractor: PHI extractor used to redact request text.
        tripwire_extractor: Residual-PHI check run on redacted text.
        policy: Privacy-gateway policy applied to detected entities.
        redaction_model: Model name passed to the default extractor.
        models: Model ids advertised by ``GET /v1/models``. Defaults to
            ``OPENMED_PRIVACY_PROXY_MODELS`` or the single local model.
        trusted_hosts: Allowed ``Host`` names. Defaults to
            ``OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS`` or loopback only.
        operational_limits: Request-byte bound. Defaults to
            ``OPENMED_PRIVACY_PROXY_MAX_REQUEST_BYTES`` or 16 MiB.
        limits: Message, text and streaming bounds. Defaults to the
            ``OPENMED_PRIVACY_PROXY_MAX_*`` settings.
        auth_config: Authentication settings. Defaults to the shared
            ``OPENMED_SERVICE_AUTH_*`` settings, which are off unless enabled.
        route_table: Model-router table that decides every request. Mutually
            exclusive with ``transport``.
        upstreams: Transport for each provider id in ``route_table``.
        resilience: Optional resilience manager whose circuit breakers decide
            fallback between a route's providers and record every upstream
            call. Requires ``route_table``.
        receipt_signing_keyring: Keyring whose active key signs response
            receipts. Defaults to the shared
            ``OPENMED_SERVICE_RECEIPT_SIGNING_*`` settings; without either,
            receipts are unsigned.
        audit_sink: Optional audit chain or sink that receives one
            value-free ``model_route.decision`` event per routing decision,
            including denials. Each receipt then names the event's entry hash.
        metrics_enabled: Serve value-free Prometheus counters at
            ``GET /metrics``. Defaults to
            ``OPENMED_PRIVACY_PROXY_METRICS_ENABLED`` or off.
        reasoning_fields: Handling of the unsigned ``reasoning_content`` and
            ``reasoning`` fields on the chat route. ``"restore"`` (default)
            restores placeholders in them like ``content``; ``"drop"`` removes
            them from responses and from assistant messages in requests.
        conversation_vault: Opt-in conversation vault. With it, requests
            that send ``x-openmed-conversation-id`` keep placeholders across
            turns, and ``DELETE /v1/openmed/conversations/{conversation_id}``
            is served. Without it, that header is refused.

    Returns:
        The configured FastAPI application.

    Raises:
        ValueError: If a security setting or reasoning_fields is invalid, or if ``transport`` and
            ``route_table`` are both set. Messages name the setting and never
            echo its value.
        ModelProviderError: If ``upstreams`` names an undeclared provider.
    """
    if reasoning_fields not in REASONING_FIELDS_MODES:
        raise ValueError("reasoning_fields must be 'restore' or 'drop'")
    hosts = resolve_trusted_hosts(trusted_hosts)
    request_limits = operational_limits or privacy_proxy_request_limits_from_env()
    auth = ServiceAuth(
        resolve_auth_config(auth_config),
        error_response=_auth_error_response,
    )
    fastapi_app = FastAPI(
        title="OpenMed Local Privacy Proxy",
        description="OpenAI-compatible local redaction boundary.",
        version="1",
    )
    proxy = PrivacyProxy(
        transport=transport,
        extractor=extractor,
        tripwire_extractor=tripwire_extractor,
        policy=policy,
        redaction_model=redaction_model,
        limits=limits or privacy_proxy_limits_from_env(),
        route_table=route_table,
        upstreams=upstreams,
        resilience=resilience,
        audit_sink=audit_sink,
        reasoning_fields=reasoning_fields,
        conversation_vault=conversation_vault,
    )
    fastapi_app.state.privacy_proxy = proxy
    fastapi_app.state.privacy_proxy_transport = transport
    fastapi_app.state.receipt_signing = (
        receipt_signing_keyring
        if receipt_signing_keyring is not None
        else receipt_signing_keyring_from_env()
    )
    fastapi_app.state.privacy_proxy_models = resolve_models(models)
    fastapi_app.state.trusted_hosts = hosts
    fastapi_app.state.operational_limits = request_limits
    fastapi_app.state.auth = auth
    if metrics_enabled is None:
        metrics_enabled = privacy_proxy_metrics_enabled_from_env()
    fastapi_app.state.privacy_proxy_metrics = (
        PrivacyProxyMetrics() if metrics_enabled else None
    )

    # Starlette runs the last-added middleware first, so the order below is
    # trusted host, then authentication, then the buffered body bound.  The
    # header-only checks reject a request before any body bytes are read.
    fastapi_app.add_middleware(BoundedRequestBodyMiddleware, limits=request_limits)
    if auth.enabled:

        @fastapi_app.middleware("http")
        async def _auth_middleware(request: Request, call_next: Any) -> Any:
            return await auth.dispatch(request, call_next)

    fastapi_app.add_middleware(
        ErrorEnvelopeTrustedHostMiddleware,
        allowed_hosts=hosts,
        www_redirect=False,
    )
    from .messages import MESSAGES_COMPATIBILITY_PATH as _MESSAGES_ALIAS
    from .messages import MESSAGES_PATH as _MESSAGES_V1

    # Outermost, so host, authentication and body-limit rejections on an SDK
    # route are re-rendered in that route's error shape too.
    fastapi_app.add_middleware(
        _SdkErrorShapeMiddleware,
        route_apis={
            CHAT_COMPLETIONS_PATH: CHAT_COMPLETIONS_API,
            CHAT_COMPLETIONS_COMPATIBILITY_PATH: CHAT_COMPLETIONS_API,
            _MESSAGES_V1: _MESSAGES_API,
            _MESSAGES_ALIAS: _MESSAGES_API,
            **dict.fromkeys(_OPENAI_SHAPED_ROUTE_PATHS, CHAT_COMPLETIONS_API),
        },
    )

    @fastapi_app.get("/health")
    async def health() -> dict[str, Any]:
        """Return local readiness without invoking a model or transport."""
        return {
            "status": "ok",
            "transport_configured": getattr(
                fastapi_app.state,
                "privacy_proxy_transport",
                None,
            )
            is not None
            or proxy.route_table is not None,
        }

    @fastapi_app.get("/v1/models")
    async def list_models(request: Request) -> Any:
        """List the advertised model ids without invoking a model or transport."""
        model_ids: tuple[str, ...] = request.app.state.privacy_proxy_models
        if request.headers.get("anthropic-version"):
            data = [
                {
                    "type": "model",
                    "id": model_id,
                    "display_name": model_id,
                    "created_at": _MODEL_CREATED_AT,
                }
                for model_id in model_ids
            ]
            return {
                "data": data,
                "has_more": False,
                "first_id": data[0]["id"] if data else None,
                "last_id": data[-1]["id"] if data else None,
            }
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "openmed",
                }
                for model_id in model_ids
            ],
        }

    if fastapi_app.state.privacy_proxy_metrics is not None:

        @fastapi_app.get("/metrics", include_in_schema=False)
        async def metrics(request: Request) -> Response:
            """Return proxy counters in the Prometheus text format."""
            registry: PrivacyProxyMetrics = request.app.state.privacy_proxy_metrics
            return Response(
                content=registry.render(),
                media_type=PROMETHEUS_CONTENT_TYPE,
            )

    async def chat_completions(request: Request) -> Any:
        metrics: Optional[PrivacyProxyMetrics] = getattr(
            request.app.state,
            "privacy_proxy_metrics",
            None,
        )
        api_shape = "chat_completions"
        payload: Any = None
        try:
            payload = await _read_json_payload(request)
            if payload.get("stream") is True:
                api_shape = "chat_completions_stream"
            active_proxy: PrivacyProxy = request.app.state.privacy_proxy
            active_transport = getattr(
                request.app.state,
                "privacy_proxy_transport",
                active_proxy.transport,
            )
            if active_transport is None and active_proxy.route_table is None:
                raise PrivacyProxyConfigurationError()
            conversation_ids = request.headers.getlist(CONVERSATION_ID_HEADER)
            if len(conversation_ids) > 1:
                raise PrivacyProxyRequestError(reason_code="conversation_id_invalid")
            prepared = active_proxy.prepare(
                payload,
                request_id_header=request.headers.get(_REQUEST_ID_HEADER),
                conversation_id=conversation_ids[0] if conversation_ids else None,
            )
            if metrics is not None:
                metrics.record_placeholders(
                    direction="outbound",
                    count=len(prepared.placeholder_map),
                )
            # Resolve the receipt key before any transport call, so an
            # unusable keyring fails closed without sending the request.
            signing_key = _receipt_signing_key(request.app.state)
            routed = active_proxy.route(
                prepared,
                transport=active_transport,
                task=request_task(RouteSurface.PROXY, request.headers),
            )
            prepared = replace(prepared, route=routed.evidence)
            result = await active_proxy.call(prepared, routed=routed)
            if prepared.stream:
                return StreamingResponse(
                    _stream_body(
                        active_proxy, result, prepared, signing_key, metrics=metrics
                    ),
                    media_type="text/event-stream",
                    headers={
                        "cache-control": "no-cache",
                        "x-privacy-proxy": "local",
                        "x-request-id": prepared.request_id,
                        PROXY_RECEIPT_ID_HEADER: prepared.receipt_id,
                    },
                )
            response = active_proxy.restore_completion(
                result,
                prepared,
                signing_key=signing_key,
            )
            if metrics is not None:
                metrics.record_placeholders(
                    direction="inbound",
                    count=_count_placeholders(result),
                )
                metrics.record_request(api_shape=api_shape, outcome="redacted")
            return JSONResponse(
                response,
                headers={
                    "x-privacy-proxy": "local",
                    "x-request-id": prepared.request_id,
                    PROXY_RECEIPT_ID_HEADER: prepared.receipt_id,
                },
            )
        except PrivacyProxyError as exc:
            _record_error(metrics, api_shape, exc)
            return _error_response(exc, request_id=_error_request_id(request, payload))
        except Exception:
            _record_error(metrics, api_shape, PrivacyProxyError())
            return _error_response(
                PrivacyProxyError(), request_id=_error_request_id(request, payload)
            )

    fastapi_app.add_api_route(
        CHAT_COMPLETIONS_PATH,
        chat_completions,
        methods=["POST"],
        name="chat_completions_v1",
    )
    fastapi_app.add_api_route(
        CHAT_COMPLETIONS_COMPATIBILITY_PATH,
        chat_completions,
        methods=["POST"],
        name="chat_completions_compatibility",
        include_in_schema=False,
    )

    # Deferred: the route modules below build on this module's helpers.
    from .decisions import (
        DECISIONS_COMPATIBILITY_PATH,
        DECISIONS_PATH,
        decisions_endpoint,
    )
    from .embeddings_api import (
        EMBEDDINGS_COMPATIBILITY_PATH,
        EMBEDDINGS_PATH,
        embeddings_endpoint,
    )
    from .responses_api import (
        RESPONSES_COMPATIBILITY_PATH,
        RESPONSES_PATH,
        responses_endpoint,
    )

    fastapi_app.add_api_route(
        RESPONSES_PATH,
        responses_endpoint,
        methods=["POST"],
        name="responses_v1",
    )
    fastapi_app.add_api_route(
        RESPONSES_COMPATIBILITY_PATH,
        responses_endpoint,
        methods=["POST"],
        name="responses_compatibility",
        include_in_schema=False,
    )
    fastapi_app.add_api_route(
        EMBEDDINGS_PATH,
        embeddings_endpoint,
        methods=["POST"],
        name="embeddings_v1",
    )
    fastapi_app.add_api_route(
        EMBEDDINGS_COMPATIBILITY_PATH,
        embeddings_endpoint,
        methods=["POST"],
        name="embeddings_compatibility",
        include_in_schema=False,
    )
    fastapi_app.add_api_route(
        DECISIONS_PATH,
        decisions_endpoint,
        methods=["POST"],
        name="decisions_v1",
    )
    fastapi_app.add_api_route(
        DECISIONS_COMPATIBILITY_PATH,
        decisions_endpoint,
        methods=["POST"],
        name="decisions_compatibility",
        include_in_schema=False,
    )

    from .messages import (
        MESSAGES_COMPATIBILITY_PATH,
        MESSAGES_PATH,
        messages_stream_body,
        prepare_messages_request,
        restore_messages_response,
    )

    async def messages(request: Request) -> Any:
        try:
            payload = await _read_json_payload(request)
            active_proxy: PrivacyProxy = request.app.state.privacy_proxy
            active_transport = getattr(
                request.app.state,
                "privacy_proxy_transport",
                active_proxy.transport,
            )
            if active_transport is None and active_proxy.route_table is None:
                raise PrivacyProxyConfigurationError()
            prepared = prepare_messages_request(
                active_proxy,
                payload,
                request_id=_stable_request_id(
                    payload, request.headers.get(_REQUEST_ID_HEADER)
                ),
            )
            # Routed like the other API shapes: a route-table provider must
            # speak the Messages API, or be the in-process transport.
            routed = active_proxy.route(
                prepared,
                transport=active_transport,
                task=request_task(RouteSurface.PROXY, request.headers),
                api_shapes=MESSAGES_API_SHAPES,
            )
            prepared = replace(prepared, route=routed.evidence)
            result = await active_proxy.call(prepared, routed=routed)
            if prepared.stream:
                return StreamingResponse(
                    messages_stream_body(active_proxy, result, prepared),
                    media_type="text/event-stream",
                    headers={
                        "cache-control": "no-cache",
                        "x-privacy-proxy": "local",
                        "x-request-id": prepared.request_id,
                    },
                )
            return JSONResponse(
                restore_messages_response(active_proxy, result, prepared),
                headers={
                    "x-privacy-proxy": "local",
                    "x-request-id": prepared.request_id,
                },
            )
        except PrivacyProxyError as exc:
            return _error_response(exc, api=_MESSAGES_API)
        except Exception:
            return _error_response(PrivacyProxyError(), api=_MESSAGES_API)

    fastapi_app.add_api_route(
        MESSAGES_PATH, messages, methods=["POST"], name="messages_v1"
    )
    fastapi_app.add_api_route(
        MESSAGES_COMPATIBILITY_PATH,
        messages,
        methods=["POST"],
        name="messages_compatibility",
        include_in_schema=False,
    )

    if conversation_vault is not None:

        async def delete_conversation(conversation_id: str) -> Response:
            """Clear one conversation's placeholders. Idempotent."""
            try:
                conversation_vault.delete(conversation_id)
            except ConversationVaultError as exc:
                return _error_response(_conversation_error(exc))
            return Response(status_code=204)

        fastapi_app.add_api_route(
            CONVERSATION_PATH,
            delete_conversation,
            methods=["DELETE"],
            name="delete_conversation",
            status_code=204,
        )
    return fastapi_app


async def _bounded_items(
    items: AsyncIterator[Any],
    max_seconds: float,
) -> AsyncIterator[Any]:
    """Yield transport items until the streaming wall-clock bound passes.

    Asynchronous transports are cancelled at the deadline.  A synchronous
    iterator cannot be interrupted while it blocks, so the bound is checked
    again after each item arrives and a late item is dropped, not emitted.
    """
    deadline = time.monotonic() + max_seconds
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PrivacyProxyTimeoutError()
            try:
                item = await asyncio.wait_for(items.__anext__(), timeout=remaining)
            except StopAsyncIteration:
                return
            except asyncio.TimeoutError:
                raise PrivacyProxyTimeoutError() from None
            if time.monotonic() >= deadline:
                raise PrivacyProxyTimeoutError()
            yield item
    finally:
        aclose = getattr(items, "aclose", None)
        if callable(aclose):
            await aclose()


def _receipt_signing_key(app_state: Any) -> Optional[SigningKey]:
    """Return the active receipt signing key, or ``None`` when unconfigured."""
    resolver = getattr(app_state, "receipt_signing", None)
    if resolver is None:
        return None
    try:
        return resolver.current().signing_key()
    except SigningKeyError:
        raise PrivacyProxyConfigurationError(
            reason_code="receipt_key_unavailable"
        ) from None


def _configured_transport(
    request: Request, proxy: PrivacyProxy
) -> Optional[ChatTransport]:
    """Return the injected transport, refusing a proxy with nothing configured.

    Raises:
        PrivacyProxyConfigurationError: With ``missing_transport`` when neither
            a transport nor a route table is configured, before the request
            body is redacted or any transport is called.
    """
    transport = getattr(request.app.state, "privacy_proxy_transport", None)
    if transport is None and proxy.route_table is None:
        raise PrivacyProxyConfigurationError()
    return transport


def _route_prepared(
    request: Request,
    proxy: PrivacyProxy,
    prepared: RedactedChatRequest,
    transport: Optional[ChatTransport],
) -> tuple[RedactedChatRequest, RoutedTransport]:
    """Route a prepared request and attach the decision for its receipt.

    The task comes from the ``x-openmed-task`` header (``chat`` without it).
    With an audit sink, the decision is recorded before this returns or
    raises.

    Returns:
        The request with its ``route`` evidence, and the routed transport.

    Raises:
        PrivacyProxyConfigurationError: With the router's reason code when
            the request is denied; nothing is sent.
    """
    routed = proxy.route(
        prepared,
        transport=transport,
        task=request_task(RouteSurface.PROXY, request.headers),
    )
    return replace(prepared, route=routed.evidence), routed


async def _read_json_payload(request: Request) -> Mapping[str, Any]:
    """Return the JSON object body or raise a coded media-type/JSON error."""
    content_types = request.headers.getlist("content-type")
    if len(content_types) != 1:
        raise _UnsupportedRequestMediaTypeError()
    try:
        _normalize_content_type(content_types[0])
    except UnsupportedContentTypeError:
        raise _UnsupportedRequestMediaTypeError() from None
    try:
        payload = await request.json()
    except (TypeError, ValueError):
        raise PrivacyProxyRequestError(reason_code="invalid_json") from None
    if not isinstance(payload, Mapping):
        raise PrivacyProxyRequestError()
    return payload


async def _stream_body(
    proxy: PrivacyProxy,
    response: Any,
    prepared: RedactedChatRequest,
    signing_key: Optional[SigningKey] = None,
    *,
    metrics: Optional[PrivacyProxyMetrics] = None,
) -> AsyncIterable[bytes]:
    """Encode restored response chunks as server-sent events."""
    state = _StreamState(
        prepared, drop_reasoning=proxy.reasoning_fields == REASONING_FIELDS_DROP
    )
    recorded = False
    try:
        async for event in proxy._stream_state_events(
            response, state, signing_key=signing_key
        ):
            if event is _DONE:
                yield b"data: [DONE]\n\n"
            else:
                yield f"data: {json.dumps(event, separators=(',', ':'))}\n\n".encode(
                    "utf-8"
                )
        if metrics is not None:
            metrics.record_placeholders(
                direction="inbound",
                count=len(state.seen_placeholders),
            )
            metrics.record_request(
                api_shape="chat_completions_stream",
                outcome="redacted",
            )
        recorded = True
    except PrivacyProxyError as exc:
        _record_error(metrics, "chat_completions_stream", exc)
        recorded = True
        error = _error_payload(exc)
        yield f"data: {json.dumps(error, separators=(',', ':'))}\n\n".encode("utf-8")
    finally:
        # A client that disconnects mid-stream closes this generator early.
        if not recorded and metrics is not None:
            metrics.record_request(
                api_shape="chat_completions_stream",
                outcome="failed",
                reason="client_disconnected",
            )


def _record_error(
    metrics: Optional[PrivacyProxyMetrics],
    api_shape: str,
    exc: PrivacyProxyError,
) -> None:
    """Count a refused (4xx) or failed (5xx) request by its reason code."""
    if metrics is None:
        return
    metrics.record_request(
        api_shape=api_shape,
        outcome="refused" if exc.status_code < 500 else "failed",
        reason=exc.reason_code,
    )


def _count_placeholders(value: Any) -> int:
    """Count placeholder tokens in a transport response without recursion."""
    if isinstance(value, PrivacyGatewayTransportResponse):
        value = value.text
    total = 0
    pending: list[Any] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, bytes):
            item = item.decode("utf-8", errors="replace")
        if isinstance(item, str):
            total += len(_PLACEHOLDER_PATTERN.findall(item))
        elif isinstance(item, Mapping):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    return total


def _validate_request_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise PrivacyProxyRequestError()
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise PrivacyProxyRequestError(reason_code="messages_required")
    for message in messages:
        if not isinstance(message, Mapping):
            raise PrivacyProxyRequestError(reason_code="invalid_message")
        role = message.get("role")
        if not isinstance(role, str) or not role.strip():
            raise PrivacyProxyRequestError(reason_code="message_role_required")
        if "content" not in message and not any(
            key in message for key in ("tool_calls", "function_call")
        ):
            raise PrivacyProxyRequestError(reason_code="message_content_required")
    model = payload.get("model", DEFAULT_MODEL)
    if not isinstance(model, str) or not model.strip():
        raise PrivacyProxyRequestError(reason_code="model_invalid")
    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise PrivacyProxyRequestError(reason_code="stream_invalid")
    if "reasoning_effort" in payload and not (
        isinstance(payload["reasoning_effort"], str)
        and _SETTING_TOKEN.fullmatch(payload["reasoning_effort"])
    ):
        raise PrivacyProxyRequestError(reason_code="reasoning_effort_invalid")
    return dict(payload)


def _without_reasoning(message: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in message.items()
        if str(key) not in _REASONING_KEYS
    }


def _drop_choice_reasoning(response: Any) -> Any:
    """Remove reasoning fields from each choice before anything restores them."""
    if not isinstance(response, Mapping):
        return response
    choices = response.get("choices")
    if not isinstance(choices, list):
        return response
    cleaned: list[Any] = []
    for choice in choices:
        if isinstance(choice, Mapping):
            choice = {
                str(key): _without_reasoning(value)
                if str(key) in ("message", "delta") and isinstance(value, Mapping)
                else value
                for key, value in choice.items()
            }
        cleaned.append(choice)
    return {**dict(response), "choices": cleaned}


def _enforce_request_limits(
    payload: Mapping[str, Any],
    limits: PrivacyProxyLimits,
) -> None:
    """Reject oversized work before any extractor or transport call."""
    if len(payload["messages"]) > limits.max_messages:
        raise PrivacyProxyLimitError(reason_code="message_count_exceeded")
    _enforce_text_limit(payload, limits)


def _enforce_text_limit(payload: Any, limits: PrivacyProxyLimits) -> None:
    """Reject a payload whose redactable text exceeds ``max_text_chars``."""
    # Count the same string leaves that ``_walk_json_strings`` redacts, without
    # recursion so deeply nested payloads cannot exhaust the stack here.
    total = 0
    pending: list[tuple[Any, tuple[str | int, ...]]] = [(payload, ())]
    while pending:
        value, path = pending.pop()
        if isinstance(value, Mapping):
            for key, child in value.items():
                child_path = (*path, str(key))
                if not (isinstance(child, str) and _is_protocol_field(child_path)):
                    pending.append((child, child_path))
        elif isinstance(value, list):
            pending.extend((child, (*path, index)) for index, child in enumerate(value))
        elif isinstance(value, str):
            total += len(value)
            if total > limits.max_text_chars:
                raise PrivacyProxyLimitError(reason_code="text_length_exceeded")


def _refuse_unsupported_content_parts(messages: Sequence[Mapping[str, Any]]) -> None:
    """Refuse the request if any message has a part other than text.

    Every message is checked before the first extractor call, so a text part
    is never redacted or forwarded when a later part or message is refused.
    Only ``messages[].content`` holds content parts; ``type`` keys elsewhere,
    such as in ``tools`` or ``tool_calls``, are not inspected.
    """
    for message_index, message in enumerate(messages):
        content = message.get("content")
        if content is None or isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise PrivacyProxyRequestError(reason_code="message_content_invalid")
        allowed = (
            _ASSISTANT_CONTENT_PART_TYPES
            if message.get("role") == "assistant"
            else _CHAT_CONTENT_PART_TYPES
        )
        for part in content:
            part_type = _check_content_part(part, allowed, message_index)
            if not isinstance(part.get(part_type), str):
                raise _UnsupportedContentPartError(
                    part_type=_INVALID_CONTENT_PART_TYPE,
                    message_index=message_index,
                )


def _check_content_part(part: Any, allowed: frozenset[str], message_index: int) -> str:
    """Reject unsupported blocks on either route before redaction or dispatch."""
    part_type = part.get("type") if isinstance(part, Mapping) else None
    if not isinstance(part_type, str) or part_type not in allowed:
        raise _UnsupportedContentPartError(
            part_type=_reportable_content_part_type(part_type),
            message_index=message_index,
        )
    if any(key in part for key in _MEDIA_CONTENT_PART_KEYS):
        raise _UnsupportedContentPartError(
            part_type=_INVALID_CONTENT_PART_TYPE, message_index=message_index
        )
    return part_type


def _reportable_content_part_type(part_type: Any) -> str:
    """Map a refused part's ``type`` to a fixed name that is safe to echo."""
    if not isinstance(part_type, str):
        return _INVALID_CONTENT_PART_TYPE
    if part_type in _REPORTABLE_CONTENT_PART_TYPES:
        return part_type
    return _UNKNOWN_CONTENT_PART_TYPE


def _validate_request_id_header(request_id_header: Optional[str]) -> None:
    if request_id_header is not None and not is_valid_request_id(request_id_header):
        raise PrivacyProxyRequestError(reason_code="request_id_invalid")


def _stable_request_id(
    payload: Mapping[str, Any],
    request_id_header: Optional[str],
) -> str:
    if request_id_header is not None:
        _validate_request_id_header(request_id_header)
        source = f"header:{request_id_header}"
    else:
        source = _canonical_json(payload)
    return sha256_text(source)[:32]


def _error_request_id(request: Request, payload: Any) -> Optional[str]:
    """Return the id a successful response would carry, or None without one.

    ``payload`` is the parsed body, or None when the request failed earlier.
    """
    header = request.headers.get(_REQUEST_ID_HEADER)
    if header is None and not isinstance(payload, Mapping):
        return None
    try:
        return _stable_request_id(payload, header)
    except (PrivacyProxyRequestError, ValueError, RecursionError):
        # An invalid header, or a body that cannot be hashed, has no stable id.
        return None


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _walk_json_strings(
    value: Any,
    redact: Callable[[str, tuple[str, ...]], str],
    path: tuple[str | int, ...] = (),
    *,
    inside_tool_arguments: bool = False,
) -> Any:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, child in value.items():
            key_text = str(key)
            child_path = (*path, key_text)
            if (
                not inside_tool_arguments
                and isinstance(child, str)
                and (
                    _is_protocol_field(child_path)
                    or _is_tool_identifier_path(child_path)
                )
            ):
                result[key_text] = child
            elif not inside_tool_arguments and _is_tool_argument_path(child_path):
                result[key_text] = _redact_tool_arguments(
                    child,
                    redact,
                    child_path,
                )
            else:
                result[key_text] = _walk_json_strings(
                    child,
                    redact,
                    child_path,
                    inside_tool_arguments=inside_tool_arguments,
                )
        return result
    if isinstance(value, list):
        return [
            _walk_json_strings(
                child,
                redact,
                (*path, index),
                inside_tool_arguments=inside_tool_arguments,
            )
            for index, child in enumerate(value)
        ]
    if isinstance(value, str):
        return redact(value, tuple(map(str, path)))
    return value


def _is_protocol_field(path: tuple[str | int, ...]) -> bool:
    match path:
        case ("model",) | ("messages", int(), "role"):
            return True
        case ("messages", int(), "content" | "tool_calls", int(), "type"):
            return True
        case ("tools", int(), "type"):
            return True
        case _:
            return False


def _is_tool_identifier_path(path: tuple[str | int, ...]) -> bool:
    """Only protocol positions can bypass redaction, never arbitrary subtrees."""
    match path:
        case ("tools", int(), "function", "name"):
            return True
        case ("messages", int(), "tool_call_id"):
            return True
        case ("messages", int(), "tool_calls", int(), "id"):
            return True
        case ("messages", int(), "tool_calls", int(), "function", "name"):
            return True
        case ("messages", int(), "function_call", "name"):
            return True
        case _:
            return False


def _is_tool_argument_path(path: tuple[str | int, ...]) -> bool:
    match path:
        case ("messages", int(), *parts) | ("choices", int(), "message", *parts):
            match parts:
                case ("function_call", "arguments") | (
                    "tool_calls",
                    int(),
                    "function",
                    "arguments",
                ):
                    return True
    return False


def _redact_tool_arguments(
    value: Any,
    redact: Callable[[str, tuple[str, ...]], str],
    path: tuple[str | int, ...],
) -> str:
    parsed = _parse_tool_arguments(value, response=False)
    redacted = _walk_json_strings(
        parsed,
        redact,
        path,
        inside_tool_arguments=True,
    )
    return _serialize_tool_arguments(redacted, response=False)


def _restore_tool_arguments(
    response: Mapping[str, Any],
    source: Mapping[str, Any],
    restorer: InboundPlaceholderRestorer,
) -> Mapping[str, Any]:
    paths = list(_tool_argument_paths(source))
    if not paths:
        return response
    parsed = [
        _parse_tool_arguments(_value_at_path(source, path), response=True)
        for path in paths
    ]
    restored = restorer.restore(parsed)
    for path, value in zip(paths, restored, strict=True):
        _set_value_at_path(
            response,
            path,
            _serialize_tool_arguments(value, response=True),
        )
    return response


def _tool_argument_paths(
    value: Any,
    path: tuple[Any, ...] = (),
) -> Iterator[tuple[Any, ...]]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = (*path, key)
            if _is_tool_argument_path(child_path):
                yield child_path
            else:
                yield from _tool_argument_paths(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _tool_argument_paths(child, (*path, index))


def _value_at_path(value: Any, path: tuple[Any, ...]) -> Any:
    for segment in path:
        value = value[segment]
    return value


def _set_value_at_path(value: Any, path: tuple[Any, ...], replacement: Any) -> None:
    for segment in path[:-1]:
        value = value[segment]
    value[path[-1]] = replacement


def _parse_tool_arguments(value: Any, *, response: bool) -> Any:
    error_type = PrivacyProxyResponseError if response else PrivacyProxyRequestError
    if not isinstance(value, str):
        raise error_type(reason_code="tool_arguments_invalid")
    try:
        return json.loads(value, parse_constant=_reject_json_constant)
    except (TypeError, ValueError):
        raise error_type(reason_code="tool_arguments_invalid") from None


def _serialize_tool_arguments(value: Any, *, response: bool) -> str:
    error_type = PrivacyProxyResponseError if response else PrivacyProxyRequestError
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        raise error_type(reason_code="tool_arguments_invalid") from None


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"unsupported JSON constant {value}")


def _call_detector(detector: EntityExtractor, text: str, **kwargs: Any) -> Any:
    try:
        signature = inspect.signature(detector)
    except (TypeError, ValueError):
        return detector(text, **kwargs)
    parameters = signature.parameters.values()
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return detector(text, **kwargs)
    accepted = {
        key: value for key, value in kwargs.items() if key in signature.parameters
    }
    return detector(text, **accepted)


def _default_extractor(text: str, **kwargs: Any) -> Any:
    import openmed

    return openmed.extract_pii(text, **kwargs)


def _invoke_transport(transport: ChatTransport, prepared: RedactedChatRequest) -> Any:
    target = transport
    stream = getattr(transport, "stream", None)
    complete = getattr(transport, "complete", None)
    if prepared.stream and callable(stream):
        target = stream
    elif not callable(target) and callable(complete):
        target = complete
    if not callable(target):
        raise PrivacyProxyTransportError(reason_code="transport_not_callable")
    metadata = {
        "request_id": prepared.request_id,
        "model": prepared.model,
        "stream": prepared.stream,
        "placeholder_count": len(prepared.placeholder_map),
        "api": prepared.api,
        "thinking_block_count": prepared.thinking_block_count,
    }
    kwargs = {
        "request_id": prepared.request_id,
        "stream": prepared.stream,
        "metadata": metadata,
    }
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return target(prepared.payload, **kwargs)
    parameters = signature.parameters.values()
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return target(prepared.payload, **kwargs)
    accepted = {
        key: value for key, value in kwargs.items() if key in signature.parameters
    }
    return target(prepared.payload, **accepted)


async def _iterate_response(response: Any) -> AsyncIterable[Any]:
    if inspect.isawaitable(response):
        response = await response
    if hasattr(response, "__aiter__"):
        async for item in response:
            yield item
        return
    if isinstance(response, (str, bytes, Mapping, PrivacyGatewayTransportResponse)):
        yield response
        return
    try:
        iterator = iter(response)
    except TypeError:
        yield response
        return
    for item in iterator:
        if inspect.isawaitable(item):
            item = await item
        yield item


def _transport_content(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, bytes):
        return response.decode("utf-8", errors="replace")
    if isinstance(response, PrivacyGatewayTransportResponse):
        return response.text
    if isinstance(response, Mapping):
        for key in ("content", "text", "response", "completion", "output"):
            if isinstance(response.get(key), str):
                return str(response[key])
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                message = first.get("message")
                if isinstance(message, Mapping) and isinstance(
                    message.get("content"), str
                ):
                    return str(message["content"])
                if isinstance(first.get("text"), str):
                    return str(first["text"])
    raise PrivacyProxyTransportError(reason_code="invalid_transport_response")


def _completion_response(
    content: str,
    *,
    completion_id: str,
    created: int,
    model: str,
) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _has_choices(response: Mapping[str, Any]) -> bool:
    return isinstance(response.get("choices"), list)


def _without_receipt_member(event: dict[str, Any]) -> dict[str, Any]:
    """Drop a transport-supplied receipt member; only the proxy issues one."""
    if PROXY_RECEIPT_MEMBER in event:
        event = dict(event)
        event.pop(PROXY_RECEIPT_MEMBER, None)
    return event


def _placeholder_tokens(value: Any) -> set[str]:
    """Return the distinct placeholder tokens in a response tree."""
    tokens: set[str] = set()
    pending: list[Any] = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, bytes):
            current = current.decode("utf-8", errors="replace")
        if isinstance(current, str):
            tokens.update(_PLACEHOLDER_PATTERN.findall(current))
        elif isinstance(current, Mapping):
            for key, child in current.items():
                pending.append(key)
                pending.append(child)
        elif isinstance(current, (list, tuple)):
            pending.extend(current)
    return tokens


def _response_digest_text(value: Any) -> Optional[str]:
    """Return the text a receipt binds for a transport response, if any."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    try:
        return _canonical_json(value)
    except (TypeError, ValueError):
        return None


def _stream_item_events(
    item: Any, state: _StreamState
) -> list[dict[str, Any] | object]:
    if isinstance(item, bytes):
        item = item.decode("utf-8", errors="replace")
    if isinstance(item, str):
        sse_events = _parse_sse_item(item)
        if sse_events is not None:
            events: list[dict[str, Any] | object] = []
            for parsed in sse_events:
                if parsed is _DONE:
                    events.append(_DONE)
                else:
                    events.extend(
                        _stream_mapping_events(cast(dict[str, Any], parsed), state)
                    )
            return events
        if item.strip() == "[DONE]":
            return [_DONE]
        restored = state.raw_restorer.feed(item)
        return [_raw_stream_chunk(restored, state)] if restored else []
    if isinstance(item, Mapping):
        return _stream_mapping_events(item, state)
    if isinstance(item, PrivacyGatewayTransportResponse):
        restored = state.raw_restorer.feed(item.text)
        return [_raw_stream_chunk(restored, state)] if restored else []
    raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")


def _stream_mapping_events(
    item: Mapping[str, Any],
    state: _StreamState,
) -> list[dict[str, Any] | object]:
    if state.drop_reasoning:
        stripped = _drop_choice_reasoning(item)
        if stripped != item and _is_empty_chunk(stripped):
            return []
        item = stripped
    try:
        restored = _restore_stream_value(item, state)
    except PrivacyGatewayError:
        raise PrivacyProxyResponseError(reason_code="mangled_placeholder") from None
    if not isinstance(restored, Mapping):
        raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
    if not _has_choices(restored):
        content = _transport_content(restored)
        return [_raw_stream_chunk(content, state)] if content else []
    result = dict(restored)
    result.setdefault("id", state.prepared.completion_id)
    result["object"] = "chat.completion.chunk"
    result.setdefault("created", state.prepared.created)
    result.setdefault("model", state.prepared.model)
    choices = result.get("choices")
    if not isinstance(choices, list):
        raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
    normalized_choices: list[dict[str, Any]] = []
    events: list[dict[str, Any] | object] = [result]
    for choice in choices:
        if not isinstance(choice, Mapping):
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        normalized = dict(choice)
        normalized.setdefault("index", 0)
        if "delta" not in normalized:
            message = normalized.pop("message", {})
            normalized["delta"] = dict(message) if isinstance(message, Mapping) else {}
        normalized_choices.append(normalized)
        finish_reason = normalized.get("finish_reason")
        if finish_reason is not None:
            state.finish_sent = True
            index = normalized["index"]
            tool_calls = _finish_tool_call_arguments(state, index)
            if tool_calls:
                # Emit the buffered argument text before this choice finishes.
                normalized["finish_reason"] = None
                events.append(_tool_call_stream_chunk(index, tool_calls, state))
                events.append(_tool_call_stream_chunk(index, [], state, finish_reason))
    result["choices"] = normalized_choices
    state.role_sent = True
    return events


def _restore_stream_value(
    value: Any,
    state: _StreamState,
    path: tuple[str, ...] = (),
    choice: Optional[Mapping[str, Any]] = None,
) -> Any:
    if isinstance(value, str):
        tool_call_key = _tool_call_arguments_key(path, choice)
        if tool_call_key is not None:
            restorer = state.tool_call_restorers.setdefault(
                tool_call_key,
                _IncrementalRestorer(
                    state.prepared.placeholder_map,
                    state.seen_placeholders,
                ),
            )
            return restorer.feed(value)
        if (path and path[-1] == "content") or _is_choice_reasoning_path(path):
            restorer = state.mapping_restorers.setdefault(
                path,
                _IncrementalRestorer(
                    state.prepared.placeholder_map,
                    state.seen_placeholders,
                ),
            )
            return restorer.feed(value)
        return _restore_stream_text(
            value,
            state.prepared.placeholder_map,
            state.seen_placeholders,
        )
    if isinstance(value, Mapping):
        if len(path) == 2 and path[0] == "choices":
            choice = value
        return {
            str(key): _restore_stream_value(child, state, (*path, str(key)), choice)
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [
            _restore_stream_value(child, state, (*path, str(index)), choice)
            for index, child in enumerate(value)
        ]
    return value


def _tool_call_arguments_key(
    path: tuple[str, ...],
    choice: Optional[Mapping[str, Any]],
) -> Optional[tuple[Any, Any]]:
    """Return the choice and tool-call index of a streamed argument fragment."""
    shape = ("delta", "tool_calls", "function", "arguments")
    if choice is None or len(path) != 7 or path[2:4] + path[5:] != shape:
        return None
    tool_call = choice["delta"]["tool_calls"][int(path[4])]
    return choice.get("index", 0), tool_call.get("index", int(path[4]))


def _finish_tool_call_arguments(
    state: _StreamState,
    choice_index: Any,
) -> list[dict[str, Any]]:
    """Flush the argument buffers of one choice as tool-call deltas."""
    tool_calls: list[dict[str, Any]] = []
    for key in [key for key in state.tool_call_restorers if key[0] == choice_index]:
        try:
            tail = state.tool_call_restorers.pop(key).finish()
        except PrivacyGatewayError:
            raise PrivacyProxyResponseError(reason_code="mangled_placeholder") from None
        if tail:
            tool_calls.append({"index": key[1], "function": {"arguments": tail}})
    return tool_calls


def _tool_call_stream_chunk(
    choice_index: Any,
    tool_calls: list[dict[str, Any]],
    state: _StreamState,
    finish_reason: Optional[str] = None,
) -> dict[str, Any]:
    chunk = _finish_stream_chunk(state)
    delta = {"tool_calls": tool_calls} if tool_calls else {}
    chunk["choices"] = [
        {"index": choice_index, "delta": delta, "finish_reason": finish_reason}
    ]
    return chunk


def _is_choice_reasoning_path(path: tuple[str, ...]) -> bool:
    """Return whether ``path`` is ``choices.<i>.delta|message.<reasoning key>``."""
    return (
        len(path) == 4
        and path[0] == "choices"
        and path[1].isdigit()
        and path[2] in ("delta", "message")
        and path[3] in _REASONING_KEYS
    )


def _is_empty_chunk(chunk: Any) -> bool:
    """Return whether a chunk has no delta content and no finish reason left."""
    if not isinstance(chunk, Mapping):
        return False
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    for choice in choices:
        if not isinstance(choice, Mapping) or choice.get("finish_reason") is not None:
            return False
        for key in ("delta", "message"):
            if choice.get(key):
                return False
    return True


def _restorer_tail_chunk(
    path: tuple[str, ...],
    text: str,
    state: _StreamState,
) -> dict[str, Any]:
    """Return the chunk that carries a restorer's held-back tail."""
    if not _is_choice_reasoning_path(path):
        return _raw_stream_chunk(text, state)
    return {
        "id": state.prepared.completion_id,
        "object": "chat.completion.chunk",
        "created": state.prepared.created,
        "model": state.prepared.model,
        "choices": [
            {"index": int(path[1]), "delta": {path[3]: text}, "finish_reason": None}
        ],
    }


def _raw_stream_chunk(text: str, state: _StreamState) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if not state.role_sent:
        delta["role"] = "assistant"
        state.role_sent = True
    if text:
        delta["content"] = text
    return {
        "id": state.prepared.completion_id,
        "object": "chat.completion.chunk",
        "created": state.prepared.created,
        "model": state.prepared.model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }


def _finish_stream_chunk(state: _StreamState) -> dict[str, Any]:
    return {
        "id": state.prepared.completion_id,
        "object": "chat.completion.chunk",
        "created": state.prepared.created,
        "model": state.prepared.model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }


def _event_finishes(event: dict[str, Any]) -> bool:
    choices = event.get("choices")
    return bool(
        isinstance(choices, list)
        and choices
        and isinstance(choices[0], Mapping)
        and choices[0].get("finish_reason") is not None
    )


def _parse_sse_item(item: str) -> Optional[list[dict[str, Any] | object]]:
    if not item.lstrip().startswith("data:"):
        return None
    events: list[dict[str, Any] | object] = []
    for line in item.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            events.append(_DONE)
            continue
        try:
            parsed = json.loads(data)
        except (TypeError, ValueError):
            events.append({"content": data})
        else:
            if isinstance(parsed, Mapping):
                events.append(dict(parsed))
            else:
                events.append({"content": str(parsed)})
    return events


def _placeholder_prefix_suffix_length(text: str) -> int:
    max_length = min(len(text), len(_PLACEHOLDER_PREFIX) - 1)
    for length in range(max_length, 0, -1):
        if text.endswith(_PLACEHOLDER_PREFIX[:length]):
            return length
    return 0


def _restore_stream_text(
    text: str,
    placeholder_map: Mapping[str, str],
    seen_placeholders: set[str],
) -> str:
    for token in _PLACEHOLDER_PATTERN.findall(text):
        if token in seen_placeholders:
            raise PrivacyProxyResponseError(reason_code="duplicate_placeholder")
        seen_placeholders.add(token)
    return reidentify_placeholders(text, placeholder_map)


def _assign_placeholders(
    text: str,
    entities: Sequence[Any],
    assign: _PlaceholderAssigner,
) -> tuple[str, dict[str, str]]:
    """Replace detected spans with placeholders chosen by ``assign``."""
    pieces: list[str] = []
    mapping: dict[str, str] = {}
    cursor = 0
    for entity in validate_gateway_entities(text, entities):
        surface = text[entity.start : entity.end]
        placeholder = assign(entity.category, surface)
        pieces.append(text[cursor : entity.start])
        pieces.append(placeholder)
        mapping[placeholder] = surface
        cursor = entity.end
    pieces.append(text[cursor:])
    return "".join(pieces), mapping


def _conversation_restoration_policy(max_entries: int) -> InboundRestorationPolicy:
    """Return restoration bounds sized for a whole conversation's mapping."""
    return InboundRestorationPolicy(
        max_placeholders=max(DEFAULT_MAX_PLACEHOLDERS, max_entries),
        max_mapping_bytes=max(
            DEFAULT_MAX_MAPPING_BYTES,
            max_entries * _CONVERSATION_MAPPING_BYTES_PER_ENTRY,
        ),
    )


def _conversation_error(exc: ConversationVaultError) -> PrivacyProxyError:
    """Map a vault refusal onto the proxy's registered error codes."""
    if exc.reason_code == "conversation_id_invalid":
        return PrivacyProxyRequestError(reason_code=exc.reason_code)
    if exc.reason_code == "conversation_vault_full":
        return PrivacyProxyLimitError(reason_code=exc.reason_code)
    return PrivacyProxyError(reason_code=exc.reason_code)


def _sdk_error_type(api: str, status_code: int) -> str:
    """Return the SDK error ``type`` for one HTTP status in one API shape."""
    table = _MESSAGES_ERROR_TYPES if api == _MESSAGES_API else _OPENAI_ERROR_TYPES
    if status_code in table:
        return table[status_code]
    if status_code >= 500:
        return "api_error" if api == _MESSAGES_API else "server_error"
    return "invalid_request_error"


def _sdk_error_body(
    api: str,
    *,
    status_code: int,
    code: str,
    reason: str,
    message: str,
    details: Any,
) -> dict[str, Any]:
    """Render one value-free error in the shape the route's client SDK parses.

    The OpenAI shape keeps the 4.x OpenMed envelope fields (``code``,
    ``message`` and ``details``) and adds ``type``, ``param`` and
    ``openmed_reason``.  The Messages shape is ``{"type": "error", "error":
    {...}}`` with the OpenMed code and reason under namespaced keys.
    """
    error_type = _sdk_error_type(api, status_code)
    if api == _MESSAGES_API:
        return {
            "type": "error",
            "error": {
                "type": error_type,
                "message": message,
                "openmed_code": code,
                "openmed_reason": reason,
            },
        }
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": code,
            "openmed_reason": reason,
            "details": details,
        }
    }


def _error_payload(
    exc: PrivacyProxyError, *, api: str = CHAT_COMPLETIONS_API
) -> dict[str, Any]:
    body = _sdk_error_body(
        api,
        status_code=exc.status_code,
        code=exc.error_code,
        reason=exc.reason_code,
        message=_ERROR_MESSAGE,
        details={"reason": exc.reason_code},
    )
    if isinstance(exc, _UnsupportedContentPartError):
        body["error"]["details"] = {
            "reason": exc.reason_code,
            "part_type": exc.part_type,
            "message_index": exc.message_index,
        }
    return body


def _error_response(
    exc: PrivacyProxyError,
    *,
    api: str = CHAT_COMPLETIONS_API,
    request_id: Optional[str] = None,
) -> JSONResponse:
    headers = {"x-privacy-proxy": "local"}
    if request_id is not None:
        headers["x-request-id"] = request_id
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_payload(exc, api=api),
        headers=headers,
    )


def _reshape_service_error(body: bytes, status_code: int, api: str) -> bytes | None:
    """Return a shared-envelope error rendered for ``api``, or ``None``.

    Only the service envelope ``{"error": {"code", "message", "details"}}``
    without a ``type`` is rewritten, so a body already in an SDK shape and any
    non-envelope body pass through unchanged.  The reason is ``details.reason``
    when that is a reason code, and the error code otherwise.
    """
    try:
        payload = json.loads(body)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or set(payload) != {"error"}:
        return None
    error = payload["error"]
    if (
        not isinstance(error, dict)
        or "type" in error
        or not isinstance(error.get("code"), str)
    ):
        return None
    code = error["code"]
    message = error.get("message")
    details = error.get("details")
    reason = details.get("reason") if isinstance(details, Mapping) else None
    if not isinstance(reason, str) or not _REASON_CODE_PATTERN.fullmatch(reason):
        reason = code
    reshaped = _sdk_error_body(
        api,
        status_code=status_code,
        code=code,
        reason=reason,
        message=message if isinstance(message, str) else _ERROR_MESSAGE,
        details=details,
    )
    return json.dumps(reshaped, separators=(",", ":")).encode("utf-8")


class _SdkErrorShapeMiddleware:
    """Render shared-envelope rejections on SDK routes in the route's shape.

    Host, authentication and body-limit middleware answer before routing with
    the service envelope.  For the paths in ``route_apis`` this outer layer
    buffers only error responses (status 400 or above with a JSON body) and
    re-renders an envelope in the OpenAI or Messages shape, keeping the status
    code and headers.  Successful and streaming responses pass through
    untouched.
    """

    def __init__(self, app: ASGIApp, *, route_apis: Mapping[str, str]) -> None:
        self.app = app
        self.route_apis = dict(route_apis)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        api = (
            self.route_apis.get(_scope_path(scope)) if scope["type"] == "http" else None
        )
        if api is None:
            await self.app(scope, receive, send)
            return

        held: list[Message] = []
        chunks: list[bytes] = []

        async def send_shaped(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = Headers(raw=message.get("headers", []))
                content_type = headers.get("content-type", "")
                if message["status"] >= 400 and content_type.startswith(
                    "application/json"
                ):
                    held.append(message)
                    return
                await send(message)
                return
            if not held or message["type"] != "http.response.body":
                await send(message)
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body", False):
                return
            start = held.pop()
            original = b"".join(chunks)
            body = _reshape_service_error(original, start["status"], api) or original
            raw_headers = [
                (key, value)
                for key, value in start.get("headers", [])
                if key.lower() != b"content-length"
            ]
            raw_headers.append((b"content-length", str(len(body)).encode("latin-1")))
            await send({**start, "headers": raw_headers})
            await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, send_shaped)


def _scope_path(scope: Scope) -> str:
    path = str(scope.get("path", ""))
    root_path = str(scope.get("root_path", ""))
    if root_path and path.startswith(root_path):
        path = path[len(root_path) :]
    return path


def _auth_error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: Optional[Any] = None,
) -> JSONResponse:
    """Build the shared service envelope for authentication refusals."""
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details}},
    )


app = create_app()


__all__ = [
    "CHAT_COMPLETIONS_API",
    "CHAT_COMPLETIONS_COMPATIBILITY_PATH",
    "CHAT_COMPLETIONS_PATH",
    "DECISIONS_API",
    "DEFAULT_MODEL",
    "DEFAULT_REDACTION_MODEL",
    "PROXY_RECEIPT_ID_HEADER",
    "PROXY_RECEIPT_MEMBER",
    "EMBEDDINGS_API",
    "RESPONSES_API",
    "PrivacyProxy",
    "PrivacyProxyConfigurationError",
    "PrivacyProxyError",
    "PrivacyProxyLimitError",
    "PrivacyProxyLimits",
    "PrivacyProxyRedactionError",
    "PrivacyProxyRequestError",
    "PrivacyProxyResponseError",
    "PrivacyProxyTimeoutError",
    "PrivacyProxyTransportError",
    "REASONING_FIELDS_DROP",
    "REASONING_FIELDS_MODES",
    "REASONING_FIELDS_RESTORE",
    "RedactedChatRequest",
    "app",
    "create_app",
]
