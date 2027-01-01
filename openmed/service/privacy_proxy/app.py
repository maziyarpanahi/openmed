"""OpenAI-compatible local endpoint with request-scoped PHI redaction.

The proxy accepts the common ``/v1/chat/completions`` request shape, redacts
text locally, and passes only the redacted JSON document to an injected
transport. Tool-call identifiers are preserved while JSON-encoded arguments
are redacted leaf by leaf and remain parseable. Placeholder mappings stay in
the request call stack and are never included in transport metadata,
responses, or logs. A second route without the ``/v1`` prefix is provided for
clients whose base URL already contains the version path.

The factory applies the shared service inbound controls before a request body
is parsed: a loopback-only trusted-host allowlist, opt-in API-key or JWT
authentication, and the operational request-byte bound.  Message count, total
text characters and streaming duration are bounded before redaction or any
transport call, with controlled ``privacy_proxy_*`` error codes.

Errors on a client-SDK route use the error shape that SDK parses: the OpenAI
shape on the chat-completions routes and the Messages shape on
``/v1/messages``.  Both carry the OpenMed reason under ``openmed_reason``,
keep the status code, and never include request text.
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
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from typing import Any, Optional, cast

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from openmed.core.errors import LegacyRootedError
from openmed.guard.operational_limits import OperationalLimits

from ..auth import ServiceAuth, ServiceAuthConfig
from ..privacy_gateway import (
    DEFAULT_PRIVACY_GATEWAY_MIN_CONFIDENCE,
    PrivacyGatewayError,
    PrivacyGatewayPolicy,
    PrivacyGatewayTransportResponse,
    PrivacyTripwireViolation,
    coerce_gateway_entities,
    redact_text,
    reidentify_placeholders,
    safety_sweep_tripwire,
    sha256_text,
)
from ..request_id import is_valid_request_id
from ..request_limits import BoundedRequestBodyMiddleware
from ..security_headers import ErrorEnvelopeTrustedHostMiddleware
from .inbound import (
    InboundPlaceholderRestorer,
    InboundRestorationError,
    InboundRestorationState,
)
from .outbound import (
    _TEXT_CONTENT_TYPES,
    UnsupportedContentTypeError,
    _normalize_content_type,
)
from .settings import (
    PrivacyProxyLimits,
    privacy_proxy_limits_from_env,
    privacy_proxy_request_limits_from_env,
    resolve_auth_config,
    resolve_trusted_hosts,
)

DEFAULT_MODEL = "openmed-local"
DEFAULT_REDACTION_MODEL = "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"
CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
CHAT_COMPLETIONS_COMPATIBILITY_PATH = "/chat/completions"
CHAT_COMPLETIONS_API = "chat.completions"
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
_REQUEST_ID_HEADER = "x-request-id"
_PLACEHOLDER_PREFIX = "<<OPENMED_PHI_"
_PLACEHOLDER_PATTERN = re.compile(r"<<OPENMED_PHI_[A-Z0-9_]+_[0-9A-F]{8}_[0-9]{6,}>>")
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
    """Raised when no local transport has been injected."""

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
    """Request-scoped redacted payload and in-memory restoration state."""

    payload: Mapping[str, Any]
    request_id: str
    completion_id: str
    created: int
    model: str
    stream: bool
    placeholder_map: Mapping[str, str] = field(repr=False)
    api: str = CHAT_COMPLETIONS_API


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

    def __init__(self, prepared: RedactedChatRequest) -> None:
        self.prepared = prepared
        self.seen_placeholders: set[str] = set()
        self.raw_restorer = _IncrementalRestorer(
            prepared.placeholder_map,
            self.seen_placeholders,
        )
        self.mapping_restorers: dict[tuple[str, ...], _IncrementalRestorer] = {}
        self.role_sent = False
        self.finish_sent = False
        self.done_sent = False
        self.emitted = False


class PrivacyProxy:
    """Redact chat requests before an injected transport and restore locally."""

    def __init__(
        self,
        *,
        transport: Optional[ChatTransport] = None,
        extractor: Optional[EntityExtractor] = None,
        tripwire_extractor: Optional[EntityExtractor] = None,
        policy: Optional[PrivacyGatewayPolicy] = None,
        redaction_model: str = DEFAULT_REDACTION_MODEL,
        limits: Optional[PrivacyProxyLimits] = None,
    ) -> None:
        self.transport: ChatTransport = transport or _MissingTransport()
        self.extractor = extractor or _default_extractor
        self.tripwire_extractor = tripwire_extractor or safety_sweep_tripwire
        self.policy = policy or PrivacyGatewayPolicy(
            min_confidence=DEFAULT_PRIVACY_GATEWAY_MIN_CONFIDENCE
        )
        self.redaction_model = redaction_model
        self.limits = limits or PrivacyProxyLimits()

    @property
    def configured(self) -> bool:
        """Return whether a transport other than the fail-closed default exists."""
        return not isinstance(self.transport, _MissingTransport)

    def prepare(
        self,
        payload: Mapping[str, Any],
        *,
        request_id_header: Optional[str] = None,
    ) -> RedactedChatRequest:
        """Validate and redact one JSON chat-completion request.

        Raises:
            PrivacyProxyRequestError: If the request is invalid. A refused
                content part has ``reason_code`` ``unsupported_content_part``
                and the safe ``part_type`` and ``message_index`` attributes.
            PrivacyProxyLimitError: If a message or text bound is exceeded.
            PrivacyProxyRedactionError: If redaction or its tripwire fails.
        """
        normalized = _validate_request_payload(payload)
        _enforce_request_limits(normalized, self.limits)
        _validate_request_id_header(request_id_header)
        # Classify parts before the body is serialized for the request ID, so
        # a refused part never reaches that step (or its UTF-8 encoding).
        _refuse_unsupported_content_parts(normalized["messages"])
        request_id = _stable_request_id(normalized, request_id_header)
        placeholder_map: dict[str, str] = {}

        def _redact(value: str, path: tuple[str, ...]) -> str:
            return self._redact_value(
                value,
                path=path,
                request_id=request_id,
                placeholder_map=placeholder_map,
            )

        redacted_payload = _walk_json_strings(normalized, _redact)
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
        )

    async def call(
        self,
        prepared: RedactedChatRequest,
        *,
        transport: Optional[ChatTransport] = None,
    ) -> Any:
        """Call the configured transport with only the redacted request."""
        active_transport = transport or self.transport
        if isinstance(active_transport, _MissingTransport):
            raise PrivacyProxyConfigurationError()
        try:
            result = _invoke_transport(active_transport, prepared)
            if inspect.isawaitable(result):
                result = await result
            return result
        except PrivacyProxyError:
            raise
        except Exception:
            raise PrivacyProxyTransportError() from None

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
            )
            with InboundPlaceholderRestorer(state) as restorer:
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

    def restore_completion(
        self,
        response: Any,
        prepared: RedactedChatRequest,
    ) -> dict[str, Any]:
        """Restore a non-streaming transport response into OpenAI shape."""
        restored = self.restore_value(response, prepared)
        if isinstance(restored, Mapping) and _has_choices(restored):
            result = dict(restored)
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

    async def stream_events(
        self,
        response: Any,
        prepared: RedactedChatRequest,
    ) -> AsyncIterable[dict[str, Any] | object]:
        """Yield restored OpenAI-compatible chunks and a final ``[DONE]`` marker."""
        state = _StreamState(prepared)
        try:
            async for item in _bounded_items(
                _iterate_response(response),
                self.limits.max_stream_seconds,
            ):
                for event in _stream_item_events(item, state):
                    if event is _DONE:
                        state.done_sent = True
                    else:
                        state.emitted = True
                        if _event_finishes(cast(dict[str, Any], event)):
                            state.finish_sent = True
                    yield event

            tail = state.raw_restorer.finish()
            if tail:
                yield _raw_stream_chunk(tail, state)
            for restorer in state.mapping_restorers.values():
                tail = restorer.finish()
                if tail:
                    yield _raw_stream_chunk(tail, state)
            if not state.finish_sent:
                state.finish_sent = True
                yield _finish_stream_chunk(state)
            if not state.done_sent:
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
    ) -> str:
        """Redact one text leaf and merge its mapping into this request."""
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
            session = redact_text(text, entities, request_id=field_request_id)
            residual = _call_detector(
                self.tripwire_extractor,
                session.redacted_text,
                model_name=self.redaction_model,
                confidence_threshold=0.0,
                use_smart_merging=True,
                lang="en",
                normalize_accents=None,
            )
            residual_entities = coerce_gateway_entities(
                residual,
                session.redacted_text,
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
        except Exception:
            raise PrivacyProxyRedactionError() from None

        for placeholder, original in session.placeholder_map.items():
            if placeholder in placeholder_map:
                raise PrivacyProxyRedactionError(reason_code="placeholder_collision")
            placeholder_map[placeholder] = original
        return session.redacted_text


def create_app(
    *,
    transport: Optional[ChatTransport] = None,
    extractor: Optional[EntityExtractor] = None,
    tripwire_extractor: Optional[EntityExtractor] = None,
    policy: Optional[PrivacyGatewayPolicy] = None,
    redaction_model: str = DEFAULT_REDACTION_MODEL,
    trusted_hosts: Optional[Sequence[str]] = None,
    operational_limits: Optional[OperationalLimits] = None,
    limits: Optional[PrivacyProxyLimits] = None,
    auth_config: Optional[ServiceAuthConfig] = None,
) -> FastAPI:
    """Create an import-safe local privacy-proxy FastAPI application.

    ``transport`` receives a copied, JSON-compatible request mapping and may
    be synchronous or asynchronous.  For streaming requests it may return a
    synchronous or asynchronous iterable of text chunks or OpenAI-style
    response chunks.  Omitting it leaves the app healthy but makes completion
    requests fail closed without attempting any network call.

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
        trusted_hosts: Allowed ``Host`` names. Defaults to
            ``OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS`` or loopback only.
        operational_limits: Request-byte bound. Defaults to
            ``OPENMED_PRIVACY_PROXY_MAX_REQUEST_BYTES`` or 16 MiB.
        limits: Message, text and streaming bounds. Defaults to the
            ``OPENMED_PRIVACY_PROXY_MAX_*`` settings.
        auth_config: Authentication settings. Defaults to the shared
            ``OPENMED_SERVICE_AUTH_*`` settings, which are off unless enabled.

    Returns:
        The configured FastAPI application.

    Raises:
        ValueError: If a security setting is invalid. Messages name the
            setting and never echo its value.
    """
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
    )
    fastapi_app.state.privacy_proxy = proxy
    fastapi_app.state.privacy_proxy_transport = transport
    fastapi_app.state.trusted_hosts = hosts
    fastapi_app.state.operational_limits = request_limits
    fastapi_app.state.auth = auth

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
            is not None,
        }

    async def chat_completions(request: Request) -> Any:
        try:
            payload = await _read_json_payload(request)
            active_proxy: PrivacyProxy = request.app.state.privacy_proxy
            active_transport = getattr(
                request.app.state,
                "privacy_proxy_transport",
                active_proxy.transport,
            )
            if active_transport is None:
                raise PrivacyProxyConfigurationError()
            prepared = active_proxy.prepare(
                payload,
                request_id_header=request.headers.get(_REQUEST_ID_HEADER),
            )
            result = await active_proxy.call(
                prepared,
                transport=active_transport,
            )
            if prepared.stream:
                return StreamingResponse(
                    _stream_body(active_proxy, result, prepared),
                    media_type="text/event-stream",
                    headers={
                        "cache-control": "no-cache",
                        "x-privacy-proxy": "local",
                        "x-request-id": prepared.request_id,
                    },
                )
            response = active_proxy.restore_completion(result, prepared)
            return JSONResponse(
                response,
                headers={
                    "x-privacy-proxy": "local",
                    "x-request-id": prepared.request_id,
                },
            )
        except PrivacyProxyError as exc:
            return _error_response(exc)
        except Exception:
            return _error_response(PrivacyProxyError())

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

    from .messages import (
        MESSAGES_COMPATIBILITY_PATH,
        MESSAGES_PATH,
        messages_response,
        prepare_messages_request,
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
            if active_transport is None:
                raise PrivacyProxyConfigurationError()
            prepared = prepare_messages_request(
                active_proxy,
                payload,
                request_id=_stable_request_id(
                    payload, request.headers.get(_REQUEST_ID_HEADER)
                ),
            )
            result = await active_proxy.call(prepared, transport=active_transport)
            restored = active_proxy.restore_value(result, prepared)
            return JSONResponse(
                messages_response(restored, prepared),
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
) -> AsyncIterable[bytes]:
    """Encode restored response chunks as server-sent events."""
    try:
        async for event in proxy.stream_events(response, prepared):
            if event is _DONE:
                yield b"data: [DONE]\n\n"
            else:
                yield f"data: {json.dumps(event, separators=(',', ':'))}\n\n".encode(
                    "utf-8"
                )
    except PrivacyProxyError as exc:
        error = _error_payload(exc)
        yield f"data: {json.dumps(error, separators=(',', ':'))}\n\n".encode("utf-8")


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
    return dict(payload)


def _enforce_request_limits(
    payload: Mapping[str, Any],
    limits: PrivacyProxyLimits,
) -> None:
    """Reject oversized work before any extractor or transport call."""
    if len(payload["messages"]) > limits.max_messages:
        raise PrivacyProxyLimitError(reason_code="message_count_exceeded")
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
    for choice in choices:
        if not isinstance(choice, Mapping):
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        normalized = dict(choice)
        normalized.setdefault("index", 0)
        if "delta" not in normalized:
            message = normalized.pop("message", {})
            normalized["delta"] = dict(message) if isinstance(message, Mapping) else {}
        normalized_choices.append(normalized)
        if normalized.get("finish_reason") is not None:
            state.finish_sent = True
    result["choices"] = normalized_choices
    state.role_sent = True
    return [result]


def _restore_stream_value(
    value: Any,
    state: _StreamState,
    path: tuple[str, ...] = (),
) -> Any:
    if isinstance(value, str):
        if path and path[-1] == "content":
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
        return {
            str(key): _restore_stream_value(child, state, (*path, str(key)))
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [
            _restore_stream_value(child, state, (*path, str(index)))
            for index, child in enumerate(value)
        ]
    return value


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
    exc: PrivacyProxyError, *, api: str = CHAT_COMPLETIONS_API
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code, content=_error_payload(exc, api=api)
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
    "DEFAULT_MODEL",
    "DEFAULT_REDACTION_MODEL",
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
    "RedactedChatRequest",
    "app",
    "create_app",
]
