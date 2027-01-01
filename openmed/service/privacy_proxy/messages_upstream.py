"""Egress-checked upstream transport for the Anthropic Messages API.

:class:`MessagesUpstream` sends a request the proxy has already redacted on
its Messages route to one Messages API endpoint.  It is opt-in: ``create_app``
never builds one, so the proxy makes no network call unless an operator passes
an upstream as its ``transport``.

Every call follows the same order:

1. Ask the service egress policy (:mod:`openmed.service.egress`) for a
   decision for the endpoint, with the ``privacy_gateway`` purpose, the
   ``deidentified_text`` data class and the ``header`` credential class.  A
   denial raises :class:`MessagesUpstreamDeniedError` (HTTP 503) before the
   API key is read, the body is serialized or a request object exists, so no
   connection is opened.
2. Read the API key from a mounted secret file
   (:func:`openmed.service.secret_files.read_secret_file`) and send it as
   ``x-api-key`` with the ``anthropic-version`` pinned on the upstream.  The
   inbound request's headers, including its own key and version, are never
   forwarded.
3. Serialize the redacted payload unchanged and check its size against the
   decision's byte budget.
4. Send it through a client that never follows redirects, ignores proxy and
   ``.netrc`` environment settings, and connects only to addresses the policy
   checked.  A redirect response is refused with ``upstream_redirect_refused``.

A streamed response is read as named server-sent events (``message_start``,
``content_block_start``, ``content_block_delta``, ``content_block_stop``,
``message_delta``, ``message_stop``, ``ping``).  Each event is passed on to the
proxy's stream restorer as soon as it is complete, as the decoded event
object, whose ``type`` matches the event name.  An upstream ``error`` event is
not forwarded: it ends the stream with ``upstream_stream_error``.

Errors carry controlled reason codes only.  URLs, API keys, request bodies and
upstream response bodies never enter exceptions, logs or proxy responses; the
only endpoint reference recorded is a SHA-256 digest of the base URL.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlsplit

from ..egress import (
    EgressAdapter,
    EgressConfigurationError,
    EgressCredential,
    EgressDataClass,
    EgressDecision,
    EgressDenied,
    EgressDestinationError,
    EgressOperation,
    EgressPolicy,
    EgressPurpose,
    egress_async_http_client,
    egress_scope,
    parse_destination,
)
from ..privacy_gateway import sha256_text
from ..secret_files import (
    SECRET_FILE_INVALID_ENCODING,
    SecretSourceError,
    is_production_profile,
    read_secret_file,
)
from .app import PrivacyProxyTransportError

MESSAGES_UPSTREAM_API = "messages"
MESSAGES_UPSTREAM_PATH = "/v1/messages"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MESSAGES_UPSTREAM_TIMEOUT_SECONDS = 60.0
DEFAULT_MESSAGES_UPSTREAM_CONNECT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_MESSAGES_UPSTREAM_RESPONSE_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_MESSAGES_UPSTREAM_EVENT_BYTES = 1024 * 1024
MESSAGES_UPSTREAM_CREDENTIAL_SETTING = "messages_upstream_credential_file"

MESSAGES_UPSTREAM_REASON_CODES = frozenset(
    {
        "egress_denied",
        "upstream_api_unsupported",
        "upstream_client_error",
        "upstream_credential_unavailable",
        "upstream_failed",
        "upstream_invalid_response",
        "upstream_rate_limited",
        "upstream_redirect_refused",
        "upstream_request_invalid",
        "upstream_response_too_large",
        "upstream_server_error",
        "upstream_stream_error",
        "upstream_timeout",
        "upstream_unauthorized",
        "upstream_unexpected_status",
        "upstream_unreachable",
    }
)

_LOGGER = logging.getLogger("openmed.service.privacy_proxy.messages_upstream")
_HTTP_SCHEMES = frozenset({"http", "https"})
_VERSION_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_EVENT_NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
# The HTTP client logs request URLs at INFO and connection hosts at DEBUG.
# Records from those loggers are dropped while this task talks to the upstream.
_HTTP_CLIENT_LOGGERS = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
)
_UPSTREAM_ACTIVE: ContextVar[bool] = ContextVar(
    "openmed_messages_upstream_active", default=False
)


class _UpstreamLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _UPSTREAM_ACTIVE.get()


@contextmanager
def _quiet_http_logs() -> Iterator[None]:
    for name in _HTTP_CLIENT_LOGGERS:
        logger = logging.getLogger(name)
        if not any(isinstance(item, _UpstreamLogFilter) for item in logger.filters):
            logger.addFilter(_UpstreamLogFilter())
    token = _UPSTREAM_ACTIVE.set(True)
    try:
        yield
    finally:
        _UPSTREAM_ACTIVE.reset(token)


class MessagesUpstreamError(PrivacyProxyTransportError):
    """Value-free failure of a Messages API upstream call.

    The error keeps the ``privacy_proxy_transport_failed`` code and HTTP 502
    of other transport failures; ``reason_code`` is one of
    :data:`MESSAGES_UPSTREAM_REASON_CODES`.
    """

    reason_code = "upstream_failed"


class MessagesUpstreamDeniedError(MessagesUpstreamError):
    """Raised when the egress policy refuses the upstream call (HTTP 503).

    Attributes:
        egress_reason_code: The controlled egress-policy reason, for example
            ``no_matching_rule`` or ``credential_not_allowed``.
    """

    status_code = 503
    error_code = "privacy_proxy_upstream_denied"
    reason_code = "egress_denied"

    def __init__(self, *, egress_reason_code: str = "no_decision") -> None:
        super().__init__()
        self.egress_reason_code = egress_reason_code


class MessagesUpstreamTimeoutError(MessagesUpstreamError):
    """Raised when the upstream does not answer within its timeout (HTTP 504)."""

    status_code = 504
    error_code = "privacy_proxy_upstream_timeout"
    reason_code = "upstream_timeout"


class MessagesUpstreamCredentialError(MessagesUpstreamError):
    """Raised when the API key file cannot be used (HTTP 503).

    Attributes:
        secret_code: The controlled secret-file reason, for example
            ``secret_file_unreadable``.
    """

    status_code = 503
    error_code = "privacy_proxy_not_configured"
    reason_code = "upstream_credential_unavailable"

    def __init__(self, *, secret_code: str = "secret_file_unreadable") -> None:
        super().__init__()
        self.secret_code = secret_code


@dataclass(frozen=True)
class _AuthorizedCall:
    """One authorized upstream request, held only for the current call."""

    url: str = field(repr=False)
    headers: Mapping[str, str] = field(repr=False)
    body: bytes = field(repr=False)
    decision: EgressDecision = field(repr=False)


class MessagesUpstream:
    """Post redacted Messages requests to one endpoint through the egress policy.

    An instance is a proxy transport: ``create_app(transport=upstream)``.
    Calls are asynchronous.  The proxy's ``metadata["api"]`` must be
    ``"messages"`` when present; a chat-completions request is refused with
    ``upstream_api_unsupported`` before any egress decision.

    Args:
        base_url: Endpoint base URL in the form Messages API clients use,
            without ``/v1``, for example ``https://llm.example.org``.
            Requests go to ``<base_url>/v1/messages``. It must be an absolute
            ``http`` or ``https`` URL without user information, query or
            fragment. It is never logged or echoed.
        credential_file: Path of a mounted secret file holding the API key,
            sent as ``x-api-key``. The file is checked when the upstream is
            created and read again on every call, so a rotated key takes
            effect without a restart. ``None`` sends no key, for a local
            endpoint that needs none.
        anthropic_version: The ``anthropic-version`` header value, pinned
            for every request (``YYYY-MM-DD``). A client's own version header
            is never forwarded.
        timeout: Per-request read, write and pool timeout in seconds. It must
            fit the egress policy's deadline ceiling.
        connect_timeout: Connection timeout in seconds.
        max_response_bytes: Largest non-streaming response body accepted.
        max_event_bytes: Largest single stream event accepted.
        egress_policy: Egress policy to apply. Defaults to the service policy
            from the ``OPENMED_EGRESS_*`` settings.
        http_transport: Optional ``httpx`` async transport used in place of
            the pinned egress transport, for example ``httpx.MockTransport``
            in tests. The egress decision still runs first; socket pinning is
            then the caller's responsibility.
        enforce_credential_permissions: Refuse a key file that other users can
            access. Defaults to the production profile.

    Raises:
        ValueError: If ``base_url``, ``anthropic_version`` or a numeric bound
            is invalid. The message never contains the value.
        SecretSourceError: If the key file cannot be used. The message names
            ``messages_upstream_credential_file`` and a fixed code only.

    Example:
        >>> upstream = MessagesUpstream(  # doctest: +SKIP
        ...     "https://llm.example.org",
        ...     credential_file="/run/secrets/messages_api_key",
        ... )
        >>> app = create_app(transport=upstream)  # doctest: +SKIP
    """

    upstream_type = "anthropic_messages"

    def __init__(
        self,
        base_url: str,
        *,
        credential_file: Optional[str] = None,
        anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
        timeout: float = DEFAULT_MESSAGES_UPSTREAM_TIMEOUT_SECONDS,
        connect_timeout: float = DEFAULT_MESSAGES_UPSTREAM_CONNECT_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_MESSAGES_UPSTREAM_RESPONSE_BYTES,
        max_event_bytes: int = DEFAULT_MAX_MESSAGES_UPSTREAM_EVENT_BYTES,
        egress_policy: Optional[EgressPolicy] = None,
        http_transport: Any = None,
        enforce_credential_permissions: Optional[bool] = None,
    ) -> None:
        self._base_url = _validated_base_url(base_url)
        self.endpoint_hash = sha256_text(self._base_url)
        if not isinstance(anthropic_version, str) or not _VERSION_PATTERN.fullmatch(
            anthropic_version
        ):
            raise ValueError("anthropic_version must be a YYYY-MM-DD date")
        self.anthropic_version = anthropic_version
        self._timeout = _positive_seconds(timeout, "timeout")
        self._connect_timeout = _positive_seconds(connect_timeout, "connect_timeout")
        self._max_response_bytes = _positive_int(
            max_response_bytes, "max_response_bytes"
        )
        self._max_event_bytes = _positive_int(max_event_bytes, "max_event_bytes")
        self._egress_policy = egress_policy
        self._http_transport = http_transport
        self._enforce_permissions = enforce_credential_permissions
        self._credential_file = credential_file
        if credential_file is not None:
            # Fail fast on a missing or unsafe key file; the value is discarded.
            self._read_api_key()

    def audit_metadata(self) -> dict[str, str]:
        """Return value-free metadata that identifies this upstream.

        Returns:
            The upstream type, the pinned API version and the SHA-256 digest of
            the base URL.
        """
        return {
            "type": self.upstream_type,
            "anthropic_version": self.anthropic_version,
            "endpoint_hash": self.endpoint_hash,
        }

    async def __call__(
        self,
        payload: Mapping[str, Any],
        *,
        request_id: Optional[str] = None,
        stream: bool = False,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """Send one redacted Messages request; stream when ``stream`` is true.

        Args:
            payload: The redacted Messages request, sent unchanged.
            request_id: Proxy request identifier. It is not forwarded.
            stream: Whether to return a stream of events.
            metadata: Proxy call metadata; ``api`` must be ``"messages"``.

        Returns:
            The decoded response object, or an async iterator of events.
        """
        if stream:
            return await self.stream(payload, metadata=metadata)
        return await self.complete(payload, metadata=metadata)

    async def complete(
        self,
        payload: Mapping[str, Any],
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Send one redacted request and return the decoded response object.

        Args:
            payload: The redacted Messages request, sent unchanged.
            metadata: Proxy call metadata; ``api`` must be ``"messages"``.

        Returns:
            The upstream ``message`` object.

        Raises:
            MessagesUpstreamError: With a reason from
                :data:`MESSAGES_UPSTREAM_REASON_CODES` when the call is
                refused or fails.
        """
        call = self._authorize(payload, metadata, stream=False)
        with _quiet_http_logs():
            client = self._client()
            try:
                response = await self._send(client, call)
                try:
                    body = await self._read_body(response)
                finally:
                    await response.aclose()
            finally:
                await client.aclose()
        return self._decode_object(body)

    async def stream(
        self,
        payload: Mapping[str, Any],
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        **_: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        """Send one redacted streaming request and return its named events.

        The egress decision, API key, status and redirect checks all run
        before this method returns, so a refusal surfaces as an HTTP error
        rather than as a stream event.

        Args:
            payload: The redacted Messages request, sent unchanged. It should
                carry ``"stream": true``.
            metadata: Proxy call metadata; ``api`` must be ``"messages"``.

        Returns:
            An async iterator of decoded event objects, one per named event,
            in upstream order.

        Raises:
            MessagesUpstreamError: With a reason from
                :data:`MESSAGES_UPSTREAM_REASON_CODES` when the call is
                refused.
        """
        call = self._authorize(payload, metadata, stream=True)
        with _quiet_http_logs():
            client = self._client()
            try:
                response = await self._send(client, call)
            except BaseException:
                await client.aclose()
                raise
        content_type = response.headers.get("content-type", "")
        if not content_type.startswith("text/event-stream"):
            with _quiet_http_logs():
                await response.aclose()
                await client.aclose()
            raise self._failure(
                MessagesUpstreamError(reason_code="upstream_invalid_response")
            )
        return self._events(client, response)

    def _authorize(
        self,
        payload: Mapping[str, Any],
        metadata: Optional[Mapping[str, Any]],
        *,
        stream: bool,
    ) -> _AuthorizedCall:
        if _api_name(metadata) != MESSAGES_UPSTREAM_API:
            raise self._failure(
                MessagesUpstreamError(reason_code="upstream_api_unsupported")
            )
        url = self._base_url + MESSAGES_UPSTREAM_PATH
        credential = (
            EgressCredential.HEADER
            if self._credential_file is not None
            else EgressCredential.NONE
        )
        try:
            operation = EgressOperation(
                EgressAdapter.PRIVACY_GATEWAY,
                policy=self._egress_policy,
                bound_destinations=(url,),
            )
            decision = operation.authorize(
                url,
                purpose=EgressPurpose.PRIVACY_GATEWAY,
                data_class=EgressDataClass.DEIDENTIFIED_TEXT,
                credential=credential,
                timeout_seconds=self._timeout,
            )
        except EgressDenied as exc:
            raise self._failure(
                MessagesUpstreamDeniedError(egress_reason_code=exc.reason_code)
            ) from None
        except EgressConfigurationError:
            raise self._failure(
                MessagesUpstreamDeniedError(egress_reason_code="policy_unavailable")
            ) from None

        headers = {
            "content-type": "application/json",
            "accept": "text/event-stream" if stream else "application/json",
            "anthropic-version": self.anthropic_version,
        }
        if self._credential_file is not None:
            try:
                api_key = self._read_api_key()
            except SecretSourceError as exc:
                raise self._failure(
                    MessagesUpstreamCredentialError(secret_code=exc.code)
                ) from None
            headers["x-api-key"] = api_key

        body = _serialize(payload)
        if body is None:
            raise self._failure(
                MessagesUpstreamError(reason_code="upstream_request_invalid")
            )
        try:
            decision = decision.require_body(len(body))
        except EgressDenied as exc:
            raise self._failure(
                MessagesUpstreamDeniedError(egress_reason_code=exc.reason_code)
            ) from None
        return _AuthorizedCall(url=url, headers=headers, body=body, decision=decision)

    def _client(self) -> Any:
        import httpx

        return egress_async_http_client(
            timeout=httpx.Timeout(self._timeout, connect=self._connect_timeout),
            transport=self._http_transport,
        )

    async def _send(self, client: Any, call: _AuthorizedCall) -> Any:
        import httpx

        error: Optional[MessagesUpstreamError] = None
        try:
            request = client.build_request(
                "POST", call.url, content=call.body, headers=dict(call.headers)
            )
        except Exception:
            error = MessagesUpstreamError(reason_code="upstream_request_invalid")
        if error is not None:
            raise self._failure(error)
        try:
            with egress_scope(call.decision):
                response = await client.send(request, stream=True)
        except EgressDenied as exc:
            error = MessagesUpstreamDeniedError(egress_reason_code=exc.reason_code)
        except httpx.TimeoutException:
            error = MessagesUpstreamTimeoutError()
        except httpx.HTTPError:
            error = MessagesUpstreamError(reason_code="upstream_unreachable")
        except Exception:
            error = MessagesUpstreamError()
        if error is not None:
            # Raised outside the handler so no client exception, which may
            # carry the URL, is chained to the proxy error.
            raise self._failure(error)
        if 200 <= response.status_code < 300:
            return response
        # Error bodies are never read: they may echo request content.
        await response.aclose()
        raise self._failure(
            MessagesUpstreamError(reason_code=_status_reason(response.status_code))
        )

    async def _read_body(self, response: Any) -> bytes:
        import httpx

        declared = response.headers.get("content-length")
        if declared is not None and declared.strip().isdigit():
            if int(declared) > self._max_response_bytes:
                raise self._failure(
                    MessagesUpstreamError(reason_code="upstream_response_too_large")
                )
        chunks: list[bytes] = []
        total = 0
        error: Optional[MessagesUpstreamError] = None
        try:
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > self._max_response_bytes:
                    error = MessagesUpstreamError(
                        reason_code="upstream_response_too_large"
                    )
                    break
                chunks.append(chunk)
        except httpx.TimeoutException:
            error = MessagesUpstreamTimeoutError()
        except httpx.HTTPError:
            error = MessagesUpstreamError(reason_code="upstream_unreachable")
        if error is not None:
            raise self._failure(error)
        return b"".join(chunks)

    def _decode_object(self, body: bytes) -> dict[str, Any]:
        decoded: Any = None
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            decoded = None
        if not isinstance(decoded, dict):
            raise self._failure(
                MessagesUpstreamError(reason_code="upstream_invalid_response")
            )
        return decoded

    async def _events(
        self, client: Any, response: Any
    ) -> AsyncIterator[dict[str, Any]]:
        try:
            async for name, data in self._sse_frames(response):
                event = self._event(name, data)
                if event is not None:
                    yield event
        finally:
            with _quiet_http_logs():
                await response.aclose()
                await client.aclose()

    def _event(self, name: Optional[str], data: str) -> Optional[dict[str, Any]]:
        """Decode one named event; ``None`` skips an empty keep-alive frame."""
        if not data.strip():
            return None
        decoded: Any = None
        try:
            decoded = json.loads(data)
        except ValueError:
            decoded = None
        if not isinstance(decoded, dict):
            raise self._failure(
                MessagesUpstreamError(reason_code="upstream_invalid_response")
            )
        event_type = decoded.get("type")
        if name is None and isinstance(event_type, str):
            name = event_type
        if (
            name is None
            or not _EVENT_NAME_PATTERN.fullmatch(name)
            or event_type != name
        ):
            raise self._failure(
                MessagesUpstreamError(reason_code="upstream_invalid_response")
            )
        if name == "error":
            # The upstream error text is not forwarded; it may echo content.
            raise self._failure(
                MessagesUpstreamError(reason_code="upstream_stream_error")
            )
        return decoded

    async def _sse_frames(
        self, response: Any
    ) -> AsyncIterator[tuple[Optional[str], str]]:
        """Parse a bounded server-sent event stream into ``(event, data)``."""
        import httpx

        buffer = b""
        name: Optional[str] = None
        data_lines: list[str] = []
        frame_bytes = 0
        chunks = response.aiter_bytes()
        while True:
            error: Optional[MessagesUpstreamError] = None
            chunk = b""
            try:
                with _quiet_http_logs():
                    chunk = await chunks.__anext__()
            except StopAsyncIteration:
                break
            except httpx.TimeoutException:
                error = MessagesUpstreamTimeoutError()
            except httpx.HTTPError:
                error = MessagesUpstreamError(reason_code="upstream_unreachable")
            if error is not None:
                raise self._failure(error)
            buffer += chunk
            while True:
                newline = buffer.find(b"\n")
                if newline < 0:
                    break
                raw_line, buffer = buffer[:newline], buffer[newline + 1 :]
                line = self._decode_line(raw_line)
                if not line:
                    if data_lines:
                        yield name, "\n".join(data_lines)
                    name, data_lines, frame_bytes = None, [], 0
                    continue
                frame_bytes += len(raw_line)
                if frame_bytes > self._max_event_bytes:
                    raise self._failure(
                        MessagesUpstreamError(reason_code="upstream_response_too_large")
                    )
                field_name, value = _sse_field(line)
                if field_name == "data":
                    data_lines.append(value)
                elif field_name == "event":
                    name = value or None
            if len(buffer) > self._max_event_bytes:
                raise self._failure(
                    MessagesUpstreamError(reason_code="upstream_response_too_large")
                )
        if buffer:
            field_name, value = _sse_field(self._decode_line(buffer))
            if field_name == "data":
                data_lines.append(value)
            elif field_name == "event":
                name = value or None
        if data_lines:
            yield name, "\n".join(data_lines)

    def _decode_line(self, raw_line: bytes) -> str:
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        try:
            return raw_line.decode("utf-8")
        except UnicodeDecodeError:
            pass
        raise self._failure(
            MessagesUpstreamError(reason_code="upstream_invalid_response")
        )

    def _read_api_key(self) -> str:
        assert self._credential_file is not None
        enforce = (
            self._enforce_permissions
            if self._enforce_permissions is not None
            else is_production_profile()
        )
        api_key = read_secret_file(
            self._credential_file,
            setting=MESSAGES_UPSTREAM_CREDENTIAL_SETTING,
            enforce_permissions=enforce,
        )
        if any(ord(char) < 0x21 or ord(char) == 0x7F for char in api_key):
            # A header value cannot hold whitespace or control characters.
            raise SecretSourceError(
                MESSAGES_UPSTREAM_CREDENTIAL_SETTING, SECRET_FILE_INVALID_ENCODING
            )
        return api_key

    def _failure(self, error: MessagesUpstreamError) -> MessagesUpstreamError:
        """Log a value-free record of ``error`` and return it for raising."""
        _LOGGER.warning(
            "messages upstream call failed: reason=%s endpoint_hash=%s",
            error.reason_code,
            self.endpoint_hash[:16],
        )
        return error

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(endpoint_hash={self.endpoint_hash[:16]!r}, "
            f"anthropic_version={self.anthropic_version!r}, "
            f"credential={'file' if self._credential_file is not None else 'none'})"
        )


def _validated_base_url(base_url: Any) -> str:
    message = "base_url must be an absolute http or https URL"
    if not isinstance(base_url, str):
        raise ValueError(message)
    candidate = base_url.strip().rstrip("/")
    try:
        destination = parse_destination(candidate)
        parts = urlsplit(candidate)
    except (EgressDestinationError, ValueError):
        raise ValueError(message) from None
    if (
        destination.scheme not in _HTTP_SCHEMES
        or parts.query
        or parts.fragment
        or parts.username is not None
        or "?" in candidate
        or "#" in candidate
    ):
        raise ValueError(message)
    return candidate


def _positive_seconds(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number of seconds")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{name} must be a positive number of seconds")
    return seconds


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _api_name(metadata: Optional[Mapping[str, Any]]) -> str:
    if isinstance(metadata, Mapping):
        api = metadata.get("api")
        if isinstance(api, str) and api:
            return api
    return MESSAGES_UPSTREAM_API


def _serialize(payload: Any) -> Optional[bytes]:
    if not isinstance(payload, Mapping):
        return None
    try:
        return json.dumps(
            dict(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


def _status_reason(status: int) -> str:
    if 300 <= status < 400:
        return "upstream_redirect_refused"
    if status in {401, 403}:
        return "upstream_unauthorized"
    if status == 429:
        return "upstream_rate_limited"
    if 400 <= status < 500:
        return "upstream_client_error"
    if 500 <= status < 600:
        return "upstream_server_error"
    return "upstream_unexpected_status"


def _sse_field(line: str) -> tuple[str, str]:
    if line.startswith(":"):
        return "", ""
    name, separator, value = line.partition(":")
    if separator and value.startswith(" "):
        value = value[1:]
    return name, value


__all__ = [
    "DEFAULT_ANTHROPIC_VERSION",
    "DEFAULT_MAX_MESSAGES_UPSTREAM_EVENT_BYTES",
    "DEFAULT_MAX_MESSAGES_UPSTREAM_RESPONSE_BYTES",
    "DEFAULT_MESSAGES_UPSTREAM_CONNECT_TIMEOUT_SECONDS",
    "DEFAULT_MESSAGES_UPSTREAM_TIMEOUT_SECONDS",
    "MESSAGES_UPSTREAM_API",
    "MESSAGES_UPSTREAM_CREDENTIAL_SETTING",
    "MESSAGES_UPSTREAM_PATH",
    "MESSAGES_UPSTREAM_REASON_CODES",
    "MessagesUpstream",
    "MessagesUpstreamCredentialError",
    "MessagesUpstreamDeniedError",
    "MessagesUpstreamError",
    "MessagesUpstreamTimeoutError",
]
