"""Egress-checked upstream transports for the local privacy proxy.

An upstream is a transport that sends the proxy's already redacted request to
a remote model provider.  It is opt-in: ``create_app`` never builds one, so the
proxy makes no network call unless an operator passes an upstream as its
``transport``.  Choosing between providers is the model router's job; an
upstream talks to the one provider it was built for.

Every call follows the same order:

1. Ask the service egress policy (:mod:`openmed.service.egress`) for a decision
   for the provider URL, with the ``privacy_gateway`` purpose and the
   ``deidentified_text`` data class.  A denial raises
   :class:`PrivacyProxyUpstreamDeniedError` (HTTP 503) before the credential
   is read, the body is serialized or any request object exists, so no socket
   is opened.
2. Read the provider credential from a mounted secret file
   (:func:`openmed.service.secret_files.read_secret_file`).  Headers of the
   inbound request are never forwarded.
3. Serialize the redacted payload unchanged and check its size against the
   decision's byte budget.
4. Send it through a client that never follows redirects, ignores proxy and
   ``.netrc`` environment settings, and connects only to addresses the policy
   checked.  A redirect response is refused with ``upstream_redirect_refused``.

Errors carry controlled reason codes only.  URLs, credentials, request bodies
and upstream response bodies never enter exceptions, logs or proxy responses;
the only provider reference recorded is a SHA-256 digest of the base URL.

:class:`EgressCheckedUpstream` holds the shared guarantees, and a provider
shape subclasses it with the API paths it serves, how its credential is sent
and how its stream events map onto the proxy's stream restorer.
:class:`OpenAICompatibleUpstream` is the OpenAI-shaped provider, and
:class:`DecisionsUpstream` is the provider of OpenAI-compatible Decisions
calls.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Optional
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
from .app import (
    CHAT_COMPLETIONS_API,
    DECISIONS_API,
    EMBEDDINGS_API,
    RESPONSES_API,
    PrivacyProxyTransportError,
)

DEFAULT_UPSTREAM_TIMEOUT_SECONDS = 60.0
DEFAULT_UPSTREAM_CONNECT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_UPSTREAM_RESPONSE_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_UPSTREAM_EVENT_BYTES = 1024 * 1024
UPSTREAM_CREDENTIAL_SETTING = "upstream_credential_file"

UPSTREAM_REASON_CODES = frozenset(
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
        "upstream_timeout",
        "upstream_unauthorized",
        "upstream_unexpected_status",
        "upstream_unreachable",
    }
)

_LOGGER = logging.getLogger("openmed.service.privacy_proxy.upstreams")
_HTTP_SCHEMES = frozenset({"http", "https"})
_STREAM_DONE = "[DONE]"
# HTTPX logs every request URL at INFO and HTTPCore logs connection hosts at
# DEBUG. Records from those loggers are dropped while this task talks to an
# upstream; unrelated concurrent requests keep logging.
_HTTP_CLIENT_LOGGERS = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)
_UPSTREAM_HTTP_ACTIVE: ContextVar[bool] = ContextVar(
    "openmed_privacy_proxy_upstream_http_active", default=False
)


class _UpstreamHTTPLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _UPSTREAM_HTTP_ACTIVE.get()


@contextmanager
def _http_log_guard() -> Iterator[None]:
    for name in _HTTP_CLIENT_LOGGERS:
        logger = logging.getLogger(name)
        if not any(isinstance(item, _UpstreamHTTPLogFilter) for item in logger.filters):
            logger.addFilter(_UpstreamHTTPLogFilter())
    marker = _UPSTREAM_HTTP_ACTIVE.set(True)
    try:
        yield
    finally:
        _UPSTREAM_HTTP_ACTIVE.reset(marker)


class PrivacyProxyUpstreamError(PrivacyProxyTransportError):
    """Value-free failure of an egress-checked upstream call.

    The error keeps the ``privacy_proxy_transport_failed`` envelope code and
    HTTP 502 of other transport failures; ``reason_code`` names what went
    wrong with one of :data:`UPSTREAM_REASON_CODES`.
    """

    reason_code = "upstream_failed"


class PrivacyProxyUpstreamDeniedError(PrivacyProxyUpstreamError):
    """Raised when the egress policy refuses the upstream call (HTTP 503).

    The response uses the registered ``privacy_proxy_not_configured`` code: no
    egress rule lets this proxy reach the provider.

    Attributes:
        egress_reason_code: The controlled egress-policy reason, for example
            ``no_matching_rule`` or ``budget_exceeded``.
    """

    status_code = 503
    error_code = "privacy_proxy_not_configured"
    reason_code = "egress_denied"

    def __init__(self, *, egress_reason_code: str = "no_decision") -> None:
        super().__init__()
        self.egress_reason_code = egress_reason_code


class PrivacyProxyUpstreamTimeoutError(PrivacyProxyUpstreamError):
    """Raised when the upstream does not answer within its timeout (HTTP 504).

    The response uses the registered ``privacy_proxy_timeout`` code.
    """

    status_code = 504
    error_code = "privacy_proxy_timeout"
    reason_code = "upstream_timeout"


class PrivacyProxyUpstreamCredentialError(PrivacyProxyUpstreamError):
    """Raised when the upstream credential file cannot be used (HTTP 503).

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
class _PreparedCall:
    """One authorized upstream request, held only for the current call."""

    url: str = field(repr=False)
    headers: Mapping[str, str] = field(repr=False)
    body: bytes = field(repr=False)
    decision: EgressDecision = field(repr=False)


class EgressCheckedUpstream:
    """Post redacted JSON to one provider through the service egress policy.

    Subclasses set :attr:`api_paths` to the provider API shapes they serve,
    implement :meth:`credential_headers`, and may override
    :meth:`stream_item` to map stream events onto the proxy's stream
    restorer.  This class owns the egress decision, the credential file,
    serialization, redirect refusal, timeouts, bounded response reading and
    value-free errors, so every provider shape gets the same guarantees.

    An instance is a proxy transport: ``create_app(transport=upstream)``.
    Calls are asynchronous.  The proxy passes ``metadata["api"]`` to pick the
    API path; it defaults to ``chat.completions``.

    Args:
        base_url: Provider base URL, for example ``https://llm.example.org/v1``.
            It must be an absolute ``http`` or ``https`` URL without user
            information, query or fragment. It is never logged or echoed.
        credential_file: Path of a mounted secret file holding the provider
            credential. The file is checked when the upstream is created and
            read again on every call, so a rotated secret takes effect without
            a restart. ``None`` sends no credential, for local servers that
            need none.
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
        enforce_credential_permissions: Refuse a credential file that other
            users can access. Defaults to the production profile.

    Raises:
        ValueError: If ``base_url`` or a numeric bound is invalid. The message
            never contains the URL.
        SecretSourceError: If the credential file cannot be used. The message
            names ``upstream_credential_file`` and a fixed code only.
    """

    api_paths: ClassVar[Mapping[str, str]] = MappingProxyType({})
    upstream_type: ClassVar[str] = "egress_checked"

    def __init__(
        self,
        base_url: str,
        *,
        credential_file: Optional[str] = None,
        timeout: float = DEFAULT_UPSTREAM_TIMEOUT_SECONDS,
        connect_timeout: float = DEFAULT_UPSTREAM_CONNECT_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_UPSTREAM_RESPONSE_BYTES,
        max_event_bytes: int = DEFAULT_MAX_UPSTREAM_EVENT_BYTES,
        egress_policy: Optional[EgressPolicy] = None,
        http_transport: Any = None,
        enforce_credential_permissions: Optional[bool] = None,
    ) -> None:
        self._base_url = _validated_base_url(base_url)
        self.endpoint_hash = sha256_text(self._base_url)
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
            # Fail fast on a missing or unsafe secret; the value is discarded.
            self._read_credential_file()

    def credential_headers(self, credential: str) -> dict[str, str]:
        """Return the request headers that carry ``credential``.

        Args:
            credential: The provider credential read from the secret file.

        Returns:
            Header names and values for the provider's authentication scheme.
        """
        raise NotImplementedError

    def request_headers(self, *, stream: bool) -> dict[str, str]:
        """Return the non-credential headers sent with every request.

        Args:
            stream: Whether the request asks for a server-sent event stream.

        Returns:
            Header names and values. Inbound request headers are never added.
        """
        return {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }

    def stream_item(self, event: Optional[str], data: str) -> Any:
        """Map one upstream server-sent event onto a proxy stream item.

        Args:
            event: The event name, or ``None`` when the event had none.
            data: The event data, with multi-line data joined by ``\\n``.

        Returns:
            An item for the proxy stream restorer, or ``None`` to skip the
            event. The default passes ``data`` through as an SSE data line.
        """
        return f"data: {data}"

    def audit_metadata(self) -> dict[str, str]:
        """Return value-free metadata that identifies this upstream.

        Returns:
            The upstream type and the SHA-256 digest of the base URL.
        """
        return {"type": self.upstream_type, "endpoint_hash": self.endpoint_hash}

    async def __call__(
        self,
        payload: Mapping[str, Any],
        *,
        request_id: Optional[str] = None,
        stream: bool = False,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """Send one redacted request; stream when ``stream`` is true.

        Args:
            payload: The redacted JSON request, sent unchanged.
            request_id: Proxy request identifier. It is not forwarded.
            stream: Whether to return a stream of events.
            metadata: Proxy call metadata; ``api`` selects the API path.

        Returns:
            The decoded JSON object, or an async iterator of stream items.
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
        """Send one redacted request and return the decoded JSON object.

        Args:
            payload: The redacted JSON request, sent unchanged.
            metadata: Proxy call metadata; ``api`` selects the API path.

        Returns:
            The upstream JSON object.

        Raises:
            PrivacyProxyUpstreamError: With a reason from
                :data:`UPSTREAM_REASON_CODES` when the call is refused or
                fails.
        """
        prepared = self._prepare(payload, metadata, stream=False)
        with _http_log_guard():
            client = self._client()
            try:
                response = await self._send(client, prepared)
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
    ) -> AsyncIterator[Any]:
        """Send one redacted streaming request and return its event items.

        The egress decision, credential, status and redirect checks all run
        before this method returns, so a refusal surfaces as an HTTP error
        rather than as a stream event.

        Args:
            payload: The redacted JSON request, sent unchanged.
            metadata: Proxy call metadata; ``api`` selects the API path.

        Returns:
            An async iterator of items from :meth:`stream_item`.

        Raises:
            PrivacyProxyUpstreamError: With a reason from
                :data:`UPSTREAM_REASON_CODES` when the call is refused.
        """
        prepared = self._prepare(payload, metadata, stream=True)
        with _http_log_guard():
            client = self._client()
            try:
                response = await self._send(client, prepared)
            except BaseException:
                await client.aclose()
                raise
        return self._stream_items(client, response)

    def _prepare(
        self,
        payload: Mapping[str, Any],
        metadata: Optional[Mapping[str, Any]],
        *,
        stream: bool,
    ) -> _PreparedCall:
        path = self.api_paths.get(_api_name(metadata))
        if path is None:
            raise self._failure(
                PrivacyProxyUpstreamError(reason_code="upstream_api_unsupported")
            )
        url = self._base_url + path
        credential = (
            EgressCredential.BEARER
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
                PrivacyProxyUpstreamDeniedError(egress_reason_code=exc.reason_code)
            ) from None
        except EgressConfigurationError:
            raise self._failure(
                PrivacyProxyUpstreamDeniedError(egress_reason_code="policy_unavailable")
            ) from None

        headers = self.request_headers(stream=stream)
        if self._credential_file is not None:
            try:
                secret = self._read_credential_file()
            except SecretSourceError as exc:
                raise self._failure(
                    PrivacyProxyUpstreamCredentialError(secret_code=exc.code)
                ) from None
            headers.update(self.credential_headers(secret))

        body = _serialize(payload)
        if body is None:
            raise self._failure(
                PrivacyProxyUpstreamError(reason_code="upstream_request_invalid")
            )
        try:
            decision = decision.require_body(len(body))
        except EgressDenied as exc:
            raise self._failure(
                PrivacyProxyUpstreamDeniedError(egress_reason_code=exc.reason_code)
            ) from None
        return _PreparedCall(url=url, headers=headers, body=body, decision=decision)

    def _client(self) -> Any:
        import httpx

        return egress_async_http_client(
            timeout=httpx.Timeout(self._timeout, connect=self._connect_timeout),
            transport=self._http_transport,
        )

    async def _send(self, client: Any, prepared: _PreparedCall) -> Any:
        import httpx

        error: Optional[PrivacyProxyUpstreamError] = None
        try:
            request = client.build_request(
                "POST",
                prepared.url,
                content=prepared.body,
                headers=dict(prepared.headers),
            )
        except Exception:
            error = PrivacyProxyUpstreamError(reason_code="upstream_request_invalid")
        if error is not None:
            raise self._failure(error)
        try:
            with egress_scope(prepared.decision):
                response = await client.send(request, stream=True)
        except EgressDenied as exc:
            error = PrivacyProxyUpstreamDeniedError(egress_reason_code=exc.reason_code)
        except httpx.TimeoutException:
            error = PrivacyProxyUpstreamTimeoutError()
        except httpx.HTTPError:
            error = PrivacyProxyUpstreamError(reason_code="upstream_unreachable")
        except Exception:
            error = PrivacyProxyUpstreamError()
        if error is not None:
            # Raised outside the handler so no transport exception, which may
            # carry the URL, is chained to the proxy error.
            raise self._failure(error)
        if 200 <= response.status_code < 300:
            return response
        await response.aclose()
        raise self._failure(
            PrivacyProxyUpstreamError(reason_code=_status_reason(response.status_code))
        )

    async def _read_body(self, response: Any) -> bytes:
        import httpx

        declared = response.headers.get("content-length")
        if declared is not None and declared.strip().isdigit():
            if int(declared) > self._max_response_bytes:
                raise self._failure(
                    PrivacyProxyUpstreamError(reason_code="upstream_response_too_large")
                )
        chunks: list[bytes] = []
        total = 0
        error: Optional[PrivacyProxyUpstreamError] = None
        try:
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > self._max_response_bytes:
                    error = PrivacyProxyUpstreamError(
                        reason_code="upstream_response_too_large"
                    )
                    break
                chunks.append(chunk)
        except httpx.TimeoutException:
            error = PrivacyProxyUpstreamTimeoutError()
        except httpx.HTTPError:
            error = PrivacyProxyUpstreamError(reason_code="upstream_unreachable")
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
                PrivacyProxyUpstreamError(reason_code="upstream_invalid_response")
            )
        return decoded

    async def _stream_items(self, client: Any, response: Any) -> AsyncIterator[Any]:
        try:
            async for event, data in self._sse_events(response):
                item = self.stream_item(event, data)
                if item is not None:
                    yield item
        finally:
            with _http_log_guard():
                await response.aclose()
                await client.aclose()

    async def _sse_events(
        self, response: Any
    ) -> AsyncIterator[tuple[Optional[str], str]]:
        """Parse a bounded server-sent event stream into ``(event, data)``."""
        import httpx

        buffer = b""
        event_name: Optional[str] = None
        data_lines: list[str] = []
        event_bytes = 0
        chunks = response.aiter_bytes()
        while True:
            error: Optional[PrivacyProxyUpstreamError] = None
            chunk = b""
            try:
                with _http_log_guard():
                    chunk = await chunks.__anext__()
            except StopAsyncIteration:
                break
            except httpx.TimeoutException:
                error = PrivacyProxyUpstreamTimeoutError()
            except httpx.HTTPError:
                error = PrivacyProxyUpstreamError(reason_code="upstream_unreachable")
            if error is not None:
                raise self._failure(error)
            buffer += chunk
            start = 0
            while True:
                newline = buffer.find(b"\n", start)
                if newline < 0:
                    break
                raw_line, start = buffer[start:newline], newline + 1
                line = self._decode_line(raw_line)
                if not line:
                    if data_lines:
                        yield event_name, "\n".join(data_lines)
                    event_name, data_lines, event_bytes = None, [], 0
                    continue
                event_bytes += len(raw_line)
                if event_bytes > self._max_event_bytes:
                    raise self._failure(
                        PrivacyProxyUpstreamError(
                            reason_code="upstream_response_too_large"
                        )
                    )
                name, value = _sse_field(line)
                if name == "data":
                    data_lines.append(value)
                elif name == "event":
                    event_name = value or None
            buffer = buffer[start:]
            if len(buffer) > self._max_event_bytes:
                raise self._failure(
                    PrivacyProxyUpstreamError(reason_code="upstream_response_too_large")
                )
        if buffer:
            name, value = _sse_field(self._decode_line(buffer))
            if name == "data":
                data_lines.append(value)
            elif name == "event":
                event_name = value or None
        if data_lines:
            yield event_name, "\n".join(data_lines)

    def _decode_line(self, raw_line: bytes) -> str:
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        try:
            return raw_line.decode("utf-8")
        except UnicodeDecodeError:
            pass
        raise self._failure(
            PrivacyProxyUpstreamError(reason_code="upstream_invalid_response")
        )

    def _read_credential_file(self) -> str:
        assert self._credential_file is not None
        enforce = (
            self._enforce_permissions
            if self._enforce_permissions is not None
            else is_production_profile()
        )
        credential = read_secret_file(
            self._credential_file,
            setting=UPSTREAM_CREDENTIAL_SETTING,
            enforce_permissions=enforce,
        )
        if any(ord(char) < 0x21 or ord(char) == 0x7F for char in credential):
            # A header value cannot hold whitespace or control characters.
            raise SecretSourceError(
                UPSTREAM_CREDENTIAL_SETTING, SECRET_FILE_INVALID_ENCODING
            )
        return credential

    def _failure(self, error: PrivacyProxyUpstreamError) -> PrivacyProxyUpstreamError:
        """Log a value-free record of ``error`` and return it for raising."""
        _LOGGER.warning(
            "privacy proxy upstream call failed: reason=%s endpoint_hash=%s",
            error.reason_code,
            self.endpoint_hash[:16],
        )
        return error

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(endpoint_hash={self.endpoint_hash[:16]!r}, "
            f"credential={'file' if self._credential_file is not None else 'none'})"
        )


class OpenAICompatibleUpstream(EgressCheckedUpstream):
    """Upstream for providers that speak the OpenAI chat-completions API.

    The credential is sent as ``Authorization: Bearer <credential>``.  The
    redacted request body is posted unchanged to ``<base_url>/chat/completions``,
    or to ``<base_url>/responses`` and ``<base_url>/embeddings`` for the proxy's
    Responses and embeddings routes, and a streaming response is read as server-sent events, one JSON chunk per
    ``data:`` line, ending with ``data: [DONE]``.

    Example:
        >>> upstream = OpenAICompatibleUpstream(  # doctest: +SKIP
        ...     "https://llm.example.org/v1",
        ...     credential_file="/run/secrets/upstream_api_key",
        ... )
        >>> app = create_app(transport=upstream)  # doctest: +SKIP
    """

    api_paths: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            CHAT_COMPLETIONS_API: "/chat/completions",
            RESPONSES_API: "/responses",
            EMBEDDINGS_API: "/embeddings",
        }
    )
    upstream_type: ClassVar[str] = "openai_compatible"

    def credential_headers(self, credential: str) -> dict[str, str]:
        """Return the bearer ``Authorization`` header for ``credential``."""
        return {"Authorization": f"Bearer {credential}"}

    def stream_item(self, event: Optional[str], data: str) -> Any:
        """Decode one OpenAI stream chunk; ``[DONE]`` passes through.

        Raises:
            PrivacyProxyUpstreamError: ``upstream_invalid_response`` when the
                data is neither ``[DONE]`` nor a JSON object.
        """
        if data.strip() == _STREAM_DONE:
            return _STREAM_DONE
        decoded: Any = None
        try:
            decoded = json.loads(data)
        except ValueError:
            decoded = None
        if not isinstance(decoded, dict):
            raise self._failure(
                PrivacyProxyUpstreamError(reason_code="upstream_invalid_response")
            )
        return decoded


class DecisionsUpstream(EgressCheckedUpstream):
    """Upstream for providers that speak the OpenAI-compatible Decisions API.

    The privacy proxy's Decisions route
    (:mod:`openmed.service.privacy_proxy.decisions`) posts its screened body,
    with questions named ``q{i}`` and choices named ``option_{j}``, unchanged
    to ``<base_url>/decisions``. The credential is sent as
    ``Authorization: Bearer <credential>``. Decisions calls are never
    streamed, and every other proxy API is refused with
    ``upstream_api_unsupported`` before the egress policy is asked.

    Bind it to a route-table provider declared with the ``openai_decisions``
    API shape, for example ``create_app(route_table=table,
    upstreams={"hosted-decider": DecisionsUpstream(...)})``.

    Example:
        >>> upstream = DecisionsUpstream(  # doctest: +SKIP
        ...     "https://decisions.example.org/v1",
        ...     credential_file="/run/secrets/decisions_api_key",
        ... )
    """

    api_paths: ClassVar[Mapping[str, str]] = MappingProxyType(
        {DECISIONS_API: "/decisions"}
    )
    upstream_type: ClassVar[str] = "openai_decisions"

    def credential_headers(self, credential: str) -> dict[str, str]:
        """Return the bearer ``Authorization`` header for ``credential``."""
        return {"Authorization": f"Bearer {credential}"}

    async def stream(
        self,
        payload: Mapping[str, Any],
        *,
        metadata: Optional[Mapping[str, Any]] = None,
        **_: Any,
    ) -> AsyncIterator[Any]:
        """Refuse a streaming call: Decisions answers are one JSON object.

        Raises:
            PrivacyProxyUpstreamError: Always, with ``upstream_api_unsupported``,
                before any egress decision or connection.
        """
        del payload, metadata
        raise self._failure(
            PrivacyProxyUpstreamError(reason_code="upstream_api_unsupported")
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
    if destination.scheme not in _HTTP_SCHEMES or parts.query or parts.fragment:
        raise ValueError(message)
    if "?" in candidate or "#" in candidate:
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
    return CHAT_COMPLETIONS_API


def _serialize(payload: Any) -> Optional[bytes]:
    if not isinstance(payload, Mapping):
        return None
    try:
        return json.dumps(
            dict(payload),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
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
    "CHAT_COMPLETIONS_API",
    "DECISIONS_API",
    "DEFAULT_MAX_UPSTREAM_EVENT_BYTES",
    "DEFAULT_MAX_UPSTREAM_RESPONSE_BYTES",
    "DEFAULT_UPSTREAM_CONNECT_TIMEOUT_SECONDS",
    "DEFAULT_UPSTREAM_TIMEOUT_SECONDS",
    "EMBEDDINGS_API",
    "RESPONSES_API",
    "UPSTREAM_CREDENTIAL_SETTING",
    "UPSTREAM_REASON_CODES",
    "DecisionsUpstream",
    "EgressCheckedUpstream",
    "OpenAICompatibleUpstream",
    "PrivacyProxyUpstreamCredentialError",
    "PrivacyProxyUpstreamDeniedError",
    "PrivacyProxyUpstreamError",
    "PrivacyProxyUpstreamTimeoutError",
]
