"""Anthropic Messages API request adapter for the local privacy proxy.

Validates a ``POST /v1/messages`` request and redacts its ``system`` text and
``text`` content blocks through the same detector, tripwire and placeholder
map as the chat-completions route.  ``model``, ``role``, ``type``,
``stop_sequences`` and numeric fields are forwarded unchanged; other string
fields such as ``metadata`` are redacted like the chat route.  Other
non-text content blocks are refused until their redaction rules exist, so no
unredacted image, document or tool payload reaches a transport.

Signed ``thinking`` and ``redacted_thinking`` blocks on ``assistant`` turns
are forwarded byte-identical, because their signature covers the redacted
text the upstream produced.  The proxy never redacts or restores them.  A
client-supplied ``thinking`` text that trips the outbound tripwire is refused
instead of edited, and ``redacted_thinking.data`` is opaque and never decoded.

Responses are restored into the Messages ``message`` shape.  Placeholders are
restored only in ``text`` blocks and in the string leaves of ``tool_use``
``input`` objects, and only when this request's own redaction created them;
every other block type is returned unchanged.

Streaming requests get the Messages server-sent event protocol: named
``event:`` lines (``message_start``, ``content_block_start``,
``content_block_delta``, ``content_block_stop``, ``message_delta``,
``message_stop``, ``ping`` and ``error``) and no ``[DONE]`` sentinel.  Each
text block keeps its own incremental restorer, so a placeholder split across
``text_delta`` events is held back until it is complete, and ``tool_use``
input fragments are restored once they are reassembled at
``content_block_stop``.
"""

from __future__ import annotations

import codecs
import json
import re
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Optional

from ..privacy_gateway import (
    PrivacyGatewayError,
    PrivacyGatewayTransportResponse,
    coerce_gateway_entities,
    sha256_text,
)
from .app import (
    _SETTING_TOKEN,
    PrivacyProxy,
    PrivacyProxyError,
    PrivacyProxyRedactionError,
    PrivacyProxyRequestError,
    PrivacyProxyResponseError,
    PrivacyProxyTransportError,
    RedactedChatRequest,
    _bounded_items,
    _call_detector,
    _enforce_request_limits,
    _error_payload,
    _IncrementalRestorer,
    _iterate_response,
    _restore_stream_text,
    _transport_content,
    _walk_json_strings,
)
from .inbound import DEFAULT_MAX_RESPONSE_BYTES

MESSAGES_PATH = "/v1/messages"
MESSAGES_COMPATIBILITY_PATH = "/messages"
MESSAGES_API = "messages"
_ROLES = frozenset({"user", "assistant"})
# Forwarded verbatim; every other top-level string leaf is redacted.
# ``thinking`` is the request's extended-thinking setting, validated as tokens
# and numbers only, not a content block.
_UNTOUCHED_FIELDS = frozenset({"model", "stop_sequences", "stream", "thinking"})
# Tool definitions are contract, not content (#5124); refused until #5518's rule lands here.
_TOOL_FIELDS = ("tools", "tool_choice")
MESSAGE_TYPE = "message"
DEFAULT_STOP_REASON = "end_turn"
# Response blocks whose text the proxy restores.  Other block types, such as
# ``thinking``, are returned exactly as the transport produced them.
_TEXT_BLOCK = "text"
_TOOL_USE_BLOCK = "tool_use"
_THINKING_BLOCK = "thinking"
_REDACTED_THINKING_BLOCK = "redacted_thinking"
# Signed reasoning blocks accepted on assistant turns and forwarded unchanged,
# with the string fields each must carry.
_SIGNED_THINKING_FIELDS = {
    _THINKING_BLOCK: ("thinking", "signature"),
    _REDACTED_THINKING_BLOCK: ("data",),
}
# OpenAI-style finish reasons a plain transport may report, mapped to the
# Messages stop reason a client expects.  Anything else ends the turn.
_FINISH_REASON_STOP_REASONS = {"length": "max_tokens"}
# Stream event names are echoed into ``event:`` lines, so only plain lowercase
# names are accepted; anything else could break the server-sent event framing.
_EVENT_NAME = re.compile(r"[a-z][a-z_]{0,63}")
_SSE_EVENT_BOUNDARY = re.compile(r"\r\n\r\n|\n\n|\r\r")
_SSE_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_SSE_IGNORED_FIELDS = frozenset({"id", "retry"})
# Upper bound on one reassembled ``tool_use`` input, matching the inbound
# restorer's response budget.
_MAX_TOOL_INPUT_CHARS = DEFAULT_MAX_RESPONSE_BYTES


def validate_messages_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a valid Messages request or raise a coded 400."""
    model = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        raise PrivacyProxyRequestError(reason_code="model_invalid")
    max_tokens = payload.get("max_tokens")
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens < 1
    ):
        raise PrivacyProxyRequestError(reason_code="max_tokens_invalid")
    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise PrivacyProxyRequestError(reason_code="stream_invalid")
    if any(field in payload for field in _TOOL_FIELDS):
        raise PrivacyProxyRequestError(reason_code="tools_unsupported")
    if "thinking" in payload:
        _validate_thinking_config(payload["thinking"])

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise PrivacyProxyRequestError(reason_code="messages_required")
    for message in messages:
        if not isinstance(message, Mapping):
            raise PrivacyProxyRequestError(reason_code="invalid_message")
        if message.get("role") not in _ROLES:
            raise PrivacyProxyRequestError(reason_code="message_role_invalid")
        if "content" not in message:
            raise PrivacyProxyRequestError(reason_code="message_content_required")
        _validate_content(message["content"], role=message["role"])

    if "system" in payload:
        _validate_content(payload["system"], field="system")
    return dict(payload)


def prepare_messages_request(
    proxy: PrivacyProxy,
    payload: Mapping[str, Any],
    *,
    request_id: str,
) -> RedactedChatRequest:
    """Validate and redact one Messages request for the injected transport."""
    normalized = validate_messages_payload(payload)
    _enforce_request_limits(normalized, proxy.limits)
    placeholder_map: dict[str, str] = {}

    def redact(value: str, path: tuple[str, ...]) -> str:
        return proxy._redact_value(
            value,
            path=path,
            request_id=request_id,
            placeholder_map=placeholder_map,
        )

    redacted = {
        key: value
        if key in _UNTOUCHED_FIELDS or key in {"system", "messages"}
        else _walk_json_strings(value, redact, (key,))
        for key, value in normalized.items()
    }

    def check_thinking(text: str) -> None:
        _refuse_identifier_in_thinking(proxy, text)

    if "system" in normalized:
        redacted["system"] = _redact_content(
            normalized["system"], ("system",), redact, check_thinking
        )
    redacted["messages"] = [
        {
            **message,
            "content": _redact_content(
                message["content"],
                ("messages", str(index), "content"),
                redact,
                check_thinking,
            ),
        }
        for index, message in enumerate(normalized["messages"])
    ]
    thinking_blocks = sum(
        1
        for message in normalized["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] in _SIGNED_THINKING_FIELDS
    )

    model = str(normalized["model"])
    digest = sha256_text(f"{request_id}:{model}")
    return RedactedChatRequest(
        payload=redacted,
        request_id=request_id,
        completion_id=f"msg_{digest[:24]}",
        created=int(digest[:8], 16),
        model=model,
        stream=bool(normalized.get("stream", False)),
        placeholder_map=placeholder_map,
        api=MESSAGES_API,
        thinking_block_count=thinking_blocks,
    )


def restore_messages_response(
    proxy: PrivacyProxy,
    response: Any,
    prepared: RedactedChatRequest,
) -> dict[str, Any]:
    """Restore a non-streaming transport reply into a Messages ``message``.

    A Messages-shaped mapping keeps its blocks, ``stop_reason`` and ``usage``;
    missing envelope fields get deterministic defaults.  Any other reply that
    carries text (a string, a ``PrivacyGatewayTransportResponse``, or a mapping
    understood by the chat route) becomes one ``text`` block in a ``message``
    whose ``id`` derives from the request digest.

    Placeholders are restored in ``text`` blocks and in the string leaves of
    ``tool_use`` ``input`` objects, which stay JSON objects.  All of them are
    checked together, so an unknown, duplicated or mangled placeholder anywhere
    in those blocks rejects the whole reply.

    Args:
        proxy: The proxy that prepared the request.
        response: The transport reply.
        prepared: The redacted request whose placeholder map may be restored.

    Returns:
        A JSON-compatible Messages response object.

    Raises:
        PrivacyProxyTransportError: If the reply has no usable Messages shape
            or text (reason ``invalid_transport_response``).
        PrivacyProxyResponseError: If restoration is rejected, for example
            with reason ``unknown_placeholder``, ``duplicate_placeholder`` or
            ``mangled_placeholder``.
    """
    value = (
        response.text
        if isinstance(response, PrivacyGatewayTransportResponse)
        else response
    )
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, Mapping) and _is_message_shaped(value):
        message = _message_from_mapping(value, prepared)
        _restore_message_blocks(proxy, message["content"], prepared)
        return message
    try:
        text = _transport_content(value)
    except PrivacyProxyTransportError:
        raise
    except Exception:
        raise PrivacyProxyTransportError(
            reason_code="invalid_transport_response"
        ) from None
    content = [{"type": _TEXT_BLOCK, "text": text}]
    _restore_message_blocks(proxy, content, prepared)
    return message_envelope(
        prepared,
        content=content,
        stop_reason=_stop_reason_from_finish(value),
    )


def message_envelope(
    prepared: RedactedChatRequest,
    *,
    content: list[dict[str, Any]],
    stop_reason: Optional[str] = DEFAULT_STOP_REASON,
) -> dict[str, Any]:
    """Return a Messages ``message`` object for proxy-built replies.

    The proxy does not count tokens for a transport that returns plain text,
    so ``usage`` reports zero input and output tokens.

    Args:
        prepared: The redacted request the reply answers.
        content: The reply's content blocks.
        stop_reason: The Messages stop reason, or ``None`` for a message that
            is still streaming.

    Returns:
        A JSON-compatible Messages response object.
    """
    return {
        "id": prepared.completion_id,
        "type": MESSAGE_TYPE,
        "role": "assistant",
        "model": prepared.model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


def _is_message_shaped(value: Mapping[str, Any]) -> bool:
    if "type" in value:
        if value["type"] != MESSAGE_TYPE:
            raise PrivacyProxyTransportError(reason_code="invalid_transport_response")
        return True
    return isinstance(value.get("content"), list)


def _message_from_mapping(
    value: Mapping[str, Any],
    prepared: RedactedChatRequest,
) -> dict[str, Any]:
    content = value.get("content")
    if not isinstance(content, list):
        raise PrivacyProxyTransportError(reason_code="invalid_transport_response")
    blocks: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, Mapping) or not isinstance(block.get("type"), str):
            raise PrivacyProxyTransportError(reason_code="invalid_transport_response")
        if block["type"] == _TEXT_BLOCK and not isinstance(block.get("text"), str):
            raise PrivacyProxyTransportError(reason_code="invalid_transport_response")
        if block["type"] == _TOOL_USE_BLOCK and not isinstance(
            block.get("input"), Mapping
        ):
            raise PrivacyProxyTransportError(reason_code="invalid_transport_response")
        blocks.append(dict(block))
    defaults = message_envelope(prepared, content=blocks)
    message = {str(key): item for key, item in value.items()}
    message["content"] = blocks
    for key, default in defaults.items():
        message.setdefault(key, default)
    return message


def _restore_message_blocks(
    proxy: PrivacyProxy,
    blocks: list[dict[str, Any]],
    prepared: RedactedChatRequest,
) -> None:
    """Restore text and tool input in place, checking all blocks together."""
    targets: list[tuple[dict[str, Any], str]] = []
    for block in blocks:
        if block["type"] == _TEXT_BLOCK:
            targets.append((block, "text"))
        elif block["type"] == _TOOL_USE_BLOCK:
            targets.append((block, "input"))
    if not targets:
        return
    restored = restore_placeholders(
        proxy,
        [block[key] for block, key in targets],
        prepared,
    )
    for (block, key), value in zip(targets, restored):
        block[key] = value


def restore_placeholders(
    proxy: PrivacyProxy,
    value: Any,
    prepared: RedactedChatRequest,
) -> Any:
    """Restore this request's placeholders in a JSON-like value.

    The chat route's restorer does the work, so unknown, duplicated and
    malformed placeholders are rejected the same way.  A malformed or
    fragmentary placeholder is reported with reason ``mangled_placeholder``.

    Args:
        proxy: The proxy that prepared the request.
        value: Text or a JSON-like tree to restore.
        prepared: The redacted request whose placeholder map may be restored.

    Returns:
        The restored value, with the same structure.

    Raises:
        PrivacyProxyResponseError: If restoration is rejected.
    """
    try:
        return proxy.restore_value(value, prepared)
    except PrivacyProxyResponseError as exc:
        if exc.reason_code == "malformed_placeholder":
            raise PrivacyProxyResponseError(reason_code="mangled_placeholder") from None
        raise


def _stop_reason_from_finish(value: Any) -> str:
    if isinstance(value, Mapping):
        choices = value.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            finish_reason = choices[0].get("finish_reason")
            if isinstance(finish_reason, str):
                return _FINISH_REASON_STOP_REASONS.get(
                    finish_reason, DEFAULT_STOP_REASON
                )
    return DEFAULT_STOP_REASON


MessagesStreamEvent = tuple[str, dict[str, Any]]


async def stream_messages_events(
    proxy: PrivacyProxy,
    response: Any,
    prepared: RedactedChatRequest,
) -> AsyncIterator[MessagesStreamEvent]:
    """Yield restored Messages stream events as ``(name, data)`` pairs.

    The transport may yield named server-sent event text from a Messages
    upstream (in chunks of any size), parsed event mappings, plain text
    chunks from a local model, or one complete Messages ``message``.  Plain
    text gets a synthesized ``message_start``, one text block and a closing
    ``message_delta`` and ``message_stop``.  A stream that ends early is
    closed the same way so the client always sees a complete sequence.

    Args:
        proxy: The proxy that prepared the request; its stream time bound
            applies.
        response: The transport's streaming reply.
        prepared: The redacted request whose placeholder map may be restored.

    Yields:
        Event name and JSON-compatible event data.

    Raises:
        PrivacyProxyTransportError: If the transport fails mid-stream
            (``transport_failed``) or sends an ``error`` event
            (``upstream_stream_error``).
        PrivacyProxyResponseError: If an event is malformed
            (``invalid_stream_chunk``) or restoration is rejected.
        PrivacyProxyTimeoutError: If the stream time bound passes.
    """
    stream = _MessagesStream(proxy, prepared)
    try:
        async for item in _bounded_items(
            _transport_items(response),
            proxy.limits.max_stream_seconds,
        ):
            for event in stream.feed(item):
                yield event
        for event in stream.finish():
            yield event
    except PrivacyProxyError:
        raise
    except PrivacyGatewayError as exc:
        raise PrivacyProxyResponseError(
            reason_code=getattr(exc, "reason_code", None) or "mangled_placeholder"
        ) from None
    except Exception:
        raise PrivacyProxyResponseError() from None


async def messages_stream_body(
    proxy: PrivacyProxy,
    response: Any,
    prepared: RedactedChatRequest,
) -> AsyncIterator[bytes]:
    """Encode restored Messages events as named server-sent events.

    A failure ends the stream with one ``error`` event that carries only the
    proxy's error code and reason, never response text.

    Args:
        proxy: The proxy that prepared the request.
        response: The transport's streaming reply.
        prepared: The redacted request whose placeholder map may be restored.

    Yields:
        UTF-8 encoded ``event:`` and ``data:`` frames.
    """
    events = stream_messages_events(proxy, response, prepared)
    try:
        async with aclosing(events):
            async for name, data in events:
                yield _sse_frame(name, data)
    except PrivacyProxyError as exc:
        yield _sse_frame("error", messages_error_event(exc))
    except Exception:
        yield _sse_frame("error", messages_error_event(PrivacyProxyResponseError()))


def messages_error_event(exc: PrivacyProxyError) -> dict[str, Any]:
    """Return the value-free ``error`` event data for a stream failure.

    Args:
        exc: The proxy error that ended the stream.

    Returns:
        The proxy's error envelope tagged with ``"type": "error"``.
    """
    return {"type": "error", **_error_payload(exc)}


def _sse_frame(name: str, data: Mapping[str, Any]) -> bytes:
    payload = json.dumps(data, separators=(",", ":"))
    return f"event: {name}\ndata: {payload}\n\n".encode("utf-8")


async def _transport_items(response: Any) -> AsyncIterator[Any]:
    """Yield transport items, reporting a failing transport without its text."""
    try:
        async for item in _iterate_response(response):
            yield item
    except PrivacyProxyError:
        raise
    except Exception:
        raise PrivacyProxyTransportError() from None


@dataclass
class _StreamBlock:
    """Restoration state for one content block index."""

    kind: str
    restorer: Optional[_IncrementalRestorer] = None
    json_parts: list[str] = field(default_factory=list)
    json_chars: int = 0
    start_input: Mapping[str, Any] = field(default_factory=dict)
    open: bool = True


class _MessagesStream:
    """Turn transport stream items into restored Messages events."""

    def __init__(self, proxy: PrivacyProxy, prepared: RedactedChatRequest) -> None:
        self.proxy = proxy
        self.prepared = prepared
        self.seen_placeholders: set[str] = set()
        # ``None`` until the first item, then ``events``, ``text`` or
        # ``message``; a transport may not switch between them.
        self.mode: Optional[str] = None
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.sse_buffer = ""
        self.pending_text = ""
        self.blocks: dict[int, _StreamBlock] = {}
        self.started = False
        self.delta_sent = False
        self.stopped = False

    def feed(self, item: Any) -> list[MessagesStreamEvent]:
        """Return the events that one transport item completes."""
        if isinstance(item, bytes):
            item = self.decoder.decode(item)
        if isinstance(item, PrivacyGatewayTransportResponse):
            return self._text(item.text)
        if isinstance(item, str):
            return self._feed_text(item)
        if isinstance(item, Mapping):
            return self._feed_mapping(item)
        raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")

    def finish(self) -> list[MessagesStreamEvent]:
        """Flush held-back text and close the message."""
        events: list[MessagesStreamEvent] = []
        tail = self.decoder.decode(b"", final=True)
        if tail:
            events.extend(self._feed_text(tail))
        if self.mode == "events":
            events.extend(self._drain_sse(final=True))
        elif self.mode is None and self.pending_text:
            events.extend(self._text(""))
        if self.stopped:
            return events
        events.extend(self._ensure_started())
        events.extend(self._close_open_blocks())
        if not self.delta_sent:
            events.append(self._message_delta())
        self.stopped = True
        events.append(("message_stop", {"type": "message_stop"}))
        return events

    def _set_mode(self, mode: str) -> None:
        if self.mode is None:
            self.mode = mode
        elif self.mode != mode:
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")

    def _feed_text(self, text: str) -> list[MessagesStreamEvent]:
        if self.mode is None:
            probe = (self.pending_text + text).lstrip()
            if not probe:
                self.pending_text += text
                return []
            self._set_mode(
                "events" if probe.startswith(("event:", "data:")) else "text"
            )
        if self.mode == "events":
            self.sse_buffer += self.pending_text + text
            self.pending_text = ""
            return self._drain_sse(final=False)
        return self._text(text)

    def _feed_mapping(self, item: Mapping[str, Any]) -> list[MessagesStreamEvent]:
        kind = item.get("type")
        if kind == MESSAGE_TYPE:
            self._set_mode("message")
            message = restore_messages_response(self.proxy, item, self.prepared)
            return self._message_events(message)
        if isinstance(kind, str):
            self._set_mode("events")
            return self._event(item)
        try:
            text = _transport_content(item)
        except Exception:
            raise PrivacyProxyResponseError(
                reason_code="invalid_stream_chunk"
            ) from None
        return self._text(text)

    def _drain_sse(self, *, final: bool) -> list[MessagesStreamEvent]:
        events: list[MessagesStreamEvent] = []
        while True:
            boundary = _SSE_EVENT_BOUNDARY.search(self.sse_buffer)
            if boundary is None:
                break
            block = self.sse_buffer[: boundary.start()]
            self.sse_buffer = self.sse_buffer[boundary.end() :]
            events.extend(self._sse_block(block))
        if final and self.sse_buffer.strip():
            block, self.sse_buffer = self.sse_buffer, ""
            events.extend(self._sse_block(block))
        return events

    def _sse_block(self, block: str) -> list[MessagesStreamEvent]:
        name: Optional[str] = None
        data_lines: list[str] = []
        for line in _SSE_LINE_BREAK.split(block):
            if not line or line.startswith(":"):
                continue
            field_name, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field_name == "event":
                name = value
            elif field_name == "data":
                data_lines.append(value)
            elif field_name not in _SSE_IGNORED_FIELDS:
                raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        if not data_lines:
            return []
        data = "\n".join(data_lines)
        if data.strip() == "[DONE]":
            return []
        try:
            parsed = json.loads(data)
        except ValueError:
            raise PrivacyProxyResponseError(
                reason_code="invalid_stream_chunk"
            ) from None
        if not isinstance(parsed, Mapping):
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        event = dict(parsed)
        if name is not None:
            if event.setdefault("type", name) != name:
                raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        return self._event(event)

    def _event(self, event: Mapping[str, Any]) -> list[MessagesStreamEvent]:
        kind = event.get("type")
        if not isinstance(kind, str) or not _EVENT_NAME.fullmatch(kind):
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        if self.stopped:
            return []
        if kind == MESSAGE_TYPE:
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        if kind == "error":
            # Upstream error text is never forwarded; only a reason code is.
            raise PrivacyProxyTransportError(reason_code="upstream_stream_error")
        if kind == "ping":
            return [("ping", {"type": "ping"})]
        if kind == "message_start":
            return self._message_start(event)
        if kind == "content_block_start":
            return self._block_start(event)
        if kind == "content_block_delta":
            return self._block_delta(event)
        if kind == "content_block_stop":
            return self._block_stop(self._open_block(event), event)
        if kind == "message_delta":
            events = self._ensure_started() + self._close_open_blocks()
            self.delta_sent = True
            events.append(("message_delta", dict(event)))
            return events
        if kind == "message_stop":
            events = self._ensure_started() + self._close_open_blocks()
            if not self.delta_sent:
                events.append(self._message_delta())
            self.stopped = True
            events.append(("message_stop", dict(event)))
            return events
        # Event types added to the protocol later pass through unchanged.
        return [(kind, dict(event))]

    def _ensure_started(self) -> list[MessagesStreamEvent]:
        if self.started:
            return []
        self.started = True
        message = message_envelope(self.prepared, content=[], stop_reason=None)
        return [("message_start", {"type": "message_start", "message": message})]

    def _message_start(self, event: Mapping[str, Any]) -> list[MessagesStreamEvent]:
        message = event.get("message")
        if self.started or not isinstance(message, Mapping):
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        if message.get("content", []) != []:
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        normalized = {str(key): value for key, value in message.items()}
        defaults = message_envelope(self.prepared, content=[], stop_reason=None)
        for key, default in defaults.items():
            normalized.setdefault(key, default)
        self.started = True
        return [("message_start", {**dict(event), "message": normalized})]

    def _block_start(self, event: Mapping[str, Any]) -> list[MessagesStreamEvent]:
        events = self._ensure_started()
        index = event.get("index")
        block = event.get("content_block")
        if (
            not _is_block_index(index)
            or index in self.blocks
            or not isinstance(block, Mapping)
            or not isinstance(block.get("type"), str)
        ):
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        if block["type"] == _TEXT_BLOCK:
            initial = block.get("text", "")
            if not isinstance(initial, str):
                raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
            state = _StreamBlock(_TEXT_BLOCK, restorer=self._restorer())
            self.blocks[index] = state
            started = {**dict(block), "text": ""}
            events.append(
                ("content_block_start", {**dict(event), "content_block": started})
            )
            if initial:
                events.extend(self._text_delta(index, state, initial))
        elif block["type"] == _TOOL_USE_BLOCK:
            start_input = block.get("input", {})
            if not isinstance(start_input, Mapping):
                raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
            self.blocks[index] = _StreamBlock(
                _TOOL_USE_BLOCK, start_input=dict(start_input)
            )
            started = {**dict(block), "input": {}}
            events.append(
                ("content_block_start", {**dict(event), "content_block": started})
            )
        else:
            self.blocks[index] = _StreamBlock(block["type"])
            events.append(("content_block_start", dict(event)))
        return events

    def _block_delta(self, event: Mapping[str, Any]) -> list[MessagesStreamEvent]:
        state = self._open_block(event)
        index = event["index"]
        delta = event.get("delta")
        if not isinstance(delta, Mapping) or not isinstance(delta.get("type"), str):
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        delta_type = delta["type"]
        if state.kind == _TEXT_BLOCK and delta_type == "text_delta":
            text = delta.get("text")
            if not isinstance(text, str):
                raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
            return self._text_delta(index, state, text, event=event)
        if state.kind == _TOOL_USE_BLOCK and delta_type == "input_json_delta":
            fragment = delta.get("partial_json")
            if not isinstance(fragment, str):
                raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
            state.json_chars += len(fragment)
            if state.json_chars > _MAX_TOOL_INPUT_CHARS:
                raise PrivacyProxyResponseError(
                    reason_code="restoration_limit_exceeded"
                )
            state.json_parts.append(fragment)
            return []
        if state.kind in (_TEXT_BLOCK, _TOOL_USE_BLOCK) and delta_type in (
            "text_delta",
            "input_json_delta",
        ):
            # A mismatched delta would bypass this block's restoration rule.
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        return [("content_block_delta", dict(event))]

    def _block_stop(
        self,
        state: _StreamBlock,
        event: Mapping[str, Any],
    ) -> list[MessagesStreamEvent]:
        index = event["index"]
        events: list[MessagesStreamEvent] = []
        if state.kind == _TEXT_BLOCK and state.restorer is not None:
            tail = state.restorer.finish()
            if tail:
                events.append(_text_delta_event(index, tail))
        elif state.kind == _TOOL_USE_BLOCK:
            events.extend(self._tool_input_delta(index, state))
        state.open = False
        events.append(("content_block_stop", dict(event)))
        return events

    def _tool_input_delta(
        self,
        index: int,
        state: _StreamBlock,
    ) -> list[MessagesStreamEvent]:
        raw = "".join(state.json_parts)
        if raw.strip():
            try:
                value = json.loads(raw)
            except ValueError:
                raise PrivacyProxyResponseError(
                    reason_code="invalid_stream_chunk"
                ) from None
            if not isinstance(value, Mapping):
                raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        else:
            value = state.start_input
        if not raw.strip() and not value:
            return []
        restored = self._restore_tree(value)
        partial_json = json.dumps(restored, ensure_ascii=False, separators=(",", ":"))
        return [_input_json_delta_event(index, partial_json)]

    def _close_open_blocks(self) -> list[MessagesStreamEvent]:
        events: list[MessagesStreamEvent] = []
        for index in sorted(self.blocks):
            state = self.blocks[index]
            if state.open:
                stop = {"type": "content_block_stop", "index": index}
                events.extend(self._block_stop(state, stop))
        return events

    def _open_block(self, event: Mapping[str, Any]) -> _StreamBlock:
        index = event.get("index")
        state = self.blocks.get(index) if _is_block_index(index) else None
        if state is None or not state.open:
            raise PrivacyProxyResponseError(reason_code="invalid_stream_chunk")
        return state

    def _text(self, text: str) -> list[MessagesStreamEvent]:
        """Append plain transport text to one synthesized text block."""
        self._set_mode("text")
        text, self.pending_text = self.pending_text + text, ""
        events = self._ensure_started()
        state = self.blocks.get(0)
        if state is None:
            state = _StreamBlock(_TEXT_BLOCK, restorer=self._restorer())
            self.blocks[0] = state
            events.append(
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": _TEXT_BLOCK, "text": ""},
                    },
                )
            )
        if text:
            events.extend(self._text_delta(0, state, text))
        return events

    def _text_delta(
        self,
        index: int,
        state: _StreamBlock,
        text: str,
        *,
        event: Optional[Mapping[str, Any]] = None,
    ) -> list[MessagesStreamEvent]:
        assert state.restorer is not None
        safe = state.restorer.feed(text)
        if not safe:
            return []
        if event is None:
            return [_text_delta_event(index, safe)]
        delta = {**dict(event["delta"]), "text": safe}
        return [("content_block_delta", {**dict(event), "delta": delta})]

    def _message_events(self, message: Mapping[str, Any]) -> list[MessagesStreamEvent]:
        """Replay one restored, complete message as a stream."""
        start = {
            **dict(message),
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
        }
        events: list[MessagesStreamEvent] = [
            ("message_start", {"type": "message_start", "message": start})
        ]
        for index, block in enumerate(message["content"]):
            if block["type"] == _TEXT_BLOCK:
                started = {**block, "text": ""}
            elif block["type"] == _TOOL_USE_BLOCK:
                started = {**block, "input": {}}
            else:
                started = dict(block)
            events.append(
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": started,
                    },
                )
            )
            if block["type"] == _TEXT_BLOCK and block["text"]:
                events.append(_text_delta_event(index, block["text"]))
            elif block["type"] == _TOOL_USE_BLOCK and block["input"]:
                partial_json = json.dumps(
                    block["input"], ensure_ascii=False, separators=(",", ":")
                )
                events.append(_input_json_delta_event(index, partial_json))
            events.append(
                ("content_block_stop", {"type": "content_block_stop", "index": index})
            )
        usage = message.get("usage")
        output_tokens = (
            usage.get("output_tokens", 0) if isinstance(usage, Mapping) else 0
        )
        events.append(
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": message.get("stop_reason", DEFAULT_STOP_REASON),
                        "stop_sequence": message.get("stop_sequence"),
                    },
                    "usage": {"output_tokens": output_tokens},
                },
            )
        )
        events.append(("message_stop", {"type": "message_stop"}))
        self.started = self.delta_sent = self.stopped = True
        return events

    def _message_delta(self) -> MessagesStreamEvent:
        return (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": DEFAULT_STOP_REASON, "stop_sequence": None},
                "usage": {"output_tokens": 0},
            },
        )

    def _restorer(self) -> _IncrementalRestorer:
        return _IncrementalRestorer(
            self.prepared.placeholder_map,
            self.seen_placeholders,
        )

    def _restore_tree(self, value: Any) -> Any:
        if isinstance(value, str):
            return _restore_stream_text(
                value,
                self.prepared.placeholder_map,
                self.seen_placeholders,
            )
        if isinstance(value, Mapping):
            restored = {
                self._restore_tree(str(key)): self._restore_tree(item)
                for key, item in value.items()
            }
            if len(restored) != len(value):
                raise PrivacyProxyResponseError(reason_code="duplicate_response_key")
            return restored
        if isinstance(value, list):
            return [self._restore_tree(item) for item in value]
        return value


def _is_block_index(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _text_delta_event(index: int, text: str) -> MessagesStreamEvent:
    return (
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": text},
        },
    )


def _input_json_delta_event(index: int, partial_json: str) -> MessagesStreamEvent:
    return (
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": partial_json},
        },
    )


def _validate_content(
    content: Any,
    *,
    field: str = "content",
    role: Optional[str] = None,
) -> None:
    if isinstance(content, str):
        return
    if not isinstance(content, list) or not content:
        raise PrivacyProxyRequestError(reason_code=f"{field}_invalid")
    for block in content:
        if not isinstance(block, Mapping) or not isinstance(block.get("type"), str):
            raise PrivacyProxyRequestError(reason_code="content_block_invalid")
        block_type = block["type"]
        if block_type in _SIGNED_THINKING_FIELDS and role == "assistant":
            required = _SIGNED_THINKING_FIELDS[block_type]
        elif block_type == _TEXT_BLOCK:
            required = ("text",)
        else:
            raise PrivacyProxyRequestError(reason_code="content_block_unsupported")
        if not all(isinstance(block.get(name), str) for name in required):
            raise PrivacyProxyRequestError(reason_code="content_block_invalid")


def _validate_thinking_config(value: Any) -> None:
    """Accept the extended-thinking setting only as tokens and numbers."""
    if not isinstance(value, Mapping):
        raise PrivacyProxyRequestError(reason_code="thinking_invalid")
    for item in value.values():
        if item is None or isinstance(item, (bool, int)):
            continue
        if isinstance(item, str) and _SETTING_TOKEN.fullmatch(item):
            continue
        raise PrivacyProxyRequestError(reason_code="thinking_invalid")


def _refuse_identifier_in_thinking(proxy: PrivacyProxy, text: str) -> None:
    """Refuse a thinking block whose text trips the outbound tripwire.

    Upstream only ever saw redacted text, so a genuine block holds placeholders,
    not identifiers.  Editing the text would invalidate its signature, so a hit
    refuses the request instead.  The text itself never enters the error.
    """
    if not text:
        return
    try:
        residual = _call_detector(
            proxy.tripwire_extractor,
            text,
            model_name=proxy.redaction_model,
            confidence_threshold=0.0,
            use_smart_merging=True,
            lang="en",
            normalize_accents=None,
        )
        entities = coerce_gateway_entities(residual, text)
    except Exception:
        raise PrivacyProxyRedactionError() from None
    if entities:
        raise PrivacyProxyRedactionError(
            reason_code="thinking_block_contains_identifier"
        )


def _redact_content(
    content: Any,
    path: tuple[str, ...],
    redact: Callable[[str, tuple[str, ...]], str],
    check_thinking: Callable[[str], None],
) -> Any:
    if isinstance(content, str):
        return redact(content, path)
    blocks: list[Any] = []
    for index, block in enumerate(content):
        if block["type"] == _THINKING_BLOCK:
            check_thinking(block["thinking"])
            blocks.append(dict(block))
        elif block["type"] == _REDACTED_THINKING_BLOCK:
            blocks.append(dict(block))
        else:
            blocks.append(
                {**block, "text": redact(block["text"], (*path, str(index), "text"))}
            )
    return blocks


__all__ = [
    "DEFAULT_STOP_REASON",
    "MESSAGES_COMPATIBILITY_PATH",
    "MESSAGES_PATH",
    "MESSAGE_TYPE",
    "MessagesStreamEvent",
    "message_envelope",
    "messages_error_event",
    "messages_stream_body",
    "prepare_messages_request",
    "restore_messages_response",
    "restore_placeholders",
    "stream_messages_events",
    "validate_messages_payload",
]
