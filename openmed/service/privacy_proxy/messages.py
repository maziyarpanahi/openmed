"""Anthropic Messages API adapter for the local privacy proxy.

Validates a ``POST /v1/messages`` request and redacts its ``system`` text,
``text`` content blocks and tool traffic through the same detector, tripwire
and placeholder map as the chat-completions route.  ``model``, ``role``,
``type``, ``stop_sequences`` and numeric fields are forwarded unchanged; other
string fields such as ``metadata`` are redacted like the chat route.

``tool_use`` blocks keep ``id`` and ``name`` byte for byte and have every
string leaf of ``input`` redacted.  ``tool_result`` blocks keep
``tool_use_id`` and ``is_error`` byte for byte and have string content or
``text`` blocks redacted.  Other content blocks, including an image or
document inside a ``tool_result``, are refused until their redaction rules
exist, so no unredacted media or thinking payload reaches a transport.

Responses are restored into the Messages ``message`` shape.  Placeholders are
restored only in ``text`` blocks and in the string leaves of ``tool_use``
``input`` objects, and only when this request's own redaction created them;
every other block type is returned unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any, Optional

from ..privacy_gateway import PrivacyGatewayTransportResponse, sha256_text
from .app import (
    _CHAT_CONTENT_PART_TYPES,
    _MEDIA_CONTENT_PART_KEYS,
    PrivacyProxy,
    PrivacyProxyError,
    PrivacyProxyLimitError,
    PrivacyProxyRequestError,
    PrivacyProxyResponseError,
    PrivacyProxyTransportError,
    RedactedChatRequest,
    _check_content_part,
    _enforce_request_limits,
    _error_payload,
    _transport_content,
    _walk_json_strings,
)

MESSAGES_PATH = "/v1/messages"
MESSAGES_COMPATIBILITY_PATH = "/messages"
MESSAGES_API = "messages"
_ROLES = frozenset({"user", "assistant"})
# Forwarded verbatim; every other top-level string leaf is redacted.
_UNTOUCHED_FIELDS = frozenset({"model", "stop_sequences", "stream"})
# Tool definitions are contract, not content (#5124); refused until #5518's rule lands here.
_TOOL_FIELDS = ("tools", "tool_choice")
_TEXT_BLOCK = "text"
_TOOL_USE_BLOCK = "tool_use"
_TOOL_RESULT_BLOCK = "tool_result"
_MESSAGE_TYPES = _CHAT_CONTENT_PART_TYPES | {_TOOL_USE_BLOCK, _TOOL_RESULT_BLOCK}
_RESULT_TYPES = _CHAT_CONTENT_PART_TYPES
# Identifiers that link a tool result to its call; forwarded byte for byte.
_TOOL_USE_VERBATIM = frozenset({"type", "id", "name"})
_TOOL_RESULT_VERBATIM = frozenset({"type", "tool_use_id", "is_error"})

MESSAGE_TYPE = "message"
DEFAULT_STOP_REASON = "end_turn"
# OpenAI-style finish reasons a plain transport may report, mapped to the
# Messages stop reason a client expects.  Anything else ends the turn.
_FINISH_REASON_STOP_REASONS = {"length": "max_tokens"}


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
    if stream:
        # Messages streaming restoration is tracked separately; fail closed.
        raise PrivacyProxyRequestError(reason_code="stream_unsupported")
    if any(field in payload for field in _TOOL_FIELDS):
        raise PrivacyProxyRequestError(reason_code="tools_unsupported")

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise PrivacyProxyRequestError(reason_code="messages_required")
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise PrivacyProxyRequestError(reason_code="invalid_message")
        if message.get("role") not in _ROLES:
            raise PrivacyProxyRequestError(reason_code="message_role_invalid")
        if "content" not in message:
            raise PrivacyProxyRequestError(reason_code="message_content_required")
        _validate_content(message["content"], message_index=index)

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
    _enforce_redacted_text_limit(normalized, proxy.limits.max_text_chars)
    placeholder_map: dict[str, str] = {}

    def redact(value: str, path: tuple[str, ...]) -> str:
        return proxy._redact_value(
            value,
            path=path,
            request_id=request_id,
            placeholder_map=placeholder_map,
        )

    redacted = _redact_payload(normalized, redact)

    model = str(normalized["model"])
    digest = sha256_text(f"{request_id}:{model}")
    return RedactedChatRequest(
        payload=redacted,
        request_id=request_id,
        completion_id=f"msg_{digest[:24]}",
        created=int(digest[:8], 16),
        model=model,
        stream=False,
        placeholder_map=placeholder_map,
        api=MESSAGES_API,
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


def messages_error_payload(exc: PrivacyProxyError) -> dict[str, Any]:
    """Return a proxy error in the Messages API error shape.

    Args:
        exc: The value-free proxy error.

    Returns:
        ``{"type": "error", "error": {"type", "message", "openmed_code",
        "openmed_reason"}}``. It never carries request text.
    """
    return _error_payload(exc, api=MESSAGES_API)


def messages_stream_error_event(exc: PrivacyProxyError) -> bytes:
    """Encode a proxy error as a Messages ``event: error`` server-sent event.

    Args:
        exc: The value-free proxy error raised while a stream is open.

    Returns:
        One UTF-8 SSE frame whose data is :func:`messages_error_payload`.
    """
    data = json.dumps(messages_error_payload(exc), separators=(",", ":"))
    return f"event: error\ndata: {data}\n\n".encode("utf-8")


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


def _validate_content(
    content: Any, *, field: str = "content", message_index: int | None = None
) -> None:
    if isinstance(content, str):
        return
    if not isinstance(content, list) or not content:
        raise PrivacyProxyRequestError(reason_code=f"{field}_invalid")
    for block in content:
        if not isinstance(block, Mapping) or not isinstance(block.get("type"), str):
            raise PrivacyProxyRequestError(reason_code="content_block_invalid")
        block_type = block["type"]
        if message_index is not None:
            _check_content_part(block, _MESSAGE_TYPES, message_index)
        elif _MEDIA_CONTENT_PART_KEYS.intersection(block):
            # System blocks have no message index.
            raise PrivacyProxyRequestError(reason_code="content_block_unsupported")
        if block_type == _TEXT_BLOCK:
            _validate_text_block(block)
        elif message_index is not None and block_type == _TOOL_USE_BLOCK:
            _validate_tool_use_block(block)
        elif message_index is not None and block_type == _TOOL_RESULT_BLOCK:
            _validate_tool_result_block(block, message_index)
        else:
            raise PrivacyProxyRequestError(reason_code="content_block_unsupported")


def _validate_text_block(block: Mapping[str, Any]) -> None:
    if not isinstance(block.get("text"), str):
        raise PrivacyProxyRequestError(reason_code="content_block_invalid")


def _validate_tool_use_block(block: Mapping[str, Any]) -> None:
    if not _non_empty_string(block.get("id")) or not _non_empty_string(
        block.get("name")
    ):
        raise PrivacyProxyRequestError(reason_code="tool_use_invalid")
    if not isinstance(block.get("input"), Mapping):
        raise PrivacyProxyRequestError(reason_code="tool_use_invalid")


def _validate_tool_result_block(block: Mapping[str, Any], message_index: int) -> None:
    if not _non_empty_string(block.get("tool_use_id")):
        raise PrivacyProxyRequestError(reason_code="tool_result_invalid")
    if "is_error" in block and not isinstance(block["is_error"], bool):
        raise PrivacyProxyRequestError(reason_code="tool_result_invalid")
    if "content" not in block or isinstance(block["content"], str):
        return
    content = block["content"]
    if not isinstance(content, list):
        raise PrivacyProxyRequestError(reason_code="tool_result_invalid")
    for item in content:
        if not isinstance(item, Mapping) or not isinstance(item.get("type"), str):
            raise PrivacyProxyRequestError(reason_code="content_block_invalid")
        _check_content_part(item, _RESULT_TYPES, message_index)
        _validate_text_block(item)


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _enforce_redacted_text_limit(normalized: Mapping[str, Any], limit: int) -> None:
    """Count exactly the leaves the redaction walk sends to the detector.

    Tool inputs are redacted under every key, including ``type``, so the
    shared pre-redaction count alone could miss text a client places there.
    The dry run uses the same walk as redaction and calls no detector.
    """
    total = 0

    def count(value: str, _path: tuple[str, ...]) -> str:
        nonlocal total
        total += len(value)
        if total > limit:
            raise PrivacyProxyLimitError(reason_code="text_length_exceeded")
        return value

    _redact_payload(normalized, count)


def _redact_payload(
    normalized: Mapping[str, Any],
    redact: Callable[[str, tuple[str, ...]], str],
) -> dict[str, Any]:
    redacted = {
        key: value
        if key in _UNTOUCHED_FIELDS or key in {"system", "messages"}
        else _walk_json_strings(value, redact, (key,))
        for key, value in normalized.items()
    }
    if "system" in normalized:
        redacted["system"] = _redact_content(normalized["system"], ("system",), redact)
    redacted["messages"] = [
        {
            **{
                key: _walk_json_strings(value, redact, ("messages", str(index), key))
                for key, value in message.items()
                if key not in {"role", "content"}
            },
            "role": message["role"],
            "content": _redact_content(
                message["content"], ("messages", str(index), "content"), redact
            ),
        }
        for index, message in enumerate(normalized["messages"])
    ]
    return redacted


def _redact_content(
    content: Any,
    path: tuple[str, ...],
    redact: Callable[[str, tuple[str, ...]], str],
) -> Any:
    if isinstance(content, str):
        return redact(content, path)
    return [
        _redact_block(block, (*path, str(index)), redact)
        for index, block in enumerate(content)
    ]


def _redact_block(
    block: Mapping[str, Any],
    path: tuple[str, ...],
    redact: Callable[[str, tuple[str, ...]], str],
) -> dict[str, Any]:
    block_type = block["type"]
    if block_type == _TOOL_USE_BLOCK:
        return _redact_tool_use(block, path, redact)
    if block_type == _TOOL_RESULT_BLOCK:
        return _redact_tool_result(block, path, redact)
    return _redact_text_block(block, path, redact)


def _redact_text_block(
    block: Mapping[str, Any],
    path: tuple[str, ...],
    redact: Callable[[str, tuple[str, ...]], str],
) -> dict[str, Any]:
    # ``citations`` and other extra fields can quote source text, so they take
    # the shared rule instead of being forwarded verbatim.
    result: dict[str, Any] = {}
    for key, value in block.items():
        if key == "type":
            result[key] = value
        elif key == "text":
            result[key] = redact(value, (*path, key))
        else:
            result[key] = _walk_json_strings(value, redact, (*path, key))
    return result


def _redact_tool_use(
    block: Mapping[str, Any],
    path: tuple[str, ...],
    redact: Callable[[str, tuple[str, ...]], str],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in block.items():
        if key in _TOOL_USE_VERBATIM:
            result[key] = value
        elif key == "input":
            result[key] = _redact_all_leaves(value, redact, (*path, key))
        else:
            result[key] = _walk_json_strings(value, redact, (*path, key))
    return result


def _redact_tool_result(
    block: Mapping[str, Any],
    path: tuple[str, ...],
    redact: Callable[[str, tuple[str, ...]], str],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in block.items():
        if key in _TOOL_RESULT_VERBATIM:
            result[key] = value
        elif key == "content":
            result[key] = _redact_content(value, (*path, key), redact)
        else:
            result[key] = _walk_json_strings(value, redact, (*path, key))
    return result


def _redact_all_leaves(
    value: Any,
    redact: Callable[[str, tuple[str, ...]], str],
    path: tuple[str, ...],
) -> Any:
    """Redact every string leaf of a tool input; object keys are its schema."""
    if isinstance(value, Mapping):
        return {
            str(key): _redact_all_leaves(child, redact, (*path, str(key)))
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [
            _redact_all_leaves(child, redact, (*path, str(index)))
            for index, child in enumerate(value)
        ]
    if isinstance(value, str):
        return redact(value, path)
    return value


__all__ = [
    "DEFAULT_STOP_REASON",
    "MESSAGES_COMPATIBILITY_PATH",
    "MESSAGES_PATH",
    "MESSAGE_TYPE",
    "message_envelope",
    "messages_error_payload",
    "messages_stream_error_event",
    "prepare_messages_request",
    "restore_messages_response",
    "restore_placeholders",
    "validate_messages_payload",
]
