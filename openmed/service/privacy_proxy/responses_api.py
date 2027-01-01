"""OpenAI Responses API route for the local privacy proxy.

``POST /v1/responses`` (and ``/responses``) accepts the non-streaming OpenAI
Responses request shape.  Its text goes through the same detector, tripwire
and request-scoped placeholder map as the chat-completions route:

* ``input`` as a string, or a list of typed items: messages (string content,
  or ``input_text`` / ``output_text`` parts, plus ``refusal`` parts on
  assistant turns), ``function_call`` arguments and ``function_call_output``
  outputs;
* ``instructions``;
* other free-form string fields such as ``metadata`` and ``user``.

``tools``, ``tool_choice`` and ``text`` (including ``text.format`` schemas)
are the contract the model must follow, so they are forwarded unredacted.
They are scanned in check-only mode, and an identifier found there refuses the
request with ``tool_definition_contains_identifier``.

Image, audio and file parts are refused with ``unsupported_content_part``,
and other item types with ``unsupported_input_item``.  Streaming
(``stream: true``), server-side state (``previous_response_id`` and
``conversation``), ``background`` mode and stored ``prompt`` templates are
refused with typed reason codes.  Every refusal happens before the extractor
or the transport runs.

The restored response carries an ``openmed_receipt`` member and an
``x-openmed-receipt-id`` header from :mod:`.receipts`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, Optional

from fastapi import Request
from fastapi.responses import JSONResponse

from ..privacy_gateway import (
    PrivacyGatewayTransportResponse,
    coerce_gateway_entities,
    sha256_text,
)
from ..receipts import receipt_issued_at
from .app import (
    _PLACEHOLDER_PATTERN,
    _REQUEST_ID_HEADER,
    DEFAULT_MODEL,
    RESPONSES_API,
    PrivacyProxy,
    PrivacyProxyConfigurationError,
    PrivacyProxyError,
    PrivacyProxyLimitError,
    PrivacyProxyRedactionError,
    PrivacyProxyRequestError,
    PrivacyProxyResponseError,
    RedactedChatRequest,
    _call_detector,
    _configured_transport,
    _enforce_text_limit,
    _error_response,
    _read_json_payload,
    _receipt_signing_key,
    _route_prepared,
    _stable_request_id,
    _transport_content,
    _walk_json_strings,
)
from .inbound import (
    InboundPlaceholderRestorer,
    InboundRestorationError,
    InboundRestorationState,
)
from .receipts import (
    PRIVACY_PROXY_RECEIPT_MEMBER,
    privacy_proxy_receipt,
    receipt_headers,
)

RESPONSES_PATH = "/v1/responses"
RESPONSES_COMPATIBILITY_PATH = "/responses"

RESPONSES_REFUSAL_REASON_CODES = frozenset(
    {
        "background_unsupported",
        "conversation_unsupported",
        "input_required",
        "instructions_invalid",
        "invalid_input_item",
        "message_content_invalid",
        "message_content_required",
        "message_role_invalid",
        "model_invalid",
        "previous_response_unsupported",
        "prompt_template_unsupported",
        "stream_invalid",
        "stream_unsupported",
        "tool_definition_contains_identifier",
        "unsupported_content_part",
        "unsupported_input_item",
    }
)

# Content-part type -> the member that holds its text.
_TEXT_PART_FIELDS = {"input_text": "text", "output_text": "text"}
_ASSISTANT_PART_FIELDS = {**_TEXT_PART_FIELDS, "refusal": "refusal"}
_MESSAGE_ROLES = frozenset({"user", "assistant", "system", "developer"})
# Contract fields: forwarded unredacted, scanned in check-only mode (#5124).
_CONTRACT_FIELDS = ("tools", "tool_choice", "text")
# Configuration forwarded unchanged; every other top-level string is redacted.
_UNTOUCHED_FIELDS = frozenset(
    {
        "background",
        "include",
        "max_output_tokens",
        "max_tool_calls",
        "model",
        "parallel_tool_calls",
        "reasoning",
        "service_tier",
        "store",
        "stream",
        "temperature",
        "top_logprobs",
        "top_p",
        "truncation",
    }
)
# Item members that are identifiers or enums, never free text.
_ITEM_ID_FIELDS = frozenset({"type", "role", "id", "status", "call_id", "name"})
# Request fields a Responses object echoes back; the client's own values are
# returned instead of restoring the echo, so no placeholder is restored twice.
_ECHO_FIELDS = (
    "instructions",
    "metadata",
    "user",
    "safety_identifier",
    "prompt_cache_key",
)

Redactor = Callable[[str, tuple[str, ...]], str]


def validate_responses_payload(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a copy of a supported Responses request or raise a coded 400.

    Only the top-level shape is checked here; input items are checked by
    :func:`validate_input_items` after the work limits.

    Args:
        payload: The parsed JSON request.

    Returns:
        A shallow copy of the request.

    Raises:
        PrivacyProxyRequestError: With a reason from
            :data:`RESPONSES_REFUSAL_REASON_CODES`.
    """
    if not isinstance(payload, Mapping):
        raise PrivacyProxyRequestError()
    model = payload.get("model", DEFAULT_MODEL)
    if not isinstance(model, str) or not model.strip():
        raise PrivacyProxyRequestError(reason_code="model_invalid")
    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise PrivacyProxyRequestError(reason_code="stream_invalid")
    if stream:
        raise PrivacyProxyRequestError(reason_code="stream_unsupported")
    if payload.get("previous_response_id") is not None:
        raise PrivacyProxyRequestError(reason_code="previous_response_unsupported")
    if payload.get("conversation") is not None:
        raise PrivacyProxyRequestError(reason_code="conversation_unsupported")
    if payload.get("background") not in (None, False):
        raise PrivacyProxyRequestError(reason_code="background_unsupported")
    if payload.get("prompt") is not None:
        raise PrivacyProxyRequestError(reason_code="prompt_template_unsupported")
    instructions = payload.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise PrivacyProxyRequestError(reason_code="instructions_invalid")
    value = payload.get("input")
    if isinstance(value, str):
        if not value:
            raise PrivacyProxyRequestError(reason_code="input_required")
    elif not isinstance(value, list) or not value:
        raise PrivacyProxyRequestError(reason_code="input_required")
    return dict(payload)


def validate_input_items(items: list[Any]) -> None:
    """Refuse any input item or content part the proxy cannot redact.

    Every item is checked before the first extractor call, so no text is
    redacted or forwarded when a later item is refused.

    Args:
        items: The request's ``input`` list.

    Raises:
        PrivacyProxyRequestError: With a reason from
            :data:`RESPONSES_REFUSAL_REASON_CODES`.
    """
    for item in items:
        if not isinstance(item, Mapping):
            raise PrivacyProxyRequestError(reason_code="invalid_input_item")
        item_type = item.get("type", "message")
        if item_type == "message":
            _validate_message(item)
        elif item_type == "function_call":
            if not all(
                isinstance(item.get(key), str)
                for key in ("call_id", "name", "arguments")
            ):
                raise PrivacyProxyRequestError(reason_code="invalid_input_item")
        elif item_type == "function_call_output":
            if not isinstance(item.get("call_id"), str):
                raise PrivacyProxyRequestError(reason_code="invalid_input_item")
            output = item.get("output")
            if isinstance(output, list):
                _validate_parts(output, _TEXT_PART_FIELDS)
            elif not isinstance(output, str):
                raise PrivacyProxyRequestError(reason_code="invalid_input_item")
        else:
            raise PrivacyProxyRequestError(reason_code="unsupported_input_item")


def prepare_responses_request(
    proxy: PrivacyProxy,
    payload: Mapping[str, Any],
    *,
    request_id_header: Optional[str] = None,
) -> tuple[RedactedChatRequest, int]:
    """Validate and redact one Responses request for the injected transport.

    Args:
        proxy: The proxy whose extractor, tripwire, policy and limits apply.
        payload: The parsed JSON request.
        request_id_header: The inbound ``X-Request-ID`` value, if any.

    Returns:
        The redacted request (``api`` is ``responses``) and the number of text
        values sent through the redactor.

    Raises:
        PrivacyProxyRequestError: When the request is invalid or refused.
        PrivacyProxyLimitError: When an item-count or text bound is exceeded.
        PrivacyProxyRedactionError: When redaction, its tripwire or the
            check-only scan of ``tools``, ``tool_choice`` or ``text`` fails.
    """
    normalized = validate_responses_payload(payload)
    items = normalized["input"]
    if isinstance(items, list) and len(items) > proxy.limits.max_messages:
        raise PrivacyProxyLimitError(reason_code="message_count_exceeded")
    _enforce_text_limit(normalized, proxy.limits)
    if isinstance(items, list):
        validate_input_items(items)
    request_id = _stable_request_id(normalized, request_id_header)
    for name in _CONTRACT_FIELDS:
        if name in normalized and _contains_identifier(proxy, normalized[name]):
            raise PrivacyProxyRequestError(
                reason_code="tool_definition_contains_identifier"
            )

    placeholder_map: dict[str, str] = {}
    text_units = 0

    def redact(value: str, path: tuple[str, ...]) -> str:
        nonlocal text_units
        if value:
            text_units += 1
        return proxy._redact_value(
            value,
            path=path,
            request_id=request_id,
            placeholder_map=placeholder_map,
        )

    redacted: dict[str, Any] = {}
    for key, value in normalized.items():
        if key == "input":
            redacted[key] = _redact_input(value, redact)
        elif key == "instructions" and isinstance(value, str):
            redacted[key] = redact(value, ("instructions",))
        elif key in _CONTRACT_FIELDS or key in _UNTOUCHED_FIELDS:
            redacted[key] = value
        else:
            redacted[key] = _walk_json_strings(value, redact, (key,))

    model = str(normalized.get("model", DEFAULT_MODEL))
    digest = sha256_text(f"{request_id}:{model}:{RESPONSES_API}")
    prepared = RedactedChatRequest(
        payload=redacted,
        request_id=request_id,
        completion_id=f"resp_{digest[:24]}",
        created=int(digest[:8], 16),
        model=model,
        stream=False,
        placeholder_map=placeholder_map,
        api=RESPONSES_API,
    )
    return prepared, text_units


def restore_responses_response(
    response: Any,
    prepared: RedactedChatRequest,
    original: Mapping[str, Any],
) -> tuple[dict[str, Any], int]:
    """Restore a transport response into the Responses object shape.

    ``output`` items are restored with the request's placeholder map.  Echoed
    request fields (``instructions``, ``metadata`` and similar) are replaced
    with the client's original values.  A plain-text transport reply becomes
    one assistant ``message`` item.

    Args:
        response: The transport result.
        prepared: The redacted request, holding the placeholder map.
        original: The client's validated request.

    Returns:
        The restored Responses object and the number of placeholders restored.

    Raises:
        PrivacyProxyResponseError: When a placeholder is unknown, malformed or
            duplicated, or the response cannot be restored safely.
        PrivacyProxyTransportError: When the transport returned no usable
            Responses object or text.
    """
    value: Any = (
        response.text
        if isinstance(response, PrivacyGatewayTransportResponse)
        else response
    )
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str) or (
        isinstance(value, Mapping) and not isinstance(value.get("output"), list)
    ):
        value = {"output": [_message_item(_transport_content(value), prepared)]}
    if not isinstance(value, Mapping):
        raise PrivacyProxyResponseError(reason_code="invalid_transport_response")

    pending = {
        str(key): item
        for key, item in value.items()
        if not (key in _ECHO_FIELDS and key in original)
    }
    restored_count = _count_placeholders(pending, prepared.placeholder_map)
    restored = _restore(pending, prepared)
    result: dict[str, Any] = {
        str(key): restored[key] if key in restored else original[key] for key in value
    }
    result.setdefault("id", prepared.completion_id)
    result.setdefault("object", "response")
    result.setdefault("created_at", prepared.created)
    result.setdefault("status", "completed")
    result.setdefault("model", prepared.model)
    return result, restored_count


async def responses_endpoint(request: Request) -> Any:
    """Handle ``POST /v1/responses``: redact, call the transport, restore."""
    try:
        payload = await _read_json_payload(request)
        proxy: PrivacyProxy = request.app.state.privacy_proxy
        transport = _configured_transport(request, proxy)
        prepared, text_units = prepare_responses_request(
            proxy,
            payload,
            request_id_header=request.headers.get(_REQUEST_ID_HEADER),
        )
        # Resolve the receipt key and the route before any transport call.
        signing_key = _receipt_signing_key(request.app.state)
        prepared, routed = _route_prepared(request, proxy, prepared, transport)
        result = await proxy.call(prepared, routed=routed)
        body, restored = restore_responses_response(result, prepared, payload)
        receipt = privacy_proxy_receipt(
            api=RESPONSES_API,
            request_id=prepared.request_id,
            policy=proxy.policy,
            redaction_model=proxy.redaction_model,
            text_units=text_units,
            placeholders_sent=len(prepared.placeholder_map),
            placeholders_restored=restored,
            transport=routed.transport,
            route=prepared.route,
            issued_at=receipt_issued_at(time.time()),
            signing_key=signing_key,
        )
        body[PRIVACY_PROXY_RECEIPT_MEMBER] = receipt.to_dict()
        return JSONResponse(
            body,
            headers={
                "x-privacy-proxy": "local",
                "x-request-id": prepared.request_id,
                **receipt_headers(receipt),
            },
        )
    except PrivacyProxyError as exc:
        return _error_response(exc)
    except Exception:
        return _error_response(PrivacyProxyError())


def _validate_message(item: Mapping[str, Any]) -> None:
    role = item.get("role")
    if role not in _MESSAGE_ROLES:
        raise PrivacyProxyRequestError(reason_code="message_role_invalid")
    if "content" not in item:
        raise PrivacyProxyRequestError(reason_code="message_content_required")
    content = item["content"]
    if isinstance(content, str):
        return
    if not isinstance(content, list):
        raise PrivacyProxyRequestError(reason_code="message_content_invalid")
    _validate_parts(
        content,
        _ASSISTANT_PART_FIELDS if role == "assistant" else _TEXT_PART_FIELDS,
    )


def _validate_parts(parts: list[Any], allowed: Mapping[str, str]) -> None:
    for part in parts:
        if not isinstance(part, Mapping):
            raise PrivacyProxyRequestError(reason_code="unsupported_content_part")
        field = allowed.get(part.get("type"))  # type: ignore[arg-type]
        if field is None or not isinstance(part.get(field), str):
            raise PrivacyProxyRequestError(reason_code="unsupported_content_part")


def _redact_input(value: Any, redact: Redactor) -> Any:
    if isinstance(value, str):
        return redact(value, ("input",))
    items: list[Any] = []
    for index, item in enumerate(value):
        path = ("input", str(index))
        item_type = item.get("type", "message")
        result: dict[str, Any] = {}
        for key, member in item.items():
            member_path = (*path, str(key))
            if key in _ITEM_ID_FIELDS:
                result[key] = member
            elif item_type == "message" and key == "content":
                result[key] = _redact_content(member, member_path, redact)
            elif item_type == "function_call" and key == "arguments":
                result[key] = redact(member, member_path)
            elif item_type == "function_call_output" and key == "output":
                result[key] = _redact_content(member, member_path, redact)
            else:
                result[key] = _walk_json_strings(member, redact, member_path)
        items.append(result)
    return items


def _redact_content(value: Any, path: tuple[str, ...], redact: Redactor) -> Any:
    if isinstance(value, str):
        return redact(value, path)
    parts: list[Any] = []
    for index, part in enumerate(value):
        field = _ASSISTANT_PART_FIELDS[part["type"]]
        part_path = (*path, str(index))
        result: dict[str, Any] = {}
        for key, member in part.items():
            if key == "type":
                result[key] = member
            elif key == field:
                result[key] = redact(member, (*part_path, key))
            else:
                result[key] = _walk_json_strings(member, redact, (*part_path, key))
        parts.append(result)
    return parts


def _contains_identifier(proxy: PrivacyProxy, value: Any) -> bool:
    """Run the extractor in check-only mode over every string in ``value``."""
    found = False

    def check(text: str, _path: tuple[str, ...]) -> str:
        nonlocal found
        if text and not found:
            detected = _call_detector(
                proxy.extractor,
                text,
                model_name=proxy.redaction_model,
                confidence_threshold=proxy.policy.detector_confidence_floor,
                use_smart_merging=True,
                lang="en",
                normalize_accents=None,
            )
            found = bool(coerce_gateway_entities(detected, text))
        return text

    try:
        _walk_json_strings(value, check)
    except Exception:
        # A detector failure must not let an unchecked contract through.
        raise PrivacyProxyRedactionError() from None
    return found


def _message_item(text: str, prepared: RedactedChatRequest) -> dict[str, Any]:
    return {
        "type": "message",
        "id": f"msg_{prepared.completion_id[5:]}",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _restore(value: Any, prepared: RedactedChatRequest) -> Any:
    try:
        state = InboundRestorationState(prepared.request_id, prepared.placeholder_map)
        with InboundPlaceholderRestorer(state) as restorer:
            return restorer.restore(value)
    except InboundRestorationError as exc:
        raise PrivacyProxyResponseError(
            reason_code=getattr(exc, "reason_code", "response_rejected")
        ) from None
    except PrivacyProxyError:
        raise
    except Exception:
        raise PrivacyProxyResponseError() from None


def _count_placeholders(value: Any, placeholder_map: Mapping[str, str]) -> int:
    count = 0
    pending: list[Any] = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, Mapping):
            pending.extend(current.values())
        elif isinstance(current, list):
            pending.extend(current)
        elif isinstance(current, str):
            count += sum(
                1
                for token in _PLACEHOLDER_PATTERN.findall(current)
                if token in placeholder_map
            )
    return count


__all__ = [
    "RESPONSES_API",
    "RESPONSES_COMPATIBILITY_PATH",
    "RESPONSES_PATH",
    "RESPONSES_REFUSAL_REASON_CODES",
    "prepare_responses_request",
    "responses_endpoint",
    "restore_responses_response",
    "validate_input_items",
    "validate_responses_payload",
]
