"""OpenAI embeddings route for the local privacy proxy.

``POST /v1/embeddings`` (and ``/embeddings``) accepts ``input`` as one string
or a list of strings.  Each input is redacted separately with the proxy's
detector, tripwire and policy, and only the redacted text reaches the
transport.  Token-array inputs are refused with ``token_input_unsupported``
because token IDs cannot be redacted.

The transport's vectors are returned unchanged.  Nothing is restored, since
an embedding response holds no text, and the response carries an
``openmed_receipt`` member and an ``x-openmed-receipt-id`` header from
:mod:`.receipts`.

Vectors of redacted text differ from vectors of the raw text: identifiers are
replaced by request-scoped placeholders before embedding.  Build and query an
index through the same proxy policy.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any, Optional

from fastapi import Request
from fastapi.responses import JSONResponse

from ..privacy_gateway import PrivacyGatewayTransportResponse, sha256_text
from ..receipts import receipt_issued_at
from .app import (
    _REQUEST_ID_HEADER,
    DEFAULT_MODEL,
    EMBEDDINGS_API,
    PrivacyProxy,
    PrivacyProxyError,
    PrivacyProxyLimitError,
    PrivacyProxyRequestError,
    PrivacyProxyTransportError,
    RedactedChatRequest,
    _configured_transport,
    _enforce_text_limit,
    _error_response,
    _read_json_payload,
    _receipt_signing_key,
    _route_prepared,
    _stable_request_id,
    _walk_json_strings,
)
from .receipts import (
    PRIVACY_PROXY_RECEIPT_MEMBER,
    privacy_proxy_receipt,
    receipt_headers,
)

EMBEDDINGS_PATH = "/v1/embeddings"
EMBEDDINGS_COMPATIBILITY_PATH = "/embeddings"

EMBEDDINGS_REFUSAL_REASON_CODES = frozenset(
    {
        "input_invalid",
        "input_required",
        "model_invalid",
        "token_input_unsupported",
    }
)

# Configuration forwarded unchanged; every other top-level string is redacted.
_UNTOUCHED_FIELDS = frozenset({"dimensions", "encoding_format", "model"})


def validate_embeddings_payload(payload: Mapping[str, Any]) -> list[str]:
    """Return the request's inputs as a list of strings or raise a coded 400.

    Args:
        payload: The parsed JSON request.

    Returns:
        The inputs, one string per element; a single string becomes a list of
        one.

    Raises:
        PrivacyProxyRequestError: With a reason from
            :data:`EMBEDDINGS_REFUSAL_REASON_CODES`.
    """
    model = payload.get("model", DEFAULT_MODEL)
    if not isinstance(model, str) or not model.strip():
        raise PrivacyProxyRequestError(reason_code="model_invalid")
    value = payload.get("input")
    if isinstance(value, str):
        inputs = [value]
    elif isinstance(value, list) and value:
        if _is_token_input(value):
            raise PrivacyProxyRequestError(reason_code="token_input_unsupported")
        if not all(isinstance(item, str) for item in value):
            raise PrivacyProxyRequestError(reason_code="input_invalid")
        inputs = list(value)
    elif value is None or value == []:
        raise PrivacyProxyRequestError(reason_code="input_required")
    else:
        raise PrivacyProxyRequestError(reason_code="input_invalid")
    if not all(inputs):
        raise PrivacyProxyRequestError(reason_code="input_required")
    return inputs


def prepare_embeddings_request(
    proxy: PrivacyProxy,
    payload: Mapping[str, Any],
    *,
    request_id_header: Optional[str] = None,
) -> tuple[RedactedChatRequest, int]:
    """Validate and redact one embeddings request for the injected transport.

    The redacted payload keeps the client's ``input`` form: a string stays a
    string and a list stays a list.

    Args:
        proxy: The proxy whose extractor, tripwire, policy and limits apply.
        payload: The parsed JSON request.
        request_id_header: The inbound ``X-Request-ID`` value, if any.

    Returns:
        The redacted request (``api`` is ``embeddings``) and the number of
        inputs.

    Raises:
        PrivacyProxyRequestError: When the request is invalid or refused.
        PrivacyProxyLimitError: When the input-count or text bound is exceeded.
        PrivacyProxyRedactionError: When redaction or its tripwire fails.
    """
    inputs = validate_embeddings_payload(payload)
    if len(inputs) > proxy.limits.max_messages:
        raise PrivacyProxyLimitError(reason_code="message_count_exceeded")
    _enforce_text_limit(payload, proxy.limits)
    request_id = _stable_request_id(payload, request_id_header)
    placeholder_map: dict[str, str] = {}

    def redact(value: str, path: tuple[str, ...]) -> str:
        return proxy._redact_value(
            value,
            path=path,
            request_id=request_id,
            placeholder_map=placeholder_map,
        )

    redacted_inputs = [
        redact(text, ("input", str(index))) for index, text in enumerate(inputs)
    ]
    redacted: dict[str, Any] = {}
    for key, value in payload.items():
        if key == "input":
            redacted[key] = (
                redacted_inputs[0] if isinstance(value, str) else redacted_inputs
            )
        elif key in _UNTOUCHED_FIELDS:
            redacted[key] = value
        else:
            redacted[key] = _walk_json_strings(value, redact, (key,))

    model = str(payload.get("model", DEFAULT_MODEL))
    digest = sha256_text(f"{request_id}:{model}:{EMBEDDINGS_API}")
    prepared = RedactedChatRequest(
        payload=redacted,
        request_id=request_id,
        completion_id=f"emb_{digest[:24]}",
        created=int(digest[:8], 16),
        model=model,
        stream=False,
        placeholder_map=placeholder_map,
        api=EMBEDDINGS_API,
    )
    return prepared, len(inputs)


def embeddings_response(
    response: Any,
    prepared: RedactedChatRequest,
    *,
    inputs: int,
) -> dict[str, Any]:
    """Return the transport's embeddings in the OpenAI list shape, unchanged.

    A mapping with a ``data`` list is returned as is, with ``object`` and
    ``model`` filled in when missing.  A bare list of vectors, as a local
    embedding function might return, is wrapped into that shape.

    Args:
        response: The transport result.
        prepared: The redacted request.
        inputs: The number of inputs sent.

    Returns:
        The embeddings response body.

    Raises:
        PrivacyProxyTransportError: With ``invalid_transport_response`` when
            the result is not one vector per input.
    """
    if isinstance(response, PrivacyGatewayTransportResponse):
        raise PrivacyProxyTransportError(reason_code="invalid_transport_response")
    if isinstance(response, list):
        body: dict[str, Any] = {
            "object": "list",
            "data": [
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in enumerate(response)
            ],
        }
    elif isinstance(response, Mapping):
        body = dict(response)
    else:
        raise PrivacyProxyTransportError(reason_code="invalid_transport_response")
    data = body.get("data")
    if not isinstance(data, list) or len(data) != inputs:
        raise PrivacyProxyTransportError(reason_code="invalid_transport_response")
    for item in data:
        if not isinstance(item, Mapping) or not _is_vector(item.get("embedding")):
            raise PrivacyProxyTransportError(reason_code="invalid_transport_response")
    body.setdefault("object", "list")
    body.setdefault("model", prepared.model)
    return body


async def embeddings_endpoint(request: Request) -> Any:
    """Handle ``POST /v1/embeddings``: redact, call the transport, add a receipt."""
    try:
        payload = await _read_json_payload(request)
        proxy: PrivacyProxy = request.app.state.privacy_proxy
        transport = _configured_transport(request, proxy)
        prepared, inputs = prepare_embeddings_request(
            proxy,
            payload,
            request_id_header=request.headers.get(_REQUEST_ID_HEADER),
        )
        # Resolve the receipt key and the route before any transport call.
        signing_key = _receipt_signing_key(request.app.state)
        prepared, routed = _route_prepared(request, proxy, prepared, transport)
        result = await proxy.call(prepared, routed=routed)
        body = embeddings_response(result, prepared, inputs=inputs)
        receipt = privacy_proxy_receipt(
            api=EMBEDDINGS_API,
            request_id=prepared.request_id,
            policy=proxy.policy,
            redaction_model=proxy.redaction_model,
            text_units=inputs,
            placeholders_sent=len(prepared.placeholder_map),
            transport=routed.transport,
            counts={"inputs": inputs, "vectors": len(body["data"])},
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


def _is_token_input(value: list[Any]) -> bool:
    """Return whether ``value`` is a token array or a list of token arrays."""

    def tokens(items: Any) -> bool:
        return (
            isinstance(items, list)
            and bool(items)
            and all(
                isinstance(item, int) and not isinstance(item, bool) for item in items
            )
        )

    return tokens(value) or all(tokens(item) for item in value)


def _is_vector(value: Any) -> bool:
    """Return whether ``value`` is a float vector or a base64-encoded one."""
    if isinstance(value, str):
        return bool(value)
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(item)
            for item in value
        )
    )


__all__ = [
    "EMBEDDINGS_COMPATIBILITY_PATH",
    "EMBEDDINGS_PATH",
    "EMBEDDINGS_REFUSAL_REASON_CODES",
    "embeddings_endpoint",
    "embeddings_response",
    "prepare_embeddings_request",
    "validate_embeddings_payload",
]
