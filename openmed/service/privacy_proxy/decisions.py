"""OpenAI-compatible Decisions route for the local privacy proxy.

``POST /v1/decisions`` (and ``/decisions``) accepts the OpenAI-compatible
Decisions body, ``{"model", "input", "questions"}`` with ``predicate``,
``choice`` and ``score`` questions, parsed by
:func:`~openmed.structured.decision_interop.from_openai_decisions_request`.
Before anything leaves the process, every model-visible text goes through the
shared screening rules of :mod:`openmed.service.decision_screening`: the
input, instructions, choice values and descriptions and level labels are
redacted by :meth:`PrivacyProxy._redact_value` and its outbound tripwire,
questions are renamed ``q{i}`` and choices ``option_{j}``, and each screened
choice value travels in its description.

The route stays off until a route table allows it: the model router resolves
each request for task ``classify`` and only a provider with the
``openai_decisions`` API shape may serve it, usually through a
:class:`~openmed.service.privacy_proxy.upstreams.DecisionsUpstream`. A
denied route, a refused request or a tripwire hit sends nothing.

The provider's answer is validated strictly with
:func:`~openmed.structured.decision_interop.from_openai_decisions_response`
against the screened request. An answer that holds an OpenMed placeholder is
refused with ``unexpected_placeholder``, and an answer that names an unknown
question, ordinal or level, or breaks a probability bound, with
``decisions_response_invalid`` (both HTTP 502, no request text). Each
``choice`` is recomputed as the option with the highest returned probability,
and ordinals are mapped back to the caller's question names, choice values
and level labels.

A remote answer is a review signal only. It is never turned into an OpenMed
``DecisionResult`` or ``GuardedSuggestion``, is not calibrated as a local
decision and triggers no action: the response carries the decision advisory,
and its value-free ``openmed_receipt`` marks it ``remote_unqualified``,
``review_required`` and not an ``autonomous_action``.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Final, Optional

from fastapi import Request
from fastapi.responses import JSONResponse

from openmed.structured.decision import (
    DECISION_ADVISORY,
    MAX_CONFIGURABLE_INPUT_CHARS,
    DecisionBackendOutput,
    DecisionError,
    DecisionMode,
    DecisionQuestion,
    DecisionUnsupportedError,
)
from openmed.structured.decision_interop import (
    from_openai_decisions_request,
    from_openai_decisions_response,
    to_openai_decisions_request,
)

from ..decision_screening import ScreenedDecisionRequest, screen_decision_request
from ..model_router.providers import ApiShape
from ..privacy_gateway import PrivacyGatewayTransportResponse, sha256_text
from ..receipts import receipt_issued_at
from .app import (
    _REQUEST_ID_HEADER,
    DECISIONS_API,
    PrivacyProxy,
    PrivacyProxyConfigurationError,
    PrivacyProxyError,
    PrivacyProxyLimitError,
    PrivacyProxyRequestError,
    PrivacyProxyResponseError,
    PrivacyProxyTransportError,
    RedactedChatRequest,
    _configured_transport,
    _enforce_text_limit,
    _error_response,
    _read_json_payload,
    _receipt_signing_key,
    _stable_request_id,
)
from .receipts import PROXY_RECEIPT_MEMBER, privacy_proxy_receipt, receipt_headers

DECISIONS_PATH: Final = "/v1/decisions"
DECISIONS_COMPATIBILITY_PATH: Final = "/decisions"

DECISIONS_TASK: Final = "classify"
"""Model-router task every Decisions request resolves with."""

DECISIONS_API_SHAPES: Final = frozenset({ApiShape.OPENAI_DECISIONS})
"""API shapes a provider must speak to serve the Decisions route."""

DECISIONS_REFUSAL_REASON_CODES: Final = frozenset(
    {"decisions_request_invalid", "decisions_request_unsupported"}
)
"""Reason codes of a ``400`` Decisions refusal, before any extractor call."""

DECISIONS_RESPONSE_REASON_CODES: Final = frozenset(
    {"decisions_response_invalid", "unexpected_placeholder"}
)
"""Reason codes of a ``502`` refusal of a provider answer."""

DECISIONS_RECEIPT_FLAGS: Final = {
    "autonomous_action": False,
    "remote_unqualified": True,
    "review_required": True,
}
"""Flags every Decisions receipt carries: a remote answer is a review signal."""

# An OpenMed placeholder, or a mangled fragment of one, anywhere in an answer.
_PLACEHOLDER_FRAGMENT: Final = re.compile(r"OPENMED[_-]?PHI", re.IGNORECASE)
_MAX_SCAN_DEPTH: Final = 64


def prepare_decisions_request(
    proxy: PrivacyProxy,
    payload: Mapping[str, Any],
    *,
    request_id_header: Optional[str] = None,
) -> tuple[RedactedChatRequest, ScreenedDecisionRequest, int]:
    """Validate and screen one Decisions request for the routed provider.

    Args:
        proxy: The proxy whose extractor, tripwire, policy and limits apply.
        payload: The parsed JSON request.
        request_id_header: The inbound ``X-Request-ID`` value, if any.

    Returns:
        The redacted request (``api`` is ``decisions``, its payload the
        screened Decisions body), the screened decision request, and the
        number of texts sent through the redactor.

    Raises:
        PrivacyProxyRequestError: With a reason from
            :data:`DECISIONS_REFUSAL_REASON_CODES`.
        PrivacyProxyLimitError: When the question-count or text bound is
            exceeded.
        PrivacyProxyRedactionError: When redaction or its tripwire fails.
    """
    try:
        original = from_openai_decisions_request(
            payload,
            max_input_chars=min(
                proxy.limits.max_text_chars, MAX_CONFIGURABLE_INPUT_CHARS
            ),
        )
    except DecisionUnsupportedError:
        raise PrivacyProxyRequestError(
            reason_code="decisions_request_unsupported"
        ) from None
    except (DecisionError, TypeError, ValueError):
        raise PrivacyProxyRequestError(
            reason_code="decisions_request_invalid"
        ) from None
    if len(original.as_questions()) > proxy.limits.max_messages:
        raise PrivacyProxyLimitError(reason_code="message_count_exceeded")
    _enforce_text_limit(payload, proxy.limits)
    request_id = _stable_request_id(payload, request_id_header)
    placeholder_map: dict[str, str] = {}
    entity_counts: dict[str, int] = {}
    text_units = 0

    def clean(text: str, path: tuple[str, ...]) -> str:
        nonlocal text_units
        text_units += 1
        return proxy._redact_value(
            text,
            path=path,
            request_id=request_id,
            placeholder_map=placeholder_map,
            counts=entity_counts,
        )

    try:
        screened = screen_decision_request(original, clean)
        model = str(payload["model"])
        body = to_openai_decisions_request(screened.request, model=model)
    except DecisionError:
        # The screened request broke a contract bound, for example a
        # placeholder made the input longer than its limit.
        raise PrivacyProxyRequestError(
            reason_code="decisions_request_invalid"
        ) from None
    digest = sha256_text(f"{request_id}:{model}:{DECISIONS_API}")
    prepared = RedactedChatRequest(
        payload=body,
        request_id=request_id,
        completion_id=f"dec_{digest[:24]}",
        created=int(digest[:8], 16),
        model=model,
        stream=False,
        placeholder_map=placeholder_map,
        entity_counts=entity_counts,
        api=DECISIONS_API,
    )
    return prepared, screened, text_units


def decisions_response(
    response: Any,
    screened: ScreenedDecisionRequest,
    prepared: RedactedChatRequest,
) -> dict[str, Any]:
    """Validate a provider answer and map it back to the caller's names.

    Args:
        response: The transport result, a Decisions response object.
        screened: The screened request the provider answered.
        prepared: The redacted request that was sent.

    Returns:
        ``{"model", "answers", "openmed"}``: the caller's model alias, one
        answer per caller question in order, and the decision advisory with
        the review flags.

    Raises:
        PrivacyProxyTransportError: With ``invalid_transport_response`` when
            the result is not a JSON object.
        PrivacyProxyResponseError: With ``unexpected_placeholder`` when the
            answer holds an OpenMed placeholder, or with
            ``decisions_response_invalid`` when it does not match the
            screened questions, ordinals, levels or probability bounds.
    """
    if isinstance(response, PrivacyGatewayTransportResponse) or not isinstance(
        response, Mapping
    ):
        raise PrivacyProxyTransportError(reason_code="invalid_transport_response")
    if _holds_placeholder(response):
        raise PrivacyProxyResponseError(reason_code="unexpected_placeholder")
    try:
        outputs = from_openai_decisions_response(screened.request, response)
        answers = [
            _caller_answer(
                question,
                outputs[screened_question.question_id],
                screened.option_names(index),
            )
            for index, (question, screened_question) in enumerate(
                zip(screened.questions, screened.screened_questions, strict=True)
            )
        ]
    except (DecisionError, KeyError, TypeError, ValueError):
        raise PrivacyProxyResponseError(
            reason_code="decisions_response_invalid"
        ) from None
    return {
        "model": prepared.model,
        "answers": answers,
        "openmed": {
            "advisory": DECISION_ADVISORY,
            **DECISIONS_RECEIPT_FLAGS,
        },
    }


async def decisions_endpoint(request: Request) -> Any:
    """Handle ``POST /v1/decisions``: screen, route, call and validate."""
    try:
        payload = await _read_json_payload(request)
        proxy: PrivacyProxy = request.app.state.privacy_proxy
        transport = _configured_transport(request, proxy)
        if proxy.route_table is None:
            # Only a route-table provider can speak ``openai_decisions``;
            # refuse before any extractor runs.
            raise PrivacyProxyConfigurationError(reason_code="api_shape_unsupported")
        prepared, screened, text_units = prepare_decisions_request(
            proxy,
            payload,
            request_id_header=request.headers.get(_REQUEST_ID_HEADER),
        )
        # Resolve the receipt key and the route before any transport call.
        signing_key = _receipt_signing_key(request.app.state)
        routed = proxy.route(
            prepared,
            transport=transport,
            task=DECISIONS_TASK,
            api_shapes=DECISIONS_API_SHAPES,
        )
        prepared = replace(prepared, route=routed.evidence)
        result = await proxy.call(prepared, routed=routed)
        body = decisions_response(result, screened, prepared)
        receipt = privacy_proxy_receipt(
            api=DECISIONS_API,
            request_id=prepared.request_id,
            policy=proxy.policy,
            redaction_model=proxy.redaction_model,
            text_units=text_units,
            placeholders_sent=len(prepared.placeholder_map),
            transport=routed.transport,
            counts={
                "entities": sum(prepared.entity_counts.values()),
                "questions": len(screened.questions),
            },
            flags=DECISIONS_RECEIPT_FLAGS,
            route=prepared.route,
            issued_at=receipt_issued_at(time.time()),
            signing_key=signing_key,
        )
        body[PROXY_RECEIPT_MEMBER] = receipt.to_dict()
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


def _caller_answer(
    question: DecisionQuestion,
    output: DecisionBackendOutput,
    option_names: Mapping[str, str],
) -> dict[str, Any]:
    """Return one answer in the caller's names, recomputed from probabilities."""
    if question.mode is DecisionMode.BOOLEAN_CHOICE:
        return {
            "type": "predicate",
            "name": question.question_id,
            "probability": output.option_scores[0],
        }
    if question.mode is DecisionMode.FIXED_CHOICE:
        scores = output.option_scores
        # The highest returned probability decides, whatever the provider's
        # own ``choice`` field says; ties keep the declared option order.
        best = max(range(len(scores)), key=lambda j: (scores[j], -j))
        values = [option_names[f"option_{j}"] for j in range(len(scores))]
        return {
            "type": "choice",
            "name": question.question_id,
            "choice": values[best],
            "probabilities": [
                {"value": value, "probability": score}
                for value, score in zip(values, scores, strict=True)
            ],
        }
    levels = question.levels
    highest = len(levels) - 1
    answer: dict[str, Any] = {"type": "score", "name": question.question_id}
    if output.option_scores:
        scores = output.option_scores
        total = math.fsum(scores)
        if total <= 0:
            raise ValueError("score probabilities are empty")
        answer["score"] = math.fsum(k * p for k, p in enumerate(scores)) / total
        answer["probabilities"] = [
            {"label": label, "value": k, "probability": score}
            for k, (label, score) in enumerate(zip(levels, scores, strict=True))
        ]
    else:
        answer["score"] = float(output.scalar_score) * highest
    return answer


def _holds_placeholder(value: Any, depth: int = 0) -> bool:
    """Return whether any key or string in ``value`` holds a placeholder.

    Raises:
        PrivacyProxyResponseError: With ``decisions_response_invalid`` when the
            answer nests deeper than any Decisions response can.
    """
    if depth > _MAX_SCAN_DEPTH:
        raise PrivacyProxyResponseError(reason_code="decisions_response_invalid")
    if isinstance(value, str):
        return _PLACEHOLDER_FRAGMENT.search(value) is not None
    if isinstance(value, Mapping):
        return any(
            _holds_placeholder(key, depth + 1) or _holds_placeholder(item, depth + 1)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_holds_placeholder(item, depth + 1) for item in value)
    return False


__all__ = [
    "DECISIONS_API_SHAPES",
    "DECISIONS_COMPATIBILITY_PATH",
    "DECISIONS_PATH",
    "DECISIONS_RECEIPT_FLAGS",
    "DECISIONS_REFUSAL_REASON_CODES",
    "DECISIONS_RESPONSE_REASON_CODES",
    "DECISIONS_TASK",
    "decisions_endpoint",
    "decisions_response",
    "prepare_decisions_request",
]
