"""Value-free policy receipts for every privacy-proxy route.

A privacy-proxy receipt is a :class:`~openmed.core.schemas.policy_receipt.PolicyReceipt`
(platform contract item P1) that records which redaction policy, redaction
model and tripwire ran for one request, how many placeholders went upstream,
and how many came back and were restored. It never holds the prompt, the
completion, placeholder tokens, the values they replace, URLs or credentials.
Every proxy response carries its receipt as the top-level ``openmed_receipt``
member (:data:`PROXY_RECEIPT_MEMBER`) and names it in the
``x-openmed-receipt-id`` header (:data:`PROXY_RECEIPT_ID_HEADER`).

This one module serves every route, with two builders:

* :func:`proxy_policy_receipt` builds the ``privacy_proxy.chat_completion``
  receipt of ``/v1/chat/completions``. The route collects a
  :class:`ProxyRedactionSummary` while it redacts and counts the placeholders
  it restored; the header repeats ``labels.receipt_id``, so a stream can be
  matched to the receipt in its final chunk (:func:`receipt_stream_chunk`).
* :func:`privacy_proxy_receipt` builds the ``privacy_proxy.<api>`` receipt of
  the Responses, embeddings and Decisions routes; the header carries the
  receipt digest (:func:`receipt_headers`).

Both builders share the policy identity digest, add the model-router
``route`` section when the request was routed (see
:func:`openmed.service.model_router.evidence.with_route_section`), and finish
with :func:`openmed.service.receipts.complete_receipt`, which dates, digests
and signs the receipt with the service receipt key.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Optional

from openmed.core.schemas.policy_receipt import PolicyReceipt, ReceiptPolicy

from ..model_router.evidence import RouteEvidence, with_route_section
from ..privacy_gateway import CUSTOM_POLICY_ID, PrivacyGatewayPolicy, sha256_text
from ..receipts import complete_receipt
from ..signing_keys import SigningKey

PROXY_RECEIPT_MEMBER: Final = "openmed_receipt"
"""Top-level response member, and stream-chunk member, holding the receipt."""

PROXY_RECEIPT_ID_HEADER: Final = "x-openmed-receipt-id"
"""Response header naming the receipt that the body or stream carries."""

CHAT_COMPLETION_RECEIPT_TYPE: Final = "privacy_proxy.chat_completion"
CHAT_COMPLETION_SOURCE_SCHEMA: Final = "openmed.privacy_proxy.chat_completion.v1"
CHAT_COMPLETION_ROUTE: Final = "chat_completions"
PROXY_RESTORED: Final = "restored"

PRIVACY_PROXY_RECEIPT_MEMBER: Final = PROXY_RECEIPT_MEMBER
"""Alias of :data:`PROXY_RECEIPT_MEMBER` used by the API-shaped routes."""

PRIVACY_PROXY_RECEIPT_ID_HEADER: Final = PROXY_RECEIPT_ID_HEADER
"""Alias of :data:`PROXY_RECEIPT_ID_HEADER` used by the API-shaped routes."""

PRIVACY_PROXY_RECEIPT_TYPE_PREFIX: Final = "privacy_proxy"
PRIVACY_PROXY_SOURCE_SCHEMA: Final = "openmed.service.privacy_proxy.v1"
PRIVACY_PROXY_POLICY_VERSION: Final = "1"
PRIVACY_PROXY_RECEIPT_COMPLETED: Final = "completed"

_POLICY_ID_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_LABEL_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.:+-]{0,127}")
_COUNT_SUFFIX_RE: Final = re.compile(r"[A-Za-z0-9_]{1,64}")
_API_RE: Final = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*")
_POLICY_NAME_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.-]{0,100}")
_HEX_DIGEST_RE: Final = re.compile(r"[0-9a-f]{64}")
_INJECTED_TRANSPORT: Final = "injected"


@dataclass(frozen=True)
class ProxyRedactionSummary:
    """Value-free summary of how one proxy request was redacted.

    Attributes:
        receipt_id: Opaque id of the receipt this request will carry; the
            ``x-openmed-receipt-id`` header repeats it.
        policy: The redaction policy that ran.
        redaction_model: The local redaction model name.
        entity_counts: Redacted entities by category.
        placeholder_count: Placeholders sent upstream.
        route: The model-router decision that chose the upstream, when the
            request was routed; the receipt then carries its ``route``
            section.
    """

    receipt_id: str
    policy: PrivacyGatewayPolicy
    redaction_model: str
    entity_counts: Mapping[str, int] = field(default_factory=dict)
    placeholder_count: int = 0
    route: Optional[RouteEvidence] = None


def new_receipt_id() -> str:
    """Return a fresh opaque receipt id (``rcpt_`` and 32 hex digits)."""

    return f"rcpt_{uuid.uuid4().hex}"


def merge_entity_counts(
    total: Mapping[str, int], addition: Mapping[str, int]
) -> dict[str, int]:
    """Return ``total`` plus ``addition``, sorted by category."""

    merged: Counter[str] = Counter(dict(total))
    merged.update(dict(addition))
    return dict(sorted(merged.items()))


def proxy_policy_receipt(
    summary: ProxyRedactionSummary,
    *,
    restored_placeholders: int,
    stream: bool,
    issued_at: str,
    signing_key: Optional[SigningKey] = None,
    content: Optional[Mapping[str, str]] = None,
    rejected_placeholders: int = 0,
    receipt_type: str = CHAT_COMPLETION_RECEIPT_TYPE,
    source_schema: str = CHAT_COMPLETION_SOURCE_SCHEMA,
    route: str = CHAT_COMPLETION_ROUTE,
) -> PolicyReceipt:
    """Build, date and optionally sign the receipt of one proxied response.

    The receipt records:

    * ``policy``: the policy name when it is a lowercase token (otherwise
      ``custom``) and the ``sha256:`` digest of its thresholds and disallowed
      categories;
    * ``counts``: ``entities`` and ``entities.<CATEGORY>``, ``placeholders``
      sent upstream, ``restored_placeholders`` and ``rejected_placeholders``
      in the reply, ``unreturned_placeholders`` (sent but absent from the
      reply) and ``tripwire_residual_entities`` (``0``: a tripwire hit blocks
      the request before any upstream call);
    * ``digests``: ``redaction_model``, ``sha256:`` of the model name, and,
      when signed, keyed digests of ``content`` (see
      :func:`openmed.service.receipts.complete_receipt`);
    * ``labels``: ``receipt_id`` and ``route``;
    * ``flags``: ``stream``, ``tripwire_clear`` and ``reply_restored`` (every
      placeholder in the reply was a known one and was restored);
    * when ``summary.route`` is set, the ``route`` section: ``route.*`` labels
      (provider id, egress class, reason code, route id, fallback reason and
      fallback provider), the ``route.table`` digest, the
      ``route.decision_event`` audit entry hash when one was recorded, and the
      ``route.shadow`` flag (see
      :func:`openmed.service.model_router.evidence.with_route_section`).

    Args:
        summary: How the request was redacted.
        restored_placeholders: Distinct placeholders restored in the reply.
        stream: Whether the response was streamed.
        issued_at: ``YYYY-MM-DDTHH:MM:SSZ`` issue time.
        signing_key: Active receipt key, or ``None`` for an unsigned receipt.
        content: Digest names mapped to texts to bind by keyed digest when
            signed; the texts are never stored.
        rejected_placeholders: Placeholders in the reply that were refused.
        receipt_type: Dotted receipt type of the route.
        source_schema: Schema identifier of the route's response.
        route: Route label, for example ``chat_completions``.

    Returns:
        The completed receipt.
    """

    sent = max(int(summary.placeholder_count), 0)
    restored = max(int(restored_placeholders), 0)
    rejected = max(int(rejected_placeholders), 0)
    counts: dict[str, int] = {
        "entities": sum(int(value) for value in summary.entity_counts.values()),
        "placeholders": sent,
        "rejected_placeholders": rejected,
        "restored_placeholders": restored,
        "tripwire_residual_entities": 0,
        "unreturned_placeholders": max(sent - restored, 0),
    }
    for category, value in sorted(summary.entity_counts.items()):
        suffix = category if _COUNT_SUFFIX_RE.fullmatch(category) else "OTHER"
        key = f"entities.{suffix}"
        counts[key] = counts.get(key, 0) + int(value)
    labels = {
        name: value
        for name, value in (("receipt_id", summary.receipt_id), ("route", route))
        if _LABEL_RE.fullmatch(value)
    }
    receipt = PolicyReceipt(
        receipt_type=receipt_type,
        decision=PROXY_RESTORED,
        source_schema=source_schema,
        policy=ReceiptPolicy(
            policy_id=(
                summary.policy.name
                if _POLICY_ID_RE.fullmatch(summary.policy.name)
                else CUSTOM_POLICY_ID
            ),
            digest=_policy_digest(summary.policy),
        ),
        counts=counts,
        digests={"redaction_model": f"sha256:{sha256_text(summary.redaction_model)}"},
        labels=labels,
        flags={
            "reply_restored": rejected == 0,
            "stream": bool(stream),
            "tripwire_clear": True,
        },
    )
    if summary.route is not None:
        receipt = with_route_section(receipt, summary.route)
    return complete_receipt(
        receipt,
        issued_at=issued_at,
        signing_key=signing_key,
        content=content,
    )


def privacy_proxy_receipt(
    *,
    api: str,
    request_id: str,
    policy: PrivacyGatewayPolicy,
    redaction_model: str,
    text_units: int,
    placeholders_sent: int,
    placeholders_restored: Optional[int] = None,
    transport: Any = None,
    counts: Optional[Mapping[str, int]] = None,
    flags: Optional[Mapping[str, bool]] = None,
    route: Optional[RouteEvidence] = None,
    issued_at: Optional[str] = None,
    signing_key: Optional[SigningKey] = None,
) -> PolicyReceipt:
    """Build the receipt for one completed API-shaped privacy-proxy request.

    The Responses, embeddings and Decisions routes share this builder, so
    each API shape produces the same receipt envelope.

    Args:
        api: Proxy API shape, for example ``responses``, ``embeddings`` or
            ``decisions``.
        request_id: The proxy request identifier; only its digest is kept.
        policy: The privacy-gateway policy the request was redacted under.
        redaction_model: Redaction model name; only its digest is kept.
        text_units: Number of text values sent through the redactor.
        placeholders_sent: Placeholders in the payload sent to the transport.
        placeholders_restored: Placeholders restored in the response, or
            ``None`` when the response holds no text to restore.
        transport: The transport that was called. Its ``audit_metadata()``
            type and ``endpoint_hash`` are recorded when it provides them.
        counts: Extra route-specific counts, such as ``inputs``.
        flags: Extra route-specific flags, such as ``review_required``.
        route: The model-router decision that chose the transport; the
            receipt then carries its ``route`` section.
        issued_at: ``YYYY-MM-DDTHH:MM:SSZ`` issue time.
        signing_key: Active receipt key, or ``None`` for an unsigned receipt.

    Returns:
        The receipt, signed when ``signing_key`` holds a secret.

    Raises:
        ValueError: If ``api`` is not a lowercase dotted token.
    """
    if not isinstance(api, str) or not _API_RE.fullmatch(api):
        raise ValueError("api must be a lowercase dotted token")
    receipt_counts: dict[str, int] = {
        "placeholders_sent": placeholders_sent,
        "text_units": text_units,
    }
    if placeholders_restored is not None:
        receipt_counts["placeholders_restored"] = placeholders_restored
    receipt_counts.update(counts or {})
    transport_type, endpoint_hash = _transport_facts(transport)
    digests = {
        "redaction_model": _sha256(redaction_model),
        "request_id": _sha256(request_id),
    }
    if endpoint_hash is not None:
        digests["upstream_endpoint"] = f"sha256:{endpoint_hash}"
    receipt_flags = {
        "mapping_returned": False,
        "restoration_applied": placeholders_restored is not None,
        "tripwire_passed": True,
    }
    receipt_flags.update(flags or {})
    receipt = PolicyReceipt(
        receipt_type=f"{PRIVACY_PROXY_RECEIPT_TYPE_PREFIX}.{api.replace('.', '_')}",
        decision=PRIVACY_PROXY_RECEIPT_COMPLETED,
        source_schema=PRIVACY_PROXY_SOURCE_SCHEMA,
        policy=_receipt_policy(policy),
        counts=receipt_counts,
        digests=digests,
        labels={"api": api, "tripwire": "passed", "transport": transport_type},
        flags=receipt_flags,
        issued_at=issued_at,
    )
    if route is not None:
        receipt = with_route_section(receipt, route)
    if issued_at is None:
        if signing_key is None or signing_key.secret is None:
            return receipt
        return receipt.sign(signing_key.secret, key_id=signing_key.key_id)
    return complete_receipt(receipt, issued_at=issued_at, signing_key=signing_key)


def receipt_headers(receipt: PolicyReceipt) -> dict[str, str]:
    """Return the response header that names ``receipt`` by its digest.

    Args:
        receipt: The receipt attached to the response.

    Returns:
        ``{"x-openmed-receipt-id": "sha256:<hex>"}``.
    """
    return {PROXY_RECEIPT_ID_HEADER: receipt.receipt_digest}


def receipt_stream_chunk(
    receipt: PolicyReceipt,
    *,
    completion_id: str,
    created: int,
    model: str,
) -> dict[str, Any]:
    """Return the final OpenAI-shaped stream chunk that carries ``receipt``.

    The chunk has an empty ``choices`` list, like the usage chunk that
    OpenAI-compatible servers send last, so clients that read
    ``choices[0].delta`` only when ``choices`` is non-empty ignore it.

    Args:
        receipt: The completed receipt.
        completion_id: The stream's completion id.
        created: The stream's creation time.
        model: The stream's model name.

    Returns:
        A ``chat.completion.chunk`` mapping with ``openmed_receipt``.
    """

    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        PROXY_RECEIPT_MEMBER: receipt.to_dict(),
    }


def _policy_digest(policy: PrivacyGatewayPolicy) -> str:
    canonical = json.dumps(
        policy.to_audit_dict(), separators=(",", ":"), sort_keys=True
    )
    return _sha256(canonical)


def _receipt_policy(policy: PrivacyGatewayPolicy) -> ReceiptPolicy:
    name = policy.name if isinstance(policy.name, str) else ""
    policy_id = (
        f"{PRIVACY_PROXY_RECEIPT_TYPE_PREFIX}.{name}"
        if _POLICY_NAME_RE.fullmatch(name)
        else f"{PRIVACY_PROXY_RECEIPT_TYPE_PREFIX}.custom"
    )
    return ReceiptPolicy(
        policy_id=policy_id,
        version=PRIVACY_PROXY_POLICY_VERSION,
        digest=_policy_digest(policy),
    )


def _transport_facts(transport: Any) -> tuple[str, Optional[str]]:
    metadata_method = getattr(transport, "audit_metadata", None)
    if not callable(metadata_method):
        return _INJECTED_TRANSPORT, None
    try:
        metadata = metadata_method()
    except Exception:
        return _INJECTED_TRANSPORT, None
    if not isinstance(metadata, Mapping):
        return _INJECTED_TRANSPORT, None
    kind = metadata.get("type")
    transport_type = (
        kind
        if isinstance(kind, str) and _LABEL_RE.fullmatch(kind)
        else _INJECTED_TRANSPORT
    )
    endpoint_hash = metadata.get("endpoint_hash")
    if not isinstance(endpoint_hash, str) or not _HEX_DIGEST_RE.fullmatch(
        endpoint_hash
    ):
        endpoint_hash = None
    return transport_type, endpoint_hash


def _sha256(value: str) -> str:
    return f"sha256:{sha256_text(value)}"


__all__ = [
    "CHAT_COMPLETION_RECEIPT_TYPE",
    "CHAT_COMPLETION_ROUTE",
    "CHAT_COMPLETION_SOURCE_SCHEMA",
    "PRIVACY_PROXY_POLICY_VERSION",
    "PRIVACY_PROXY_RECEIPT_COMPLETED",
    "PRIVACY_PROXY_RECEIPT_ID_HEADER",
    "PRIVACY_PROXY_RECEIPT_MEMBER",
    "PRIVACY_PROXY_RECEIPT_TYPE_PREFIX",
    "PRIVACY_PROXY_SOURCE_SCHEMA",
    "PROXY_RECEIPT_ID_HEADER",
    "PROXY_RECEIPT_MEMBER",
    "PROXY_RESTORED",
    "ProxyRedactionSummary",
    "merge_entity_counts",
    "new_receipt_id",
    "privacy_proxy_receipt",
    "proxy_policy_receipt",
    "receipt_headers",
    "receipt_stream_chunk",
]
