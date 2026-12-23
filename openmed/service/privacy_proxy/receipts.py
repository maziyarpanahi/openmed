"""Value-free policy receipts for privacy-proxy responses.

A privacy-proxy receipt is a :class:`~openmed.core.schemas.policy_receipt.PolicyReceipt`
(platform contract item P1) that records which redaction policy, redaction
model and tripwire ran for one request, how many placeholders went upstream,
and how many came back and were restored. It never holds the prompt, the
completion, placeholder tokens or the values they replace.

The helpers here are route-agnostic. A route collects a
:class:`ProxyRedactionSummary` while it redacts, counts the placeholders it
restored, and calls :func:`proxy_policy_receipt`; the shared
:func:`openmed.service.receipts.complete_receipt` step then dates, digests and
signs the receipt with the service receipt key. The chat-completions route
uses them today; other proxy routes (Messages, embeddings) are expected to
reuse them with their own ``receipt_type`` and ``route`` label.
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

_POLICY_ID_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_LABEL_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.:+-]{0,127}")
_COUNT_SUFFIX_RE: Final = re.compile(r"[A-Za-z0-9_]{1,64}")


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
    policy_document = json.dumps(
        summary.policy.to_audit_dict(), separators=(",", ":"), sort_keys=True
    )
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
            digest=f"sha256:{sha256_text(policy_document)}",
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


__all__ = [
    "CHAT_COMPLETION_RECEIPT_TYPE",
    "CHAT_COMPLETION_ROUTE",
    "CHAT_COMPLETION_SOURCE_SCHEMA",
    "PROXY_RECEIPT_ID_HEADER",
    "PROXY_RECEIPT_MEMBER",
    "PROXY_RESTORED",
    "ProxyRedactionSummary",
    "merge_entity_counts",
    "new_receipt_id",
    "proxy_policy_receipt",
    "receipt_stream_chunk",
]
