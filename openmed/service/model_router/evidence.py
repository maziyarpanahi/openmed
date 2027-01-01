"""Record route decisions in policy receipts and on the unified audit chain.

A receipt that names only the redaction policy leaves out where the redacted
text went. This module adds that evidence in two places, both value-free:

* :func:`record_route_decision` appends one ``model_route.decision`` event
  (:data:`ROUTE_DECISION_EVENT_TYPE`) to an audit sink for every decision,
  allowed or denied. The payload holds the surface, task and data class (only
  when they are vocabulary values), the outcome and reason code, a refusal
  code when a binding could not serve an allowed decision, the route and
  provider ids, the egress class, the fallback reason and the provider it
  passed over, the route-table digest, a domain-separated request digest and
  a UTC timestamp. The event type is registered in
  :mod:`openmed.core.audit_events`, so the chain refuses any other field and
  any free text before hashing.
* :class:`RouteEvidence` and :func:`with_route_section` add a ``route``
  section to an unsigned :class:`~openmed.core.schemas.policy_receipt.PolicyReceipt`
  as ``route.*`` keys of the receipt's maps: ``labels`` ``route.provider_id``,
  ``route.egress_class``, ``route.reason_code``, ``route.route_id`` and, after
  a fallback, ``route.fallback_reason`` and ``route.fallback_from``;
  ``digests`` ``route.table`` and, when the decision was recorded,
  ``route.decision_event`` (the chain entry hash); and ``flags``
  ``route.shadow``. The keys are part of the signed payload, so the receipt
  envelope and its JSON Schema do not change. :func:`receipt_route_section`
  reads them back as one mapping.

Neither place holds a model alias, an endpoint, a credential, request text or
a raw request id.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Final, Optional

from openmed.core.audit_chain import AuditChain
from openmed.core.errors import LegacyRootedError
from openmed.core.schemas.policy_receipt import PolicyReceipt

from .policy import DataClass
from .routes import RouteContext, RouteDecision, RouteSurface, RouteTask
from .shadow import _request_digest

ROUTE_DECISION_EVENT_TYPE: Final = "model_route.decision"
"""Audit event type of one route decision."""

ROUTE_RECEIPT_PREFIX: Final = "route."
"""Prefix of the receipt keys that make up the ``route`` section."""

ROUTE_AUDIT_UNAVAILABLE: Final = "route_audit_unavailable"
"""Reason code of an allowed call refused because its decision was not recorded."""

_LOGGER = logging.getLogger(__name__)
_CHAIN_LOCK = threading.RLock()
_SURFACES: Final = frozenset(surface.value for surface in RouteSurface)
_TASKS: Final = frozenset(task.value for task in RouteTask)
_DATA_CLASSES: Final = frozenset(data_class.value for data_class in DataClass)


class RouteEvidenceError(RuntimeError, LegacyRootedError):
    """Raised when a route decision cannot be recorded.

    The message is the value-free reason code only.

    Attributes:
        reason_code: ``route_audit_unavailable``.
    """

    reason_code = ROUTE_AUDIT_UNAVAILABLE

    def __init__(self, reason_code: str = ROUTE_AUDIT_UNAVAILABLE) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True)
class RouteEvidence:
    """The value-free evidence a receipt carries about one routed call.

    Attributes:
        decision: The route decision that allowed the call.
        shadowed: Whether a shadow challenger also received the redacted
            request. Surfaces that do not run shadow challengers report
            ``False``.
        decision_event: Entry hash of the call's ``model_route.decision``
            audit event, or ``None`` when no audit sink was configured.
    """

    decision: RouteDecision
    shadowed: bool = False
    decision_event: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.decision, RouteDecision):
            raise TypeError("decision must be a RouteDecision")
        if not isinstance(self.shadowed, bool):
            raise TypeError("shadowed must be a boolean")

    def receipt_fields(self) -> dict[str, dict[str, Any]]:
        """Return the ``route.*`` receipt keys grouped by receipt map.

        Returns:
            ``{"labels": ..., "digests": ..., "flags": ...}``. Labels and
            digests that the decision does not carry are omitted.
        """

        decision = self.decision
        prefix = ROUTE_RECEIPT_PREFIX
        egress_class = decision.egress_class
        labels: dict[str, str] = {}
        for name, value in (
            ("provider_id", decision.provider_id),
            ("egress_class", egress_class.value if egress_class else None),
            ("reason_code", decision.reason_code),
            ("route_id", decision.route_id),
            ("fallback_reason", decision.fallback_reason),
            ("fallback_from", decision.fallback_from),
        ):
            if value is not None:
                labels[prefix + name] = value
        digests = {prefix + "table": decision.table_digest}
        if self.decision_event is not None:
            digests[prefix + "decision_event"] = self.decision_event
        return {
            "labels": labels,
            "digests": digests,
            "flags": {prefix + "shadow": self.shadowed},
        }


def with_route_section(
    receipt: PolicyReceipt, evidence: RouteEvidence
) -> PolicyReceipt:
    """Return ``receipt`` with the ``route`` section of ``evidence`` added.

    Args:
        receipt: An unsigned receipt; sign it after this call.
        evidence: The routed call's evidence.

    Returns:
        A new receipt whose ``labels``, ``digests`` and ``flags`` also hold
        the ``route.*`` keys.

    Raises:
        ValueError: If ``receipt`` is already signed, because adding keys
            would invalidate its signature, or already has a route section.
        PolicyReceiptError: If a value does not fit the receipt envelope.
    """

    if receipt.signature is not None:
        raise ValueError("add the route section before the receipt is signed")
    if receipt_route_section(receipt) is not None:
        raise ValueError("receipt already has a route section")
    fields = evidence.receipt_fields()
    return replace(
        receipt,
        labels={**receipt.labels, **fields["labels"]},
        digests={**receipt.digests, **fields["digests"]},
        flags={**receipt.flags, **fields["flags"]},
    )


def receipt_route_section(
    receipt: PolicyReceipt | Mapping[str, Any],
) -> Optional[dict[str, Any]]:
    """Return a receipt's ``route`` section as one mapping.

    Args:
        receipt: A receipt or its JSON object.

    Returns:
        ``provider_id``, ``egress_class``, ``reason_code``, ``route_id``,
        ``fallback_reason``, ``fallback_from``, ``table_digest``,
        ``decision_event`` and ``shadow`` (absent values are ``None``), or
        ``None`` when the receipt has no route section.
    """

    if isinstance(receipt, PolicyReceipt):
        labels: Mapping[str, Any] = receipt.labels
        digests: Mapping[str, Any] = receipt.digests
        flags: Mapping[str, Any] = receipt.flags
    elif isinstance(receipt, Mapping):
        labels = receipt.get("labels") or {}
        digests = receipt.get("digests") or {}
        flags = receipt.get("flags") or {}
    else:
        return None
    prefix = ROUTE_RECEIPT_PREFIX
    if prefix + "table" not in digests:
        return None
    section: dict[str, Any] = {
        name: labels.get(prefix + name)
        for name in (
            "provider_id",
            "egress_class",
            "reason_code",
            "route_id",
            "fallback_reason",
            "fallback_from",
        )
    }
    section["table_digest"] = digests.get(prefix + "table")
    section["decision_event"] = digests.get(prefix + "decision_event")
    section["shadow"] = flags.get(prefix + "shadow")
    return section


def route_decision_event(
    decision: RouteDecision,
    *,
    context: Optional[RouteContext] = None,
    refusal_code: Optional[str] = None,
    request_id: Optional[str] = None,
    timestamp: Optional[datetime] = None,
) -> dict[str, Any]:
    """Return the value-free ``model_route.decision`` payload of a decision.

    Args:
        decision: The route decision.
        context: The context it was resolved from. Its surface, task and data
            class are recorded only when they are vocabulary values; the model
            alias is never recorded.
        refusal_code: Code with which a binding refused an allowed decision,
            for example ``api_shape_unsupported``.
        request_id: Opaque request id. Only its domain-separated SHA-256
            digest is recorded, the same digest a shadow comparison of the
            request carries.
        timestamp: Decision time; the current UTC time when omitted.

    Returns:
        The JSON-ready event payload.
    """

    egress_class = decision.egress_class
    moment = timestamp if timestamp is not None else datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return {
        "surface": _vocabulary(getattr(context, "surface", None), _SURFACES),
        "task": _vocabulary(getattr(context, "task", None), _TASKS),
        "data_class": _vocabulary(getattr(context, "data_class", None), _DATA_CLASSES),
        "outcome": decision.outcome.value,
        "reason_code": decision.reason_code,
        "refusal_code": refusal_code,
        "route_id": decision.route_id,
        "provider_id": decision.provider_id,
        "egress_class": egress_class.value if egress_class is not None else None,
        "fallback_reason": decision.fallback_reason,
        "fallback_from": decision.fallback_from,
        "table_digest": decision.table_digest,
        "request_digest": (
            _request_digest(request_id) if isinstance(request_id, str) else None
        ),
        "timestamp": moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def record_route_decision(
    audit_sink: Any,
    decision: RouteDecision,
    *,
    context: Optional[RouteContext] = None,
    refusal_code: Optional[str] = None,
    request_id: Optional[str] = None,
) -> Optional[str]:
    """Append one ``model_route.decision`` event and return its entry hash.

    Args:
        audit_sink: An :class:`~openmed.core.audit_chain.AuditChain`, an
            object with ``append_event(event_type, payload)`` (for example
            :class:`~openmed.service.privacy_gateway.PrivacyGatewayAuditTrail`)
            or an :class:`~openmed.compliance.audit_chain.AuditSink` such as
            :class:`~openmed.compliance.audit_chain.CoreAuditSink`; ``None``
            records nothing.
        decision: The route decision, allowed or denied.
        context: The context it was resolved from.
        refusal_code: Code with which a binding refused an allowed decision.
        request_id: Opaque request id, recorded by digest only.

    Returns:
        The appended entry's hash, or ``None`` when ``audit_sink`` is ``None``
        or returned no entry hash.

    Raises:
        RouteEvidenceError: With ``route_audit_unavailable`` when the sink
            refuses or fails the append. The original error is not chained,
            so nothing it carried reaches the caller.
    """

    if audit_sink is None:
        return None
    payload = route_decision_event(
        decision,
        context=context,
        refusal_code=refusal_code,
        request_id=request_id,
    )
    try:
        entry = _append(audit_sink, payload)
    except Exception as error:
        _LOGGER.warning(
            "route decision not recorded (outcome=%s, reason_code=%s, error_type=%s)",
            decision.outcome.value,
            decision.reason_code,
            type(error).__name__,
        )
        raise RouteEvidenceError() from None
    entry_hash = getattr(entry, "entry_hash", None)
    return entry_hash if isinstance(entry_hash, str) else None


def _append(audit_sink: Any, payload: Mapping[str, Any]) -> Any:
    if isinstance(audit_sink, AuditChain):
        # A bare chain has no lock of its own; serialize appends made here.
        with _CHAIN_LOCK:
            return audit_sink.append_event(ROUTE_DECISION_EVENT_TYPE, payload)
    append_event = getattr(audit_sink, "append_event", None)
    if callable(append_event):
        return append_event(ROUTE_DECISION_EVENT_TYPE, payload)
    return audit_sink.append(ROUTE_DECISION_EVENT_TYPE, payload)


def _vocabulary(value: Any, allowed: frozenset[str]) -> Optional[str]:
    raw = getattr(value, "value", value)
    return raw if isinstance(raw, str) and raw in allowed else None


__all__ = [
    "ROUTE_AUDIT_UNAVAILABLE",
    "ROUTE_DECISION_EVENT_TYPE",
    "ROUTE_RECEIPT_PREFIX",
    "RouteEvidence",
    "RouteEvidenceError",
    "receipt_route_section",
    "record_route_decision",
    "route_decision_event",
    "with_route_section",
]
