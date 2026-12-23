"""Value-free policy receipts for privacy-proxy responses.

A proxy route that redacts a request and calls a transport returns one
:class:`~openmed.core.schemas.policy_receipt.PolicyReceipt` with its response:
as the top-level ``openmed_receipt`` member of a JSON body and as the
``x-openmed-receipt-id`` header, which carries the receipt digest.

The receipt records which API shape ran, the redaction policy and model (as
digests), how many text units were redacted, how many placeholders went to
the transport and came back restored, and an opaque digest of the request
identifier and of the upstream endpoint when the transport reports one. It
never holds prompt or completion text, placeholders, the replacement map,
URLs or credentials.

:func:`privacy_proxy_receipt` is shared by every proxy route, so each API
shape produces the same receipt envelope. A receipt is unsigned unless the
caller passes a :class:`~openmed.service.signing_keys.SigningKey`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, Final, Optional

from openmed.core.schemas.policy_receipt import PolicyReceipt, ReceiptPolicy

from ..privacy_gateway import PrivacyGatewayPolicy, sha256_text
from ..signing_keys import SigningKey

PRIVACY_PROXY_RECEIPT_MEMBER: Final = "openmed_receipt"
PRIVACY_PROXY_RECEIPT_ID_HEADER: Final = "x-openmed-receipt-id"
PRIVACY_PROXY_RECEIPT_TYPE_PREFIX: Final = "privacy_proxy"
PRIVACY_PROXY_SOURCE_SCHEMA: Final = "openmed.service.privacy_proxy.v1"
PRIVACY_PROXY_POLICY_VERSION: Final = "1"
PRIVACY_PROXY_RECEIPT_COMPLETED: Final = "completed"

_API_RE: Final = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*")
_LABEL_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.:+-]{0,127}")
_POLICY_NAME_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.-]{0,100}")
_HEX_DIGEST_RE: Final = re.compile(r"[0-9a-f]{64}")
_INJECTED_TRANSPORT: Final = "injected"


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
    issued_at: Optional[str] = None,
    signing_key: Optional[SigningKey] = None,
) -> PolicyReceipt:
    """Build the receipt for one completed privacy-proxy request.

    Args:
        api: Proxy API shape, for example ``chat.completions``, ``responses``
            or ``embeddings``.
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
    receipt = PolicyReceipt(
        receipt_type=f"{PRIVACY_PROXY_RECEIPT_TYPE_PREFIX}.{api.replace('.', '_')}",
        decision=PRIVACY_PROXY_RECEIPT_COMPLETED,
        source_schema=PRIVACY_PROXY_SOURCE_SCHEMA,
        policy=_receipt_policy(policy),
        counts=receipt_counts,
        digests=digests,
        labels={"api": api, "tripwire": "passed", "transport": transport_type},
        flags={
            "mapping_returned": False,
            "restoration_applied": placeholders_restored is not None,
            "tripwire_passed": True,
        },
        issued_at=issued_at,
    )
    if signing_key is None or signing_key.secret is None:
        return receipt
    return receipt.sign(signing_key.secret, key_id=signing_key.key_id)


def receipt_headers(receipt: PolicyReceipt) -> dict[str, str]:
    """Return the response header that names ``receipt`` by its digest.

    Args:
        receipt: The receipt attached to the response.

    Returns:
        ``{"x-openmed-receipt-id": "sha256:<hex>"}``.
    """
    return {PRIVACY_PROXY_RECEIPT_ID_HEADER: receipt.receipt_digest}


def _receipt_policy(policy: PrivacyGatewayPolicy) -> ReceiptPolicy:
    name = policy.name if isinstance(policy.name, str) else ""
    policy_id = (
        f"{PRIVACY_PROXY_RECEIPT_TYPE_PREFIX}.{name}"
        if _POLICY_NAME_RE.fullmatch(name)
        else f"{PRIVACY_PROXY_RECEIPT_TYPE_PREFIX}.custom"
    )
    canonical = json.dumps(
        policy.to_audit_dict(), sort_keys=True, separators=(",", ":")
    )
    return ReceiptPolicy(
        policy_id=policy_id,
        version=PRIVACY_PROXY_POLICY_VERSION,
        digest=_sha256(canonical),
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
    "PRIVACY_PROXY_POLICY_VERSION",
    "PRIVACY_PROXY_RECEIPT_COMPLETED",
    "PRIVACY_PROXY_RECEIPT_ID_HEADER",
    "PRIVACY_PROXY_RECEIPT_MEMBER",
    "PRIVACY_PROXY_RECEIPT_TYPE_PREFIX",
    "PRIVACY_PROXY_SOURCE_SCHEMA",
    "privacy_proxy_receipt",
    "receipt_headers",
]
