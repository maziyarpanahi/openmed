"""Read-only verification of 4.x compliance audit chains.

OpenMed 4.x recorded compliance events (DSAR, Part 11 and similar) in a
separate hash chain anchored at ``openmed.compliance.audit``. 5.0 records
those events in the core :class:`~openmed.core.audit_chain.AuditChain`
instead, but existing 4.x payloads must still verify. This module checks a
legacy ``{"genesis_hash": ..., "records": [...]}`` payload without importing
the removed compliance classes and without echoing any record value.

The legacy payload carries no declared record count or head hash, so it cannot
detect a deleted tail on its own; compare its head with a separately retained
copy when that matters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .audit import stable_hash
from .audit_chain import ChainVerificationResult

LEGACY_COMPLIANCE_CHAIN = "openmed.compliance.audit"
LEGACY_COMPLIANCE_GENESIS_HASH = stable_hash(
    {"chain": LEGACY_COMPLIANCE_CHAIN, "sequence": -1}
)
_LEGACY_PAYLOAD_FIELDS = frozenset({"genesis_hash", "records"})
_LEGACY_RECORD_FIELDS = frozenset(
    {"sequence", "event_type", "payload", "previous_hash", "record_hash"}
)


def _malformed(
    reason: str, checked: int = 0, index: int | None = None
) -> ChainVerificationResult:
    return ChainVerificationResult(
        False,
        checked,
        reason,
        index,
        code="chain_invalid",
        sequence=index,
    )


def _legacy_record_hash(record: Mapping[str, Any]) -> str | None:
    try:
        return stable_hash(
            {
                "sequence": record["sequence"],
                "event_type": record["event_type"],
                "payload": record["payload"],
                "previous_hash": record["previous_hash"],
            }
        )
    except (TypeError, ValueError):
        return None


def verify_legacy_compliance_chain(
    payload: Mapping[str, Any],
) -> ChainVerificationResult:
    """Verify a 4.x compliance audit payload read-only.

    Args:
        payload: Decoded ``{"genesis_hash": ..., "records": [...]}`` object, as
            written by the 4.x ``HashChainAuditLog.to_payload()`` and embedded
            under ``"chain"`` in version 1 Part 11 audit trails.

    Returns:
        The verification result. A failure names the record sequence number
        and a stable code from
        :data:`~openmed.core.audit_chain.CHAIN_VERIFICATION_CODES`; the reason
        text never contains a record value.
    """

    if not isinstance(payload, Mapping) or set(payload) != _LEGACY_PAYLOAD_FIELDS:
        return _malformed("legacy compliance chain must hold genesis_hash and records")
    if payload.get("genesis_hash") != LEGACY_COMPLIANCE_GENESIS_HASH:
        return _malformed("legacy compliance chain genesis_hash does not match")
    records = payload.get("records")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        return _malformed("legacy compliance chain records must be a list")

    previous_hash = LEGACY_COMPLIANCE_GENESIS_HASH
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != _LEGACY_RECORD_FIELDS:
            return _malformed(
                f"malformed legacy compliance record at entry {index}", index, index
            )
        sequence = record.get("sequence")
        if type(sequence) is not int or sequence != index:
            listed = [
                item.get("sequence") if isinstance(item, Mapping) else None
                for item in records
            ]
            reordered = sorted(
                (value for value in listed if type(value) is int),
            ) == list(range(len(records)))
            return ChainVerificationResult(
                False,
                index,
                (
                    "reordering detected: record sequence is out of order"
                    if reordered
                    else "insertion or deletion detected: record sequence is "
                    "not contiguous"
                ),
                index,
                code="sequence_reordered" if reordered else "sequence_gap",
                sequence=index,
            )
        if record.get("previous_hash") != previous_hash:
            return ChainVerificationResult(
                False,
                index,
                f"reordering or mutation detected: broken link at entry {index}",
                index,
                code="broken_link",
                sequence=index,
            )
        if record.get("record_hash") != _legacy_record_hash(record):
            return ChainVerificationResult(
                False,
                index,
                f"mutation detected: hash mismatch at entry {index}",
                index,
                code="entry_hash_mismatch",
                sequence=index,
            )
        previous_hash = record["record_hash"]
    return ChainVerificationResult(True, len(records), "chain is valid")


__all__ = [
    "LEGACY_COMPLIANCE_CHAIN",
    "LEGACY_COMPLIANCE_GENESIS_HASH",
    "verify_legacy_compliance_chain",
]
