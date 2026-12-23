"""Read-only verification and re-anchoring of pre-5.0 audit chains.

OpenMed 4.x recorded compliance events (DSAR, Part 11 and similar) in a
separate hash chain anchored at ``openmed.compliance.audit``, and Part 11
exports (version 1) embed that chain. 5.0 records those events in the core
:class:`~openmed.core.audit_chain.AuditChain` instead. Rewriting a stored
chain would destroy its tamper evidence, so this module:

* verifies a legacy payload read-only, without importing the removed
  compliance classes and without echoing any record value; and
* re-anchors a verified legacy document on the unified chain: it builds a new
  chain whose first entry is an ``audit_chain.anchor`` event recording the
  legacy format, version, entry count, genesis and head hashes and the SHA-256
  digest of the legacy file's bytes. The legacy file is never modified.

Report-only core chains (versions 1 and 2) still load and accept entries in
5.0, but can be re-anchored the same way when a deployment wants to freeze a
pre-5.0 file and start a new chain.

The 4.x compliance payload carries no declared record count or head hash, so
it cannot detect a deleted tail on its own; compare its head with a separately
retained copy when that matters.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .audit import stable_hash
from .audit_chain import (
    CHAIN_FORMAT,
    AuditChain,
    AuditEventEntry,
    ChainVerificationResult,
    verify_chain,
)
from .errors import LegacyRootedError

LEGACY_COMPLIANCE_CHAIN = "openmed.compliance.audit"
LEGACY_COMPLIANCE_GENESIS_HASH = stable_hash(
    {"chain": LEGACY_COMPLIANCE_CHAIN, "sequence": -1}
)
LEGACY_PART11_FORMAT = "openmed.part11-audit-trail"
LEGACY_PART11_VERSION = 1
LEGACY_CORE_CHAIN_VERSIONS = frozenset({1, 2})
AUDIT_CHAIN_ANCHOR_EVENT = "audit_chain.anchor"
"""Event type of the first entry of a re-anchored chain."""

_PART11_EVENT_TYPE = "part11.audit"
_PART11_TRAIL_FIELDS = frozenset(
    {
        "format",
        "version",
        "record_count",
        "head_hash",
        "chain",
        "records",
        "readiness_checklist",
        "notice",
        "trail_hash",
    }
)
_PART11_RECORD_CORE_FIELDS = (
    "record_id",
    "actor_id",
    "action",
    "timestamp_utc",
    "before_state",
    "after_state",
    "reason_code",
)
_PART11_RECORD_FIELDS = frozenset(
    {
        *_PART11_RECORD_CORE_FIELDS,
        "chain_sequence",
        "chain_previous_hash",
        "chain_entry_hash",
        "record_hash",
    }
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


def _legacy_compliance_head(payload: Mapping[str, Any]) -> str:
    records = payload["records"]
    return records[-1]["record_hash"] if records else LEGACY_COMPLIANCE_GENESIS_HASH


def verify_legacy_part11_trail(
    document: Mapping[str, Any],
) -> ChainVerificationResult:
    """Verify a 4.x (version 1) Part 11 audit-trail export read-only.

    Checks the embedded compliance chain, every record hash and its match with
    the chain entry it references, the declared record count and head hash,
    and the trail hash over the whole export.

    Args:
        document: Decoded version 1 ``openmed.part11-audit-trail`` export.

    Returns:
        The verification result. Failures inside the embedded chain or a
        record name the chain sequence number; the reason text never contains
        a record value.
    """

    if (
        not isinstance(document, Mapping)
        or set(document) != _PART11_TRAIL_FIELDS
        or document.get("format") != LEGACY_PART11_FORMAT
        or document.get("version") != LEGACY_PART11_VERSION
    ):
        return _malformed("not a version 1 Part 11 audit-trail export")
    chain_payload = document["chain"]
    chain_result = verify_legacy_compliance_chain(chain_payload)
    if not chain_result.valid:
        return chain_result
    chain_records = chain_payload["records"]
    records = document["records"]
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        return _malformed("Part 11 records must be a list", len(chain_records))
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != _PART11_RECORD_FIELDS:
            return _malformed(
                f"malformed Part 11 record at position {index}", len(chain_records)
            )
        sequence = record["chain_sequence"]
        if type(sequence) is not int or not 0 <= sequence < len(chain_records):
            return _malformed(
                f"Part 11 record at position {index} references no chain entry",
                len(chain_records),
            )
        core = {name: record[name] for name in _PART11_RECORD_CORE_FIELDS}
        entry = chain_records[sequence]
        try:
            record_hash = stable_hash(
                {
                    **core,
                    "chain_sequence": sequence,
                    "chain_previous_hash": record["chain_previous_hash"],
                    "chain_entry_hash": record["chain_entry_hash"],
                }
            )
        except (TypeError, ValueError):
            record_hash = None
        if (
            record_hash != record["record_hash"]
            or entry["event_type"] != _PART11_EVENT_TYPE
            or entry["payload"] != core
            or entry["previous_hash"] != record["chain_previous_hash"]
            or entry["record_hash"] != record["chain_entry_hash"]
        ):
            return ChainVerificationResult(
                False,
                len(chain_records),
                f"mutation detected: Part 11 record does not match entry {sequence}",
                sequence,
                code="entry_hash_mismatch",
                sequence=sequence,
            )
    if document["record_count"] != len(records):
        return ChainVerificationResult(
            False,
            len(chain_records),
            "Part 11 record_count does not match the exported records",
            code="entry_count_deficit"
            if type(document["record_count"]) is int
            and document["record_count"] > len(records)
            else "entry_count_excess",
            sequence=len(chain_records),
        )
    if document["head_hash"] != _legacy_compliance_head(chain_payload):
        return ChainVerificationResult(
            False,
            len(chain_records),
            "Part 11 head_hash does not match the embedded chain",
            code="head_mismatch",
            sequence=len(chain_records),
        )
    unhashed = {key: value for key, value in document.items() if key != "trail_hash"}
    try:
        trail_hash = stable_hash(unhashed)
    except (TypeError, ValueError):
        trail_hash = None
    if trail_hash != document["trail_hash"]:
        return _malformed(
            "Part 11 trail_hash does not match the export", len(chain_records)
        )
    return ChainVerificationResult(
        True, len(chain_records), "Part 11 audit trail is valid"
    )


class LegacyAuditChainError(ValueError, LegacyRootedError):
    """Raised when a document cannot be re-anchored on the unified chain.

    Messages carry the legacy format, a verification code and a sequence
    number at most, never a record value or a path.

    Attributes:
        reason: ``unreadable``, ``unrecognized`` or ``unverified``.
        result: The failing verification result for ``unverified``.
        sequence: Sequence number at which verification failed, if known.
    """

    code = "legacy_audit_chain_invalid"

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        result: ChainVerificationResult | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.result = result
        self.sequence = result.sequence if result is not None else None


@dataclass(frozen=True)
class LegacyChainSummary:
    """Value-free summary of a verified pre-5.0 audit-chain document.

    Attributes:
        format: ``openmed.compliance.audit``, ``openmed.part11-audit-trail``
            or ``openmed.audit-chain``.
        version: Document version, or ``None`` for the unversioned 4.x
            compliance payload.
        entry_count: Number of chain entries in the document.
        genesis_hash: Hash the first entry links to.
        head_hash: Hash of the last entry, or the genesis hash when empty.
        document_hash: ``sha256:`` digest of the document's exact bytes.
        trail_hash: Declared trail hash of a Part 11 export, else ``None``.
    """

    format: str
    version: int | None
    entry_count: int
    genesis_hash: str
    head_hash: str
    document_hash: str
    trail_hash: str | None = None

    def anchor_payload(self) -> dict[str, Any]:
        """Return the ``audit_chain.anchor`` event payload for this document."""

        payload: dict[str, Any] = {
            "legacy_format": self.format,
            "legacy_entry_count": self.entry_count,
            "legacy_genesis_hash": self.genesis_hash,
            "legacy_head_hash": self.head_hash,
            "legacy_document_hash": self.document_hash,
        }
        if self.version is not None:
            payload["legacy_version"] = self.version
        if self.trail_hash is not None:
            payload["legacy_trail_hash"] = self.trail_hash
        return payload


def detect_legacy_chain_format(document: Any) -> str | None:
    """Return the pre-5.0 format of a decoded document, or ``None``.

    Args:
        document: Decoded JSON document.

    Returns:
        ``openmed.compliance.audit`` for a 4.x compliance payload,
        ``openmed.part11-audit-trail`` for a version 1 Part 11 export,
        ``openmed.audit-chain`` for a report-only core chain (versions 1 and
        2), or ``None`` for anything else, including chains that already hold
        events.
    """

    if not isinstance(document, Mapping):
        return None
    if set(document) == _LEGACY_PAYLOAD_FIELDS:
        return LEGACY_COMPLIANCE_CHAIN
    if (
        document.get("format") == LEGACY_PART11_FORMAT
        and document.get("version") == LEGACY_PART11_VERSION
    ):
        return LEGACY_PART11_FORMAT
    version = document.get("version")
    if (
        document.get("format") == CHAIN_FORMAT
        and type(version) is int
        and version in LEGACY_CORE_CHAIN_VERSIONS
    ):
        return CHAIN_FORMAT
    return None


def _core_chain(document: Mapping[str, Any]) -> AuditChain | ChainVerificationResult:
    try:
        return AuditChain.from_dict(document)
    except (TypeError, ValueError, KeyError, AttributeError):
        return _malformed("core audit chain document is malformed")


def verify_legacy_chain(document: Mapping[str, Any]) -> ChainVerificationResult:
    """Verify any pre-5.0 audit-chain document read-only.

    Args:
        document: Decoded document in a format that
            :func:`detect_legacy_chain_format` recognizes.

    Returns:
        The verification result, with a ``chain_invalid`` code for an
        unrecognized document.
    """

    legacy_format = detect_legacy_chain_format(document)
    if legacy_format == LEGACY_COMPLIANCE_CHAIN:
        return verify_legacy_compliance_chain(document)
    if legacy_format == LEGACY_PART11_FORMAT:
        return verify_legacy_part11_trail(document)
    if legacy_format == CHAIN_FORMAT:
        chain = _core_chain(document)
        return chain if isinstance(chain, ChainVerificationResult) else chain.verify()
    return _malformed("not a pre-5.0 audit-chain document")


def summarize_legacy_chain(data: bytes) -> LegacyChainSummary:
    """Verify a pre-5.0 audit-chain document and summarize it value-free.

    Args:
        data: The exact bytes of the legacy JSON file.

    Returns:
        The summary recorded by the anchor event.

    Raises:
        LegacyAuditChainError: If the bytes are not UTF-8 JSON, the document
            is not a recognized pre-5.0 format, or it fails verification. The
            error carries the failing sequence number.
    """

    try:
        document = json.loads(bytes(data).decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError, TypeError):
        raise LegacyAuditChainError(
            "The legacy audit chain is not valid UTF-8 JSON.", reason="unreadable"
        ) from None
    legacy_format = detect_legacy_chain_format(document)
    if legacy_format is None:
        raise LegacyAuditChainError(
            "The document is not a pre-5.0 audit chain (4.x compliance payload, "
            "version 1 Part 11 export, or report-only core chain).",
            reason="unrecognized",
        )
    result = verify_legacy_chain(document)
    if not result.valid:
        where = f" at sequence {result.sequence}" if result.sequence is not None else ""
        raise LegacyAuditChainError(
            f"The {legacy_format} chain failed verification ({result.code}){where}.",
            reason="unverified",
            result=result,
        )
    document_hash = f"sha256:{hashlib.sha256(bytes(data)).hexdigest()}"
    if legacy_format == LEGACY_COMPLIANCE_CHAIN:
        return LegacyChainSummary(
            format=legacy_format,
            version=None,
            entry_count=len(document["records"]),
            genesis_hash=LEGACY_COMPLIANCE_GENESIS_HASH,
            head_hash=_legacy_compliance_head(document),
            document_hash=document_hash,
        )
    if legacy_format == LEGACY_PART11_FORMAT:
        chain_payload = document["chain"]
        return LegacyChainSummary(
            format=legacy_format,
            version=LEGACY_PART11_VERSION,
            entry_count=len(chain_payload["records"]),
            genesis_hash=LEGACY_COMPLIANCE_GENESIS_HASH,
            head_hash=document["head_hash"],
            document_hash=document_hash,
            trail_hash=document["trail_hash"],
        )
    chain = AuditChain.from_dict(document)
    return LegacyChainSummary(
        format=legacy_format,
        version=chain.version,
        entry_count=len(chain.entries),
        genesis_hash=chain.base_hash,
        head_hash=chain.head_hash,
        document_hash=document_hash,
    )


def reanchor_legacy_chain(data: bytes) -> AuditChain:
    """Start a unified chain anchored on a verified pre-5.0 chain document.

    The legacy document is verified first and refused if broken. The returned
    chain holds one ``audit_chain.anchor`` event; append new reports and
    events to it and persist it with :meth:`AuditChain.write`. Nothing is
    written to the legacy file.

    Args:
        data: The exact bytes of the legacy JSON file.

    Returns:
        A new :class:`~openmed.core.audit_chain.AuditChain` whose first entry
        anchors the legacy document.

    Raises:
        LegacyAuditChainError: If the document cannot be read, is not a
            pre-5.0 audit chain, or fails verification.
    """

    summary = summarize_legacy_chain(data)
    chain = AuditChain()
    chain.append_event(AUDIT_CHAIN_ANCHOR_EVENT, summary.anchor_payload())
    return chain


def verify_legacy_anchor(
    chain: AuditChain | Mapping[str, Any], data: bytes
) -> ChainVerificationResult:
    """Check a re-anchored chain against the legacy document it anchors.

    Verifies the unified chain, then the legacy document, then that the
    chain's first entry is an ``audit_chain.anchor`` event matching the legacy
    document's format, entry count, genesis and head hashes and byte digest.

    Args:
        chain: The re-anchored unified chain, as an object or decoded mapping.
        data: The exact bytes of the legacy JSON file.

    Returns:
        The first failing result, or a valid result. An anchor mismatch has
        code ``head_mismatch`` and the anchor's sequence number.
    """

    if not isinstance(chain, AuditChain):
        loaded = _core_chain(chain)
        if isinstance(loaded, ChainVerificationResult):
            return loaded
        chain = loaded
    result = verify_chain(chain)
    if not result.valid:
        return result
    first = chain.entry_at(chain.base_sequence) if chain.entries else None
    if (
        not isinstance(first, AuditEventEntry)
        or first.event_type != AUDIT_CHAIN_ANCHOR_EVENT
    ):
        return ChainVerificationResult(
            False,
            len(chain.entries),
            "the chain's first entry is not an audit_chain.anchor event",
            0 if chain.entries else None,
            code="chain_invalid",
            sequence=chain.base_sequence if chain.entries else None,
        )
    try:
        summary = summarize_legacy_chain(data)
    except LegacyAuditChainError as exc:
        if exc.result is not None:
            return exc.result
        return _malformed(str(exc))
    expected = summary.anchor_payload()
    recorded = dict(first.payload)
    for name in sorted(set(expected) | set(recorded)):
        if recorded.get(name) != expected.get(name):
            return ChainVerificationResult(
                False,
                len(chain.entries),
                f"anchor field {name} does not match the legacy document",
                first.sequence - chain.base_sequence,
                code="head_mismatch",
                sequence=first.sequence,
            )
    return ChainVerificationResult(
        True, len(chain.entries), "chain and legacy anchor are valid"
    )


__all__ = [
    "AUDIT_CHAIN_ANCHOR_EVENT",
    "LEGACY_COMPLIANCE_CHAIN",
    "LEGACY_COMPLIANCE_GENESIS_HASH",
    "LEGACY_CORE_CHAIN_VERSIONS",
    "LEGACY_PART11_FORMAT",
    "LEGACY_PART11_VERSION",
    "LegacyAuditChainError",
    "LegacyChainSummary",
    "detect_legacy_chain_format",
    "reanchor_legacy_chain",
    "summarize_legacy_chain",
    "verify_legacy_anchor",
    "verify_legacy_chain",
    "verify_legacy_compliance_chain",
    "verify_legacy_part11_trail",
]
