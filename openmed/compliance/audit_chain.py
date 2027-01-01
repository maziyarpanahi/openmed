"""Compliance audit events on the core tamper-evident audit chain.

DSAR, Part 11, required-audit and federated key-compromise workflows append
event metadata to an :class:`AuditSink`. :class:`CoreAuditSink` is the OpenMed sink:
it records each event as a value-free
:class:`~openmed.core.audit_chain.AuditEventEntry` in a core
:class:`~openmed.core.audit_chain.AuditChain`, so compliance events and
de-identification reports verify together with one ``verify_chain()`` call
or ``openmed audit verify-chain``. Event payloads are checked against the
allowlist in :mod:`openmed.core.audit_events` before anything is hashed.

The 4.x ``HashChainAuditLog`` kept a separate chain anchored at
``openmed.compliance.audit`` with free-form payloads. It was removed in 5.0.
:func:`openmed.core.audit_chain_legacy.verify_legacy_compliance_chain` still
verifies those payloads read-only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Protocol, runtime_checkable

from openmed.core.audit import stable_hash
from openmed.core.audit_chain import AuditChain, AuditEventEntry


@dataclass
class AuditRecord:
    """One record of the 4.x compliance hash chain.

    5.0 no longer writes this record format for compliance events; it remains
    for reading 4.x exports and for ledgers that reuse its hashing.
    ``payload`` carries export metadata, provenance and content hashes only.
    ``record_hash`` commits to the sequence, event type, payload, and
    ``previous_hash``.
    """

    sequence: int
    event_type: str
    payload: Mapping[str, Any]
    previous_hash: str
    record_hash: str = field(default="")

    def compute_hash(self) -> str:
        """Return the deterministic hash this record should carry."""

        return stable_hash(
            {
                "sequence": self.sequence,
                "event_type": self.event_type,
                "payload": self.payload,
                "previous_hash": self.previous_hash,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record to JSON-compatible fields."""

        return {
            "sequence": self.sequence,
            "event_type": self.event_type,
            "payload": dict(self.payload),
            "previous_hash": self.previous_hash,
            "record_hash": self.record_hash,
        }


@runtime_checkable
class AuditSink(Protocol):
    """A narrow append-only audit sink.

    Callers depend on this protocol, not the concrete sink. OpenMed's own
    implementation is :class:`CoreAuditSink`.
    """

    def append(self, event_type: str, payload: Mapping[str, Any]) -> AuditEventEntry:
        """Record an event and return the resulting chain entry."""
        ...


class _ComplianceRecordLog:
    """A self-contained, tamper-evident append-only log of 4.x records.

    Private. It keeps 4.x-format records for ledgers that reuse the record
    hashing, such as the federated contribution ledger.
    """

    #: Anchor that the first record's ``previous_hash`` links to.
    GENESIS_HASH: str = stable_hash(
        {"chain": "openmed.compliance.audit", "sequence": -1}
    )

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []

    @property
    def records(self) -> list[AuditRecord]:
        """The append-only records in insertion order."""

        return self._records

    def append(self, event_type: str, payload: Mapping[str, Any]) -> AuditRecord:
        """Append an event, linking it to the current chain head."""

        if not isinstance(payload, Mapping):
            raise TypeError("audit payload must be a mapping")

        previous_hash = (
            self._records[-1].record_hash if self._records else self.GENESIS_HASH
        )
        record = AuditRecord(
            sequence=len(self._records),
            event_type=str(event_type),
            payload=dict(payload),
            previous_hash=previous_hash,
        )
        record.record_hash = record.compute_hash()
        self._records.append(record)
        return record

    def verify(self) -> bool:
        """Return ``True`` when the chain is intact and untampered."""

        previous_hash = self.GENESIS_HASH
        for index, record in enumerate(self._records):
            if record.sequence != index:
                return False
            if record.previous_hash != previous_hash:
                return False
            if record.record_hash != record.compute_hash():
                return False
            previous_hash = record.record_hash
        return True

    def to_payload(self) -> dict[str, Any]:
        """Serialize the whole chain, including the genesis anchor."""

        return {
            "genesis_hash": self.GENESIS_HASH,
            "records": [record.to_dict() for record in self._records],
        }


class CoreAuditSink:
    """Record value-free compliance events in a core audit chain.

    Each :meth:`append` adds one
    :class:`~openmed.core.audit_chain.AuditEventEntry` to :attr:`chain`. Pass
    the chain that already holds your de-identification reports to verify
    both kinds of entry together, and persist it with ``chain.write(path)``.

    Args:
        chain: Chain that receives the events. A new empty
            :class:`~openmed.core.audit_chain.AuditChain` is used when omitted.
    """

    GENESIS_HASH = AuditChain.GENESIS_HASH

    def __init__(self, chain: AuditChain | None = None) -> None:
        if chain is not None and not isinstance(chain, AuditChain):
            raise TypeError("CoreAuditSink requires an openmed AuditChain")
        self.chain = chain if chain is not None else AuditChain()
        self._sequences: list[int] = []
        self._lock = RLock()

    def append(self, event_type: str, payload: Mapping[str, Any]) -> AuditEventEntry:
        """Check and append one event to the core chain.

        Args:
            event_type: Registered dotted event type, for example
                ``"dsar.export"``.
            payload: Allowlisted, value-free event payload.

        Returns:
            The appended chain entry. Its ``record_hash`` is an alias of
            ``entry_hash``.

        Raises:
            AuditEventError: If the event type is not registered or the
                payload is not value-free. Nothing is appended.
            ValueError: If the chain does not verify.
        """
        with self._lock:
            entry = self.chain.append_event(event_type, payload)
            self._sequences.append(entry.sequence)
            return entry

    @property
    def records(self) -> tuple[AuditEventEntry, ...]:
        """Return the retained events appended through this sink, in order."""
        with self._lock:
            entries = (self.chain.entry_at(sequence) for sequence in self._sequences)
            return tuple(
                entry for entry in entries if isinstance(entry, AuditEventEntry)
            )

    def verify(self) -> bool:
        """Verify the chain and that each retained sink event is still an event."""
        with self._lock:
            if not self.chain.verify():
                return False
            for sequence in self._sequences:
                if sequence < self.chain.base_sequence:
                    continue
                if not isinstance(self.chain.entry_at(sequence), AuditEventEntry):
                    return False
            return True

    def to_payload(self) -> dict[str, Any]:
        """Return the chain document, the same as ``chain.to_dict()``."""
        with self._lock:
            return self.chain.to_dict()


__all__ = [
    "AuditRecord",
    "AuditSink",
    "CoreAuditSink",
]
