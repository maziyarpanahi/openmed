"""Tamper-evident audit chains for de-identification runs and audit events.

The chain stores only canonical labels, offsets, and cryptographic hashes from
an :class:`~openmed.core.audit.AuditReport`. It deliberately excludes source
text, replacements, detector evidence, context, and reversible mappings.

The same chain also records value-free audit events, such as a DSAR export or
a required-audit outcome, as :class:`AuditEventEntry` values. An event payload
is checked against the allowlist in :mod:`openmed.core.audit_events` before it
is hashed. A chain that holds an event uses envelope version 3; report entries
keep the hash they had in versions 1 and 2, so appending the first event to an
existing chain changes only the envelope version.

A chain may be pruned under a retention policy. A pruned chain keeps the
sequence number and entry hash of its last removed entry as a retained base,
so the remaining entries still link and verify. The removed prefix is
described elsewhere by value-free tombstones in the continuity manifest
(:mod:`openmed.core.audit_continuity`).
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audit import AuditReport, AuditSpan, stable_hash
from .audit_events import thaw_audit_payload, validate_audit_event
from .labels import CANONICAL_LABELS, normalize_label

CHAIN_FORMAT = "openmed.audit-chain"
CHAIN_VERSION = 1
PRUNED_CHAIN_VERSION = 2
EVENT_CHAIN_VERSION = 3
SUPPORTED_CHAIN_VERSIONS = frozenset(
    {CHAIN_VERSION, PRUNED_CHAIN_VERSION, EVENT_CHAIN_VERSION}
)
EVENT_ENTRY_KIND = "event"
GENESIS_HASH = stable_hash(
    {"format": CHAIN_FORMAT, "version": CHAIN_VERSION, "sequence": -1}
)
CHAIN_VERIFICATION_CODES = frozenset(
    {
        "valid",
        "entry_count_excess",
        "entry_count_deficit",
        "sequence_reordered",
        "sequence_gap",
        "broken_link",
        "entry_hash_mismatch",
        "head_mismatch",
        "chain_invalid",
    }
)

_CHAIN_FIELDS = {
    "format",
    "version",
    "genesis_hash",
    "entry_count",
    "head_hash",
    "entries",
}
_PRUNED_CHAIN_FIELDS = _CHAIN_FIELDS | {"base_sequence", "base_hash"}
_EVENT_ENTRY_FIELDS = {
    "sequence",
    "previous_hash",
    "kind",
    "event_type",
    "payload",
    "entry_hash",
}
_ENTRY_FIELDS = {
    "sequence",
    "previous_hash",
    "report_hash",
    "input_hash",
    "deidentified_text_hash",
    "spans",
    "entry_hash",
}
_SPAN_FIELDS = {"start", "end", "label", "text_hash"}


def _canonical_json(data: Any) -> str:
    return json.dumps(
        data,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _is_sha256_hash(value: Any) -> bool:
    if not isinstance(value, str) or not value.startswith("sha256:"):
        return False
    digest = value.removeprefix("sha256:")
    return len(digest) == 64 and all(char in "0123456789abcdef" for char in digest)


def _require_sha256_hash(value: Any, field_name: str) -> str:
    if not _is_sha256_hash(value):
        raise ValueError(f"{field_name} must be a sha256:<hex> hash")
    return value


def _reject_unknown_fields(
    data: Mapping[str, Any],
    allowed: set[str],
    object_name: str,
) -> None:
    if any(key not in allowed for key in data):
        raise ValueError(f"{object_name} contains unsupported fields")


def _fsync_directory(directory: Path) -> None:
    """Best-effort flush of a directory entry after an atomic rename."""
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(directory, flags)
    except OSError:  # pragma: no cover - platform/filesystem dependent
        return
    try:
        os.fsync(descriptor)
    except OSError:  # pragma: no cover - platform/filesystem dependent
        pass
    finally:
        os.close(descriptor)


def _atomic_write_text(path: Path, text: str) -> Path:
    """Durably replace ``path`` with ``text`` via a same-directory rename.

    The temporary file is flushed and fsynced before the rename and the parent
    directory is fsynced afterwards, so a crash leaves either the previous or
    the complete new document. A failed write removes its temporary file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            delete=False,
            dir=path.parent,
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        _fsync_directory(path.parent)
    finally:
        if temporary is not None:
            with contextlib.suppress(OSError):
                temporary.unlink()
    return path


@dataclass(frozen=True)
class AuditChainSpan:
    """PHI-safe span material committed to an audit-chain entry."""

    start: int
    end: int
    label: str
    text_hash: str

    def __post_init__(self) -> None:
        if type(self.start) is not int or self.start < 0:
            raise ValueError("audit chain span start must be a non-negative integer")
        if type(self.end) is not int or self.end < self.start:
            raise ValueError("audit chain span end must be at or after start")
        if not isinstance(self.label, str) or self.label not in CANONICAL_LABELS:
            raise ValueError("audit chain span label must be canonical")
        _require_sha256_hash(self.text_hash, "audit chain span text_hash")

    @classmethod
    def from_audit_span(cls, span: AuditSpan) -> "AuditChainSpan":
        """Reduce an audit span to canonical label, offsets, and text hash."""
        return cls(
            start=span.start,
            end=span.end,
            label=normalize_label(span.canonical_label or span.label),
            text_hash=span.text_hash,
        )

    def to_dict(self) -> dict[str, int | str]:
        """Return the JSON-compatible safe span payload."""
        return {
            "start": self.start,
            "end": self.end,
            "label": self.label,
            "text_hash": self.text_hash,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AuditChainSpan":
        """Load a safe span while rejecting fields that could hide raw PHI."""
        _reject_unknown_fields(data, _SPAN_FIELDS, "audit chain span")
        return cls(
            start=data.get("start"),  # type: ignore[arg-type]
            end=data.get("end"),  # type: ignore[arg-type]
            label=data.get("label"),  # type: ignore[arg-type]
            text_hash=data.get("text_hash"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class AuditChainEntry:
    """One de-identification run committed to the preceding entry hash."""

    sequence: int
    previous_hash: str
    report_hash: str
    input_hash: str
    deidentified_text_hash: str
    spans: tuple[AuditChainSpan, ...]
    entry_hash: str

    kind = "report"

    def __post_init__(self) -> None:
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("audit chain sequence must be a non-negative integer")
        _require_sha256_hash(self.previous_hash, "audit chain previous_hash")
        _require_sha256_hash(self.report_hash, "audit chain report_hash")
        _require_sha256_hash(self.input_hash, "audit chain input_hash")
        _require_sha256_hash(
            self.deidentified_text_hash,
            "audit chain deidentified_text_hash",
        )
        _require_sha256_hash(self.entry_hash, "audit chain entry_hash")
        if not all(isinstance(span, AuditChainSpan) for span in self.spans):
            raise TypeError("audit chain spans must contain AuditChainSpan values")

    def _hash_payload(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "previous_hash": self.previous_hash,
            "report_hash": self.report_hash,
            "input_hash": self.input_hash,
            "deidentified_text_hash": self.deidentified_text_hash,
            "spans": [span.to_dict() for span in self.spans],
        }

    def compute_hash(self) -> str:
        """Return the deterministic hash this entry should carry."""
        return stable_hash(self._hash_payload())

    def matches_report(self, report: AuditReport) -> bool:
        """Return whether this entry commits to the supplied audit report."""
        try:
            expected = _entry_from_report(
                report,
                sequence=self.sequence,
                previous_hash=self.previous_hash,
            )
        except (TypeError, ValueError):
            return False
        return self._hash_payload() == expected._hash_payload()

    def to_dict(self) -> dict[str, Any]:
        """Return the complete JSON-compatible entry payload."""
        return {**self._hash_payload(), "entry_hash": self.entry_hash}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AuditChainEntry":
        """Load an entry while rejecting uncommitted or PHI-bearing fields."""
        _reject_unknown_fields(data, _ENTRY_FIELDS, "audit chain entry")
        spans = data.get("spans")
        if not isinstance(spans, Sequence) or isinstance(spans, (str, bytes)):
            raise TypeError("audit chain entry spans must be a list")
        loaded_spans: list[AuditChainSpan] = []
        for span in spans:
            if not isinstance(span, Mapping):
                raise TypeError("audit chain spans must contain objects")
            loaded_spans.append(AuditChainSpan.from_dict(span))
        return cls(
            sequence=data.get("sequence"),  # type: ignore[arg-type]
            previous_hash=data.get("previous_hash"),  # type: ignore[arg-type]
            report_hash=data.get("report_hash"),  # type: ignore[arg-type]
            input_hash=data.get("input_hash"),  # type: ignore[arg-type]
            deidentified_text_hash=data.get(  # type: ignore[arg-type]
                "deidentified_text_hash"
            ),
            spans=tuple(loaded_spans),
            entry_hash=data.get("entry_hash"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class AuditEventEntry:
    """One value-free audit event committed to the preceding entry hash.

    Attributes:
        sequence: Position of the entry in the chain.
        previous_hash: Entry hash this entry links to.
        event_type: Registered dotted event type, for example
            ``"dsar.export"``.
        payload: Read-only, allowlisted payload of digests, counts, flags,
            scores, timestamps, codes and labels.
        entry_hash: Hash of the sequence, link, kind, event type and payload.
    """

    sequence: int
    previous_hash: str
    event_type: str
    payload: Mapping[str, Any]
    entry_hash: str

    kind = EVENT_ENTRY_KIND

    def __post_init__(self) -> None:
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("audit chain sequence must be a non-negative integer")
        _require_sha256_hash(self.previous_hash, "audit chain previous_hash")
        _require_sha256_hash(self.entry_hash, "audit chain entry_hash")
        if not isinstance(self.payload, Mapping):
            raise TypeError("audit event payload must be a mapping")

    @property
    def record_hash(self) -> str:
        """Alias of :attr:`entry_hash` for code written against 4.x records."""
        return self.entry_hash

    def _hash_payload(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "previous_hash": self.previous_hash,
            "kind": EVENT_ENTRY_KIND,
            "event_type": self.event_type,
            "payload": thaw_audit_payload(self.payload),
        }

    def compute_hash(self) -> str:
        """Return the deterministic hash this entry should carry."""
        return stable_hash(self._hash_payload())

    def matches_report(self, report: AuditReport) -> bool:
        """Return ``False``: an event entry never commits to an audit report."""
        del report
        return False

    def to_dict(self) -> dict[str, Any]:
        """Return the complete JSON-compatible entry payload."""
        return {**self._hash_payload(), "entry_hash": self.entry_hash}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AuditEventEntry":
        """Load an event entry and check its payload for value-free kinds.

        Event types registered in this process are checked against their
        allowlist; other event types are checked for value-free kinds only.
        """
        _reject_unknown_fields(data, _EVENT_ENTRY_FIELDS, "audit chain event entry")
        if data.get("kind") != EVENT_ENTRY_KIND:
            raise ValueError("audit chain event entry kind is not supported")
        payload = data.get("payload")
        if not isinstance(payload, Mapping):
            raise TypeError("audit chain event payload must be an object")
        normalized = validate_audit_event(
            data.get("event_type"),  # type: ignore[arg-type]
            payload,
            require_registered=False,
        )
        return cls(
            sequence=data.get("sequence"),  # type: ignore[arg-type]
            previous_hash=data.get("previous_hash"),  # type: ignore[arg-type]
            event_type=data.get("event_type"),  # type: ignore[arg-type]
            payload=normalized,
            entry_hash=data.get("entry_hash"),  # type: ignore[arg-type]
        )


AuditChainItem = AuditChainEntry | AuditEventEntry
"""A de-identification report entry or an audit event entry."""


def _entry_from_dict(data: Mapping[str, Any]) -> AuditChainItem:
    if "kind" in data:
        return AuditEventEntry.from_dict(data)
    return AuditChainEntry.from_dict(data)


@dataclass(frozen=True)
class ChainVerificationResult:
    """Detailed result of an offline audit-chain verification.

    Attributes:
        valid: Whether the chain verified.
        checked_entries: Number of entries checked before the result.
        reason: Human-readable, value-free description.
        entry_index: Position of the failing entry when one is identifiable.
        code: Stable value-free reason code from
            :data:`CHAIN_VERIFICATION_CODES`.
        sequence: Chain sequence number at which verification failed, when
            one is identifiable. For a deleted entry it is the sequence of the
            first missing entry.
    """

    valid: bool
    checked_entries: int
    reason: str
    entry_index: int | None = None
    code: str | None = None
    sequence: int | None = None

    def __post_init__(self) -> None:
        code = self.code
        if code is None:
            code = "valid" if self.valid else "chain_invalid"
        if code not in CHAIN_VERIFICATION_CODES or (code == "valid") != self.valid:
            raise ValueError("audit chain verification code is not supported")
        object.__setattr__(self, "code", code)

    def __bool__(self) -> bool:
        return self.valid

    @property
    def is_valid(self) -> bool:
        """Compatibility alias for callers that prefer an ``is_valid`` field."""
        return self.valid

    @property
    def error(self) -> str | None:
        """Return the failure reason, or ``None`` for a valid chain."""
        return None if self.valid else self.reason


def _entry_from_report(
    report: AuditReport,
    *,
    sequence: int,
    previous_hash: str,
) -> AuditChainEntry:
    if not isinstance(report, AuditReport):
        raise TypeError("audit chain entries require an AuditReport")
    if not report.repro_hash_matches():
        raise ValueError("cannot append an audit report with an invalid repro_hash")

    safe_spans = tuple(
        sorted(
            (AuditChainSpan.from_audit_span(span) for span in report.spans),
            key=lambda span: (
                span.start,
                span.end,
                span.label,
                span.text_hash,
            ),
        )
    )
    material = {
        "sequence": sequence,
        "previous_hash": _require_sha256_hash(
            previous_hash, "audit chain previous_hash"
        ),
        "report_hash": _require_sha256_hash(
            report.repro_hash, "audit chain report_hash"
        ),
        "input_hash": _require_sha256_hash(report.input_hash, "audit chain input_hash"),
        "deidentified_text_hash": _require_sha256_hash(
            report.deidentified_text_hash,
            "audit chain deidentified_text_hash",
        ),
        "spans": [span.to_dict() for span in safe_spans],
    }
    return AuditChainEntry(
        sequence=sequence,
        previous_hash=previous_hash,
        report_hash=report.repro_hash,
        input_hash=report.input_hash,
        deidentified_text_hash=report.deidentified_text_hash,
        spans=safe_spans,
        entry_hash=stable_hash(material),
    )


class AuditChain:
    """Append-only sequence of PHI-safe report entries and audit events.

    Args:
        entries: Retained report and event entries in sequence order.
        declared_entry_count: Retained entry count recorded with the chain.
        declared_head_hash: Retained head hash recorded with the chain.
        base_sequence: Sequence number of the first retained entry. It is
            ``0`` for an unpruned chain and the number of pruned entries after
            policy-approved pruning.
        base_hash: Entry hash of the last pruned entry, which the first
            retained entry links to. It is :data:`GENESIS_HASH` when nothing
            was pruned.
    """

    GENESIS_HASH = GENESIS_HASH

    def __init__(
        self,
        entries: Sequence[AuditChainItem] | None = None,
        *,
        declared_entry_count: int | None = None,
        declared_head_hash: str | None = None,
        base_sequence: int = 0,
        base_hash: str | None = None,
    ) -> None:
        if type(base_sequence) is not int or base_sequence < 0:
            raise ValueError("audit chain base_sequence must be a non-negative integer")
        resolved_base = self.GENESIS_HASH if base_hash is None else base_hash
        _require_sha256_hash(resolved_base, "audit chain base_hash")
        if (base_sequence == 0) != (resolved_base == self.GENESIS_HASH):
            raise ValueError("audit chain base_hash does not match base_sequence")
        self._base_sequence = base_sequence
        self._base_hash = resolved_base
        self._entries: list[AuditChainItem] = list(entries or ())
        self._event_format = any(
            isinstance(entry, AuditEventEntry) for entry in self._entries
        )
        self._declared_entry_count = (
            len(self._entries) if declared_entry_count is None else declared_entry_count
        )
        current_head = self._entries[-1].entry_hash if self._entries else resolved_base
        self._declared_head_hash = (
            current_head if declared_head_hash is None else declared_head_hash
        )

    @property
    def entries(self) -> tuple[AuditChainItem, ...]:
        """Return the entries in insertion order as an immutable tuple."""
        return tuple(self._entries)

    @property
    def report_entries(self) -> tuple[AuditChainEntry, ...]:
        """Return the de-identification report entries in sequence order."""
        return tuple(
            entry for entry in self._entries if isinstance(entry, AuditChainEntry)
        )

    @property
    def event_entries(self) -> tuple[AuditEventEntry, ...]:
        """Return the audit event entries in sequence order."""
        return tuple(
            entry for entry in self._entries if isinstance(entry, AuditEventEntry)
        )

    @property
    def version(self) -> int:
        """Return the envelope version :meth:`to_dict` writes."""
        if self._event_format:
            return EVENT_CHAIN_VERSION
        return PRUNED_CHAIN_VERSION if self.is_pruned else CHAIN_VERSION

    @property
    def head_hash(self) -> str:
        """Return the retained head hash that anchors the serialized chain."""
        return self._declared_head_hash

    @property
    def base_sequence(self) -> int:
        """Return the sequence number of the first retained entry."""
        return self._base_sequence

    @property
    def base_hash(self) -> str:
        """Return the hash the first retained entry links to."""
        return self._base_hash

    @property
    def next_sequence(self) -> int:
        """Return the sequence number the next appended entry will receive."""
        return self._base_sequence + len(self._entries)

    @property
    def is_pruned(self) -> bool:
        """Return whether a policy-approved prefix has been removed."""
        return self._base_sequence > 0

    def entry_at(self, sequence: int) -> AuditChainItem | None:
        """Return the retained entry at ``sequence``, or ``None`` if absent."""
        if type(sequence) is not int:
            return None
        offset = sequence - self._base_sequence
        if not 0 <= offset < len(self._entries):
            return None
        return self._entries[offset]

    def _require_valid_for_append(self) -> str:
        current = self.verify()
        if not current.valid:
            raise ValueError(
                f"cannot append to an invalid audit chain: {current.reason}"
            )
        return self._entries[-1].entry_hash if self._entries else self._base_hash

    def _commit(self, entry: AuditChainItem) -> None:
        self._entries.append(entry)
        self._declared_entry_count = len(self._entries)
        self._declared_head_hash = entry.entry_hash

    def append(self, report: AuditReport) -> AuditChainEntry:
        """Verify and append one audit report without retaining raw PHI fields."""
        previous_hash = self._require_valid_for_append()
        entry = _entry_from_report(
            report,
            sequence=self.next_sequence,
            previous_hash=previous_hash,
        )
        self._commit(entry)
        return entry

    append_report = append

    def append_event(
        self,
        event_type: str,
        payload: Mapping[str, Any],
    ) -> AuditEventEntry:
        """Check and append one value-free audit event.

        The payload is checked against the allowlist registered for
        ``event_type`` before anything is hashed. The first event promotes the
        chain envelope to version 3; existing entry hashes do not change.

        Args:
            event_type: Registered dotted event type, for example
                ``"dsar.export"``.
            payload: Event payload holding only allowlisted, value-free
                fields.

        Returns:
            The appended event entry.

        Raises:
            AuditEventError: If the event type is not registered or the
                payload holds an unlisted field or a value that is not
                value-free. Nothing is appended.
            ValueError: If the chain itself does not verify.
        """
        normalized = validate_audit_event(event_type, payload)
        previous_hash = self._require_valid_for_append()
        sequence = self.next_sequence
        entry_hash = stable_hash(
            {
                "sequence": sequence,
                "previous_hash": previous_hash,
                "kind": EVENT_ENTRY_KIND,
                "event_type": event_type,
                "payload": thaw_audit_payload(normalized),
            }
        )
        entry = AuditEventEntry(
            sequence=sequence,
            previous_hash=previous_hash,
            event_type=event_type,
            payload=normalized,
            entry_hash=entry_hash,
        )
        self._commit(entry)
        self._event_format = True
        return entry

    def prune_through(self, last_sequence: int) -> tuple[AuditChainItem, ...]:
        """Remove retained entries up to and including ``last_sequence``.

        The chain keeps the last removed entry hash as its new base so the
        remaining entries still verify. Callers that need continuity evidence
        should record a tombstone first, for example through
        :meth:`openmed.core.audit_continuity.AuditContinuityStore.prune_through`.

        Args:
            last_sequence: Highest retained sequence number to remove.

        Returns:
            The removed entries, in sequence order.

        Raises:
            ValueError: If the chain is invalid or ``last_sequence`` is not a
                retained sequence number.
        """
        current = self.verify()
        if not current.valid:
            raise ValueError(f"cannot prune an invalid audit chain: {current.reason}")
        if (
            type(last_sequence) is not int
            or not self._base_sequence <= last_sequence < self.next_sequence
        ):
            raise ValueError("prune sequence must name a retained audit chain entry")
        cut = last_sequence - self._base_sequence + 1
        removed = tuple(self._entries[:cut])
        self._entries = self._entries[cut:]
        self._base_sequence = last_sequence + 1
        self._base_hash = removed[-1].entry_hash
        self._declared_entry_count = len(self._entries)
        return removed

    def verify(self) -> ChainVerificationResult:
        """Verify count, order, links, entry hashes, and retained head offline.

        A failing result names the sequence number at which verification
        failed when one is identifiable, for report and event entries alike.
        """
        actual_count = len(self._entries)
        sequences = [entry.sequence for entry in self._entries]
        expected_sequences = list(
            range(self._base_sequence, self._base_sequence + actual_count)
        )
        deviation = next(
            (
                index
                for index, (found, expected) in enumerate(
                    zip(sequences, expected_sequences, strict=True)
                )
                if found != expected
            ),
            None,
        )
        if actual_count != self._declared_entry_count:
            first_missing = self._base_sequence + (
                deviation
                if deviation is not None
                else min(actual_count, self._declared_entry_count)
            )
            if actual_count > self._declared_entry_count:
                return ChainVerificationResult(
                    False,
                    0,
                    "insertion detected: chain contains more entries than declared",
                    code="entry_count_excess",
                    sequence=first_missing,
                )
            return ChainVerificationResult(
                False,
                0,
                "deletion detected: chain contains fewer entries than declared",
                code="entry_count_deficit",
                sequence=first_missing,
            )

        if deviation is not None:
            if sorted(sequences) == expected_sequences:
                reason = "reordering detected: entry sequence is out of order"
                code = "sequence_reordered"
            else:
                reason = (
                    "insertion or deletion detected: entry sequence is not contiguous"
                )
                code = "sequence_gap"
            return ChainVerificationResult(
                False,
                0,
                reason,
                code=code,
                sequence=self._base_sequence + deviation,
            )

        previous_hash = self._base_hash
        for index, entry in enumerate(self._entries):
            if entry.previous_hash != previous_hash:
                return ChainVerificationResult(
                    False,
                    index,
                    f"reordering or mutation detected: broken link at entry {index}",
                    index,
                    code="broken_link",
                    sequence=entry.sequence,
                )
            if entry.entry_hash != entry.compute_hash():
                return ChainVerificationResult(
                    False,
                    index,
                    f"mutation detected: hash mismatch at entry {index}",
                    index,
                    code="entry_hash_mismatch",
                    sequence=entry.sequence,
                )
            previous_hash = entry.entry_hash

        if self._declared_head_hash != previous_hash:
            return ChainVerificationResult(
                False,
                actual_count,
                "deletion or mutation detected: retained head hash does not match",
                code="head_mismatch",
                sequence=self._base_sequence + actual_count,
            )
        return ChainVerificationResult(
            True,
            actual_count,
            "chain is valid",
        )

    def contains_report(self, report: AuditReport) -> bool:
        """Return whether a valid chain contains the supplied audit report."""
        return bool(self.verify()) and any(
            entry.matches_report(report) for entry in self._entries
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the versioned chain envelope and retained head anchor.

        Unpruned report-only chains keep the version 1 layout. Pruned
        report-only chains use version 2, which adds ``base_sequence`` and
        ``base_hash``. A chain that holds or has held an audit event uses
        version 3, which adds event entries and keeps the two base fields when
        the chain is pruned.
        """
        payload: dict[str, Any] = {
            "format": CHAIN_FORMAT,
            "version": self.version,
            "genesis_hash": self.GENESIS_HASH,
            "entry_count": self._declared_entry_count,
            "head_hash": self._declared_head_hash,
            "entries": [entry.to_dict() for entry in self._entries],
        }
        if self.is_pruned:
            payload["base_sequence"] = self._base_sequence
            payload["base_hash"] = self._base_hash
        return payload

    def to_json(self) -> str:
        """Serialize the chain deterministically."""
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AuditChain":
        """Load a versioned audit chain from a mapping.

        Versions 1 and 2 hold report entries only. Version 3 also holds audit
        event entries and carries ``base_sequence`` and ``base_hash`` when the
        chain is pruned.
        """
        version = data.get("version")
        event_format = type(version) is int and version == EVENT_CHAIN_VERSION
        pruned = type(version) is int and (
            version == PRUNED_CHAIN_VERSION
            or (event_format and ("base_sequence" in data or "base_hash" in data))
        )
        _reject_unknown_fields(
            data,
            _PRUNED_CHAIN_FIELDS if pruned else _CHAIN_FIELDS,
            "audit chain",
        )
        if data.get("format") != CHAIN_FORMAT:
            raise ValueError(f"audit chain format must be {CHAIN_FORMAT!r}")
        if type(version) is not int or version not in SUPPORTED_CHAIN_VERSIONS:
            raise ValueError("unsupported audit chain version")
        base_sequence: Any = 0
        base_hash = GENESIS_HASH
        if pruned:
            base_sequence = data.get("base_sequence")
            if type(base_sequence) is not int or base_sequence < 1:
                raise ValueError("audit chain base_sequence must be a positive integer")
            base_hash = _require_sha256_hash(
                data.get("base_hash"), "audit chain base_hash"
            )
        if data.get("genesis_hash") != GENESIS_HASH:
            raise ValueError("audit chain genesis_hash does not match this format")
        declared_count = data.get("entry_count")
        if type(declared_count) is not int or declared_count < 0:
            raise ValueError("audit chain entry_count must be a non-negative integer")
        declared_head = _require_sha256_hash(
            data.get("head_hash"), "audit chain head_hash"
        )
        entries = data.get("entries")
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
            raise TypeError("audit chain entries must be a list")
        loaded_entries: list[AuditChainItem] = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise TypeError("audit chain entries must contain objects")
            if "kind" in entry and not event_format:
                raise ValueError(
                    f"audit chain event entries require version {EVENT_CHAIN_VERSION}"
                )
            loaded_entries.append(_entry_from_dict(entry))
        chain = cls(
            loaded_entries,
            declared_entry_count=declared_count,
            declared_head_hash=declared_head,
            base_sequence=base_sequence,
            base_hash=base_hash,
        )
        chain._event_format = chain._event_format or event_format
        return chain

    @classmethod
    def from_json(cls, data: str | bytes) -> "AuditChain":
        """Load an audit chain from JSON."""
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON for AuditChain: {exc}") from exc
        if not isinstance(parsed, Mapping):
            raise ValueError("AuditChain JSON must contain an object")
        return cls.from_dict(parsed)

    @classmethod
    def load(cls, path: str | Path) -> "AuditChain":
        """Load a UTF-8 audit-chain document from disk."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def write(self, path: str | Path) -> Path:
        """Atomically and durably persist the complete chain document."""
        return _atomic_write_text(Path(path), self.to_json() + "\n")


def verify_chain(chain: AuditChain | Mapping[str, Any]) -> ChainVerificationResult:
    """Verify an audit chain supplied as an object or decoded JSON mapping."""
    if not isinstance(chain, AuditChain):
        chain = AuditChain.from_dict(chain)
    return chain.verify()


def append_to_chain_file(path: str | Path, report: AuditReport) -> AuditChainEntry:
    """Append one report to a new or existing chain file and persist atomically."""
    destination = Path(path)
    chain = AuditChain.load(destination) if destination.exists() else AuditChain()
    entry = chain.append(report)
    chain.write(destination)
    return entry


def append_event_to_chain_file(
    path: str | Path,
    event_type: str,
    payload: Mapping[str, Any],
) -> AuditEventEntry:
    """Append one value-free event to a new or existing chain file atomically.

    Args:
        path: Chain document to create or extend.
        event_type: Registered dotted event type.
        payload: Allowlisted, value-free event payload.

    Returns:
        The appended event entry.

    Raises:
        AuditEventError: If the event is not registered or not value-free.
        ValueError: If the existing chain does not verify.
    """
    destination = Path(path)
    chain = AuditChain.load(destination) if destination.exists() else AuditChain()
    entry = chain.append_event(event_type, payload)
    chain.write(destination)
    return entry


__all__ = [
    "AuditChain",
    "AuditChainEntry",
    "AuditChainItem",
    "AuditChainSpan",
    "AuditEventEntry",
    "CHAIN_FORMAT",
    "CHAIN_VERIFICATION_CODES",
    "CHAIN_VERSION",
    "ChainVerificationResult",
    "EVENT_CHAIN_VERSION",
    "EVENT_ENTRY_KIND",
    "GENESIS_HASH",
    "PRUNED_CHAIN_VERSION",
    "SUPPORTED_CHAIN_VERSIONS",
    "append_event_to_chain_file",
    "append_to_chain_file",
    "verify_chain",
]
