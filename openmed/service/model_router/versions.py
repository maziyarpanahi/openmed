"""Promote and roll back route-table versions through a content-hashed pointer.

Editing a route table used to change routing in place, with no way back.
:class:`RouteTableStore` keeps every staged table as an immutable,
content-addressed version and routes through one active pointer.

* :meth:`RouteTableStore.stage` validates a table document and stores its
  canonical JSON under ``versions/<sha256>.json``. The version digest is the
  SHA-256 of exactly those bytes, so ``sha256sum`` on the file reproduces it.
* :meth:`RouteTableStore.promote` activates a stored version by digest.
* :meth:`RouteTableStore.rollback` reactivates the last known good version.

The pointer (``pointer.json``) holds the ``active``, ``previous`` and
``last_known_good`` digests and a transition ``sequence``:

* ``previous`` is the version that was active before the latest transition;
  after a rollback it is the version that was rolled back from.
* ``last_known_good`` is the newest version that was active and was not rolled
  back from. A promote treats the version it replaces as known good; a
  rollback makes its target the known good version.

A rollback goes to ``last_known_good`` and refuses when that is missing or
already active, so rolling back twice never returns to a version that was
rolled back from.

Every transition re-reads the target version, checks its bytes against its
digest and validates it as a :class:`~openmed.service.model_router.routes.RouteTable`
before anything changes; a version that fails is never activated and the
pointer is left as it was. The pointer is replaced atomically (a same-directory
temporary file and ``os.replace``) and the in-process active snapshot is swapped
as one reference, so a reader sees either the old or the new version, never a
mix. Each transition is appended to the audit sink, when one is set, before the
pointer moves; if the sink refuses, the transition does not happen.

Errors and audit records carry reason codes, digests and sequence numbers only;
they never carry table contents, endpoints, credential paths or store paths.
The store expects one writer process at a time; readers may be many.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Optional

from openmed.core.errors import ConfigurationError
from openmed.service.model_router.providers import ModelProviderError
from openmed.service.model_router.routes import ModelRouteError, RouteTable

if TYPE_CHECKING:  # pragma: no cover - typing only
    from openmed.compliance.audit_chain import AuditSink

ROUTE_VERSION_REASON_CODES: Final = frozenset(
    {
        "already_active",
        "audit_unavailable",
        "invalid_digest",
        "invalid_document",
        "invalid_pointer",
        "invalid_route_table",
        "no_rollback_target",
        "store_unavailable",
        "version_digest_mismatch",
        "version_not_found",
    }
)
"""Reason codes a :class:`RouteVersionError` can carry."""

TRANSITION_EVENT_TYPE: Final = "openmed.service.model_router.route_table_transition"
"""Audit event type of every :class:`RouteTableTransition`."""

POINTER_FORMAT: Final = "openmed.model_router.route_pointer"
POINTER_VERSION: Final = 1

_DIGEST_RE: Final = re.compile(r"^(?:sha256:)?([0-9a-f]{64})$")
_POINTER_RE: Final = re.compile(r"^(?:/[A-Za-z0-9_.~-]*)*$")
_POINTER_FIELDS: Final = frozenset(
    {"format", "version", "active", "previous", "last_known_good", "sequence"}
)
_VERSIONS_DIR: Final = "versions"
_POINTER_FILE: Final = "pointer.json"


class RouteVersionError(ConfigurationError):
    """Raised when a route-table version operation is refused.

    The message and details carry only a controlled reason code and, for a
    table that fails validation, the table's own reason code and the JSON
    pointer of the offending field. Digests are not attached; table contents,
    endpoints and paths never are.

    Args:
        reason_code: One of :data:`ROUTE_VERSION_REASON_CODES`; any other value
            is reported as ``store_unavailable``.
        table_reason_code: Reason code from the route-table or provider
            validator when ``reason_code`` is ``invalid_route_table``.
        table_pointer: JSON pointer of the refused table field, for example
            ``/providers/1/egress_class``; dropped unless it holds plain keys
            and indices only.
    """

    def __init__(
        self,
        reason_code: str,
        *,
        table_reason_code: Optional[str] = None,
        table_pointer: Optional[str] = None,
    ) -> None:
        safe_reason = (
            reason_code
            if reason_code in ROUTE_VERSION_REASON_CODES
            else "store_unavailable"
        )
        safe_pointer = (
            table_pointer
            if isinstance(table_pointer, str) and _POINTER_RE.fullmatch(table_pointer)
            else None
        )
        details: dict[str, str] = {"reason_code": safe_reason}
        if table_reason_code is not None:
            details["table_reason_code"] = table_reason_code
        if safe_pointer is not None:
            details["table_pointer"] = safe_pointer
        super().__init__(f"Route-table version refused: {safe_reason}", details=details)
        self.reason_code = safe_reason
        self.table_reason_code = table_reason_code
        self.table_pointer = safe_pointer

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _rebuild_error,
            (type(self), self.reason_code, self.table_reason_code, self.table_pointer),
        )


def _rebuild_error(
    cls: type[RouteVersionError],
    reason_code: str,
    table_reason_code: Optional[str],
    table_pointer: Optional[str] = None,
) -> RouteVersionError:
    return cls(
        reason_code, table_reason_code=table_reason_code, table_pointer=table_pointer
    )


def canonical_table_bytes(document: Mapping[str, Any]) -> bytes:
    """Return the canonical JSON bytes a route-table document is stored as.

    Keys are sorted, separators are compact, non-ASCII is escaped and lists
    keep their order, so route priority is preserved.

    Args:
        document: Route-table document in its JSON object form.

    Returns:
        UTF-8 encoded canonical JSON.

    Raises:
        RouteVersionError: With ``invalid_document`` when the document is not
            a JSON object of JSON values.
    """

    if not isinstance(document, Mapping):
        raise RouteVersionError("invalid_document")
    try:
        text = json.dumps(
            document,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        raise RouteVersionError("invalid_document") from None
    return text.encode("utf-8")


def version_digest(document: Mapping[str, Any]) -> str:
    """Return the content address of a route-table document.

    Args:
        document: Route-table document in its JSON object form.

    Returns:
        ``sha256:`` followed by the hex SHA-256 of :func:`canonical_table_bytes`.
    """

    return "sha256:" + hashlib.sha256(canonical_table_bytes(document)).hexdigest()


@dataclass(frozen=True)
class RouteTableVersion:
    """One stored, validated route-table version.

    Attributes:
        digest: Content address of the stored document.
        table: The validated table. Its own :attr:`RouteTable.digest` is the
            digest route decisions carry.
    """

    digest: str
    table: RouteTable

    @property
    def table_digest(self) -> str:
        """Return the digest route decisions made by this version carry."""

        return self.table.digest


@dataclass(frozen=True)
class RoutePointer:
    """The active pointer of a :class:`RouteTableStore`.

    Attributes:
        active: Digest of the active version, or ``None`` before the first
            promote.
        previous: Digest that was active before the latest transition.
        last_known_good: Newest digest that was active and not rolled back
            from; the rollback target.
        sequence: Number of transitions applied so far.
    """

    active: Optional[str] = None
    previous: Optional[str] = None
    last_known_good: Optional[str] = None
    sequence: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the pointer document written to ``pointer.json``."""

        return {
            "format": POINTER_FORMAT,
            "version": POINTER_VERSION,
            "active": self.active,
            "previous": self.previous,
            "last_known_good": self.last_known_good,
            "sequence": self.sequence,
        }

    @classmethod
    def from_dict(cls, value: Any) -> "RoutePointer":
        """Load a pointer document.

        Args:
            value: Parsed ``pointer.json`` content.

        Returns:
            The pointer.

        Raises:
            RouteVersionError: With ``invalid_pointer`` for any malformed
                document.
        """

        if (
            not isinstance(value, Mapping)
            or set(value) != _POINTER_FIELDS
            or value.get("format") != POINTER_FORMAT
            or value.get("version") != POINTER_VERSION
        ):
            raise RouteVersionError("invalid_pointer")
        sequence = value["sequence"]
        if type(sequence) is not int or sequence < 0:
            raise RouteVersionError("invalid_pointer")
        digests = []
        for name in ("active", "previous", "last_known_good"):
            item = value[name]
            if item is not None and (
                not isinstance(item, str) or _DIGEST_RE.fullmatch(item) is None
            ):
                raise RouteVersionError("invalid_pointer")
            digests.append(item)
        return cls(
            active=digests[0],
            previous=digests[1],
            last_known_good=digests[2],
            sequence=sequence,
        )


class RouteTransitionAction(str, Enum):
    """Kind of pointer transition."""

    PROMOTE = "promote"
    ROLLBACK = "rollback"


@dataclass(frozen=True)
class RouteTableTransition:
    """The value-free record of one applied pointer transition.

    Attributes:
        action: ``promote`` or ``rollback``.
        sequence: Pointer sequence after the transition.
        from_digest: Digest that was active before, or ``None``.
        to_digest: Digest that is active now.
        previous_digest: The pointer's new ``previous`` digest.
        last_known_good_digest: The pointer's new ``last_known_good`` digest.
        table_digest: :attr:`RouteTable.digest` of the now-active version.
    """

    action: RouteTransitionAction
    sequence: int
    from_digest: Optional[str]
    to_digest: str
    previous_digest: Optional[str]
    last_known_good_digest: Optional[str]
    table_digest: str

    def to_safe_dict(self) -> dict[str, Any]:
        """Return the transition as the JSON-ready audit payload."""

        return {
            "action": self.action.value,
            "sequence": self.sequence,
            "from_digest": self.from_digest,
            "to_digest": self.to_digest,
            "previous_digest": self.previous_digest,
            "last_known_good_digest": self.last_known_good_digest,
            "table_digest": self.table_digest,
        }


class RouteTableStore:
    """Content-addressed route-table versions behind one active pointer.

    Args:
        root: Store directory. ``versions/`` and ``pointer.json`` live in it;
            it is created on the first write.
        audit_sink: Optional append-only sink (for example
            :class:`~openmed.compliance.audit_chain.CoreAuditSink`) that
            receives each transition under :data:`TRANSITION_EVENT_TYPE`
            before the pointer moves.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        audit_sink: Optional["AuditSink"] = None,
    ) -> None:
        self._root = Path(root)
        self._versions = self._root / _VERSIONS_DIR
        self._pointer_path = self._root / _POINTER_FILE
        self._audit_sink = audit_sink
        self._lock = threading.RLock()
        self._active: Optional[RouteTableVersion] = None
        self._active_loaded = False

    def __repr__(self) -> str:
        return f"{type(self).__name__}(audit={self._audit_sink is not None})"

    def stage(self, document: Mapping[str, Any]) -> str:
        """Validate a table document and store it as an immutable version.

        Staging never changes the active pointer. Staging the same document
        twice returns the same digest and writes nothing the second time.

        Args:
            document: Route-table document in its JSON object form.

        Returns:
            The version digest, ``sha256:<hex>``.

        Raises:
            RouteVersionError: With ``invalid_document`` or
                ``invalid_route_table`` when the document is refused (nothing
                is stored), ``version_digest_mismatch`` when a stored file for
                the digest holds other bytes, or ``store_unavailable`` when
                the store cannot be written.
        """

        data = canonical_table_bytes(document)
        _validated_table(document)
        hexdigest = hashlib.sha256(data).hexdigest()
        path = self._versions / f"{hexdigest}.json"
        with self._lock:
            existing = _read_bytes(path)
            if existing is not None:
                if existing != data:
                    raise RouteVersionError("version_digest_mismatch")
                return "sha256:" + hexdigest
            try:
                self._versions.mkdir(parents=True, exist_ok=True)
                _write_atomic(path, data)
            except OSError:
                raise RouteVersionError("store_unavailable") from None
        return "sha256:" + hexdigest

    def digests(self) -> tuple[str, ...]:
        """Return the digests of every stored version, sorted."""

        try:
            names = sorted(entry.name for entry in self._versions.iterdir())
        except FileNotFoundError:
            return ()
        except OSError:
            raise RouteVersionError("store_unavailable") from None
        return tuple(
            "sha256:" + name[:-5]
            for name in names
            if name.endswith(".json") and _DIGEST_RE.fullmatch(name[:-5]) is not None
        )

    def get(self, digest: str) -> RouteTableVersion:
        """Load, verify and validate one stored version.

        Args:
            digest: ``sha256:<hex>`` or bare 64-character hex digest.

        Returns:
            The version.

        Raises:
            RouteVersionError: With ``invalid_digest``, ``version_not_found``,
                ``version_digest_mismatch`` when the stored bytes do not hash
                to the digest, or ``invalid_route_table`` when the stored
                table no longer validates.
        """

        hexdigest = _hex(digest)
        data = _read_bytes(self._versions / f"{hexdigest}.json")
        if data is None:
            raise RouteVersionError("version_not_found")
        if hashlib.sha256(data).hexdigest() != hexdigest:
            raise RouteVersionError("version_digest_mismatch")
        try:
            document = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise RouteVersionError("invalid_document") from None
        if not isinstance(document, Mapping):
            raise RouteVersionError("invalid_document")
        return RouteTableVersion(
            digest="sha256:" + hexdigest, table=_validated_table(document)
        )

    def pointer(self) -> RoutePointer:
        """Read the pointer from disk.

        Returns:
            The pointer; an empty pointer when nothing was promoted yet.

        Raises:
            RouteVersionError: With ``invalid_pointer`` for a malformed file.
        """

        data = _read_bytes(self._pointer_path)
        if data is None:
            return RoutePointer()
        try:
            value = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise RouteVersionError("invalid_pointer") from None
        return RoutePointer.from_dict(value)

    def active(self, *, refresh: bool = False) -> Optional[RouteTableVersion]:
        """Return the active version snapshot.

        The snapshot is cached in process and replaced as one reference by
        each transition, so concurrent readers see either the old or the new
        version. ``refresh=True`` re-reads the pointer and the version from
        disk, for example to pick up a transition made by another process.

        Args:
            refresh: Re-read the pointer and version from disk.

        Returns:
            The active version, or ``None`` before the first promote.

        Raises:
            RouteVersionError: When the pointer or the active version cannot
                be loaded; the routing caller should then deny.
        """

        if not refresh and self._active_loaded:
            return self._active
        with self._lock:
            pointer = self.pointer()
            snapshot = None if pointer.active is None else self.get(pointer.active)
            self._active = snapshot
            self._active_loaded = True
            return snapshot

    def promote(self, digest: str) -> RouteTableTransition:
        """Activate a stored version.

        Args:
            digest: Version digest from :meth:`stage`.

        Returns:
            The applied transition.

        Raises:
            RouteVersionError: With ``already_active`` when the version is
                active, the :meth:`get` reason codes when it is missing,
                altered or invalid, or ``audit_unavailable`` when the audit
                sink refuses. The pointer is unchanged on every refusal.
        """

        with self._lock:
            current = self.pointer()
            version = self.get(digest)
            if current.active == version.digest:
                raise RouteVersionError("already_active")
            known_good = (
                current.active
                if current.active is not None
                else current.last_known_good
            )
            pointer = RoutePointer(
                active=version.digest,
                previous=current.active,
                last_known_good=known_good,
                sequence=current.sequence + 1,
            )
            return self._apply(RouteTransitionAction.PROMOTE, current, pointer, version)

    def rollback(self) -> RouteTableTransition:
        """Reactivate the last known good version.

        Returns:
            The applied transition.

        Raises:
            RouteVersionError: With ``no_rollback_target`` when there is no
                last known good version or it is already active, the
                :meth:`get` reason codes when it is missing, altered or
                invalid, or ``audit_unavailable`` when the audit sink refuses.
                The pointer is unchanged on every refusal.
        """

        with self._lock:
            current = self.pointer()
            target = current.last_known_good
            if target is None or target == current.active:
                raise RouteVersionError("no_rollback_target")
            version = self.get(target)
            pointer = RoutePointer(
                active=version.digest,
                previous=current.active,
                last_known_good=version.digest,
                sequence=current.sequence + 1,
            )
            return self._apply(
                RouteTransitionAction.ROLLBACK, current, pointer, version
            )

    def _apply(
        self,
        action: RouteTransitionAction,
        current: RoutePointer,
        pointer: RoutePointer,
        version: RouteTableVersion,
    ) -> RouteTableTransition:
        transition = RouteTableTransition(
            action=action,
            sequence=pointer.sequence,
            from_digest=current.active,
            to_digest=version.digest,
            previous_digest=pointer.previous,
            last_known_good_digest=pointer.last_known_good,
            table_digest=version.table_digest,
        )
        if self._audit_sink is not None:
            try:
                self._audit_sink.append(
                    TRANSITION_EVENT_TYPE, transition.to_safe_dict()
                )
            except Exception:
                raise RouteVersionError("audit_unavailable") from None
        data = json.dumps(pointer.to_dict(), sort_keys=True, indent=2) + "\n"
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            _write_atomic(self._pointer_path, data.encode("utf-8"))
        except OSError:
            raise RouteVersionError("store_unavailable") from None
        self._active = version
        self._active_loaded = True
        return transition


def _validated_table(document: Mapping[str, Any]) -> RouteTable:
    try:
        return RouteTable.from_mapping(document)
    except (ModelRouteError, ModelProviderError) as error:
        raise RouteVersionError(
            "invalid_route_table",
            table_reason_code=error.reason_code,
            table_pointer=getattr(error, "pointer", None),
        ) from None


def _hex(digest: Any) -> str:
    if not isinstance(digest, str):
        raise RouteVersionError("invalid_digest")
    match = _DIGEST_RE.fullmatch(digest)
    if match is None:
        raise RouteVersionError("invalid_digest")
    return match.group(1)


def _read_bytes(path: Path) -> Optional[bytes]:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError:
        raise RouteVersionError("store_unavailable") from None


def _write_atomic(path: Path, data: bytes) -> None:
    """Replace ``path`` with ``data`` through a same-directory rename."""

    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    _fsync_directory(path.parent)


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":  # pragma: no cover - platform dependent
        return
    try:
        descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:  # pragma: no cover - filesystem dependent
        return
    try:
        os.fsync(descriptor)
    except OSError:  # pragma: no cover - filesystem dependent
        pass
    finally:
        os.close(descriptor)


__all__ = [
    "POINTER_FORMAT",
    "POINTER_VERSION",
    "ROUTE_VERSION_REASON_CODES",
    "TRANSITION_EVENT_TYPE",
    "RoutePointer",
    "RouteTableStore",
    "RouteTableTransition",
    "RouteTableVersion",
    "RouteTransitionAction",
    "RouteVersionError",
    "canonical_table_bytes",
    "version_digest",
]
