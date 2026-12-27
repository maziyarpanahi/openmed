"""Canonical value-free evidence references (platform contract item E1).

An :class:`EvidenceRef` points at one piece of evidence without carrying it.
It holds a controlled evidence type, a ``sha256:`` or keyed ``hmac-sha256:``
digest of the referenced content, and optionally a media type, the schema
identifier of the referenced document, an opaque locator id and, for located
kinds, coordinates inside the referenced artifact. It never holds the evidence
itself, a file-system path, a URL or a raw value.

Two kinds exist in schema version 1:

``digest``
    The whole artifact whose canonical bytes hash to ``digest``.
``text_span``
    The half-open ``[start, end)`` range of Unicode scalar offsets inside a
    text artifact. ``digest`` is the digest of the covered content, for example
    a span's keyed ``text_hash``. ``location`` has the same ``{"start", "end"}``
    shape as the ``text_span`` location of
    :class:`openmed.clinical.journey_contracts.EvidenceLocator`, so later kinds
    can reuse the other Journey locator coordinate shapes (``page_box``,
    ``table_cell`` and so on) additively.

The JSON Schema is ``openmed/core/schemas/json/evidence_ref.schema.json``
(``load_schema("evidence_ref")``). Validation errors carry a reason code and,
for known fields, the field name; they never echo an input value.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

from openmed.core.errors import LegacyRootedError
from openmed.core.portable_bundle import (
    MAX_SAFE_INTEGER,
    PortableBundleError,
    canonical_json_bytes,
)

EVIDENCE_REF_SCHEMA_NAME: Final = "evidence_ref"
EVIDENCE_REF_SCHEMA_VERSION: Final = 1
EVIDENCE_REF_KIND_DIGEST: Final = "digest"
EVIDENCE_REF_KIND_TEXT_SPAN: Final = "text_span"
EVIDENCE_REF_KINDS: Final = (EVIDENCE_REF_KIND_DIGEST, EVIDENCE_REF_KIND_TEXT_SPAN)
EVIDENCE_DIGEST_ALGORITHMS: Final = ("sha256", "hmac-sha256")

_DIGEST_RE: Final = re.compile(r"(?:sha256|hmac-sha256):[0-9a-f]{64}")
_TOKEN_RE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")
_SCHEMA_ID_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_MEDIA_TYPE_RE: Final = re.compile(
    r"(?=.{3,127}\Z)[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*"
)
# Same grammar as Journey opaque ids, so a locator can name a stored artifact.
_LOCATOR_RE: Final = re.compile(r"[a-z][a-z0-9_]{0,31}_[A-Za-z0-9_-]{16,128}")

_REQUIRED_FIELDS: Final = frozenset({"digest", "evidence_type", "kind"})
_OPTIONAL_FIELDS: Final = frozenset(
    {"evidence_schema", "location", "locator", "media_type"}
)
_KNOWN_FIELDS: Final = _REQUIRED_FIELDS | _OPTIONAL_FIELDS | {"schema_version"}
_TEXT_SPAN_FIELDS: Final = frozenset({"end", "start"})


class EvidenceRefError(ValueError, LegacyRootedError):
    """Value-free validation error for :class:`EvidenceRef` records.

    Attributes:
        reason_code: Stable machine-readable reason, such as
            ``digest_invalid`` or ``field_unknown``.
        field: Name of the offending known field, or ``None``.
    """

    def __init__(
        self,
        reason_code: str = "evidence_ref_invalid",
        field: str | None = None,
    ) -> None:
        self.reason_code = reason_code
        self.field = field
        super().__init__(reason_code if field is None else f"{field}: {reason_code}")


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    """One value-free reference to evidence by digest.

    Build instances with :meth:`for_digest`, :meth:`for_json`,
    :meth:`for_bytes` or :meth:`for_text_span` rather than positionally.

    Attributes:
        kind: ``digest`` or ``text_span``.
        evidence_type: Controlled token naming what the evidence is, for
            example ``round_manifest`` or ``text``.
        digest: ``sha256:<hex>`` or keyed ``hmac-sha256:<hex>`` digest of the
            referenced content.
        media_type: Optional IANA media type of the referenced bytes.
        evidence_schema: Optional controlled schema identifier of the
            referenced document, for example
            ``openmed.training.federated_status.v1``.
        locator: Optional opaque id of the artifact in a local store. It is
            never a path or a URL.
        location: Coordinates for located kinds; ``None`` for ``digest``.
        schema_version: Record schema version, always ``1``.
    """

    kind: str
    evidence_type: str
    digest: str
    media_type: str | None = None
    evidence_schema: str | None = None
    locator: str | None = None
    location: Mapping[str, int] | None = field(default=None, hash=False)
    schema_version: int = EVIDENCE_REF_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or (
            self.schema_version != EVIDENCE_REF_SCHEMA_VERSION
        ):
            raise EvidenceRefError("schema_version_unsupported", "schema_version")
        if self.kind not in EVIDENCE_REF_KINDS:
            raise EvidenceRefError("kind_unsupported", "kind")
        _require(_TOKEN_RE, self.evidence_type, "evidence_type", "token_invalid")
        _require(_DIGEST_RE, self.digest, "digest", "digest_invalid")
        if self.media_type is not None:
            _require(_MEDIA_TYPE_RE, self.media_type, "media_type", "media_invalid")
        if self.evidence_schema is not None:
            _require(
                _SCHEMA_ID_RE, self.evidence_schema, "evidence_schema", "schema_invalid"
            )
        if self.locator is not None:
            _require(_LOCATOR_RE, self.locator, "locator", "locator_invalid")
        object.__setattr__(self, "location", _normalize_location(self))

    @classmethod
    def for_digest(
        cls,
        evidence_type: str,
        digest: str,
        *,
        media_type: str | None = None,
        evidence_schema: str | None = None,
        locator: str | None = None,
    ) -> "EvidenceRef":
        """Reference a whole artifact by an existing digest.

        Args:
            evidence_type: Controlled token naming the evidence.
            digest: ``sha256:`` or ``hmac-sha256:`` digest of the artifact.
            media_type: Optional IANA media type.
            evidence_schema: Optional schema identifier of the artifact.
            locator: Optional opaque artifact id.

        Returns:
            A ``digest``-kind reference.
        """

        return cls(
            kind=EVIDENCE_REF_KIND_DIGEST,
            evidence_type=evidence_type,
            digest=digest,
            media_type=media_type,
            evidence_schema=evidence_schema,
            locator=locator,
        )

    @classmethod
    def for_bytes(
        cls,
        evidence_type: str,
        content: bytes,
        *,
        media_type: str | None = None,
        evidence_schema: str | None = None,
        locator: str | None = None,
    ) -> "EvidenceRef":
        """Reference a byte artifact by its SHA-256 digest.

        The bytes are hashed and dropped; they are never stored.
        """

        if not isinstance(content, (bytes, bytearray, memoryview)):
            raise EvidenceRefError("content_invalid", "content")
        return cls.for_digest(
            evidence_type,
            sha256_digest(bytes(content)),
            media_type=media_type,
            evidence_schema=evidence_schema,
            locator=locator,
        )

    @classmethod
    def for_json(
        cls,
        evidence_type: str,
        document: Any,
        *,
        evidence_schema: str | None = None,
        locator: str | None = None,
    ) -> "EvidenceRef":
        """Reference a JSON document by the digest of its canonical bytes.

        The digest is :func:`canonical_digest` of ``document`` (RFC 8785
        canonical JSON). The document itself is not stored.
        """

        return cls.for_digest(
            evidence_type,
            canonical_digest(document),
            media_type="application/json",
            evidence_schema=evidence_schema,
            locator=locator,
        )

    @classmethod
    def for_text_span(
        cls,
        digest: str,
        start: int,
        end: int,
        *,
        evidence_type: str = "text",
        locator: str | None = None,
    ) -> "EvidenceRef":
        """Reference a ``[start, end)`` range of Unicode scalar offsets.

        Args:
            digest: Digest of the covered content, typically a keyed
                ``hmac-sha256:`` text hash.
            start: Inclusive start offset.
            end: Exclusive end offset, greater than ``start``.
            evidence_type: Controlled token, ``text`` by default.
            locator: Optional opaque id of the source text artifact.

        Returns:
            A ``text_span``-kind reference.
        """

        return cls(
            kind=EVIDENCE_REF_KIND_TEXT_SPAN,
            evidence_type=evidence_type,
            digest=digest,
            locator=locator,
            location={"start": start, "end": end},
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON object; optional fields appear only when set."""

        payload: dict[str, Any] = {
            "digest": self.digest,
            "evidence_type": self.evidence_type,
            "kind": self.kind,
            "schema_version": self.schema_version,
        }
        if self.evidence_schema is not None:
            payload["evidence_schema"] = self.evidence_schema
        if self.location is not None:
            payload["location"] = dict(self.location)
        if self.locator is not None:
            payload["locator"] = self.locator
        if self.media_type is not None:
            payload["media_type"] = self.media_type
        return payload

    def to_json(self) -> str:
        """Return RFC 8785 canonical JSON text."""

        return canonical_json_bytes(self.to_dict()).decode("utf-8")

    @property
    def ref_digest(self) -> str:
        """SHA-256 digest of this reference's canonical JSON."""

        return canonical_digest(self.to_dict())

    def sort_key(self) -> tuple[str, str, str, str]:
        """Deterministic ordering key used by receipts and packets."""

        return (self.evidence_type, self.kind, self.digest, self.to_json())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EvidenceRef":
        """Parse one strict mapping.

        Raises:
            EvidenceRefError: The mapping has an unknown or missing field, or
                a field fails its grammar.
        """

        if not isinstance(payload, Mapping):
            raise EvidenceRefError("record_invalid")
        if any(not isinstance(key, str) or key not in _KNOWN_FIELDS for key in payload):
            raise EvidenceRefError("field_unknown")
        for name in sorted(_REQUIRED_FIELDS | {"schema_version"}):
            if name not in payload:
                raise EvidenceRefError("field_missing", name)
        for name in sorted(_OPTIONAL_FIELDS):
            # Optional members are omitted when unset, never ``null``: the
            # schema refuses ``null`` and a signed receipt must not verify
            # for a wire form its own schema rejects.
            if name in payload and payload[name] is None:
                raise EvidenceRefError("field_null", name)
        location = payload.get("location")
        if location is not None and not isinstance(location, Mapping):
            raise EvidenceRefError("location_invalid", "location")
        return cls(
            kind=payload["kind"],
            evidence_type=payload["evidence_type"],
            digest=payload["digest"],
            media_type=payload.get("media_type"),
            evidence_schema=payload.get("evidence_schema"),
            locator=payload.get("locator"),
            location=location,
            schema_version=payload["schema_version"],
        )

    @classmethod
    def from_json(cls, text: str | bytes) -> "EvidenceRef":
        """Parse strict JSON, rejecting duplicate keys and non-integer numbers."""

        return cls.from_dict(strict_json_object(text, error=EvidenceRefError))


def sha256_digest(content: bytes) -> str:
    """Return ``sha256:<hex>`` for ``content``."""

    return f"sha256:{hashlib.sha256(content).hexdigest()}"


def canonical_digest(document: Any) -> str:
    """Return ``sha256:<hex>`` of the RFC 8785 canonical JSON of ``document``.

    Raises:
        EvidenceRefError: ``document_not_canonical`` when the document holds a
            float, an unsafe integer, a non-string key or another value outside
            the canonical JSON subset.
    """

    return sha256_digest(_canonical_bytes(document, EvidenceRefError))


def strict_json_object(text: str | bytes, *, error: type[Exception]) -> dict[str, Any]:
    """Parse one JSON object, refusing duplicates, floats and constants.

    Args:
        text: JSON text or UTF-8 bytes.
        error: Value-free error class raised with ``record_invalid``.

    Returns:
        The parsed object.
    """

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def refuse(_value: str) -> Any:
        raise ValueError("number not allowed")

    try:
        if isinstance(text, (bytes, bytearray)):
            text = bytes(text).decode("utf-8")
        parsed = json.loads(
            text,
            object_pairs_hook=pairs,
            parse_float=refuse,
            parse_constant=refuse,
        )
    except (TypeError, ValueError, UnicodeDecodeError, RecursionError):
        raise error("record_invalid") from None
    if not isinstance(parsed, dict):
        raise error("record_invalid")
    return parsed


def _canonical_bytes(document: Any, error: type[Exception]) -> bytes:
    try:
        return canonical_json_bytes(document)
    except PortableBundleError:
        raise error("document_not_canonical") from None


def _require(pattern: re.Pattern[str], value: Any, name: str, code: str) -> None:
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise EvidenceRefError(code, name)


def _normalize_location(ref: EvidenceRef) -> Mapping[str, int] | None:
    location = ref.location
    if ref.kind == EVIDENCE_REF_KIND_DIGEST:
        if location is not None:
            raise EvidenceRefError("location_not_allowed", "location")
        return None
    if not isinstance(location, Mapping) or set(location) != _TEXT_SPAN_FIELDS:
        raise EvidenceRefError("location_invalid", "location")
    start, end = location["start"], location["end"]
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= MAX_SAFE_INTEGER
    ):
        raise EvidenceRefError("location_invalid", "location")
    return MappingProxyType({"end": end, "start": start})


__all__ = [
    "EVIDENCE_DIGEST_ALGORITHMS",
    "EVIDENCE_REF_KINDS",
    "EVIDENCE_REF_KIND_DIGEST",
    "EVIDENCE_REF_KIND_TEXT_SPAN",
    "EVIDENCE_REF_SCHEMA_NAME",
    "EVIDENCE_REF_SCHEMA_VERSION",
    "EvidenceRef",
    "EvidenceRefError",
    "canonical_digest",
    "sha256_digest",
    "strict_json_object",
]
