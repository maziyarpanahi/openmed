"""Canonical span record and schema-version helpers."""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import re
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

from openmed.core.errors import ConfigurationError, InputError, LegacyRootedError
from openmed.core.labels import CANONICAL_LABELS, policy_label_for

from .evidence_ref import EVIDENCE_REF_KIND_TEXT_SPAN, EvidenceRef

CURRENT_SCHEMA_VERSION = 2
#: Version of the 4.x span record, whose ``evidence`` was a JSON object. Only
#: :func:`read_span_v1` (and the ``openmed migrate`` span rule built on it)
#: accepts it.
SPAN_SCHEMA_VERSION_V1: Final = 1
SCHEMA_PACKAGE = "openmed.core.schemas.json"
PACKAGED_SCHEMA_ROOT = "openmed"
PACKAGED_SCHEMA_SUFFIX = ".schema.json"
SCHEMA_NAMES = (
    "span",
    "action",
    "audit",
    "audit_report",
    "attestation",
    "entity",
    "relation",
    "code",
    "provenance",
    "service_job_record",
    "service_webhook_payload",
    "service_error_envelope",
    "settings",
    "error_code_registry",
    "evidence_ref",
    "policy_receipt",
    "model_route_table",
)
_SCHEMA_ALIASES: dict[str, str] = {
    # ``audit`` stays the bundled name; ``audit_event`` is the unambiguous
    # name for the per-span OpenMedAuditEvent document.
    "audit_event": "audit",
}
# Schemas published outside ``SCHEMA_PACKAGE`` keep their documented location:
# logical name -> (package, file name).  The settings schema sits next to
# ``config.schema.json`` because its ``core`` section references that file.
_SCHEMA_RESOURCES = {"settings": ("openmed.core", "settings.schema.json")}
ACTION_KEEP = "keep"
ACTION_FORMAT_PRESERVE = "format_preserve"
ACTION_VALUES = (
    ACTION_KEEP,
    "redact",
    "replace",
    "mask",
    "hash",
    ACTION_FORMAT_PRESERVE,
)
_TEXT_HASH_RE = re.compile(r"^hmac-sha256:[0-9a-f]{64}$")
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_LABEL_VERSION_RE = re.compile(r"^(?P<label>.*?)v(?P<major>0|[1-9]\d*)$")
_ID_SEMVER_RE = re.compile(r"/((?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*))$")

#: Member of a stored 4.x span's ``evidence`` object that held typed evidence
#: references. In 5.0 the ``evidence`` field itself is that list.
EVIDENCE_REFS_KEY = "refs"
#: Legacy identifier for clients interpreting warning records from 4.3.
FREE_FORM_EVIDENCE_WARNING_CODE = "span_evidence_free_form"
#: ``OpenMedSpan.metadata`` member that holds how a detector found a span.
DETECTION_METADATA_KEY: Final = "detection"
#: 4.x ``evidence`` keys that described how a detector found a span. 5.0 keeps
#: them, with the same values, under ``metadata["detection"]``.
DETECTION_EVIDENCE_KEYS: Final = (
    "rule",
    "patterns_version",
    "custom_recognizer",
    "structure_valid",
    "validator",
    "sources",
    "threshold",
)
#: ``evidence_type`` of the text locator a span carries for its own range.
SPAN_TEXT_EVIDENCE_TYPE: Final = "text"
#: Record-migration schema id of stored spans (the ``span.schema.json`` stem).
#: ``openmed migrate`` converts version 1 spans to version 2 under it.
SPAN_MIGRATION_SCHEMA_ID: Final = "span"
#: The ``openmed migrate`` rule that converts stored 4.x span evidence.
SPAN_EVIDENCE_MIGRATION_RULE: Final = (
    f"{SPAN_MIGRATION_SCHEMA_ID} {SPAN_SCHEMA_VERSION_V1} -> {CURRENT_SCHEMA_VERSION}"
)
_MAPPING_EVIDENCE_MESSAGE = (
    "OpenMedSpan.evidence must be a list of EvidenceRef; mapping evidence is "
    "the 4.x span shape. Convert stored spans with the openmed migrate rule "
    f"{SPAN_EVIDENCE_MIGRATION_RULE} and keep detector details under "
    f'metadata["{DETECTION_METADATA_KEY}"].'
)
_V1_RECORD_MESSAGE = (
    "OpenMedSpan reads schema_version {expected}; got a version {got} span. "
    "Convert stored 4.x spans with the openmed migrate rule "
    f"{SPAN_EVIDENCE_MIGRATION_RULE}."
)


#: ``SpanEvidenceError.reason_code`` for 4.x mapping evidence.
SPAN_EVIDENCE_MAPPING: Final = "span_evidence_mapping"
#: ``SpanEvidenceError.reason_code`` for any other non-``EvidenceRef`` value.
SPAN_EVIDENCE_INVALID: Final = "span_evidence_invalid"
_INVALID_EVIDENCE_MESSAGE = "OpenMedSpan.evidence must be a list of EvidenceRef"


class SpanEvidenceError(TypeError, LegacyRootedError):
    """``OpenMedSpan.evidence`` is not a list of ``EvidenceRef`` locators.

    A ``TypeError``, so existing ``except TypeError`` handlers keep working.
    The message never contains span values.

    Attributes:
        reason_code: :data:`SPAN_EVIDENCE_MAPPING` for 4.x mapping evidence
            (the message names the ``openmed migrate`` rule) or
            :data:`SPAN_EVIDENCE_INVALID` for any other value.
    """

    def __init__(
        self,
        message: str = _INVALID_EVIDENCE_MESSAGE,
        reason_code: str = SPAN_EVIDENCE_INVALID,
    ) -> None:
        self.reason_code = reason_code
        super().__init__(message)


@dataclass(frozen=True)
class OpenMedSpan:
    """Immutable span contract shared across OpenMed privacy layers.

    ``evidence`` is a tuple of
    :class:`~openmed.core.schemas.evidence_ref.EvidenceRef` source locators:
    value-free pointers, by offsets and digest, to where a span came from. The
    usual locator is :meth:`EvidenceRef.for_text_span` over the span's own
    ``[start, end)`` range with its keyed ``text_hash`` digest. A locator never
    carries surface text.

    How a detector found a span (rule ids, pattern versions, validators,
    detector sources, thresholds) is not evidence; it lives under
    ``metadata["detection"]`` (:data:`DETECTION_METADATA_KEY`).

    Schema version 2 removed the 4.x mapping form of ``evidence``. Passing a
    mapping raises ``TypeError``; stored 4.x spans convert with the
    ``openmed migrate`` rule :data:`SPAN_EVIDENCE_MIGRATION_RULE`.
    """

    doc_id: str
    start: int
    end: int
    text_hash: str
    entity_type: str
    canonical_label: str
    policy_label: str | None = None
    regulatory_tags: Sequence[str] = field(default_factory=tuple)
    score: float | None = None
    detector: str | None = None
    evidence: Sequence[EvidenceRef] = field(default_factory=tuple)
    action: str = ACTION_KEEP
    replacement: str | None = None
    reversible_id: str | None = None
    section: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = CURRENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        # Evidence is checked first so a stored 4.x span names the migration.
        object.__setattr__(self, "evidence", _evidence_refs(self.evidence))
        if self.schema_version != CURRENT_SCHEMA_VERSION:
            if self.schema_version == SPAN_SCHEMA_VERSION_V1:
                raise ValueError(
                    _V1_RECORD_MESSAGE.format(
                        expected=CURRENT_SCHEMA_VERSION,
                        got=SPAN_SCHEMA_VERSION_V1,
                    )
                )
            raise ValueError(
                f"schema_version must be {CURRENT_SCHEMA_VERSION}, "
                f"got {self.schema_version!r}"
            )
        _check_span_fields(self)
        object.__setattr__(
            self, "regulatory_tags", tuple(map(str, self.regulatory_tags))
        )
        object.__setattr__(self, "metadata", _plain_mapping(self.metadata))
        if self.policy_label is None:
            object.__setattr__(
                self, "policy_label", policy_label_for(self.canonical_label)
            )

    @property
    def evidence_refs(self) -> tuple[EvidenceRef, ...]:
        """The evidence locators; the same tuple as :attr:`evidence`.

        Kept so 4.3 code that read typed references through this property
        keeps working.
        """

        return self.evidence  # type: ignore[return-value]

    @property
    def detection(self) -> dict[str, Any]:
        """A copy of ``metadata["detection"]``, or an empty dict."""

        value = self.metadata.get(DETECTION_METADATA_KEY)
        return copy.deepcopy(dict(value)) if isinstance(value, Mapping) else {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize this span to a JSON-compatible dictionary.

        ``evidence`` is a JSON array of ``EvidenceRef`` objects.
        """

        return {
            "schema_version": self.schema_version,
            "doc_id": self.doc_id,
            "start": self.start,
            "end": self.end,
            "text_hash": self.text_hash,
            "entity_type": self.entity_type,
            "canonical_label": self.canonical_label,
            "policy_label": self.policy_label,
            "regulatory_tags": list(self.regulatory_tags),
            "score": self.score,
            "detector": self.detector,
            "evidence": [ref.to_dict() for ref in self.evidence],
            "action": self.action,
            "replacement": self.replacement,
            "reversible_id": self.reversible_id,
            "section": self.section,
            "metadata": copy.deepcopy(dict(self.metadata)),
        }

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize this span to deterministic JSON."""

        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OpenMedSpan":
        """Deserialize a schema version 2 span from a JSON-compatible dictionary.

        Raises:
            TypeError: ``evidence`` is a mapping (a stored 4.x span). The
                message names the ``openmed migrate`` rule and no span value.
            ValueError: The record is a version 1 span, or a field is invalid.
            EvidenceRefError: An ``evidence`` entry is not a valid
                ``EvidenceRef`` object.
        """

        data = dict(payload)
        return cls(
            doc_id=str(data["doc_id"]),
            start=int(data["start"]),
            end=int(data["end"]),
            text_hash=str(data["text_hash"]),
            entity_type=str(data["entity_type"]),
            canonical_label=str(data["canonical_label"]),
            policy_label=data.get("policy_label"),
            regulatory_tags=tuple(data.get("regulatory_tags") or ()),
            score=data.get("score"),
            detector=data.get("detector"),
            evidence=_evidence_from_wire(data.get("evidence")),
            action=str(data.get("action") or ACTION_KEEP),
            replacement=data.get("replacement"),
            reversible_id=data.get("reversible_id"),
            section=data.get("section"),
            metadata=data.get("metadata") or {},
            schema_version=int(data.get("schema_version", CURRENT_SCHEMA_VERSION)),
        )

    @classmethod
    def from_json(cls, text: str) -> "OpenMedSpan":
        """Deserialize a span from JSON text."""

        return cls.from_dict(json.loads(text))


def parse_span_evidence(value: Any) -> tuple[EvidenceRef, ...]:
    """Parse span evidence from its JSON wire form.

    Transports use this to turn a span's ``evidence`` (a list of
    ``EvidenceRef`` objects or their JSON mappings) into typed records.

    Args:
        value: The wire ``evidence`` value; ``None`` means no evidence.

    Returns:
        The validated ``EvidenceRef`` records, in order.

    Raises:
        SpanEvidenceError: ``value`` is a mapping (the 4.x shape) or not a
            list.
        EvidenceRefError: An item is not a valid ``EvidenceRef``.
    """

    return _evidence_from_wire(value)


def span_text_locator(start: int, end: int, text_hash: str) -> tuple[EvidenceRef, ...]:
    """Return the text locator for a span's own ``[start, end)`` range.

    The locator carries the offsets (Unicode scalar values) and the span's keyed
    ``text_hash`` as its digest, never the text itself.

    Args:
        start: Inclusive start offset of the span.
        end: Exclusive end offset of the span.
        text_hash: The span's ``hmac-sha256`` text hash.

    Returns:
        A one-element tuple, or an empty tuple for an empty range, which has no
        text locator.
    """

    if end <= start:
        return ()
    return (
        EvidenceRef.for_text_span(
            text_hash, start, end, evidence_type=SPAN_TEXT_EVIDENCE_TYPE
        ),
    )


def is_span_text_locator(span: OpenMedSpan, ref: EvidenceRef) -> bool:
    """Return whether ``ref`` locates ``span``'s own range and text.

    Args:
        span: The span the locator belongs to.
        ref: One of the span's evidence locators.

    Returns:
        ``True`` for a ``text_span`` locator over ``[span.start, span.end)``
        whose digest is ``span.text_hash``.
    """

    location = ref.location or {}
    return (
        ref.kind == EVIDENCE_REF_KIND_TEXT_SPAN
        and ref.digest == span.text_hash
        and location.get("start") == span.start
        and location.get("end") == span.end
    )


def relocate_span(
    span: OpenMedSpan,
    *,
    start: int,
    end: int,
    text_hash: str | None = None,
) -> OpenMedSpan:
    """Return ``span`` moved to ``[start, end)`` with its own locator moved along.

    Use this whenever span offsets change, for example when they are mapped
    from normalized back to original text or shifted by a window offset, so
    the span's own text locator keeps matching ``start``, ``end`` and
    ``text_hash``. Other locators are kept unchanged.

    Args:
        span: The span to move.
        start: New inclusive start offset.
        end: New exclusive end offset.
        text_hash: New text hash, or ``None`` to keep the current one.

    Returns:
        The moved span.
    """

    new_hash = span.text_hash if text_hash is None else text_hash
    evidence: list[EvidenceRef] = []
    for ref in span.evidence:
        if not is_span_text_locator(span, ref):
            evidence.append(ref)
        elif end > start:
            evidence.append(
                EvidenceRef.for_text_span(
                    new_hash,
                    start,
                    end,
                    evidence_type=ref.evidence_type,
                    locator=ref.locator,
                )
            )
    return replace(span, start=start, end=end, text_hash=new_hash, evidence=evidence)


def read_span_v1(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Read one stored 4.x (schema version 1) span record without upgrading it.

    This is the read-only reader behind the ``openmed migrate`` span rule
    (:data:`SPAN_EVIDENCE_MIGRATION_RULE`). It checks every field with the 4.x
    rules, keeps ``evidence`` as the JSON object it was, and never builds an
    :class:`OpenMedSpan`. Application code reads current spans with
    :meth:`OpenMedSpan.from_dict`.

    Args:
        payload: A version 1 span record.

    Returns:
        A normalized deep copy of the record: every field present,
        ``policy_label`` filled from the canonical label when it was null.

    Raises:
        ValueError: The record is not a valid version 1 span. Messages name
            the field and never echo a record value.
        TypeError: ``evidence`` or ``metadata`` is not a JSON object.
    """

    if not isinstance(payload, Mapping):
        raise TypeError("span record must be a JSON object")
    data = dict(payload)
    version = data.get("schema_version", SPAN_SCHEMA_VERSION_V1)
    if type(version) is not int or version != SPAN_SCHEMA_VERSION_V1:
        raise ValueError(f"schema_version must be {SPAN_SCHEMA_VERSION_V1}")
    for name in ("doc_id", "start", "end", "text_hash", "entity_type"):
        if name not in data:
            raise ValueError(f"{name} is required")
    if "canonical_label" not in data:
        raise ValueError("canonical_label is required")
    evidence = data.get("evidence")
    if evidence is None:
        evidence = {}
    if not isinstance(evidence, Mapping):
        raise TypeError("evidence must be a JSON object in a version 1 span")
    metadata = data.get("metadata")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a JSON object")
    record = {
        "schema_version": SPAN_SCHEMA_VERSION_V1,
        "doc_id": data["doc_id"],
        "start": data["start"],
        "end": data["end"],
        "text_hash": data["text_hash"],
        "entity_type": data["entity_type"],
        "canonical_label": data["canonical_label"],
        "policy_label": data.get("policy_label"),
        "regulatory_tags": data.get("regulatory_tags") or [],
        "score": data.get("score"),
        "detector": data.get("detector"),
        "evidence": evidence,
        "action": data.get("action") or ACTION_KEEP,
        "replacement": data.get("replacement"),
        "reversible_id": data.get("reversible_id"),
        "section": data.get("section"),
        "metadata": metadata,
    }
    if not isinstance(record["doc_id"], str):
        raise ValueError("doc_id must be a string")
    for name in ("start", "end"):
        if type(record[name]) is not int:
            raise ValueError("start and end must be integers")
    if not isinstance(record["text_hash"], str):
        raise ValueError("text_hash must be hmac-sha256:<64 lowercase hex chars>")
    for name in ("entity_type", "canonical_label", "action"):
        if not isinstance(record[name], str):
            raise ValueError(f"{name} must be a string")
    tags = record["regulatory_tags"]
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("regulatory_tags must be a list of strings")
    score = record["score"]
    if score is not None and (
        isinstance(score, bool) or not isinstance(score, (int, float))
    ):
        raise ValueError("score must be a number or null")
    for name in ("policy_label", "detector", "replacement", "reversible_id"):
        if record[name] is not None and not isinstance(record[name], str):
            raise ValueError(f"{name} must be a string or null")
    if record["section"] is not None and not isinstance(record["section"], str):
        raise ValueError("section must be a string or null")
    _check_span_fields(_SpanFields(**{k: record[k] for k in _SpanFields.FIELDS}))
    if record["policy_label"] is None:
        record["policy_label"] = policy_label_for(record["canonical_label"])
    return json.loads(json.dumps(record, sort_keys=True))


_V1_RECORD_FIELDS: Final = frozenset(
    {
        "schema_version",
        "doc_id",
        "start",
        "end",
        "text_hash",
        "entity_type",
        "canonical_label",
        "policy_label",
        "regulatory_tags",
        "score",
        "detector",
        "evidence",
        "action",
        "replacement",
        "reversible_id",
        "section",
        "metadata",
    }
)


def unknown_span_evidence_keys(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the 4.x ``evidence`` keys of a span that the span rule does not know.

    The ``openmed migrate`` span rule (:data:`SPAN_EVIDENCE_MIGRATION_RULE`)
    knows the detector keys in :data:`DETECTION_EVIDENCE_KEYS` and the 4.3
    ``refs`` list (:data:`EVIDENCE_REFS_KEY`). Any other key is still moved,
    with its value, to ``metadata["detection"]``; this function names those
    keys so tools can report them by name and count, never by value.

    Args:
        payload: A stored span record.

    Returns:
        The sorted unknown key names, or an empty tuple when ``evidence`` is
        not a JSON object.
    """

    evidence = payload.get("evidence") if isinstance(payload, Mapping) else None
    if not isinstance(evidence, Mapping):
        return ()
    known = {*DETECTION_EVIDENCE_KEYS, EVIDENCE_REFS_KEY}
    return tuple(sorted(str(key) for key in evidence if key not in known))


def migrate_span_v1(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Convert one stored 4.x (schema version 1) span record to version 2.

    This is the ``openmed migrate`` span rule
    (:data:`SPAN_EVIDENCE_MIGRATION_RULE`). The conversion keeps every value:

    * every 4.x ``evidence`` key except ``refs`` moves, with its value, to
      ``metadata["detection"]`` (:data:`DETECTION_METADATA_KEY`); keys outside
      :data:`DETECTION_EVIDENCE_KEYS` move too and are named by
      :func:`unknown_span_evidence_keys`;
    * ``evidence`` becomes a list that starts with the span's own text locator
      (:func:`span_text_locator`, none for an empty range), followed by the
      4.3 ``refs`` entries that differ from it, in their stored order;
    * ``schema_version`` becomes 2. Other fields are read with the 4.x rules
      of :func:`read_span_v1`.

    The result is a version 2 record that :meth:`OpenMedSpan.from_dict`
    accepts. Converting it again is refused, because it is no longer a
    version 1 span.

    Args:
        payload: A version 1 span record.

    Returns:
        A new version 2 span record.

    Raises:
        ValueError: The record is not a valid version 1 span, has fields the
            version 1 schema does not define, or ``metadata["detection"]``
            already holds a different value for a moved key. Messages name
            the field and never echo a record value.
        TypeError: ``evidence``, ``metadata`` or ``metadata["detection"]``
            is not a JSON object, or ``refs`` is not a list.
        EvidenceRefError: A ``refs`` entry is not a valid ``EvidenceRef``.
    """

    if isinstance(payload, Mapping) and not set(payload) <= _V1_RECORD_FIELDS:
        raise ValueError("span record has fields the version 1 schema does not define")
    record = read_span_v1(payload)
    evidence = dict(record.pop("evidence"))
    refs = evidence.pop(EVIDENCE_REFS_KEY, None)
    metadata = dict(record["metadata"])
    if evidence:
        existing = metadata.get(DETECTION_METADATA_KEY, {})
        if not isinstance(existing, Mapping):
            raise TypeError(
                f'metadata["{DETECTION_METADATA_KEY}"] must be a JSON object'
            )
        detection = dict(existing)
        for key, value in evidence.items():
            if key in detection and detection[key] != value:
                raise ValueError(
                    f'metadata["{DETECTION_METADATA_KEY}"] already holds a '
                    "different value for a moved evidence key"
                )
            detection[key] = value
        metadata[DETECTION_METADATA_KEY] = detection
    if refs is not None and not isinstance(refs, list):
        raise TypeError(f"evidence {EVIDENCE_REFS_KEY} must be a list")
    own = span_text_locator(record["start"], record["end"], record["text_hash"])
    stored = parse_span_evidence(refs or [])
    record.update(
        schema_version=CURRENT_SCHEMA_VERSION,
        evidence=[*own, *(ref for ref in stored if ref not in own)],
        metadata=metadata,
    )
    return OpenMedSpan.from_dict(record).to_dict()


@dataclass(frozen=True)
class _SpanFields:
    """The fields :func:`_check_span_fields` validates, for the v1 reader."""

    FIELDS = (
        "doc_id",
        "start",
        "end",
        "text_hash",
        "entity_type",
        "canonical_label",
        "action",
        "score",
    )

    doc_id: str
    start: int
    end: int
    text_hash: str
    entity_type: str
    canonical_label: str
    action: str
    score: float | None


def _check_span_fields(span: Any) -> None:
    """Apply the field rules shared by version 1 and version 2 spans."""

    if not span.doc_id:
        raise ValueError("doc_id must be non-empty")
    if not isinstance(span.start, int) or not isinstance(span.end, int):
        raise TypeError("start and end must be integers")
    if span.start < 0 or span.end < span.start:
        # InputError is still a ValueError with the same message.
        raise InputError(
            "start/end must be non-negative offsets with end >= start",
            details={"start": span.start, "end": span.end},
        )
    if not _TEXT_HASH_RE.fullmatch(span.text_hash):
        raise ValueError("text_hash must be hmac-sha256:<64 lowercase hex chars>")
    if span.canonical_label not in CANONICAL_LABELS:
        raise ValueError(
            f"canonical_label must be in CANONICAL_LABELS: {span.canonical_label!r}"
        )
    if not span.entity_type:
        raise ValueError("entity_type must be non-empty")
    if span.action not in ACTION_VALUES:
        raise ValueError(f"action must be one of {ACTION_VALUES!r}")
    if span.score is not None and not 0.0 <= float(span.score) <= 1.0:
        raise ValueError("score must be between 0.0 and 1.0")


@dataclass(frozen=True)
class SchemaDriftResult:
    """Result of comparing one schema against a saved fingerprint snapshot.

    Versions keep the form the schema declares: an integer for the core
    records, a semver string such as ``"1.2.0"`` or a versioned label for
    others, and ``None`` when a schema declares no version at all.
    """

    schema_name: str
    schema_version: int | str | None
    snapshot_version: int | str | None
    fingerprint: str
    snapshot_fingerprint: str | None
    version_bumped: bool
    breaking_change: bool
    removed_required: tuple[str, ...] = ()
    removed_properties: tuple[str, ...] = ()


def _resolve_hmac_secret(secret: str | bytes | None) -> bytes:
    """Resolve an explicit key or a private key for one operation's lifetime."""
    if secret is None:
        from secrets import token_bytes

        return token_bytes(32)
    if isinstance(secret, str):
        key = secret.encode("utf-8")
    elif isinstance(secret, (bytes, bytearray)):
        key = bytes(secret)
    else:
        raise TypeError("hmac_secret must be a string or bytes")
    if not key:
        # ConfigurationError is still a ValueError with the same message.
        raise ConfigurationError(
            "hmac_secret must be non-empty",
            details={"argument": "hmac_secret"},
        )
    return key


def hmac_text_hash(surface: str | bytes, secret: str | bytes) -> str:
    """Return the safe loggable HMAC-SHA256 hash for source surface text."""

    payload = surface.encode("utf-8") if isinstance(surface, str) else surface
    if secret is None:
        raise TypeError("hmac_text_hash requires an explicit key")
    key = _resolve_hmac_secret(secret)
    digest = hmac.new(key, payload, hashlib.sha256).hexdigest()
    return f"hmac-sha256:{digest}"


def current_schema_version() -> int:
    """Return the current ``OpenMedSpan`` schema version.

    The other core record schemas declare their own ``schema_version``.
    """

    return CURRENT_SCHEMA_VERSION


def schema_aliases() -> dict[str, str]:
    """Return the accepted schema-name aliases and the names they resolve to.

    Each key is an alternative name accepted by :func:`load_schema` and
    :func:`compare_schema_drift`; each value is the bundled name used in
    :data:`SCHEMA_NAMES`, :func:`load_all_schemas` and the fingerprint
    snapshot. ``audit_event`` is the unambiguous name for the per-span
    ``OpenMedAuditEvent`` schema; ``audit`` keeps working.

    Returns:
        A new mapping of alias to bundled schema name, safe to modify.
    """

    return dict(_SCHEMA_ALIASES)


def load_schema(name: str) -> dict[str, Any]:
    """Load one bundled JSON Schema by logical name or alias.

    Args:
        name: A name from ``SCHEMA_NAMES`` or an alias from
            :func:`schema_aliases`, optionally with a ``.schema`` or
            ``.schema.json`` suffix.

    Raises:
        KeyError: If the name is neither a bundled schema nor an alias.
    """

    schema_name = _normalise_schema_name(name)
    package, filename = _SCHEMA_RESOURCES.get(
        schema_name, (SCHEMA_PACKAGE, f"{schema_name}.schema.json")
    )
    resource = resources.files(package).joinpath(filename)
    with resource.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    if "schema_version" not in schema:
        raise ValueError(f"{schema_name} schema is missing schema_version")
    return schema


def load_all_schemas() -> dict[str, dict[str, Any]]:
    """Load every bundled JSON Schema."""

    return {name: load_schema(name) for name in SCHEMA_NAMES}


def load_schema_bundle() -> dict[str, Any]:
    """Return the current span schema_version plus parsed bundled schemas."""

    return {
        "schema_version": current_schema_version(),
        "schemas": load_all_schemas(),
    }


def schema_fingerprint(schema: Mapping[str, Any]) -> str:
    """Return a deterministic SHA256 fingerprint for a JSON Schema."""

    payload = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def build_schema_snapshot(
    schemas: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build the drift snapshot format from parsed schemas."""

    return {
        name: _schema_state(schema)
        for name, schema in sorted(schemas.items(), key=lambda item: item[0])
    }


def load_schema_snapshot(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load the committed schema fingerprint snapshot."""

    if path is None:
        resource = resources.files(SCHEMA_PACKAGE).joinpath("schema-fingerprints.json")
        with resource.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_schema_drift(
    schema_name: str,
    current_schema: Mapping[str, Any] | None = None,
    *,
    snapshot: Mapping[str, Mapping[str, Any]] | None = None,
) -> SchemaDriftResult:
    """Compare one schema against a saved snapshot.

    A field removal without a schema_version bump is reported as a breaking
    change. Gate wiring that turns this result into CI failure is owned by a
    later task.
    """

    name = _normalise_schema_name(schema_name)
    schema = dict(current_schema or load_schema(name))
    saved = snapshot or load_schema_snapshot()
    return _drift_result(name, schema, saved.get(name))


def compare_all_schema_drift(
    *,
    schemas: Mapping[str, Mapping[str, Any]] | None = None,
    snapshot: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, SchemaDriftResult]:
    """Compare all current schemas against the committed snapshot."""

    current = schemas or load_all_schemas()
    saved = snapshot or load_schema_snapshot()
    return {
        name: compare_schema_drift(name, schema, snapshot=saved)
        for name, schema in current.items()
    }


def schema_version_of(schema: Mapping[str, Any]) -> int | str | None:
    """Return the version a JSON Schema declares for its records.

    Bundled schemas declare their version in one of four ways, checked in this
    order: a top-level ``schema_version`` keyword, a ``const`` on the
    ``schema_version`` property, an ``enum`` of accepted ``schema_version``
    values (the highest one is the current version), or a trailing semver
    segment in ``$id`` such as ``.../decision-request/1.2.0``.

    Args:
        schema: A parsed JSON Schema document.

    Returns:
        The declared version as an integer, a semver string, or a versioned
        label such as ``"openmed.reviewer_disagreement.v1"``; ``None`` when the
        schema declares no version.
    """

    if "schema_version" in schema:
        return _version_value(schema["schema_version"])
    properties = schema.get("properties")
    declared = (
        properties.get("schema_version") if isinstance(properties, Mapping) else None
    )
    if isinstance(declared, Mapping):
        if "const" in declared:
            return _version_value(declared["const"])
        values = declared.get("enum")
        if isinstance(values, Sequence) and not isinstance(values, str) and values:
            return _highest_version(values)
    schema_id = schema.get("$id")
    if isinstance(schema_id, str):
        match = _ID_SEMVER_RE.search(schema_id)
        if match:
            return match.group(1)
    return None


def schema_version_bumped(
    current: int | str | None,
    saved: int | str | None,
) -> bool:
    """Return whether ``current`` is a newer schema version than ``saved``.

    Integers compare numerically, semver strings compare by major, minor and
    patch (so ``"1.10.0"`` is newer than ``"1.9.0"``), and versioned labels
    ending in ``vN`` compare by ``N`` when their prefix matches. Versions that
    cannot be ordered count as bumped only when they differ. A schema that
    declares no version, before or after, is never bumped.

    Args:
        current: Version declared by the current schema.
        saved: Version recorded in the snapshot.

    Returns:
        ``True`` when the current version supersedes the saved one.
    """

    if current is None or saved is None:
        return False
    current_key = _version_key(current)
    saved_key = _version_key(saved)
    if (
        current_key is not None
        and saved_key is not None
        and current_key[0] == saved_key[0]
    ):
        return current_key[1] > saved_key[1]
    return current != saved


def packaged_schema_paths() -> tuple[str, ...]:
    """Return the path of every JSON Schema file bundled in the package.

    The package tree is walked through :mod:`importlib.resources`, so the list
    is the same for a source checkout and an installed wheel. Paths are POSIX
    and relative to the distribution root (for example
    ``openmed/core/config.schema.json``); they never include a local
    installation prefix.

    Returns:
        Sorted package paths of every ``*.schema.json`` file.
    """

    found: list[str] = []
    pending = [(resources.files(PACKAGED_SCHEMA_ROOT), PACKAGED_SCHEMA_ROOT)]
    while pending:
        node, prefix = pending.pop()
        for child in node.iterdir():
            name = child.name
            if child.is_dir():
                if name != "__pycache__" and not name.startswith("."):
                    pending.append((child, f"{prefix}/{name}"))
            elif name.endswith(PACKAGED_SCHEMA_SUFFIX):
                found.append(f"{prefix}/{name}")
    return tuple(sorted(found))


def load_packaged_schema(path: str) -> dict[str, Any]:
    """Load one bundled JSON Schema by its package path.

    Args:
        path: An entry of :func:`packaged_schema_paths`.

    Returns:
        The parsed schema document.

    Raises:
        KeyError: If ``path`` is not a bundled schema file.
    """

    if path not in packaged_schema_paths():
        raise KeyError(f"unknown packaged schema: {path!r}")
    parts = path.split("/")[1:]
    resource = resources.files(PACKAGED_SCHEMA_ROOT).joinpath(*parts)
    with resource.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_packaged_schemas() -> dict[str, dict[str, Any]]:
    """Load every bundled JSON Schema keyed by its package path."""

    return {path: load_packaged_schema(path) for path in packaged_schema_paths()}


def build_packaged_schema_snapshot(
    schemas: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build the drift snapshot for every bundled JSON Schema.

    Each entry records the declared version, the fingerprint, and the record
    field names (``required`` and ``properties``). The entries for the core
    records are identical to those in ``schema-fingerprints.json``.

    Args:
        schemas: Parsed schemas keyed by package path. Defaults to every
            bundled schema.

    Returns:
        One snapshot entry per schema, keyed by package path.
    """

    current = load_packaged_schemas() if schemas is None else schemas
    return build_schema_snapshot(current)


def compare_packaged_schema_drift(
    path: str,
    current_schema: Mapping[str, Any] | None = None,
    *,
    snapshot: Mapping[str, Mapping[str, Any]],
) -> SchemaDriftResult:
    """Compare one bundled JSON Schema against a saved snapshot.

    Removing a required or declared property without a newer
    ``schema_version`` (see :func:`schema_version_bumped`) is reported as a
    breaking change. Adding properties never is.

    Args:
        path: Package path of the schema, as in :func:`packaged_schema_paths`.
        current_schema: Schema to compare. Defaults to the bundled file.
        snapshot: Snapshot built by :func:`build_packaged_schema_snapshot`.

    Returns:
        The drift result for ``path``.
    """

    schema = (
        dict(current_schema)
        if current_schema is not None
        else load_packaged_schema(path)
    )
    return _drift_result(path, schema, snapshot.get(path))


def compare_all_packaged_schema_drift(
    *,
    snapshot: Mapping[str, Mapping[str, Any]],
    schemas: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, SchemaDriftResult]:
    """Compare every bundled JSON Schema against a saved snapshot.

    Args:
        snapshot: Snapshot built by :func:`build_packaged_schema_snapshot`.
        schemas: Parsed schemas keyed by package path. Defaults to every
            bundled schema.

    Returns:
        One drift result per current schema, keyed by package path. Snapshot
        entries without a current schema are not included; callers that need
        to report removed schemas compare the key sets.
    """

    current = load_packaged_schemas() if schemas is None else schemas
    return {
        path: compare_packaged_schema_drift(path, schema, snapshot=snapshot)
        for path, schema in sorted(current.items(), key=lambda item: item[0])
    }


def _plain_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(dict(value), sort_keys=True))


def _evidence_refs(value: Any) -> tuple[EvidenceRef, ...]:
    """Return ``evidence`` as a tuple of ``EvidenceRef`` records.

    Raises:
        SpanEvidenceError: ``value`` is a mapping (the 4.x shape; the message
            names the migration rule) or is not a list of ``EvidenceRef``.
    """

    if isinstance(value, Mapping):
        raise SpanEvidenceError(_MAPPING_EVIDENCE_MESSAGE, SPAN_EVIDENCE_MAPPING)
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, (list, tuple)
    ):
        raise SpanEvidenceError()
    for item in value:
        if not isinstance(item, EvidenceRef):
            raise SpanEvidenceError()
    return tuple(value)


def _evidence_from_wire(value: Any) -> tuple[EvidenceRef, ...]:
    """Parse the JSON ``evidence`` array of a version 2 span record."""

    if value is None:
        return ()
    if isinstance(value, Mapping):
        raise SpanEvidenceError(_MAPPING_EVIDENCE_MESSAGE, SPAN_EVIDENCE_MAPPING)
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, (list, tuple)
    ):
        raise SpanEvidenceError()
    return tuple(
        item if isinstance(item, EvidenceRef) else EvidenceRef.from_dict(item)
        for item in value
    )


def _normalise_schema_name(name: str) -> str:
    schema_name = name.removesuffix(".schema.json").removesuffix(".schema")
    schema_name = _SCHEMA_ALIASES.get(schema_name, schema_name)
    if schema_name not in SCHEMA_NAMES:
        raise KeyError(f"unknown schema: {name!r}")
    return schema_name


def _schema_state(schema: Mapping[str, Any]) -> dict[str, Any]:
    required, properties = _record_fields(schema)
    return {
        "schema_version": schema_version_of(schema),
        "fingerprint": schema_fingerprint(schema),
        "required": required,
        "properties": properties,
    }


def _drift_result(
    name: str,
    schema: Mapping[str, Any],
    saved_state: Mapping[str, Any] | None,
) -> SchemaDriftResult:
    state = _schema_state(schema)
    snapshot_state = dict(saved_state or {})
    snapshot_version = snapshot_state.get("schema_version")
    version_bumped = schema_version_bumped(state["schema_version"], snapshot_version)
    removed_required = tuple(
        sorted(set(snapshot_state.get("required", ())) - set(state["required"]))
    )
    removed_properties = tuple(
        sorted(set(snapshot_state.get("properties", ())) - set(state["properties"]))
    )
    breaking_change = bool(
        not version_bumped
        and (removed_required or removed_properties)
        and snapshot_state
    )
    return SchemaDriftResult(
        schema_name=name,
        schema_version=state["schema_version"],
        snapshot_version=snapshot_version,
        fingerprint=str(state["fingerprint"]),
        snapshot_fingerprint=snapshot_state.get("fingerprint"),
        version_bumped=version_bumped,
        breaking_change=breaking_change,
        removed_required=removed_required,
        removed_properties=removed_properties,
    )


def _record_fields(schema: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Return the sorted required and declared field names of a record schema.

    Object schemas contribute their own ``properties``. An array-rooted schema
    contributes its item schema, and a schema whose root is a ``oneOf`` or
    ``anyOf`` of record variants contributes each variant's fields qualified
    by the variant name (``definition.measure_id``). Local ``$ref`` pointers
    are followed.
    """

    root = _resolve_local_ref(schema, schema)
    items = root.get("items")
    if root.get("type") == "array" and isinstance(items, Mapping):
        root = _resolve_local_ref(schema, items)
    required = {str(item) for item in root.get("required") or ()}
    properties = {str(key) for key in root.get("properties") or {}}
    if not properties:
        for keyword in ("oneOf", "anyOf"):
            variants = root.get(keyword)
            if not isinstance(variants, Sequence) or isinstance(variants, str):
                continue
            for index, variant in enumerate(variants):
                if not isinstance(variant, Mapping):
                    continue
                ref = variant.get("$ref")
                label = (
                    ref.rsplit("/", 1)[-1]
                    if isinstance(ref, str) and ref.startswith("#/")
                    else f"{keyword}[{index}]"
                )
                target = _resolve_local_ref(schema, variant)
                required |= {f"{label}.{item}" for item in target.get("required") or ()}
                properties |= {
                    f"{label}.{key}" for key in target.get("properties") or {}
                }
    return sorted(required), sorted(properties)


def _resolve_local_ref(
    schema: Mapping[str, Any], node: Mapping[str, Any]
) -> Mapping[str, Any]:
    seen: set[str] = set()
    while isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            break
        seen.add(ref)
        target: Any = schema
        for part in ref[2:].split("/"):
            if not isinstance(target, Mapping) or part not in target:
                return node
            target = target[part]
        if not isinstance(target, Mapping):
            break
        node = target
    return node


def _version_value(value: Any) -> int | str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, str)):
        return value
    return None


def _highest_version(values: Sequence[Any]) -> int | str | None:
    candidates = [_version_value(value) for value in values]
    versions = [value for value in candidates if value is not None]
    if not versions:
        return None
    keys = [_version_key(value) for value in versions]
    if all(key is not None for key in keys) and len({key[0] for key in keys}) == 1:
        return max(zip(keys, versions, strict=True), key=lambda pair: pair[0][1])[1]
    return versions[-1]


def _version_key(version: int | str) -> tuple[str, tuple[int, ...]] | None:
    if isinstance(version, bool):
        return None
    if isinstance(version, int):
        return ("", (version,))
    text = version.strip()
    if text.isascii() and text.isdigit():
        return ("", (int(text),))
    semver = _SEMVER_RE.match(text)
    if semver:
        return ("", tuple(int(part) for part in semver.groups()))
    label = _LABEL_VERSION_RE.match(text)
    if label:
        return (label.group("label"), (int(label.group("major")),))
    return None


__all__ = [
    "ACTION_KEEP",
    "ACTION_FORMAT_PRESERVE",
    "ACTION_VALUES",
    "CURRENT_SCHEMA_VERSION",
    "DETECTION_EVIDENCE_KEYS",
    "DETECTION_METADATA_KEY",
    "FREE_FORM_EVIDENCE_WARNING_CODE",
    "EVIDENCE_REFS_KEY",
    "PACKAGED_SCHEMA_ROOT",
    "PACKAGED_SCHEMA_SUFFIX",
    "SCHEMA_NAMES",
    "SPAN_EVIDENCE_INVALID",
    "SPAN_EVIDENCE_MAPPING",
    "SPAN_EVIDENCE_MIGRATION_RULE",
    "SPAN_MIGRATION_SCHEMA_ID",
    "SPAN_SCHEMA_VERSION_V1",
    "SPAN_TEXT_EVIDENCE_TYPE",
    "OpenMedSpan",
    "SchemaDriftResult",
    "SpanEvidenceError",
    "build_packaged_schema_snapshot",
    "build_schema_snapshot",
    "compare_all_packaged_schema_drift",
    "compare_all_schema_drift",
    "compare_packaged_schema_drift",
    "compare_schema_drift",
    "current_schema_version",
    "hmac_text_hash",
    "is_span_text_locator",
    "load_all_schemas",
    "load_packaged_schema",
    "load_packaged_schemas",
    "load_schema",
    "load_schema_bundle",
    "load_schema_snapshot",
    "migrate_span_v1",
    "read_span_v1",
    "relocate_span",
    "schema_aliases",
    "packaged_schema_paths",
    "schema_fingerprint",
    "schema_version_bumped",
    "schema_version_of",
    "parse_span_evidence",
    "span_text_locator",
    "unknown_span_evidence_keys",
]
