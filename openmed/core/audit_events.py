"""Value-free event payloads for the unified audit chain.

Compliance and service callers record events, such as a DSAR export or a
required-audit outcome, in the same :class:`~openmed.core.audit_chain.AuditChain`
that holds de-identification report entries. An event carries an
``event_type`` and a payload. Every payload field is checked against a
per-event-type allowlist before anything is hashed, and every value must be
one of a small set of value-free kinds: digests, counts, flags, scores,
timestamps, lowercase codes, whitespace-free labels, or lists and count maps
of those. Free text, nested objects and unlisted fields are refused, so a
payload cannot carry source text or a plaintext identifier by accident.

The built-in catalogue below lists the event types OpenMed itself records.
Applications can add their own with :func:`register_audit_event`. A chain
loaded from disk checks registered event types against their allowlist, and
checks events of a type this process has not registered for value-free kinds
only, so a chain written by another application still verifies.
"""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Any, Final

from .errors import LegacyRootedError

MAX_EVENT_FIELDS: Final = 64
MAX_EVENT_LIST_ITEMS: Final = 10_000
MAX_EVENT_MAP_KEYS: Final = 256

_EVENT_TYPE_RE: Final = re.compile(
    r"[a-z][a-z0-9_]{0,63}(?:\.[a-z][a-z0-9_]{0,63}){1,7}"
)
_FIELD_NAME_RE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")
_DIGEST_RE: Final = re.compile(r"(?:sha256|hmac-sha256):[0-9a-f]{64}")
_CODE_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.:-]{0,127}")
_LABEL_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,255}")
_TIMESTAMP_RE: Final = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)"
)


class AuditEventError(ValueError, LegacyRootedError):
    """Raised when an audit event or its payload is not value-free.

    Messages name the event field at most, never a value or an unlisted field
    name, because either could carry an identifier.

    Attributes:
        reason: Stable value-free reason code, one of
            ``event_type_invalid``, ``event_type_unregistered``,
            ``payload_invalid``, ``field_unlisted``, ``field_missing`` or
            ``field_invalid``.
    """

    code = "audit_event_invalid"

    def __init__(self, message: str, *, reason: str = "payload_invalid") -> None:
        super().__init__(message)
        self.reason = reason


class AuditEventFieldKind(str, Enum):
    """Value-free kinds an audit event payload field may hold."""

    DIGEST = "digest"
    """A ``sha256:<hex>`` or ``hmac-sha256:<hex>`` digest."""

    DIGEST_LIST = "digest_list"
    """A list of digests."""

    COUNT = "count"
    """A non-negative integer."""

    FLAG = "flag"
    """A boolean."""

    SCORE = "score"
    """A finite number from 0 to 1, stored as a float."""

    TIMESTAMP = "timestamp"
    """An ISO-8601 UTC timestamp ending in ``Z`` or ``+00:00``."""

    CODE = "code"
    """A lowercase machine code without whitespace."""

    CODE_LIST = "code_list"
    """A list of codes."""

    LABEL = "label"
    """An opaque identifier or category label without whitespace."""

    LABEL_LIST = "label_list"
    """A list of labels."""

    COUNT_MAP = "count_map"
    """An object mapping labels to non-negative integers."""


@dataclass(frozen=True)
class AuditEventField:
    """Allowlist entry for one event payload field.

    Args:
        kind: Value-free kind the field must hold.
        required: Whether the field must be present.
        nullable: Whether ``None`` is accepted in place of a value.
        choices: Optional closed set of accepted values for ``code`` and
            ``label`` fields.
    """

    kind: AuditEventFieldKind
    required: bool = True
    nullable: bool = False
    choices: frozenset[str] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", AuditEventFieldKind(self.kind))
        if self.choices is not None:
            if self.kind not in (AuditEventFieldKind.CODE, AuditEventFieldKind.LABEL):
                raise ValueError("choices apply to code and label fields only")
            choices = frozenset(self.choices)
            if not choices or not all(
                _matches(_LABEL_RE, choice) for choice in choices
            ):
                raise ValueError("choices must be non-empty labels")
            object.__setattr__(self, "choices", choices)


AuditEventSchema = Mapping[str, AuditEventField]


def _matches(pattern: re.Pattern[str], value: Any) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _field(kind: AuditEventFieldKind, **options: Any) -> AuditEventField:
    return AuditEventField(kind, **options)


_K = AuditEventFieldKind

_PRIVACY_GATEWAY_FIELDS: Final[dict[str, AuditEventField]] = {
    "request_id": _field(_K.LABEL, required=False),
    "request_id_hash": _field(_K.DIGEST),
    "timestamp": _field(_K.TIMESTAMP),
    "reason_code": _field(_K.CODE, nullable=True),
    "policy_name": _field(_K.LABEL, required=False),
    "policy_hash": _field(_K.DIGEST),
    "policy_min_confidence": _field(_K.SCORE),
    "policy_detector_confidence_floor": _field(_K.SCORE),
    "policy_disallowed_categories": _field(_K.LABEL_LIST),
    "entity_counts": _field(_K.COUNT_MAP),
    "placeholder_hashes": _field(_K.DIGEST_LIST),
    "residual_counts": _field(_K.COUNT_MAP),
    "response_placeholder_count": _field(_K.COUNT),
    "transport_type": _field(_K.LABEL),
    "transport_endpoint_hash": _field(_K.DIGEST, required=False),
}

_REIDENTIFICATION_FIELDS: Final[dict[str, AuditEventField]] = {
    "request_id": _field(_K.LABEL),
    "timestamp": _field(_K.TIMESTAMP),
    "principal_hash": _field(_K.DIGEST),
    "document_keys": _field(_K.DIGEST_LIST),
    "reason_code": _field(_K.CODE, nullable=True),
    "placeholder_count": _field(_K.COUNT),
}

_SHADOW_OBSERVATION_FIELDS: Final[dict[str, AuditEventField]] = {
    "placeholder_integrity": _field(_K.FLAG),
    "known_placeholders": _field(_K.COUNT),
    "unknown_placeholders": _field(_K.COUNT),
    "mangled_placeholders": _field(_K.COUNT),
    "missing_placeholders": _field(_K.COUNT),
    "schema_valid": _field(_K.FLAG, nullable=True),
    "refused": _field(_K.FLAG),
    "input_tokens": _field(_K.COUNT, nullable=True),
    "output_tokens": _field(_K.COUNT, nullable=True),
    "error_code": _field(_K.CODE, nullable=True),
}

# Model-router events. Provider and route ids are lowercase labels, egress
# classes, surfaces, tasks and data classes are closed vocabularies of the
# router, and every digest is a ``sha256:`` table, version or request digest.
_MODEL_ROUTE_DECISION_FIELDS: Final[dict[str, AuditEventField]] = {
    "surface": _field(_K.CODE, nullable=True),
    "task": _field(_K.CODE, nullable=True),
    "data_class": _field(_K.CODE, nullable=True),
    "outcome": _field(_K.CODE, choices=frozenset({"allow", "deny"})),
    "reason_code": _field(_K.CODE),
    "refusal_code": _field(_K.CODE, nullable=True),
    "route_id": _field(_K.LABEL, nullable=True),
    "provider_id": _field(_K.LABEL, nullable=True),
    "egress_class": _field(_K.CODE, nullable=True),
    "fallback_reason": _field(_K.CODE, nullable=True),
    "fallback_from": _field(_K.LABEL, nullable=True),
    "table_digest": _field(_K.DIGEST),
    "request_digest": _field(_K.DIGEST, nullable=True),
    "timestamp": _field(_K.TIMESTAMP),
}

_MODEL_ROUTER_SHADOW_FIELDS: Final[dict[str, AuditEventField]] = {
    "route_id": _field(_K.LABEL),
    "table_digest": _field(_K.DIGEST),
    "request_digest": _field(_K.DIGEST),
    "data_class": _field(_K.CODE),
    "sample_fraction": _field(_K.SCORE),
    "champion_provider_id": _field(_K.LABEL),
    "champion_egress_class": _field(_K.CODE),
    "challenger_provider_id": _field(_K.LABEL),
    "challenger_egress_class": _field(_K.CODE),
    **{
        f"{role}_{name}": spec
        for role in ("champion", "challenger")
        for name, spec in _SHADOW_OBSERVATION_FIELDS.items()
    },
    "agreement_placeholder_integrity": _field(_K.FLAG),
    "agreement_schema_valid": _field(_K.FLAG),
    "agreement_refused": _field(_K.FLAG),
}

_MODEL_ROUTER_TRANSITION_FIELDS: Final[dict[str, AuditEventField]] = {
    "action": _field(_K.CODE, choices=frozenset({"promote", "rollback"})),
    "sequence": _field(_K.COUNT),
    "from_digest": _field(_K.DIGEST, nullable=True),
    "to_digest": _field(_K.DIGEST),
    "previous_digest": _field(_K.DIGEST, nullable=True),
    "last_known_good_digest": _field(_K.DIGEST, nullable=True),
    "table_digest": _field(_K.DIGEST),
}

_BUILTIN_EVENTS: Final[dict[str, dict[str, AuditEventField]]] = {
    **{
        f"privacy_gateway.{status}": dict(_PRIVACY_GATEWAY_FIELDS)
        for status in ("forwarded", "blocked", "rejected", "transport_error")
    },
    **{
        f"reidentification.{status}": dict(_REIDENTIFICATION_FIELDS)
        for status in ("succeeded", "denied", "rejected", "failed")
    },
    "dsar.export": {
        "subject_ref": _field(_K.DIGEST),
        "identifier_count": _field(_K.COUNT),
        "entry_count": _field(_K.COUNT),
        "categories": _field(_K.LABEL_LIST),
        "text_hashes": _field(_K.DIGEST_LIST),
        "audit_references": _field(_K.LABEL_LIST),
    },
    "dsar.erasure_preview": {
        "subject_ref": _field(_K.DIGEST),
        "erasable_count": _field(_K.COUNT),
        "text_hashes": _field(_K.DIGEST_LIST),
        "destructive": _field(_K.FLAG),
    },
    "audit_chain.anchor": {
        "legacy_format": _field(_K.CODE),
        "legacy_version": _field(_K.COUNT, required=False),
        "legacy_entry_count": _field(_K.COUNT),
        "legacy_genesis_hash": _field(_K.DIGEST),
        "legacy_head_hash": _field(_K.DIGEST),
        "legacy_document_hash": _field(_K.DIGEST),
        "legacy_trail_hash": _field(_K.DIGEST, required=False),
    },
    "part11.audit": {
        "record_id": _field(_K.LABEL),
        "actor_id": _field(_K.LABEL),
        "action": _field(_K.LABEL),
        "timestamp_utc": _field(_K.TIMESTAMP),
        "before_label": _field(_K.LABEL),
        "before_hash": _field(_K.DIGEST),
        "after_label": _field(_K.LABEL),
        "after_hash": _field(_K.DIGEST),
        "reason_code": _field(_K.LABEL),
    },
    "openmed.service.required_audit.outcome": {
        "receipt_id": _field(_K.LABEL),
        "operation": _field(_K.CODE),
        "outcome": _field(_K.CODE),
        "evidence": _field(_K.CODE),
        "reason": _field(_K.CODE),
    },
    "training.federated.key_compromise.recorded": {
        "schema_version": _field(_K.CODE),
        "incident_digest": _field(_K.DIGEST),
        "status": _field(_K.CODE),
        "window_closed": _field(_K.FLAG),
        "held_round_count": _field(_K.COUNT),
        "held_checkpoint_count": _field(_K.COUNT),
        "held_set_digest": _field(_K.DIGEST),
        "affected_commitment_digest": _field(_K.DIGEST),
        "remediation": _field(_K.CODE),
    },
    "model_route.decision": dict(_MODEL_ROUTE_DECISION_FIELDS),
    "openmed.service.model_router.shadow_comparison": dict(_MODEL_ROUTER_SHADOW_FIELDS),
    "openmed.service.model_router.route_table_transition": dict(
        _MODEL_ROUTER_TRANSITION_FIELDS
    ),
    "training.federated.key_compromise.lifted": {
        "schema_version": _field(_K.CODE),
        "incident_digest": _field(_K.DIGEST),
        "status": _field(_K.CODE),
        "grant_digest": _field(_K.DIGEST),
    },
}

_REGISTRY: dict[str, MappingProxyType[str, AuditEventField]] = {}
_REGISTRY_LOCK = threading.Lock()


class _FrozenPayload(dict):  # type: ignore[type-arg]
    """Read-only ``dict`` so payloads stay JSON-serializable and immutable."""

    __slots__ = ()

    def _refuse(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("audit event payloads are read-only")

    __setitem__ = __delitem__ = __ior__ = _refuse  # type: ignore[assignment]
    clear = pop = popitem = setdefault = update = _refuse  # type: ignore[assignment]

    def __copy__(self) -> "_FrozenPayload":
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "_FrozenPayload":
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (dict(self),))


def _invalid(field_name: str, expected: str) -> AuditEventError:
    return AuditEventError(
        f"audit event field {field_name!r} must be {expected}",
        reason="field_invalid",
    )


def _require_event_type(event_type: Any) -> str:
    if not _matches(_EVENT_TYPE_RE, event_type):
        raise AuditEventError(
            "audit event type must be a dotted lowercase code",
            reason="event_type_invalid",
        )
    return event_type


def _normalize_schema(fields: Mapping[str, Any]) -> dict[str, AuditEventField]:
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError("audit event schema must be a non-empty mapping")
    if len(fields) > MAX_EVENT_FIELDS:
        raise ValueError("audit event schema has too many fields")
    schema: dict[str, AuditEventField] = {}
    for name, spec in fields.items():
        if not _matches(_FIELD_NAME_RE, name):
            raise ValueError("audit event field names must be lowercase codes")
        if isinstance(spec, AuditEventField):
            schema[name] = spec
        else:
            schema[name] = AuditEventField(AuditEventFieldKind(spec))
    return schema


def register_audit_event(
    event_type: str,
    fields: Mapping[str, AuditEventField | AuditEventFieldKind | str],
) -> None:
    """Register the payload allowlist for an application event type.

    Registering the same schema again is a no-op, so modules may register at
    import time. Registering a different schema for a known event type raises,
    which keeps a verifier from silently accepting a wider payload.

    Args:
        event_type: Dotted lowercase event type, for example
            ``"billing.export"``.
        fields: Field name to :class:`AuditEventField` or field kind.

    Raises:
        AuditEventError: If ``event_type`` is not a dotted lowercase code.
        ValueError: If the schema is malformed or conflicts with an existing
            registration.
    """

    resolved_type = _require_event_type(event_type)
    schema = MappingProxyType(_normalize_schema(fields))
    with _REGISTRY_LOCK:
        existing = _REGISTRY.get(resolved_type)
        if existing is not None:
            if dict(existing) != dict(schema):
                raise ValueError("audit event type is already registered differently")
            return
        _REGISTRY[resolved_type] = schema


def audit_event_schema(event_type: str) -> AuditEventSchema | None:
    """Return the registered allowlist for ``event_type``, or ``None``."""

    with _REGISTRY_LOCK:
        return _REGISTRY.get(event_type)


def registered_audit_event_types() -> tuple[str, ...]:
    """Return every registered event type in sorted order."""

    with _REGISTRY_LOCK:
        return tuple(sorted(_REGISTRY))


def _check_list(
    value: Any, field_name: str, pattern: re.Pattern[str], expected: str
) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise _invalid(field_name, f"a list of {expected}")
    if len(value) > MAX_EVENT_LIST_ITEMS:
        raise _invalid(field_name, f"a bounded list of {expected}")
    items = tuple(value)
    if not all(_matches(pattern, item) for item in items):
        raise _invalid(field_name, f"a list of {expected}")
    return items


def _check_count(value: Any, field_name: str) -> int:
    if type(value) is not int or value < 0:
        raise _invalid(field_name, "a non-negative integer")
    return value


def _check_timestamp(value: Any, field_name: str) -> str:
    if not _matches(_TIMESTAMP_RE, value):
        raise _invalid(field_name, "an ISO-8601 UTC timestamp")
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise _invalid(field_name, "an ISO-8601 UTC timestamp") from None
    return value


def _check_value(field_name: str, spec: AuditEventField, value: Any) -> Any:
    if value is None:
        if spec.nullable:
            return None
        raise _invalid(field_name, "present and not null")
    kind = spec.kind
    if kind is AuditEventFieldKind.DIGEST:
        if not _matches(_DIGEST_RE, value):
            raise _invalid(field_name, "a sha256 digest")
        return value
    if kind is AuditEventFieldKind.DIGEST_LIST:
        return _check_list(value, field_name, _DIGEST_RE, "sha256 digests")
    if kind is AuditEventFieldKind.COUNT:
        return _check_count(value, field_name)
    if kind is AuditEventFieldKind.FLAG:
        if type(value) is not bool:
            raise _invalid(field_name, "a boolean")
        return value
    if kind is AuditEventFieldKind.SCORE:
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise _invalid(field_name, "a number from 0 to 1")
        return float(value)
    if kind is AuditEventFieldKind.TIMESTAMP:
        return _check_timestamp(value, field_name)
    if kind in (AuditEventFieldKind.CODE, AuditEventFieldKind.LABEL):
        pattern = _CODE_RE if kind is AuditEventFieldKind.CODE else _LABEL_RE
        if not _matches(pattern, value):
            raise _invalid(field_name, f"a {kind.value} without whitespace")
        if spec.choices is not None and value not in spec.choices:
            raise _invalid(field_name, "one of its listed values")
        return value
    if kind is AuditEventFieldKind.CODE_LIST:
        return _check_list(value, field_name, _CODE_RE, "codes")
    if kind is AuditEventFieldKind.LABEL_LIST:
        return _check_list(value, field_name, _LABEL_RE, "labels")
    # COUNT_MAP
    if not isinstance(value, Mapping) or len(value) > MAX_EVENT_MAP_KEYS:
        raise _invalid(field_name, "a bounded object of label counts")
    counts: dict[str, int] = {}
    for key, count in value.items():
        if not _matches(_LABEL_RE, key):
            raise _invalid(field_name, "an object keyed by labels")
        counts[key] = _check_count(count, field_name)
    return _FrozenPayload(sorted(counts.items()))


def _generic_spec(value: Any) -> AuditEventField:
    """Infer the narrowest value-free kind for an unregistered event field."""

    if value is None:
        return AuditEventField(_K.CODE, nullable=True)
    if type(value) is bool:
        return AuditEventField(_K.FLAG)
    if type(value) is int:
        return AuditEventField(_K.COUNT)
    if type(value) is float:
        return AuditEventField(_K.SCORE)
    if isinstance(value, str):
        for kind, pattern in (
            (_K.DIGEST, _DIGEST_RE),
            (_K.TIMESTAMP, _TIMESTAMP_RE),
        ):
            if _matches(pattern, value):
                return AuditEventField(kind)
        return AuditEventField(_K.LABEL)
    if isinstance(value, Mapping):
        return AuditEventField(_K.COUNT_MAP)
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        items = list(value)
        if items and all(_matches(_DIGEST_RE, item) for item in items):
            return AuditEventField(_K.DIGEST_LIST)
        return AuditEventField(_K.LABEL_LIST)
    return AuditEventField(_K.LABEL)


def validate_audit_event(
    event_type: str,
    payload: Mapping[str, Any],
    *,
    require_registered: bool = True,
) -> Mapping[str, Any]:
    """Check an event payload and return an immutable normalized copy.

    Args:
        event_type: Dotted lowercase event type.
        payload: Event payload mapping.
        require_registered: When ``True`` (the default, used when appending),
            the event type must be registered. When ``False`` (used when a
            chain is loaded), an unregistered event type is checked for
            value-free field kinds only.

    Returns:
        A read-only, JSON-serializable payload with lists as tuples and count
        maps sorted by label.

    Raises:
        AuditEventError: If the event type or any payload field is not
            value-free or not allowlisted. The message never echoes a value.
    """

    resolved_type = _require_event_type(event_type)
    if not isinstance(payload, Mapping):
        raise AuditEventError(
            "audit event payload must be an object", reason="payload_invalid"
        )
    if len(payload) > MAX_EVENT_FIELDS:
        raise AuditEventError(
            "audit event payload has too many fields", reason="payload_invalid"
        )
    schema = audit_event_schema(resolved_type)
    if schema is None and require_registered:
        raise AuditEventError(
            "audit event type is not registered; call register_audit_event first",
            reason="event_type_unregistered",
        )
    normalized: dict[str, Any] = {}
    for name, value in payload.items():
        if not _matches(_FIELD_NAME_RE, name):
            raise AuditEventError(
                "audit event payload contains a field name that is not a code",
                reason="field_unlisted",
            )
        if schema is None:
            spec = _generic_spec(value)
        else:
            spec = schema.get(name)  # type: ignore[assignment]
            if spec is None:
                raise AuditEventError(
                    "audit event payload contains a field outside the allowlist",
                    reason="field_unlisted",
                )
        normalized[name] = _check_value(name, spec, value)
    if schema is not None:
        for name, spec in schema.items():
            if spec.required and name not in normalized:
                raise AuditEventError(
                    f"audit event field {name!r} is required",
                    reason="field_missing",
                )
    return _FrozenPayload(normalized)


def thaw_audit_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-compatible copy of a normalized event payload."""

    thawed: dict[str, Any] = {}
    for name, value in payload.items():
        if isinstance(value, Mapping):
            thawed[name] = dict(value)
        elif isinstance(value, tuple):
            thawed[name] = list(value)
        else:
            thawed[name] = value
    return thawed


for _event_type, _schema in _BUILTIN_EVENTS.items():
    register_audit_event(_event_type, _schema)
del _event_type, _schema


__all__ = [
    "AuditEventError",
    "AuditEventField",
    "AuditEventFieldKind",
    "AuditEventSchema",
    "MAX_EVENT_FIELDS",
    "MAX_EVENT_LIST_ITEMS",
    "MAX_EVENT_MAP_KEYS",
    "audit_event_schema",
    "register_audit_event",
    "registered_audit_event_types",
    "thaw_audit_payload",
    "validate_audit_event",
]
