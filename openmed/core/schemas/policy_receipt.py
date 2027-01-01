"""Canonical value-free policy receipt envelope (platform contract item P1).

A :class:`PolicyReceipt` records that one policy-governed operation happened
and what it decided, in a single wire shape that a shared verifier understands.
It carries controlled codes, counts, count bands, digests, labels, flags,
schema identifiers and :class:`~openmed.core.schemas.evidence_ref.EvidenceRef`
values only. It never carries source text, replacements, identifiers, paths,
credentials or per-record metrics.

Existing bespoke receipt classes keep their own shape and *project* onto the
envelope: a class either implements :class:`SupportsPolicyReceipt`
(``to_policy_receipt()``) or registers a projection function with
:func:`register_policy_receipt_projection`. :func:`project_policy_receipt`
resolves either.

The canonical form is RFC 8785 JSON (the encoding portable bundles use, see
:func:`openmed.core.portable_bundle.canonical_json_bytes`). Every receipt
member is ASCII and no member is a float, so the bytes also equal the sorted,
compact JSON that :class:`openmed.core.audit.AuditReport` signs. A receipt is
signed with HMAC-SHA256 over the canonical bytes of the receipt without its
``signature`` member, using a caller-supplied key; OpenMed ships no key.

The JSON Schema is ``openmed/core/schemas/json/policy_receipt.schema.json``
(``load_schema("policy_receipt")``).

A record written before its producer issued receipts cannot be given one after
the fact: nobody can sign for a past decision. Record migrators put the
:func:`not_recorded_receipt` marker (``{"status": "not_recorded",
"receipt_type": ...}``) in the receipt slot instead, and
:func:`verify_policy_receipt` reports it as ``receipt_not_recorded``, never as
valid.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Final, Protocol, runtime_checkable

from openmed.core.errors import LegacyRootedError
from openmed.core.portable_bundle import MAX_SAFE_INTEGER

from .evidence_ref import (
    EvidenceRef,
    EvidenceRefError,
    _canonical_bytes,
    sha256_digest,
    strict_json_object,
)

POLICY_RECEIPT_SCHEMA_NAME: Final = "policy_receipt"
POLICY_RECEIPT_SCHEMA_VERSION: Final = 1
POLICY_RECEIPT_SIGNATURE_ALGORITHM: Final = "HMAC-SHA256"
POLICY_RECEIPT_MAX_ENTRIES: Final = 256
POLICY_RECEIPT_MAX_REASON_CODES: Final = 64

VERIFIED: Final = "verified"
RECEIPT_INVALID: Final = "receipt_invalid"
RECEIPT_UNSIGNED: Final = "receipt_unsigned"
RECEIPT_NOT_RECORDED: Final = "receipt_not_recorded"
SIGNATURE_ALGORITHM_UNSUPPORTED: Final = "signature_algorithm_unsupported"
SIGNATURE_KEY_MISMATCH: Final = "signature_key_mismatch"
SIGNATURE_MISMATCH: Final = "signature_mismatch"
VERIFICATION_REASON_CODES: Final = (
    VERIFIED,
    RECEIPT_INVALID,
    RECEIPT_UNSIGNED,
    RECEIPT_NOT_RECORDED,
    SIGNATURE_ALGORITHM_UNSUPPORTED,
    SIGNATURE_KEY_MISMATCH,
    SIGNATURE_MISMATCH,
)
NOT_RECORDED_STATUS: Final = "not_recorded"
"""``status`` of the marker that stands in for a receipt that was never issued."""

_TOKEN_RE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")
_RECEIPT_TYPE_RE: Final = re.compile(r"(?=.{1,128}\Z)[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*")
_SCHEMA_ID_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_KEY_RE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}(?:\.[A-Za-z0-9_]{1,64}){0,3}")
_BAND_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.+-]{0,63}")
_LABEL_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.:+-]{0,127}")
_DIGEST_RE: Final = re.compile(r"(?:sha256|hmac-sha256):[0-9a-f]{64}")
_POLICY_ID_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_VERSION_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")
_TIMESTAMP_RE: Final = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"
)
_KEY_ID_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_SIGNATURE_VALUE_RE: Final = re.compile(r"[0-9a-f]{64}")

_FIELDS: Final = (
    "count_bands",
    "counts",
    "decision",
    "digests",
    "evidence",
    "flags",
    "issued_at",
    "labels",
    "policy",
    "reason_codes",
    "receipt_type",
    "schema_version",
    "signature",
    "source_schema",
)
_POLICY_FIELDS: Final = frozenset({"digest", "policy_id", "version"})
_SIGNATURE_FIELDS: Final = frozenset({"algorithm", "key_id", "value"})


class PolicyReceiptError(ValueError, LegacyRootedError):
    """Value-free validation or projection error for policy receipts.

    Attributes:
        reason_code: Stable machine-readable reason, such as
            ``digest_invalid`` or ``projection_missing``.
        field: Name of the offending known field, or ``None``.
    """

    def __init__(
        self,
        reason_code: str = "policy_receipt_invalid",
        field: str | None = None,
    ) -> None:
        self.reason_code = reason_code
        self.field = field
        super().__init__(reason_code if field is None else f"{field}: {reason_code}")


@dataclass(frozen=True, slots=True)
class ReceiptPolicy:
    """The policy a receipt was produced under.

    Attributes:
        policy_id: Controlled policy identifier, for example
            ``hipaa_safe_harbor`` or ``private_learning.release.v4.2``.
        version: Optional policy version, for example ``1.0.0``.
        digest: Optional digest of the resolved policy document.
    """

    policy_id: str
    version: str | None = None
    digest: str | None = None

    def __post_init__(self) -> None:
        _require(_POLICY_ID_RE, self.policy_id, "policy.policy_id", "token_invalid")
        if self.version is not None:
            _require(_VERSION_RE, self.version, "policy.version", "version_invalid")
        if self.digest is not None:
            _require(_DIGEST_RE, self.digest, "policy.digest", "digest_invalid")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON object; absent members are ``null``."""

        return {
            "digest": self.digest,
            "policy_id": self.policy_id,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReceiptPolicy":
        """Parse one strict ``policy`` object."""

        _exact_fields(payload, _POLICY_FIELDS, "policy")
        return cls(
            policy_id=payload["policy_id"],
            version=payload["version"],
            digest=payload["digest"],
        )


@dataclass(frozen=True, slots=True)
class ReceiptSignature:
    """HMAC-SHA256 signature over a receipt's unsigned canonical bytes.

    The shape matches :class:`openmed.core.audit.AuditSignature`.
    """

    key_id: str
    value: str
    algorithm: str = POLICY_RECEIPT_SIGNATURE_ALGORITHM

    def __post_init__(self) -> None:
        _require(_KEY_ID_RE, self.key_id, "signature.key_id", "key_id_invalid")
        if self.algorithm != POLICY_RECEIPT_SIGNATURE_ALGORITHM:
            raise PolicyReceiptError(SIGNATURE_ALGORITHM_UNSUPPORTED, "signature")
        _require(
            _SIGNATURE_VALUE_RE, self.value, "signature.value", "signature_invalid"
        )

    def to_dict(self) -> dict[str, str]:
        """Return the JSON object."""

        return {"algorithm": self.algorithm, "key_id": self.key_id, "value": self.value}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReceiptSignature":
        """Parse one strict ``signature`` object."""

        _exact_fields(payload, _SIGNATURE_FIELDS, "signature")
        return cls(
            key_id=payload["key_id"],
            value=payload["value"],
            algorithm=payload["algorithm"],
        )


@dataclass(frozen=True, slots=True)
class PolicyReceipt:
    """Canonical value-free receipt for one policy-governed operation.

    Every member is always present on the wire; an unsigned receipt carries
    ``"signature": null`` rather than omitting it.

    Attributes:
        receipt_type: Dotted controlled name of what the receipt attests, for
            example ``deidentification`` or
            ``private_learning.site_budget_reservation``.
        decision: Controlled outcome token, for example ``accepted``,
            ``rejected``, ``ready`` or ``blocked``.
        source_schema: Optional schema identifier of the record this receipt
            was projected from.
        policy: Optional policy the operation ran under.
        reason_codes: Controlled reason codes, stored sorted and unique.
        counts: Non-negative integer counts keyed by controlled names.
        count_bands: Coarse count bands (for example ``ge_10``) keyed by
            controlled names, for counts too small to publish exactly.
        digests: ``sha256:`` or keyed ``hmac-sha256:`` digests keyed by
            controlled names.
        labels: Lowercase controlled tokens keyed by controlled names, for
            example a stability label or a source commit.
        flags: Booleans keyed by controlled names.
        evidence: Value-free evidence references, stored in canonical order.
        issued_at: Optional caller-supplied UTC time
            (``YYYY-MM-DDTHH:MM:SSZ``). The envelope never reads a clock.
        signature: Optional HMAC-SHA256 signature.
        schema_version: Envelope schema version, always ``1``.
    """

    receipt_type: str
    decision: str
    source_schema: str | None = None
    policy: ReceiptPolicy | None = None
    reason_codes: tuple[str, ...] = ()
    counts: Mapping[str, int] = field(default_factory=dict, hash=False)
    count_bands: Mapping[str, str] = field(default_factory=dict, hash=False)
    digests: Mapping[str, str] = field(default_factory=dict, hash=False)
    labels: Mapping[str, str] = field(default_factory=dict, hash=False)
    flags: Mapping[str, bool] = field(default_factory=dict, hash=False)
    evidence: tuple[EvidenceRef, ...] = ()
    issued_at: str | None = None
    signature: ReceiptSignature | None = None
    schema_version: int = POLICY_RECEIPT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or (
            self.schema_version != POLICY_RECEIPT_SCHEMA_VERSION
        ):
            raise PolicyReceiptError("schema_version_unsupported", "schema_version")
        _require(_RECEIPT_TYPE_RE, self.receipt_type, "receipt_type", "token_invalid")
        _require(_TOKEN_RE, self.decision, "decision", "token_invalid")
        if self.source_schema is not None:
            _require(
                _SCHEMA_ID_RE, self.source_schema, "source_schema", "schema_invalid"
            )
        if self.policy is not None and not isinstance(self.policy, ReceiptPolicy):
            raise PolicyReceiptError("policy_invalid", "policy")
        object.__setattr__(self, "reason_codes", _reason_codes(self.reason_codes))
        object.__setattr__(self, "counts", _counts(self.counts))
        object.__setattr__(
            self,
            "count_bands",
            _string_map(self.count_bands, "count_bands", _BAND_RE, "band_invalid"),
        )
        object.__setattr__(
            self,
            "digests",
            _string_map(self.digests, "digests", _DIGEST_RE, "digest_invalid"),
        )
        object.__setattr__(
            self,
            "labels",
            _string_map(self.labels, "labels", _LABEL_RE, "label_invalid"),
        )
        object.__setattr__(self, "flags", _flags(self.flags))
        object.__setattr__(self, "evidence", _evidence(self.evidence))
        if self.issued_at is not None:
            _require(_TIMESTAMP_RE, self.issued_at, "issued_at", "timestamp_invalid")
        if self.signature is not None and not isinstance(
            self.signature, ReceiptSignature
        ):
            raise PolicyReceiptError("signature_invalid", "signature")

    # -- wire shape ---------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return the complete JSON object, including ``signature``."""

        payload = self.unsigned_dict()
        payload["signature"] = (
            None if self.signature is None else self.signature.to_dict()
        )
        return payload

    def unsigned_dict(self) -> dict[str, Any]:
        """Return the JSON object without ``signature``: the signed payload."""

        return {
            "count_bands": dict(self.count_bands),
            "counts": dict(self.counts),
            "decision": self.decision,
            "digests": dict(self.digests),
            "evidence": [ref.to_dict() for ref in self.evidence],
            "flags": dict(self.flags),
            "issued_at": self.issued_at,
            "labels": dict(self.labels),
            "policy": None if self.policy is None else self.policy.to_dict(),
            "reason_codes": list(self.reason_codes),
            "receipt_type": self.receipt_type,
            "schema_version": self.schema_version,
            "source_schema": self.source_schema,
        }

    def canonical_bytes(self) -> bytes:
        """Return the RFC 8785 canonical bytes of :meth:`to_dict`."""

        return canonical_receipt_bytes(self.to_dict())

    def to_json(self) -> str:
        """Return canonical JSON text."""

        return self.canonical_bytes().decode("utf-8")

    @property
    def receipt_digest(self) -> str:
        """``sha256:`` digest of the unsigned canonical bytes.

        The digest identifies the receipt content independently of whether
        or with which key it was signed, so other evidence can cite it.
        """

        return sha256_digest(canonical_receipt_bytes(self.unsigned_dict()))

    @property
    def is_signed(self) -> bool:
        """Whether a signature is attached (not whether it verifies)."""

        return self.signature is not None

    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]:
        # The mapping members are read-only proxies, which neither pickle nor
        # deep-copy. Results that carry a receipt cross process boundaries
        # (worker pools, Spark, Beam), so rebuild from the canonical wire form.
        return (PolicyReceipt.from_dict, (self.to_dict(),))

    # -- parsing ------------------------------------------------------------

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PolicyReceipt":
        """Parse one strict receipt mapping.

        Raises:
            PolicyReceiptError: A member is unknown, missing or malformed. The
                message names the field and reason, never the value.
        """

        if not isinstance(payload, Mapping):
            raise PolicyReceiptError("record_invalid")
        _exact_fields(payload, frozenset(_FIELDS), None)
        policy = payload["policy"]
        signature = payload["signature"]
        evidence = payload["evidence"]
        if not isinstance(evidence, list):
            raise PolicyReceiptError("evidence_invalid", "evidence")
        reason_codes = payload["reason_codes"]
        if not isinstance(reason_codes, list):
            raise PolicyReceiptError("reason_codes_invalid", "reason_codes")
        try:
            refs = tuple(EvidenceRef.from_dict(item) for item in evidence)
        except EvidenceRefError:
            raise PolicyReceiptError("evidence_invalid", "evidence") from None
        receipt = cls(
            receipt_type=payload["receipt_type"],
            decision=payload["decision"],
            source_schema=payload["source_schema"],
            policy=None if policy is None else ReceiptPolicy.from_dict(policy),
            reason_codes=tuple(reason_codes),
            counts=_mapping(payload["counts"], "counts"),
            count_bands=_mapping(payload["count_bands"], "count_bands"),
            digests=_mapping(payload["digests"], "digests"),
            labels=_mapping(payload["labels"], "labels"),
            flags=_mapping(payload["flags"], "flags"),
            evidence=refs,
            issued_at=payload["issued_at"],
            signature=(
                None if signature is None else ReceiptSignature.from_dict(signature)
            ),
            schema_version=payload["schema_version"],
        )
        if list(reason_codes) != list(receipt.reason_codes) or [
            ref.to_dict() for ref in refs
        ] != [ref.to_dict() for ref in receipt.evidence]:
            # Signed bytes must equal re-serialized bytes, so the wire form
            # must already be canonical: sorted, unique codes and references.
            raise PolicyReceiptError("record_not_canonical")
        return receipt

    @classmethod
    def from_json(cls, text: str | bytes) -> "PolicyReceipt":
        """Parse strict JSON, rejecting duplicate keys and non-integer numbers."""

        return cls.from_dict(strict_json_object(text, error=PolicyReceiptError))

    # -- signing ------------------------------------------------------------

    def sign(self, key: bytes | str, *, key_id: str) -> "PolicyReceipt":
        """Return a copy signed with a caller-supplied HMAC key.

        Args:
            key: Non-empty HMAC key bytes or text. OpenMed never supplies one.
            key_id: Non-secret identifier recorded next to the signature.

        Returns:
            A new receipt with ``signature`` set; ``self`` is unchanged.

        Raises:
            PolicyReceiptError: ``signing_key_missing`` for an empty or
                missing key, ``key_id_invalid`` for a malformed key id.
        """

        material = _key_material(key)
        value = hmac.new(
            material,
            canonical_receipt_bytes(self.unsigned_dict()),
            hashlib.sha256,
        ).hexdigest()
        return replace(self, signature=ReceiptSignature(key_id=key_id, value=value))

    def unsigned(self) -> "PolicyReceipt":
        """Return a copy with no signature."""

        return replace(self, signature=None)

    def verify(
        self, key: bytes | str, *, key_id: str | None = None
    ) -> "PolicyReceiptVerification":
        """Verify the signature offline; see :func:`verify_policy_receipt`."""

        return verify_policy_receipt(self, key, key_id=key_id)


@dataclass(frozen=True, slots=True)
class PolicyReceiptVerification:
    """Outcome of :func:`verify_policy_receipt`.

    Attributes:
        valid: ``True`` only when the signature verifies.
        reason_code: One of :data:`VERIFICATION_REASON_CODES`.
        key_id: Key id recorded on the receipt, when it parsed.
        receipt_digest: Digest of the unsigned receipt, when it parsed.
    """

    valid: bool
    reason_code: str
    key_id: str | None = None
    receipt_digest: str | None = None

    def __bool__(self) -> bool:
        return self.valid


def verify_policy_receipt(
    receipt: PolicyReceipt | Mapping[str, Any] | str | bytes,
    key: bytes | str,
    *,
    key_id: str | None = None,
) -> PolicyReceiptVerification:
    """Verify a receipt's HMAC-SHA256 signature offline.

    A mapping or JSON text is parsed strictly first, so a tampered member that
    breaks the schema fails with ``receipt_invalid`` and one that keeps it
    fails with ``signature_mismatch``.

    Args:
        receipt: A receipt, its JSON object or its JSON text.
        key: The caller-supplied HMAC key.
        key_id: When given, the receipt must name this key id.

    Returns:
        The verification outcome. It never raises for a bad receipt.

    Raises:
        PolicyReceiptError: ``signing_key_missing`` for an empty key; a
            missing key is a caller error, not a receipt failure.
    """

    material = _key_material(key)
    if is_not_recorded_receipt(receipt):
        return PolicyReceiptVerification(False, RECEIPT_NOT_RECORDED)
    try:
        if isinstance(receipt, PolicyReceipt):
            parsed = PolicyReceipt.from_dict(receipt.to_dict())
        elif isinstance(receipt, (str, bytes, bytearray)):
            parsed = PolicyReceipt.from_json(receipt)
        else:
            parsed = PolicyReceipt.from_dict(receipt)
    except PolicyReceiptError as error:
        if error.reason_code == SIGNATURE_ALGORITHM_UNSUPPORTED:
            return PolicyReceiptVerification(False, SIGNATURE_ALGORITHM_UNSUPPORTED)
        return PolicyReceiptVerification(False, RECEIPT_INVALID)
    except (EvidenceRefError, TypeError):
        return PolicyReceiptVerification(False, RECEIPT_INVALID)
    digest = parsed.receipt_digest
    signature = parsed.signature
    if signature is None:
        return PolicyReceiptVerification(False, RECEIPT_UNSIGNED, None, digest)
    if key_id is not None and signature.key_id != key_id:
        return PolicyReceiptVerification(
            False, SIGNATURE_KEY_MISMATCH, signature.key_id, digest
        )
    expected = hmac.new(
        material,
        canonical_receipt_bytes(parsed.unsigned_dict()),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected, signature.value):
        return PolicyReceiptVerification(
            False, SIGNATURE_MISMATCH, signature.key_id, digest
        )
    return PolicyReceiptVerification(True, VERIFIED, signature.key_id, digest)


def not_recorded_receipt(receipt_type: str) -> dict[str, str]:
    """Return the marker for a receipt that was never issued.

    Record migrators put it in the receipt slot of records written before
    their producer issued receipts. It holds no digests, counts or signature,
    because a receipt cannot be reconstructed for a past operation.

    Args:
        receipt_type: Dotted controlled name of the receipt the record lacks,
            for example ``decision``.

    Returns:
        ``{"status": "not_recorded", "receipt_type": receipt_type}``.

    Raises:
        PolicyReceiptError: ``token_invalid`` for a malformed name.
    """

    _require(_RECEIPT_TYPE_RE, receipt_type, "receipt_type", "token_invalid")
    return {"status": NOT_RECORDED_STATUS, "receipt_type": receipt_type}


def is_not_recorded_receipt(value: Any) -> bool:
    """Return whether ``value`` is a :func:`not_recorded_receipt` marker.

    Args:
        value: A receipt candidate: a mapping, JSON text or anything else.

    Returns:
        ``True`` for a mapping (or JSON object text) with exactly the members
        ``status`` (``not_recorded``) and a well-formed ``receipt_type``.
    """

    if isinstance(value, (str, bytes, bytearray)):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return False
    if not isinstance(value, Mapping) or set(value) != {"status", "receipt_type"}:
        return False
    receipt_type = value.get("receipt_type")
    return (
        value.get("status") == NOT_RECORDED_STATUS
        and isinstance(receipt_type, str)
        and _RECEIPT_TYPE_RE.fullmatch(receipt_type) is not None
    )


def sign_policy_receipt(
    receipt: PolicyReceipt, key: bytes | str, *, key_id: str
) -> PolicyReceipt:
    """Return ``receipt`` signed with a caller-supplied key."""

    if not isinstance(receipt, PolicyReceipt):
        raise PolicyReceiptError("record_invalid")
    return receipt.sign(key, key_id=key_id)


def canonical_receipt_bytes(document: Any) -> bytes:
    """Return the RFC 8785 canonical bytes of a receipt-shaped document.

    Raises:
        PolicyReceiptError: ``document_not_canonical`` for floats, unsafe
            integers, non-string keys and other values outside the subset.
    """

    return _canonical_bytes(document, PolicyReceiptError)


def receipt_digest(document: PolicyReceipt | Mapping[str, Any]) -> str:
    """Return the ``sha256:`` digest of a receipt's unsigned canonical bytes."""

    if isinstance(document, PolicyReceipt):
        return document.receipt_digest
    return PolicyReceipt.from_dict(document).receipt_digest


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------


@runtime_checkable
class SupportsPolicyReceipt(Protocol):
    """A receipt class that projects itself onto the canonical envelope."""

    def to_policy_receipt(self) -> PolicyReceipt:
        """Return the value-free :class:`PolicyReceipt` for this record."""
        ...


PolicyReceiptProjection = Callable[[Any], PolicyReceipt]


class PolicyReceiptProjectionRegistry:
    """Maps bespoke receipt classes to their :class:`PolicyReceipt` projection.

    Lookups use the exact class, never a base class, so a subclass that needs
    its own projection cannot silently inherit a parent's.
    """

    def __init__(self) -> None:
        self._projections: dict[type, PolicyReceiptProjection] = {}
        self._lock = threading.Lock()

    def register(
        self,
        receipt_class: type,
        projection: PolicyReceiptProjection,
        *,
        replace: bool = False,
    ) -> PolicyReceiptProjection:
        """Register ``projection`` for ``receipt_class``.

        Args:
            receipt_class: The bespoke receipt class.
            projection: Callable taking one instance and returning a
                :class:`PolicyReceipt`.
            replace: Allow replacing an existing registration.

        Returns:
            ``projection``, so the method can back a decorator.

        Raises:
            PolicyReceiptError: ``projection_invalid`` for a non-class or a
                non-callable, ``projection_already_registered`` for a second
                registration without ``replace``.
        """

        if not isinstance(receipt_class, type) or not callable(projection):
            raise PolicyReceiptError("projection_invalid")
        with self._lock:
            if receipt_class in self._projections and not replace:
                raise PolicyReceiptError("projection_already_registered")
            self._projections[receipt_class] = projection
        return projection

    def unregister(self, receipt_class: type) -> None:
        """Remove a registration; unknown classes are ignored."""

        with self._lock:
            self._projections.pop(receipt_class, None)

    def projection_for(self, receipt_class: type) -> PolicyReceiptProjection | None:
        """Return the registered projection for exactly ``receipt_class``."""

        with self._lock:
            return self._projections.get(receipt_class)

    def __contains__(self, receipt_class: object) -> bool:
        with self._lock:
            return receipt_class in self._projections

    def registered_classes(self) -> tuple[type, ...]:
        """Return registered classes ordered by module and qualified name."""

        with self._lock:
            classes = tuple(self._projections)
        return tuple(
            sorted(classes, key=lambda item: (item.__module__, item.__qualname__))
        )

    def project(self, receipt: Any) -> PolicyReceipt:
        """Project one receipt instance onto the canonical envelope.

        A registered projection wins; otherwise a ``to_policy_receipt()``
        method is used.

        Raises:
            PolicyReceiptError: ``projection_missing`` when neither exists,
                ``projection_invalid`` when the result is not a receipt.
        """

        projection = self.projection_for(type(receipt))
        if projection is None:
            if not isinstance(receipt, SupportsPolicyReceipt):
                raise PolicyReceiptError("projection_missing")
            projected = receipt.to_policy_receipt()
        else:
            projected = projection(receipt)
        if not isinstance(projected, PolicyReceipt):
            raise PolicyReceiptError("projection_invalid")
        return projected


POLICY_RECEIPT_PROJECTIONS: Final = PolicyReceiptProjectionRegistry()
"""Process-wide default projection registry."""


def register_policy_receipt_projection(
    receipt_class: type,
    projection: PolicyReceiptProjection,
    *,
    replace: bool = False,
) -> PolicyReceiptProjection:
    """Register a projection in :data:`POLICY_RECEIPT_PROJECTIONS`."""

    return POLICY_RECEIPT_PROJECTIONS.register(
        receipt_class, projection, replace=replace
    )


def project_policy_receipt(
    receipt: Any,
    *,
    registry: PolicyReceiptProjectionRegistry | None = None,
) -> PolicyReceipt:
    """Project a bespoke receipt with ``registry`` (default: the global one)."""

    return (registry or POLICY_RECEIPT_PROJECTIONS).project(receipt)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _require(pattern: re.Pattern[str], value: Any, name: str, code: str) -> None:
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise PolicyReceiptError(code, name)


def _exact_fields(payload: Any, expected: frozenset[str], name: str | None) -> None:
    if not isinstance(payload, Mapping):
        raise PolicyReceiptError("record_invalid", name)
    if any(not isinstance(key, str) or key not in expected for key in payload):
        raise PolicyReceiptError("field_unknown", name)
    for member in sorted(expected):
        if member not in payload:
            qualified = member if name is None else f"{name}.{member}"
            raise PolicyReceiptError("field_missing", qualified)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PolicyReceiptError("mapping_invalid", name)
    return value


def _keys(value: Any, name: str) -> list[str]:
    if not isinstance(value, Mapping):
        raise PolicyReceiptError("mapping_invalid", name)
    if len(value) > POLICY_RECEIPT_MAX_ENTRIES:
        raise PolicyReceiptError("too_many_entries", name)
    keys = list(value)
    if any(type(key) is not str or _KEY_RE.fullmatch(key) is None for key in keys):
        raise PolicyReceiptError("key_invalid", name)
    return sorted(keys)


def _counts(value: Any) -> Mapping[str, int]:
    result: dict[str, int] = {}
    for key in _keys(value, "counts"):
        count = value[key]
        if type(count) is not int or not 0 <= count <= MAX_SAFE_INTEGER:
            raise PolicyReceiptError("count_invalid", "counts")
        result[key] = count
    return MappingProxyType(result)


def _string_map(
    value: Any, name: str, pattern: re.Pattern[str], code: str
) -> Mapping[str, str]:
    result: dict[str, str] = {}
    for key in _keys(value, name):
        item = value[key]
        if type(item) is not str or pattern.fullmatch(item) is None:
            raise PolicyReceiptError(code, name)
        result[key] = item
    return MappingProxyType(result)


def _flags(value: Any) -> Mapping[str, bool]:
    result: dict[str, bool] = {}
    for key in _keys(value, "flags"):
        if type(value[key]) is not bool:
            raise PolicyReceiptError("flag_invalid", "flags")
        result[key] = value[key]
    return MappingProxyType(result)


def _reason_codes(value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise PolicyReceiptError("reason_codes_invalid", "reason_codes")
    codes = list(value)
    if any(
        type(code) is not str or _TOKEN_RE.fullmatch(code) is None for code in codes
    ):
        raise PolicyReceiptError("reason_code_invalid", "reason_codes")
    unique = tuple(sorted(set(codes)))
    if len(unique) > POLICY_RECEIPT_MAX_REASON_CODES:
        raise PolicyReceiptError("too_many_entries", "reason_codes")
    return unique


def _evidence(value: Any) -> tuple[EvidenceRef, ...]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise PolicyReceiptError("evidence_invalid", "evidence")
    refs = list(value)
    if any(not isinstance(ref, EvidenceRef) for ref in refs):
        raise PolicyReceiptError("evidence_invalid", "evidence")
    unique = {ref.to_json(): ref for ref in refs}
    if len(unique) > POLICY_RECEIPT_MAX_ENTRIES:
        raise PolicyReceiptError("too_many_entries", "evidence")
    return tuple(sorted(unique.values(), key=EvidenceRef.sort_key))


def _key_material(key: Any) -> bytes:
    if isinstance(key, str):
        key = key.encode("utf-8")
    if not isinstance(key, (bytes, bytearray)) or not key:
        raise PolicyReceiptError("signing_key_missing")
    return bytes(key)


__all__ = [
    "POLICY_RECEIPT_MAX_ENTRIES",
    "POLICY_RECEIPT_MAX_REASON_CODES",
    "POLICY_RECEIPT_PROJECTIONS",
    "POLICY_RECEIPT_SCHEMA_NAME",
    "POLICY_RECEIPT_SCHEMA_VERSION",
    "POLICY_RECEIPT_SIGNATURE_ALGORITHM",
    "NOT_RECORDED_STATUS",
    "RECEIPT_INVALID",
    "RECEIPT_NOT_RECORDED",
    "RECEIPT_UNSIGNED",
    "SIGNATURE_ALGORITHM_UNSUPPORTED",
    "SIGNATURE_KEY_MISMATCH",
    "SIGNATURE_MISMATCH",
    "VERIFICATION_REASON_CODES",
    "VERIFIED",
    "PolicyReceipt",
    "PolicyReceiptError",
    "PolicyReceiptProjection",
    "PolicyReceiptProjectionRegistry",
    "PolicyReceiptVerification",
    "ReceiptPolicy",
    "ReceiptSignature",
    "SupportsPolicyReceipt",
    "canonical_receipt_bytes",
    "is_not_recorded_receipt",
    "not_recorded_receipt",
    "project_policy_receipt",
    "receipt_digest",
    "register_policy_receipt_projection",
    "sign_policy_receipt",
    "verify_policy_receipt",
]
