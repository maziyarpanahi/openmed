"""Signed, offline-verifiable evidence for private training rounds.

A release claim about a private training round is not defensible when the
round configuration, privacy accounting, aggregation, evaluation and operator
decisions are unauthenticated logs. This module binds the six pieces of
evidence a round produces into one signed record:

``round_manifest``
    The round's configuration manifest.
``client_quorum``
    Whether the aggregate participant quorum was met.
``privacy_account``
    The privacy accountant state after the round and whether it stayed within
    budget.
``aggregate_commitment``
    The commitment to the aggregated update.
``test_results``
    The round's evaluation and test results.
``final_checkpoint``
    The checkpoint the round produced.

Producers are not imported. Each piece arrives as a :class:`RoundEvidenceItem`:
a component name, the ``sha256:`` digest and schema identifier of the
producer's artifact, and a controlled outcome. The record never holds client
or site identities, per-client metrics, epsilon values, paths or other raw
values, so it can leave the coordinator.

Signing uses HMAC-SHA256 over the canonical JSON of the record (the same
scheme as :meth:`openmed.core.audit.AuditReport.sign`) with a key from a
caller-supplied :class:`openmed.core.key_provider.KeyProvider`. OpenMed ships
no key. Verification is offline and honours the provider's key lifecycle:
after a rotation the previous key verifies older evidence (``decrypt_only``),
while a retired or revoked key fails with a stable reason code.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from openmed.core.errors import LegacyRootedError
from openmed.core.key_provider import (
    KeyProvider,
    KeyProviderError,
    KeyRetiredError,
    KeyRevokedError,
    require_decryption_key,
    require_encryption_key,
)
from openmed.core.portable_bundle import PortableBundleError, canonical_json_bytes

PRIVATE_ROUND_EVIDENCE_SCHEMA_VERSION: Final = (
    "openmed.compliance.private_round_evidence.v1"
)
PRIVATE_ROUND_EVIDENCE_KEY_PURPOSE: Final = "private-round-evidence"
SIGNATURE_ALGORITHM: Final = "HMAC-SHA256"

ROUND_MANIFEST: Final = "round_manifest"
CLIENT_QUORUM: Final = "client_quorum"
PRIVACY_ACCOUNT: Final = "privacy_account"
AGGREGATE_COMMITMENT: Final = "aggregate_commitment"
TEST_RESULTS: Final = "test_results"
FINAL_CHECKPOINT: Final = "final_checkpoint"
ROUND_EVIDENCE_COMPONENTS: Final = (
    ROUND_MANIFEST,
    CLIENT_QUORUM,
    PRIVACY_ACCOUNT,
    AGGREGATE_COMMITMENT,
    TEST_RESULTS,
    FINAL_CHECKPOINT,
)
COMPONENT_OUTCOMES: Final[Mapping[str, frozenset[str]]] = {
    ROUND_MANIFEST: frozenset({"recorded"}),
    CLIENT_QUORUM: frozenset({"met", "not_met"}),
    PRIVACY_ACCOUNT: frozenset({"within_budget", "exceeded"}),
    AGGREGATE_COMMITMENT: frozenset({"recorded"}),
    TEST_RESULTS: frozenset({"passed", "failed"}),
    FINAL_CHECKPOINT: frozenset({"recorded"}),
}
_FAILING_OUTCOMES: Final = {
    (CLIENT_QUORUM, "not_met"): "quorum_not_met",
    (PRIVACY_ACCOUNT, "exceeded"): "privacy_budget_exceeded",
    (TEST_RESULTS, "failed"): "tests_failed",
}

ACCEPTED: Final = "accepted"
REJECTED: Final = "rejected"

VERIFIED: Final = "verified"
EVIDENCE_INVALID: Final = "evidence_invalid"
EVIDENCE_UNSIGNED: Final = "evidence_unsigned"
SIGNATURE_ALGORITHM_UNSUPPORTED: Final = "signature_algorithm_unsupported"
SIGNATURE_MISMATCH: Final = "signature_mismatch"
KEY_UNAVAILABLE: Final = "key_unavailable"
KEY_RETIRED: Final = "key_retired"
KEY_REVOKED: Final = "key_revoked"
MANIFEST_MISMATCH: Final = "manifest_mismatch"
VERIFICATION_REASON_CODES: Final = (
    VERIFIED,
    EVIDENCE_INVALID,
    EVIDENCE_UNSIGNED,
    SIGNATURE_ALGORITHM_UNSUPPORTED,
    SIGNATURE_MISMATCH,
    KEY_UNAVAILABLE,
    KEY_RETIRED,
    KEY_REVOKED,
    MANIFEST_MISMATCH,
)

_DIGEST_RE: Final = re.compile(r"sha256:[0-9a-f]{64}")
_SCHEMA_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_TIMESTAMP_RE: Final = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"
)
_KEY_ID_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_SIGNATURE_VALUE_RE: Final = re.compile(r"[0-9a-f]{64}")
_MAX_ROUND_INDEX: Final = 1_000_000_000

_ITEM_FIELDS: Final = frozenset({"component", "digest", "outcome", "schema"})
_SIGNATURE_FIELDS: Final = frozenset({"algorithm", "key_id", "value"})
_RECORD_FIELDS: Final = frozenset(
    {
        "decision",
        "issued_at",
        "items",
        "reason_codes",
        "round_index",
        "schema_version",
        "signature",
    }
)


class PrivateRoundEvidenceError(ValueError, LegacyRootedError):
    """Value-free error for malformed round evidence or unusable keys.

    Attributes:
        reason_code: Stable reason, such as ``component_missing``.
        field: Name of the offending known field, or ``None``.
    """

    def __init__(
        self,
        reason_code: str = "private_round_evidence_invalid",
        field: str | None = None,
    ) -> None:
        self.reason_code = reason_code
        self.field = field
        super().__init__(reason_code if field is None else f"{field}: {reason_code}")


@dataclass(frozen=True, slots=True)
class RoundEvidenceItem:
    """One digest-only piece of round evidence.

    Attributes:
        component: One of :data:`ROUND_EVIDENCE_COMPONENTS`.
        digest: ``sha256:`` digest of the producer's canonical artifact.
        schema: Schema identifier of that artifact.
        outcome: Controlled outcome allowed for the component (see
            :data:`COMPONENT_OUTCOMES`).
    """

    component: str
    digest: str
    schema: str
    outcome: str = "recorded"

    def __post_init__(self) -> None:
        if self.component not in COMPONENT_OUTCOMES:
            raise PrivateRoundEvidenceError("component_unknown", "component")
        _require(_DIGEST_RE, self.digest, "digest", "digest_invalid")
        _require(_SCHEMA_RE, self.schema, "schema", "schema_invalid")
        if self.outcome not in COMPONENT_OUTCOMES[self.component]:
            raise PrivateRoundEvidenceError("outcome_invalid", "outcome")

    def to_dict(self) -> dict[str, str]:
        """Return the JSON object."""

        return {
            "component": self.component,
            "digest": self.digest,
            "outcome": self.outcome,
            "schema": self.schema,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RoundEvidenceItem":
        """Parse one strict item object."""

        _exact(payload, _ITEM_FIELDS, "items")
        return cls(
            component=payload["component"],
            digest=payload["digest"],
            schema=payload["schema"],
            outcome=payload["outcome"],
        )


@dataclass(frozen=True, slots=True)
class RoundEvidenceSignature:
    """HMAC-SHA256 signature, shaped like ``AuditSignature``."""

    key_id: str
    value: str
    algorithm: str = SIGNATURE_ALGORITHM

    def __post_init__(self) -> None:
        _require(_KEY_ID_RE, self.key_id, "signature.key_id", "key_id_invalid")
        if self.algorithm != SIGNATURE_ALGORITHM:
            raise PrivateRoundEvidenceError(
                SIGNATURE_ALGORITHM_UNSUPPORTED, "signature"
            )
        _require(
            _SIGNATURE_VALUE_RE, self.value, "signature.value", "signature_invalid"
        )

    def to_dict(self) -> dict[str, str]:
        """Return the JSON object."""

        return {"algorithm": self.algorithm, "key_id": self.key_id, "value": self.value}


@dataclass(frozen=True, slots=True)
class PrivateRoundEvidence:
    """Signed evidence for one private training round.

    Build it with :func:`build_private_round_evidence`, then sign it with
    :func:`sign_private_round_evidence`.

    Attributes:
        round_index: Non-negative round number within the training run.
        items: Exactly one item per component, in canonical order.
        decision: ``accepted`` when quorum was met, the privacy account stayed
            within budget and tests passed; ``rejected`` otherwise.
        reason_codes: Sorted codes for each failing outcome.
        issued_at: Caller-supplied UTC time (``YYYY-MM-DDTHH:MM:SSZ``).
        signature: HMAC signature, or ``None`` before signing.
        schema_version: Record schema identifier.
    """

    round_index: int
    items: tuple[RoundEvidenceItem, ...]
    decision: str
    reason_codes: tuple[str, ...]
    issued_at: str
    signature: RoundEvidenceSignature | None = None
    schema_version: str = PRIVATE_ROUND_EVIDENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != PRIVATE_ROUND_EVIDENCE_SCHEMA_VERSION:
            raise PrivateRoundEvidenceError(
                "schema_version_unsupported", "schema_version"
            )
        if type(self.round_index) is not int or not (
            0 <= self.round_index <= _MAX_ROUND_INDEX
        ):
            raise PrivateRoundEvidenceError("round_index_invalid", "round_index")
        items = _canonical_items(self.items)
        object.__setattr__(self, "items", items)
        decision, reasons = _decide(items)
        if self.decision != decision or tuple(self.reason_codes) != reasons:
            raise PrivateRoundEvidenceError("decision_inconsistent", "decision")
        object.__setattr__(self, "reason_codes", reasons)
        _require(_TIMESTAMP_RE, self.issued_at, "issued_at", "timestamp_invalid")
        if self.signature is not None and not isinstance(
            self.signature, RoundEvidenceSignature
        ):
            raise PrivateRoundEvidenceError("signature_invalid", "signature")

    def item(self, component: str) -> RoundEvidenceItem:
        """Return the item for ``component``."""

        for item in self.items:
            if item.component == component:
                return item
        raise PrivateRoundEvidenceError("component_unknown", "component")

    @property
    def manifest_digest(self) -> str:
        """Digest of the round manifest the evidence is bound to."""

        return self.item(ROUND_MANIFEST).digest

    def unsigned_dict(self) -> dict[str, Any]:
        """Return the signed payload: the record without ``signature``."""

        return {
            "decision": self.decision,
            "issued_at": self.issued_at,
            "items": [item.to_dict() for item in self.items],
            "reason_codes": list(self.reason_codes),
            "round_index": self.round_index,
            "schema_version": self.schema_version,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the complete JSON object; unsigned records carry ``null``."""

        payload = self.unsigned_dict()
        payload["signature"] = (
            None if self.signature is None else self.signature.to_dict()
        )
        return payload

    def to_json(self) -> str:
        """Return canonical JSON text."""

        return _canonical(self.to_dict()).decode("utf-8")

    @property
    def evidence_digest(self) -> str:
        """``sha256:`` digest of the unsigned canonical record."""

        return "sha256:" + hashlib.sha256(_canonical(self.unsigned_dict())).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PrivateRoundEvidence":
        """Parse one strict record mapping.

        Raises:
            PrivateRoundEvidenceError: An unknown, missing or malformed member.
                Messages name the field and reason, never the value.
        """

        _exact(payload, _RECORD_FIELDS, None)
        items, reasons, signature = (
            payload["items"],
            payload["reason_codes"],
            payload["signature"],
        )
        if not isinstance(items, list) or not isinstance(reasons, list):
            raise PrivateRoundEvidenceError("record_invalid")
        parsed_items = tuple(RoundEvidenceItem.from_dict(item) for item in items)
        if [item.to_dict() for item in parsed_items] != [
            item.to_dict() for item in _canonical_items(parsed_items)
        ]:
            raise PrivateRoundEvidenceError("record_not_canonical", "items")
        if signature is not None:
            _exact(signature, _SIGNATURE_FIELDS, "signature")
            signature = RoundEvidenceSignature(
                key_id=signature["key_id"],
                value=signature["value"],
                algorithm=signature["algorithm"],
            )
        return cls(
            round_index=payload["round_index"],
            items=parsed_items,
            decision=payload["decision"],
            reason_codes=tuple(reasons),
            issued_at=payload["issued_at"],
            signature=signature,
            schema_version=payload["schema_version"],
        )


@dataclass(frozen=True, slots=True)
class RoundEvidenceVerification:
    """Outcome of :func:`verify_private_round_evidence`.

    Attributes:
        valid: ``True`` only when every check passed.
        reason_code: One of :data:`VERIFICATION_REASON_CODES`.
        key_id: Key id recorded on the evidence, when it parsed.
    """

    valid: bool
    reason_code: str
    key_id: str | None = None

    def __bool__(self) -> bool:
        return self.valid


def build_private_round_evidence(
    items: Iterable[RoundEvidenceItem],
    *,
    round_index: int,
    issued_at: str,
) -> PrivateRoundEvidence:
    """Assemble unsigned round evidence and derive its decision.

    Args:
        items: One :class:`RoundEvidenceItem` per component, in any order.
        round_index: Non-negative round number.
        issued_at: Injected UTC time; the module never reads a clock.

    Returns:
        Unsigned evidence; sign it with :func:`sign_private_round_evidence`.

    Raises:
        PrivateRoundEvidenceError: ``component_missing`` or
            ``component_duplicate`` for an incomplete item set.
    """

    canonical = _canonical_items(items)
    decision, reasons = _decide(canonical)
    return PrivateRoundEvidence(
        round_index=round_index,
        items=canonical,
        decision=decision,
        reason_codes=reasons,
        issued_at=issued_at,
    )


def sign_private_round_evidence(
    evidence: PrivateRoundEvidence,
    key_provider: KeyProvider,
    *,
    purpose: str = PRIVATE_ROUND_EVIDENCE_KEY_PURPOSE,
) -> PrivateRoundEvidence:
    """Sign evidence with the provider's active key for ``purpose``.

    Raises:
        PrivateRoundEvidenceError: ``signing_key_unavailable``,
            ``signing_key_retired`` or ``signing_key_revoked`` when the
            provider has no usable active key.
    """

    if not isinstance(evidence, PrivateRoundEvidence):
        raise PrivateRoundEvidenceError("record_invalid")
    try:
        key = require_encryption_key(key_provider.active_key(purpose), purpose=purpose)
    except KeyRevokedError:
        raise PrivateRoundEvidenceError("signing_key_revoked") from None
    except KeyRetiredError:
        raise PrivateRoundEvidenceError("signing_key_retired") from None
    except (KeyProviderError, AttributeError, TypeError):
        raise PrivateRoundEvidenceError("signing_key_unavailable") from None
    signature = RoundEvidenceSignature(
        key_id=key.key_id,
        value=_hmac(key.material, evidence.unsigned_dict()),
    )
    return PrivateRoundEvidence(
        round_index=evidence.round_index,
        items=evidence.items,
        decision=evidence.decision,
        reason_codes=evidence.reason_codes,
        issued_at=evidence.issued_at,
        signature=signature,
    )


def verify_private_round_evidence(
    evidence: PrivateRoundEvidence | Mapping[str, Any],
    key_provider: KeyProvider,
    *,
    expected_manifest_digest: str | None = None,
    purpose: str = PRIVATE_ROUND_EVIDENCE_KEY_PURPOSE,
) -> RoundEvidenceVerification:
    """Verify signed round evidence offline.

    Args:
        evidence: The record or its JSON object.
        key_provider: Caller-supplied provider that resolves the signing key
            id and reports its lifecycle state.
        expected_manifest_digest: When given, the evidence must be bound to
            this round-manifest digest.
        purpose: Key purpose the signing key must belong to.

    Returns:
        The outcome with a stable reason code; it never raises for bad
        evidence.
    """

    try:
        record = (
            PrivateRoundEvidence.from_dict(evidence.to_dict())
            if isinstance(evidence, PrivateRoundEvidence)
            else PrivateRoundEvidence.from_dict(evidence)
        )
    except PrivateRoundEvidenceError as error:
        if error.reason_code == SIGNATURE_ALGORITHM_UNSUPPORTED:
            return RoundEvidenceVerification(False, SIGNATURE_ALGORITHM_UNSUPPORTED)
        return RoundEvidenceVerification(False, EVIDENCE_INVALID)
    except (TypeError, KeyError):
        return RoundEvidenceVerification(False, EVIDENCE_INVALID)
    signature = record.signature
    if signature is None:
        return RoundEvidenceVerification(False, EVIDENCE_UNSIGNED)
    key_id = signature.key_id
    try:
        key = require_decryption_key(
            key_provider.resolve_key(key_id, purpose=purpose),
            purpose=purpose,
            key_id=key_id,
        )
    except KeyRevokedError:
        return RoundEvidenceVerification(False, KEY_REVOKED, key_id)
    except KeyRetiredError:
        return RoundEvidenceVerification(False, KEY_RETIRED, key_id)
    except (KeyProviderError, AttributeError, TypeError):
        return RoundEvidenceVerification(False, KEY_UNAVAILABLE, key_id)
    if not hmac.compare_digest(
        _hmac(key.material, record.unsigned_dict()), signature.value
    ):
        return RoundEvidenceVerification(False, SIGNATURE_MISMATCH, key_id)
    if (
        expected_manifest_digest is not None
        and record.manifest_digest != expected_manifest_digest
    ):
        return RoundEvidenceVerification(False, MANIFEST_MISMATCH, key_id)
    return RoundEvidenceVerification(True, VERIFIED, key_id)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _canonical_items(items: Iterable[Any]) -> tuple[RoundEvidenceItem, ...]:
    if isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Iterable):
        raise PrivateRoundEvidenceError("items_invalid", "items")
    collected = list(items)
    if any(not isinstance(item, RoundEvidenceItem) for item in collected):
        raise PrivateRoundEvidenceError("items_invalid", "items")
    by_component: dict[str, RoundEvidenceItem] = {}
    for item in collected:
        if item.component in by_component:
            raise PrivateRoundEvidenceError("component_duplicate", "items")
        by_component[item.component] = item
    if set(by_component) != set(ROUND_EVIDENCE_COMPONENTS):
        raise PrivateRoundEvidenceError("component_missing", "items")
    return tuple(by_component[name] for name in ROUND_EVIDENCE_COMPONENTS)


def _decide(items: tuple[RoundEvidenceItem, ...]) -> tuple[str, tuple[str, ...]]:
    reasons = sorted(
        code
        for item in items
        if (code := _FAILING_OUTCOMES.get((item.component, item.outcome)))
    )
    return (REJECTED if reasons else ACCEPTED), tuple(reasons)


def _canonical(payload: Any) -> bytes:
    try:
        return canonical_json_bytes(payload)
    except PortableBundleError:
        raise PrivateRoundEvidenceError("record_not_canonical") from None


def _hmac(material: bytes, payload: Mapping[str, Any]) -> str:
    return hmac.new(material, _canonical(payload), hashlib.sha256).hexdigest()


def _require(pattern: re.Pattern[str], value: Any, name: str, code: str) -> None:
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise PrivateRoundEvidenceError(code, name)


def _exact(payload: Any, expected: frozenset[str], name: str | None) -> None:
    if not isinstance(payload, Mapping):
        raise PrivateRoundEvidenceError("record_invalid", name)
    if any(not isinstance(key, str) or key not in expected for key in payload):
        raise PrivateRoundEvidenceError("field_unknown", name)
    for member in sorted(expected):
        if member not in payload:
            qualified = member if name is None else f"{name}.{member}"
            raise PrivateRoundEvidenceError("field_missing", qualified)


__all__ = [
    "ACCEPTED",
    "AGGREGATE_COMMITMENT",
    "CLIENT_QUORUM",
    "COMPONENT_OUTCOMES",
    "EVIDENCE_INVALID",
    "EVIDENCE_UNSIGNED",
    "FINAL_CHECKPOINT",
    "KEY_RETIRED",
    "KEY_REVOKED",
    "KEY_UNAVAILABLE",
    "MANIFEST_MISMATCH",
    "PRIVACY_ACCOUNT",
    "PRIVATE_ROUND_EVIDENCE_KEY_PURPOSE",
    "PRIVATE_ROUND_EVIDENCE_SCHEMA_VERSION",
    "REJECTED",
    "ROUND_EVIDENCE_COMPONENTS",
    "ROUND_MANIFEST",
    "SIGNATURE_ALGORITHM",
    "SIGNATURE_ALGORITHM_UNSUPPORTED",
    "SIGNATURE_MISMATCH",
    "TEST_RESULTS",
    "VERIFICATION_REASON_CODES",
    "VERIFIED",
    "PrivateRoundEvidence",
    "PrivateRoundEvidenceError",
    "RoundEvidenceItem",
    "RoundEvidenceSignature",
    "RoundEvidenceVerification",
    "build_private_round_evidence",
    "sign_private_round_evidence",
    "verify_private_round_evidence",
]
