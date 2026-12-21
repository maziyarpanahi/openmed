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

The wire shape is the canonical v4.0 contract, so shared receipt verifiers
understand it and other evidence packets can cite it: each piece of evidence
is a digest-kind :class:`~openmed.core.schemas.evidence_ref.EvidenceRef` and
the round outcome is one :class:`~openmed.core.schemas.policy_receipt.PolicyReceipt`
(``receipt_type`` ``private_learning.round_evidence``). No private-round
schema of its own is registered. :class:`PrivateRoundEvidence` is a thin
read-only view over that receipt.

Producers are not imported. Each piece arrives as a :class:`RoundEvidenceItem`:
a component name, the ``sha256:`` digest and schema identifier of the
producer's artifact, and a controlled outcome. The receipt never holds client
or site identities, per-site metrics, epsilon values, paths or other raw
values, so it can leave the coordinator.

Signing is the receipt's HMAC-SHA256 over its canonical bytes, with a key from
a caller-supplied :class:`openmed.core.key_provider.KeyProvider`. OpenMed ships
no key. Verification is offline and honours the provider's key lifecycle:
after a rotation the previous key verifies older evidence (``decrypt_only``),
while a retired or revoked key fails with a stable reason code.
"""

from __future__ import annotations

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
from openmed.core.schemas.evidence_ref import (
    EVIDENCE_REF_KIND_DIGEST,
    EvidenceRef,
    EvidenceRefError,
)
from openmed.core.schemas.policy_receipt import VERIFIED as RECEIPT_VERIFIED
from openmed.core.schemas.policy_receipt import (
    PolicyReceipt,
    PolicyReceiptError,
    ReceiptSignature,
    verify_policy_receipt,
)

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

PRIVATE_ROUND_EVIDENCE_SCHEMA_VERSION: Final = (
    "openmed.compliance.private_round_evidence.v2"
)
PRIVATE_ROUND_EVIDENCE_RECEIPT_TYPE: Final = "private_learning.round_evidence"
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
_MAX_ROUND_INDEX: Final = 1_000_000_000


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

    def to_evidence_ref(self) -> EvidenceRef:
        """Return the digest-kind reference for this item.

        The component is the ``evidence_type`` and the schema is the
        ``evidence_schema``; the outcome is recorded on the receipt.
        """

        return EvidenceRef.for_digest(
            self.component, self.digest, evidence_schema=self.schema
        )


@dataclass(frozen=True, slots=True)
class PrivateRoundEvidence:
    """Read-only view over the signed round :class:`PolicyReceipt`.

    The receipt is the only wire shape: :meth:`to_dict` returns it and
    :meth:`from_dict` parses it. Build evidence with
    :func:`build_private_round_evidence`, then sign it with
    :func:`sign_private_round_evidence`.

    Attributes:
        receipt: The canonical round receipt.
    """

    receipt: PolicyReceipt

    def __post_init__(self) -> None:
        if not isinstance(self.receipt, PolicyReceipt):
            raise PrivateRoundEvidenceError("receipt_invalid", "receipt")
        _items_from_receipt(self.receipt)

    @property
    def items(self) -> tuple[RoundEvidenceItem, ...]:
        """The six items in canonical component order."""

        return _items_from_receipt(self.receipt)

    def item(self, component: str) -> RoundEvidenceItem:
        """Return the item for ``component``."""

        for item in self.items:
            if item.component == component:
                return item
        raise PrivateRoundEvidenceError("component_unknown", "component")

    @property
    def round_index(self) -> int:
        """Non-negative round number within the training run."""

        return self.receipt.counts["round_index"]

    @property
    def decision(self) -> str:
        """``accepted`` or ``rejected``."""

        return self.receipt.decision

    @property
    def reason_codes(self) -> tuple[str, ...]:
        """Sorted codes for each failing outcome."""

        return self.receipt.reason_codes

    @property
    def issued_at(self) -> str:
        """Caller-supplied UTC time."""

        return self.receipt.issued_at or ""

    @property
    def signature(self) -> ReceiptSignature | None:
        """The receipt signature, or ``None`` before signing."""

        return self.receipt.signature

    @property
    def manifest_digest(self) -> str:
        """Digest of the round manifest the evidence is bound to."""

        return self.receipt.digests[ROUND_MANIFEST]

    @property
    def evidence_digest(self) -> str:
        """Digest of the unsigned receipt, for citing this round elsewhere."""

        return self.receipt.receipt_digest

    def to_policy_receipt(self) -> PolicyReceipt:
        """Return the canonical receipt (``SupportsPolicyReceipt``)."""

        return self.receipt

    def unsigned_dict(self) -> dict[str, Any]:
        """Return the signed payload: the receipt without ``signature``."""

        return self.receipt.unsigned_dict()

    def to_dict(self) -> dict[str, Any]:
        """Return the receipt JSON object; unsigned receipts carry ``null``."""

        return self.receipt.to_dict()

    def to_json(self) -> str:
        """Return the receipt's canonical JSON text."""

        return self.receipt.to_json()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PrivateRoundEvidence":
        """Parse a round receipt strictly.

        Raises:
            PrivateRoundEvidenceError: The receipt does not parse against the
                ``policy_receipt`` contract (``receipt_invalid``, or
                ``signature_algorithm_unsupported``) or is not a well-formed
                round receipt (``receipt_shape_invalid``).
        """

        try:
            receipt = PolicyReceipt.from_dict(payload)
        except PolicyReceiptError as error:
            code = (
                SIGNATURE_ALGORITHM_UNSUPPORTED
                if error.reason_code == SIGNATURE_ALGORITHM_UNSUPPORTED
                else "receipt_invalid"
            )
            raise PrivateRoundEvidenceError(code) from None
        except (EvidenceRefError, TypeError, KeyError):
            raise PrivateRoundEvidenceError("receipt_invalid") from None
        return cls(receipt)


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
    """Assemble the unsigned round receipt and derive its decision.

    Args:
        items: One :class:`RoundEvidenceItem` per component, in any order.
        round_index: Non-negative round number.
        issued_at: Injected UTC time (``YYYY-MM-DDTHH:MM:SSZ``); the module
            never reads a clock.

    Returns:
        Unsigned evidence; sign it with :func:`sign_private_round_evidence`.

    Raises:
        PrivateRoundEvidenceError: ``component_missing`` or
            ``component_duplicate`` for an incomplete item set,
            ``round_index_invalid`` or ``timestamp_invalid``.
    """

    canonical = _canonical_items(items)
    if type(round_index) is not int or not 0 <= round_index <= _MAX_ROUND_INDEX:
        raise PrivateRoundEvidenceError("round_index_invalid", "round_index")
    decision, reasons = _decide(canonical)
    try:
        receipt = PolicyReceipt(
            receipt_type=PRIVATE_ROUND_EVIDENCE_RECEIPT_TYPE,
            decision=decision,
            source_schema=PRIVATE_ROUND_EVIDENCE_SCHEMA_VERSION,
            reason_codes=reasons,
            counts={"round_index": round_index},
            digests={ROUND_MANIFEST: canonical[0].digest},
            labels={item.component: item.outcome for item in canonical},
            evidence=tuple(item.to_evidence_ref() for item in canonical),
            issued_at=issued_at,
        )
    except PolicyReceiptError as error:
        code = "timestamp_invalid" if error.field == "issued_at" else "receipt_invalid"
        raise PrivateRoundEvidenceError(code, error.field) from None
    return PrivateRoundEvidence(receipt)


def sign_private_round_evidence(
    evidence: PrivateRoundEvidence,
    key_provider: KeyProvider,
    *,
    purpose: str = PRIVATE_ROUND_EVIDENCE_KEY_PURPOSE,
) -> PrivateRoundEvidence:
    """Sign the round receipt with the provider's active key for ``purpose``.

    Raises:
        PrivateRoundEvidenceError: ``signing_key_unavailable``,
            ``signing_key_retired`` or ``signing_key_revoked`` when the
            provider has no usable active key; ``key_id_invalid`` when the
            key id does not fit the receipt signature grammar.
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
    try:
        signed = evidence.receipt.sign(key.material, key_id=key.key_id)
    except PolicyReceiptError:
        raise PrivateRoundEvidenceError("key_id_invalid") from None
    return PrivateRoundEvidence(signed)


def verify_private_round_evidence(
    evidence: PrivateRoundEvidence | Mapping[str, Any],
    key_provider: KeyProvider,
    *,
    expected_manifest_digest: str | None = None,
    purpose: str = PRIVATE_ROUND_EVIDENCE_KEY_PURPOSE,
) -> RoundEvidenceVerification:
    """Verify a signed round receipt offline.

    Args:
        evidence: The view or the receipt's JSON object.
        key_provider: Caller-supplied provider that resolves the signing key
            id and reports its lifecycle state.
        expected_manifest_digest: When given, the receipt must be bound to
            this round-manifest digest.
        purpose: Key purpose the signing key must belong to.

    Returns:
        The outcome with a stable reason code; it never raises for bad
        evidence.
    """

    try:
        record = PrivateRoundEvidence.from_dict(
            evidence.to_dict()
            if isinstance(evidence, PrivateRoundEvidence)
            else evidence
        )
    except PrivateRoundEvidenceError as error:
        if error.reason_code == SIGNATURE_ALGORITHM_UNSUPPORTED:
            return RoundEvidenceVerification(False, SIGNATURE_ALGORITHM_UNSUPPORTED)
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
    result = verify_policy_receipt(record.receipt, key.material, key_id=key_id)
    if result.reason_code != RECEIPT_VERIFIED:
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


def _items_from_receipt(receipt: PolicyReceipt) -> tuple[RoundEvidenceItem, ...]:
    """Rebuild and check the items of a round receipt; fail closed."""

    refs = {ref.evidence_type: ref for ref in receipt.evidence}
    if (
        receipt.receipt_type != PRIVATE_ROUND_EVIDENCE_RECEIPT_TYPE
        or receipt.source_schema != PRIVATE_ROUND_EVIDENCE_SCHEMA_VERSION
        or receipt.policy is not None
        or receipt.issued_at is None
        or set(receipt.counts) != {"round_index"}
        or receipt.counts["round_index"] > _MAX_ROUND_INDEX
        or receipt.count_bands
        or receipt.flags
        or len(receipt.evidence) != len(ROUND_EVIDENCE_COMPONENTS)
        or set(refs) != set(ROUND_EVIDENCE_COMPONENTS)
        or set(receipt.labels) != set(ROUND_EVIDENCE_COMPONENTS)
        or any(
            ref.kind != EVIDENCE_REF_KIND_DIGEST
            or ref.media_type is not None
            or ref.locator is not None
            or ref.evidence_schema is None
            for ref in refs.values()
        )
    ):
        raise PrivateRoundEvidenceError("receipt_shape_invalid")
    try:
        items = tuple(
            RoundEvidenceItem(
                component=name,
                digest=refs[name].digest,
                schema=refs[name].evidence_schema or "",
                outcome=receipt.labels[name],
            )
            for name in ROUND_EVIDENCE_COMPONENTS
        )
    except PrivateRoundEvidenceError:
        raise PrivateRoundEvidenceError("receipt_shape_invalid") from None
    if receipt.digests != {ROUND_MANIFEST: items[0].digest} or (
        (receipt.decision, receipt.reason_codes) != _decide(items)
    ):
        raise PrivateRoundEvidenceError("receipt_shape_invalid")
    return items


def _require(pattern: re.Pattern[str], value: Any, name: str, code: str) -> None:
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise PrivateRoundEvidenceError(code, name)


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
    "PRIVATE_ROUND_EVIDENCE_RECEIPT_TYPE",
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
    "RoundEvidenceVerification",
    "build_private_round_evidence",
    "sign_private_round_evidence",
    "verify_private_round_evidence",
]
