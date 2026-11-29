"""Record consent withdrawal across private-training rounds.

A site, or one data subject at a site, can withdraw consent for private
training. :class:`ConsentWithdrawalRegister` records each withdrawal as an
opaque, hash-chained :class:`ConsentWithdrawalTombstone` that blocks every
later round for the withdrawn consent scope, and
:func:`assess_withdrawal_impact` walks checkpoint lineage by digest to find the
rounds, aggregates and released adapters a past contribution reached.

The register reuses OpenMed's consent machinery instead of a new consent
model. Consent scopes and revisions are fingerprinted with
:func:`~openmed.clinical.consent_cache.fingerprint_consent_scope` and
:func:`~openmed.clinical.consent_cache.fingerprint_consent_revision`, a
:class:`~openmed.clinical.consent_cache.ConsentCache` passed to
:meth:`ConsentWithdrawalRegister.record` is revoked for the same scope so cached
derived outputs are invalidated, a signed
:class:`~openmed.mcp.consent_receipts.ConsentReceipt` with a ``deny`` decision
can serve as withdrawal evidence (only its digest is kept), and a blocked site
maps to :attr:`~openmed.compliance.data_use.DataUseTag.CONSENT_WITHDRAWN` so a
compiled training-use policy denies every stage.

Withdrawal does not unlearn. A contribution that already reached an aggregate
cannot, in general, be removed mathematically, so the impact report classifies
remediation as ``no_action``, ``adapter_removal``, ``retrain`` or
``unsupported`` and always states that limitation. Checkpoint lineage (#2835)
is consumed through the :class:`LineageNode` protocol.

Tombstones, decisions and reports hold only opaque ``sha256:`` references,
round numbers, counts and closed codes. Raw consent scopes, subject or site
names and evidence content are never stored, and errors carry codes and field
names only. The module is deterministic and makes no network call.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from threading import RLock
from typing import Any, Final, Protocol, runtime_checkable

from openmed.clinical.consent_cache import (
    ConsentCache,
    fingerprint_consent_revision,
    fingerprint_consent_scope,
)
from openmed.compliance.data_use import DataUseTag
from openmed.compliance.governance.training_use_policy import TrainingUseTerms
from openmed.core.errors import LegacyRootedError
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

CONSENT_WITHDRAWAL_SCHEMA_VERSION: Final = (
    "openmed.compliance.governance.consent_withdrawal.v1"
)
WITHDRAWAL_IMPACT_SCHEMA_VERSION: Final = (
    "openmed.compliance.governance.withdrawal_impact.v1"
)
MAX_WITHDRAWAL_ROUND: Final = 1_000_000
MAX_TOMBSTONES: Final = 100_000
MAX_LINEAGE_NODES: Final = 10_000
MAX_LINEAGE_PARENTS: Final = 32
LINEAGE_KINDS: Final = frozenset(
    {"base_model", "round_manifest", "aggregate", "released_adapter"}
)

_TOMBSTONE_DOMAIN: Final = b"openmed.compliance.governance.withdrawal_tombstone.v1\0"
_EVIDENCE_DOMAIN: Final = b"openmed.compliance.governance.withdrawal_evidence.v1\0"
_REPORT_DOMAIN: Final = b"openmed.compliance.governance.withdrawal_impact.v1\0"
_DIGEST_RE: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_TOMBSTONE_FIELDS: Final = frozenset(
    {
        "consent_revision_fingerprint",
        "consent_scope_fingerprint",
        "digest",
        "effective_round",
        "evidence_digest",
        "previous_digest",
        "scope",
        "sequence",
        "site_ref",
        "subject_ref",
    }
)


class WithdrawalScope(str, Enum):
    """Who withdrew consent."""

    SITE = "site"
    SUBJECT = "subject"


class ParticipationReason(str, Enum):
    """Closed reason codes for a participation check."""

    ALLOWED = "allowed"
    SITE_WITHDRAWN = "site_withdrawn"
    SUBJECT_WITHDRAWN = "subject_withdrawn"


class RemediationClass(str, Enum):
    """Remediation a withdrawal impact report recommends."""

    NO_ACTION = "no_action"
    ADAPTER_REMOVAL = "adapter_removal"
    RETRAIN = "retrain"
    UNSUPPORTED = "unsupported"


class WithdrawalEvidence(str, Enum):
    """Closed evidence codes that justify a remediation class."""

    NO_RECORDED_CONTRIBUTION = "no_recorded_contribution"
    AFFECTED_ARTIFACTS_TERMINAL = "affected_artifacts_terminal"
    AFFECTED_ARTIFACT_REUSED_DOWNSTREAM = "affected_artifact_reused_downstream"
    CONTRIBUTION_NOT_RELEASED = "contribution_not_released"
    CONTRIBUTION_AFTER_WITHDRAWAL = "contribution_after_withdrawal"
    LINEAGE_INCOMPLETE = "lineage_incomplete"
    LINEAGE_INVALID = "lineage_invalid"
    ARTIFACT_BEYOND_CONTROL = "artifact_beyond_control"


class WithdrawalLimitation(str, Enum):
    """Closed limitation codes every impact report states explicitly."""

    AGGREGATE_NOT_UNLEARNED = "aggregate_not_unlearned"
    RELIES_ON_RECORDED_CONTRIBUTIONS = "relies_on_recorded_contributions"
    CLASSIFICATION_ONLY = "classification_only"
    REMOVAL_AFFECTS_ALL_CONTRIBUTORS = "removal_affects_all_contributors"
    SUBJECT_MEMBERSHIP_ASSUMED = "subject_membership_assumed"
    RELEASED_COPIES_NOT_RECALLED = "released_copies_not_recalled"


class ConsentWithdrawalError(ValueError, LegacyRootedError):
    """Raised when a withdrawal, register or lineage input is invalid.

    Attributes:
        code: Stable machine-readable error code.
        field: Name of the offending field, or ``None``.

    The message is built from the code and field name only and never repeats a
    submitted value.
    """

    def __init__(self, code: str, field: str | None = None) -> None:
        self.code = code
        self.field = field
        suffix = "" if field is None else f" ({field})"
        super().__init__(f"consent withdrawal refused: {code}{suffix}")


@runtime_checkable
class WithdrawalEvidenceReceipt(Protocol):
    """Signed evidence of a withdrawal decision.

    :class:`openmed.mcp.consent_receipts.ConsentReceipt` satisfies this
    protocol. The receipt must carry a ``deny`` decision; only a
    domain-separated digest of its signed payload and signature is kept.
    """

    @property
    def decision(self) -> Any:
        """Return the receipt decision (``deny`` for a withdrawal)."""

    @property
    def signature(self) -> str:
        """Return the receipt signature."""

    def signing_payload(self) -> Mapping[str, Any]:
        """Return the signed receipt payload."""


@runtime_checkable
class LineageNode(Protocol):
    """One checkpoint-lineage node addressed by digest.

    :class:`~openmed.training.federated.checkpoint_lineage.CheckpointLineageNode`
    satisfies this protocol, and a validated
    :class:`~openmed.training.federated.checkpoint_lineage.CheckpointLineageGraph`
    iterates over such nodes. ``kind`` is one of :data:`LINEAGE_KINDS`;
    ``parent_digests`` are direct parents.
    """

    @property
    def digest(self) -> str:
        """Return the artifact's ``sha256:`` digest."""

    @property
    def kind(self) -> str:
        """Return the artifact kind."""

    @property
    def parent_digests(self) -> tuple[str, ...]:
        """Return the digests of the direct parents."""


@dataclass(frozen=True, slots=True)
class ConsentWithdrawalTombstone:
    """Opaque, hash-chained record that a consent scope was withdrawn.

    Attributes:
        scope: Whether the whole site or one subject withdrew.
        site_ref: Opaque ``sha256:`` site reference.
        subject_ref: Opaque ``sha256:`` subject reference for a subject
            withdrawal, else ``None``.
        consent_scope_fingerprint: Fingerprint of the withdrawn consent scope.
        consent_revision_fingerprint: Fingerprint of the withdrawn revision, or
            ``None`` when every revision of the scope is withdrawn.
        effective_round: First round sequence the withdrawal blocks.
        evidence_digest: Digest of the withdrawal evidence, or ``None``.
        sequence: One-based position in the register.
        previous_digest: Digest of the previous tombstone, or ``None``.
        digest: Domain-separated digest of every field above.
    """

    scope: WithdrawalScope
    site_ref: str
    subject_ref: str | None
    consent_scope_fingerprint: str
    consent_revision_fingerprint: str | None
    effective_round: int
    evidence_digest: str | None
    sequence: int
    previous_digest: str | None
    digest: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "scope", _enum_value(self.scope, WithdrawalScope, "scope")
        )
        _digest_value(self.site_ref, "site_ref")
        if self.scope is WithdrawalScope.SUBJECT:
            _digest_value(self.subject_ref, "subject_ref")
        elif self.subject_ref is not None:
            raise ConsentWithdrawalError("unexpected_subject_ref", "subject_ref")
        _digest_value(self.consent_scope_fingerprint, "consent_scope_fingerprint")
        _optional_digest(
            self.consent_revision_fingerprint, "consent_revision_fingerprint"
        )
        _round(self.effective_round, "effective_round")
        _optional_digest(self.evidence_digest, "evidence_digest")
        if type(self.sequence) is not int or not 1 <= self.sequence <= MAX_TOMBSTONES:
            raise ConsentWithdrawalError("invalid_integer", "sequence")
        if (self.sequence == 1) != (self.previous_digest is None):
            raise ConsentWithdrawalError("invalid_chain", "previous_digest")
        _optional_digest(self.previous_digest, "previous_digest")
        if _digest(_TOMBSTONE_DOMAIN, self._payload()) != self.digest:
            raise ConsentWithdrawalError("tombstone_digest_mismatch", "digest")

    @property
    def withdrawal_key(self) -> tuple[str, str, str | None, str, str | None]:
        """Return the tuple that identifies the same withdrawal."""

        return (
            self.scope.value,
            self.site_ref,
            self.subject_ref,
            self.consent_scope_fingerprint,
            self.consent_revision_fingerprint,
        )

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": CONSENT_WITHDRAWAL_SCHEMA_VERSION,
            "scope": self.scope.value,
            "site_ref": self.site_ref,
            "subject_ref": self.subject_ref,
            "consent_scope_fingerprint": self.consent_scope_fingerprint,
            "consent_revision_fingerprint": self.consent_revision_fingerprint,
            "effective_round": self.effective_round,
            "evidence_digest": self.evidence_digest,
            "sequence": self.sequence,
            "previous_digest": self.previous_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible tombstone with its digest."""

        payload = self._payload()
        del payload["schema_version"]
        payload["digest"] = self.digest
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ConsentWithdrawalTombstone:
        """Load a stored tombstone and verify its digest.

        Raises:
            ConsentWithdrawalError: If the mapping is malformed or does not
                match its digest.
        """

        if not isinstance(payload, Mapping):
            raise ConsentWithdrawalError("invalid_mapping", "tombstone")
        keys = set(payload)
        if any(type(key) is not str for key in keys) or keys != _TOMBSTONE_FIELDS:
            raise ConsentWithdrawalError("unsupported_field", "tombstone")
        return cls(**{name: payload[name] for name in _TOMBSTONE_FIELDS})


@dataclass(frozen=True, slots=True)
class ParticipationDecision:
    """Value-free answer to whether a site or subject may join a round.

    Attributes:
        round_index: Round sequence that was checked.
        reason: Closed reason code.
        tombstone_digests: Digests of the tombstones that block the request.
        excluded_subject_count: Withdrawn subjects the site must exclude
            locally when the site itself may still participate.
    """

    round_index: int
    reason: ParticipationReason
    tombstone_digests: tuple[str, ...] = ()
    excluded_subject_count: int = 0

    @property
    def allowed(self) -> bool:
        """Return whether participation is permitted."""

        return self.reason is ParticipationReason.ALLOWED

    @property
    def data_use_tags(self) -> tuple[DataUseTag, ...]:
        """Return ``(CONSENT_WITHDRAWN,)`` when blocked, else ``()``."""

        return () if self.allowed else (DataUseTag.CONSENT_WITHDRAWN,)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible decision."""

        return {
            "round_index": self.round_index,
            "decision": "allow" if self.allowed else "deny",
            "reason": self.reason.value,
            "tombstone_digests": list(self.tombstone_digests),
            "excluded_subject_count": self.excluded_subject_count,
        }


@dataclass(frozen=True, slots=True)
class RoundContribution:
    """Record that a site's data entered one round.

    Attributes:
        round_digest: Digest of the round's ``round_manifest`` lineage node.
        site_ref: Opaque ``sha256:`` site reference.
        round_index: Round sequence the contribution was made in.
        subject_ref: Opaque subject reference when the site records
            subject-level membership, or ``None`` for the whole site cohort.
    """

    round_digest: str
    site_ref: str
    round_index: int
    subject_ref: str | None = None

    def __post_init__(self) -> None:
        _digest_value(self.round_digest, "round_digest")
        _digest_value(self.site_ref, "site_ref")
        _round(self.round_index, "round_index")
        _optional_digest(self.subject_ref, "subject_ref")


@dataclass(frozen=True, slots=True)
class WithdrawalImpactReport:
    """Value-free lineage impact of one withdrawal and its remediation class.

    Attributes:
        tombstone_digest: Digest of the assessed tombstone.
        remediation: Recommended remediation class.
        evidence: Evidence codes supporting the class.
        limitations: Limitation codes that always accompany the class.
        contributed_round_digests: Round manifests the withdrawn data entered
            before the withdrawal took effect.
        post_withdrawal_round_digests: Round manifests recorded at or after
            the effective round, which the block should have prevented.
        affected_digests: Affected lineage digests grouped by kind.
        restart_digests: Unaffected parents to remove back to or retrain from.
    """

    tombstone_digest: str
    remediation: RemediationClass
    evidence: tuple[WithdrawalEvidence, ...]
    limitations: tuple[WithdrawalLimitation, ...]
    contributed_round_digests: tuple[str, ...] = ()
    post_withdrawal_round_digests: tuple[str, ...] = ()
    affected_digests: Mapping[str, tuple[str, ...]] | None = None
    restart_digests: tuple[str, ...] = ()

    def _payload(self) -> dict[str, Any]:
        affected = self.affected_digests or {}
        return {
            "schema_version": WITHDRAWAL_IMPACT_SCHEMA_VERSION,
            "tombstone_digest": self.tombstone_digest,
            "remediation": self.remediation.value,
            "evidence": [code.value for code in self.evidence],
            "limitations": [code.value for code in self.limitations],
            "contributed_round_digests": list(self.contributed_round_digests),
            "post_withdrawal_round_digests": list(self.post_withdrawal_round_digests),
            "affected_digests": {
                kind: list(affected[kind]) for kind in sorted(affected)
            },
            "affected_counts": {kind: len(affected[kind]) for kind in sorted(affected)},
            "restart_digests": list(self.restart_digests),
        }

    @property
    def digest(self) -> str:
        """Return the domain-separated digest of the report payload."""

        return _digest(_REPORT_DOMAIN, self._payload())

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible report with its digest."""

        payload = self._payload()
        payload["digest"] = self.digest
        return payload

    def to_json(self) -> str:
        """Return the canonical compact JSON report."""

        return _canonical_json(self.to_dict())


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class ConsentWithdrawalRegister:
    """Append-only, hash-chained register of consent-withdrawal tombstones.

    Recording is idempotent: repeating a withdrawal that an existing tombstone
    already covers returns that tombstone. Tombstones are never removed; a
    renewed consent is a new consent revision, which a withdrawal of one named
    revision does not cover.
    """

    def __init__(self, tombstones: Iterable[ConsentWithdrawalTombstone] = ()) -> None:
        self._lock = RLock()
        self._tombstones: list[ConsentWithdrawalTombstone] = []
        previous: str | None = None
        for index, tombstone in enumerate(_bounded(tombstones, MAX_TOMBSTONES)):
            if not isinstance(tombstone, ConsentWithdrawalTombstone):
                raise ConsentWithdrawalError("invalid_tombstone", "tombstones")
            if tombstone.sequence != index + 1 or tombstone.previous_digest != previous:
                raise ConsentWithdrawalError("invalid_chain", "tombstones")
            self._tombstones.append(tombstone)
            previous = tombstone.digest

    @property
    def tombstones(self) -> tuple[ConsentWithdrawalTombstone, ...]:
        """Return every tombstone in register order."""

        with self._lock:
            return tuple(self._tombstones)

    @property
    def head_digest(self) -> str | None:
        """Return the digest of the latest tombstone, or ``None``."""

        with self._lock:
            return self._tombstones[-1].digest if self._tombstones else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._tombstones)

    def record(
        self,
        *,
        site_ref: str,
        consent_scope: Any,
        effective_round: int,
        subject_ref: str | None = None,
        consent_revision: Any = None,
        evidence: WithdrawalEvidenceReceipt | None = None,
        evidence_digest: str | None = None,
        cache: ConsentCache[Any] | None = None,
    ) -> ConsentWithdrawalTombstone:
        """Record a withdrawal and block every round from ``effective_round``.

        Args:
            site_ref: Opaque ``sha256:`` site reference.
            consent_scope: Withdrawn consent scope, fingerprinted with
                :func:`~openmed.clinical.consent_cache.fingerprint_consent_scope`
                and never stored.
            effective_round: First round sequence the withdrawal blocks.
            subject_ref: Opaque ``sha256:`` subject reference for a subject
                withdrawal; omit it when the whole site withdraws.
            consent_revision: Withdrawn consent revision, or ``None`` to
                withdraw every revision of the scope.
            evidence: Optional signed receipt with a ``deny`` decision, such as
                a :class:`~openmed.mcp.consent_receipts.ConsentReceipt`.
            evidence_digest: Optional precomputed ``sha256:`` evidence digest,
                used instead of ``evidence``.
            cache: Optional consent cache to revoke for the same scope and
                revision, so cached derived outputs are invalidated.

        Returns:
            The new tombstone, or the existing one that already covers the
            withdrawal.

        Raises:
            ConsentWithdrawalError: If an argument is invalid.
        """

        _digest_value(site_ref, "site_ref")
        scope = WithdrawalScope.SITE if subject_ref is None else WithdrawalScope.SUBJECT
        if subject_ref is not None:
            _digest_value(subject_ref, "subject_ref")
        _round(effective_round, "effective_round")
        scope_fingerprint = _fingerprint(fingerprint_consent_scope, consent_scope)
        revision_fingerprint = (
            None
            if consent_revision is None
            else _fingerprint(fingerprint_consent_revision, consent_revision)
        )
        if evidence is not None and evidence_digest is not None:
            raise ConsentWithdrawalError("ambiguous_evidence", "evidence")
        resolved_evidence = (
            _evidence_digest(evidence)
            if evidence is not None
            else _optional_digest(evidence_digest, "evidence_digest")
        )
        if cache is not None and not isinstance(cache, ConsentCache):
            raise ConsentWithdrawalError("invalid_cache", "cache")
        key = (
            scope.value,
            site_ref,
            subject_ref,
            scope_fingerprint,
            revision_fingerprint,
        )

        with self._lock:
            if cache is not None:
                cache.revoke(consent_scope, consent_revision)
            for existing in self._tombstones:
                if (
                    existing.withdrawal_key == key
                    and existing.effective_round <= effective_round
                ):
                    return existing
            if len(self._tombstones) >= MAX_TOMBSTONES:
                raise ConsentWithdrawalError("register_full", "tombstones")
            sequence = len(self._tombstones) + 1
            previous = self._tombstones[-1].digest if self._tombstones else None
            draft = _TombstoneDraft(
                scope=scope,
                site_ref=site_ref,
                subject_ref=subject_ref,
                consent_scope_fingerprint=scope_fingerprint,
                consent_revision_fingerprint=revision_fingerprint,
                effective_round=effective_round,
                evidence_digest=resolved_evidence,
                sequence=sequence,
                previous_digest=previous,
            )
            tombstone = ConsentWithdrawalTombstone(
                **draft.fields(), digest=_digest(_TOMBSTONE_DOMAIN, draft.payload())
            )
            self._tombstones.append(tombstone)
            return tombstone

    def check_participation(
        self,
        *,
        site_ref: str,
        round_index: int,
        consent_scope: Any,
        consent_revision: Any = None,
        subject_ref: str | None = None,
    ) -> ParticipationDecision:
        """Return whether a site, or one subject at it, may join a round.

        Without ``subject_ref`` the check is for the site: a site withdrawal
        blocks it, and subject withdrawals are reported as a count the site
        must exclude locally. With ``subject_ref`` a site or subject withdrawal
        blocks that subject.

        Args:
            site_ref: Opaque ``sha256:`` site reference.
            round_index: Round sequence to check.
            consent_scope: Consent scope the round uses.
            consent_revision: Consent revision the data was collected under,
                or ``None`` when it is not known. A withdrawal of every
                revision always matches, and an unknown revision also matches
                a withdrawal of one named revision, so the check fails closed.
            subject_ref: Opaque ``sha256:`` subject reference, or ``None``.

        Returns:
            A value-free participation decision.
        """

        _digest_value(site_ref, "site_ref")
        _round(round_index, "round_index")
        if subject_ref is not None:
            _digest_value(subject_ref, "subject_ref")
        scope_fingerprint = _fingerprint(fingerprint_consent_scope, consent_scope)
        revision_fingerprint = (
            None
            if consent_revision is None
            else _fingerprint(fingerprint_consent_revision, consent_revision)
        )
        active = [
            tombstone
            for tombstone in self.tombstones
            if tombstone.site_ref == site_ref
            and tombstone.consent_scope_fingerprint == scope_fingerprint
            and tombstone.effective_round <= round_index
            and _revision_matches(tombstone, revision_fingerprint)
        ]
        site_level = [t for t in active if t.scope is WithdrawalScope.SITE]
        if site_level:
            return ParticipationDecision(
                round_index,
                ParticipationReason.SITE_WITHDRAWN,
                _sorted_digests(site_level),
            )
        subject_level = [t for t in active if t.scope is WithdrawalScope.SUBJECT]
        if subject_ref is not None:
            matching = [t for t in subject_level if t.subject_ref == subject_ref]
            if matching:
                return ParticipationDecision(
                    round_index,
                    ParticipationReason.SUBJECT_WITHDRAWN,
                    _sorted_digests(matching),
                )
            return ParticipationDecision(round_index, ParticipationReason.ALLOWED)
        excluded = {t.subject_ref for t in subject_level}
        return ParticipationDecision(
            round_index,
            ParticipationReason.ALLOWED,
            excluded_subject_count=len(excluded),
        )

    def excluded_subject_refs(
        self,
        *,
        site_ref: str,
        round_index: int,
        consent_scope: Any,
        consent_revision: Any = None,
    ) -> tuple[str, ...]:
        """Return the opaque subject references a site must exclude locally.

        The result is for the site's own data loader; keep it at the site.
        """

        _digest_value(site_ref, "site_ref")
        _round(round_index, "round_index")
        scope_fingerprint = _fingerprint(fingerprint_consent_scope, consent_scope)
        revision_fingerprint = (
            None
            if consent_revision is None
            else _fingerprint(fingerprint_consent_revision, consent_revision)
        )
        return tuple(
            sorted(
                {
                    tombstone.subject_ref
                    for tombstone in self.tombstones
                    if tombstone.scope is WithdrawalScope.SUBJECT
                    and tombstone.subject_ref is not None
                    and tombstone.site_ref == site_ref
                    and tombstone.consent_scope_fingerprint == scope_fingerprint
                    and tombstone.effective_round <= round_index
                    and _revision_matches(tombstone, revision_fingerprint)
                }
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible register."""

        tombstones = self.tombstones
        return {
            "schema_version": CONSENT_WITHDRAWAL_SCHEMA_VERSION,
            "head_digest": tombstones[-1].digest if tombstones else None,
            "tombstones": [tombstone.to_dict() for tombstone in tombstones],
        }

    def to_json(self) -> str:
        """Return the canonical compact JSON register."""

        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        expected_head_digest: str | None = None,
    ) -> ConsentWithdrawalRegister:
        """Load a stored register and verify every digest and chain link.

        The stored ``head_digest`` travels with the register, so dropping the
        newest tombstones and rewriting it goes unnoticed. Pass
        ``expected_head_digest`` from a trusted record whenever the register
        comes from storage that someone else can write.

        Args:
            payload: Mapping produced by :meth:`to_dict`.
            expected_head_digest: Optional head digest from a trusted record;
                the loaded register must end at exactly that tombstone.

        Raises:
            ConsentWithdrawalError: If the register is malformed, a tombstone
                was edited, the chain was reordered, or its head differs from
                ``expected_head_digest`` (``invalid_chain``).
        """

        if expected_head_digest is not None:
            _digest_value(expected_head_digest, "expected_head_digest")
        if not isinstance(payload, Mapping) or set(payload) != {
            "schema_version",
            "head_digest",
            "tombstones",
        }:
            raise ConsentWithdrawalError("unsupported_field", "register")
        if payload["schema_version"] != CONSENT_WITHDRAWAL_SCHEMA_VERSION:
            raise ConsentWithdrawalError("unsupported_schema_version", "schema_version")
        raw = payload["tombstones"]
        if isinstance(raw, (str, bytes, Mapping)):
            raise ConsentWithdrawalError("invalid_collection", "tombstones")
        register = cls(
            ConsentWithdrawalTombstone.from_dict(item)
            for item in _bounded(raw, MAX_TOMBSTONES)
        )
        if register.head_digest != payload["head_digest"]:
            raise ConsentWithdrawalError("invalid_chain", "head_digest")
        if expected_head_digest is not None and not hmac.compare_digest(
            register.head_digest or "", expected_head_digest
        ):
            raise ConsentWithdrawalError("invalid_chain", "expected_head_digest")
        return register


def with_withdrawal_tags(
    terms: TrainingUseTerms, decision: ParticipationDecision
) -> TrainingUseTerms:
    """Return terms that carry ``consent-withdrawn`` when a site is blocked.

    Compiling the returned terms with
    :func:`~openmed.compliance.governance.training_use_policy.compile_training_use_policy`
    yields a policy that denies every training stage.

    Args:
        terms: The site's training-use terms.
        decision: A site-level participation decision.

    Returns:
        ``terms`` unchanged when participation is allowed, otherwise a copy
        with :attr:`~openmed.compliance.data_use.DataUseTag.CONSENT_WITHDRAWN`.
    """

    if not isinstance(terms, TrainingUseTerms):
        raise ConsentWithdrawalError("invalid_terms", "terms")
    if not isinstance(decision, ParticipationDecision):
        raise ConsentWithdrawalError("invalid_decision", "decision")
    if decision.allowed:
        return terms
    return replace(terms, data_use_tags=terms.data_use_tags + decision.data_use_tags)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def assess_withdrawal_impact(
    tombstone: ConsentWithdrawalTombstone,
    *,
    contributions: Iterable[RoundContribution],
    lineage: Iterable[LineageNode],
    uncontrolled_digests: Iterable[str] = (),
) -> WithdrawalImpactReport:
    """Identify the lineage a withdrawn contribution reached and classify it.

    The classification is:

    * ``no_action`` when no recorded contribution precedes the withdrawal, so
      blocking future rounds is enough;
    * ``adapter_removal`` when the affected aggregates and adapters were never
      reused by a later round, so withdrawing them from use and reverting to
      their unaffected parents removes the contribution;
    * ``retrain`` when a later round was trained on an affected artifact, so
      the chain must be retrained from the unaffected restart points;
    * ``unsupported`` when the lineage is incomplete or invalid, or an affected
      artifact was distributed beyond the federation's control.

    Args:
        tombstone: The withdrawal to assess.
        contributions: Recorded round contributions; records for other sites
            are ignored.
        lineage: Checkpoint-lineage nodes covering every contributed round and
            its descendants.
        uncontrolled_digests: Digests of artifacts distributed outside the
            federation's control.

    Returns:
        A value-free impact report with evidence and limitation codes.

    Raises:
        ConsentWithdrawalError: If an argument has the wrong type.
    """

    if not isinstance(tombstone, ConsentWithdrawalTombstone):
        raise ConsentWithdrawalError("invalid_tombstone", "tombstone")
    records = _bounded(contributions, MAX_LINEAGE_NODES)
    if any(not isinstance(item, RoundContribution) for item in records):
        raise ConsentWithdrawalError("invalid_contribution", "contributions")
    uncontrolled = frozenset(
        _digest_value(item, "uncontrolled_digests")
        for item in _bounded(uncontrolled_digests, MAX_LINEAGE_NODES)
    )

    limitations = {
        WithdrawalLimitation.AGGREGATE_NOT_UNLEARNED,
        WithdrawalLimitation.RELIES_ON_RECORDED_CONTRIBUTIONS,
        WithdrawalLimitation.CLASSIFICATION_ONLY,
    }
    relevant: list[RoundContribution] = []
    for record in records:
        if record.site_ref != tombstone.site_ref:
            continue
        if tombstone.scope is WithdrawalScope.SUBJECT:
            if record.subject_ref is None:
                limitations.add(WithdrawalLimitation.SUBJECT_MEMBERSHIP_ASSUMED)
            elif record.subject_ref != tombstone.subject_ref:
                continue
        relevant.append(record)

    contributed = sorted(
        {r.round_digest for r in relevant if r.round_index < tombstone.effective_round}
    )
    post_withdrawal = sorted(
        {r.round_digest for r in relevant if r.round_index >= tombstone.effective_round}
    )
    evidence: set[WithdrawalEvidence] = set()
    if post_withdrawal:
        evidence.add(WithdrawalEvidence.CONTRIBUTION_AFTER_WITHDRAWAL)
    seeds = sorted(set(contributed) | set(post_withdrawal))

    def report(
        remediation: RemediationClass,
        affected: Mapping[str, tuple[str, ...]] | None = None,
        restart: tuple[str, ...] = (),
    ) -> WithdrawalImpactReport:
        return WithdrawalImpactReport(
            tombstone_digest=tombstone.digest,
            remediation=remediation,
            evidence=tuple(sorted(evidence, key=lambda code: code.value)),
            limitations=tuple(sorted(limitations, key=lambda code: code.value)),
            contributed_round_digests=tuple(contributed),
            post_withdrawal_round_digests=tuple(post_withdrawal),
            affected_digests=affected,
            restart_digests=restart,
        )

    if not seeds:
        limitations.discard(WithdrawalLimitation.SUBJECT_MEMBERSHIP_ASSUMED)
        evidence.add(WithdrawalEvidence.NO_RECORDED_CONTRIBUTION)
        return report(RemediationClass.NO_ACTION)

    graph = _read_lineage(lineage)
    if graph is None:
        evidence.add(WithdrawalEvidence.LINEAGE_INVALID)
        return report(RemediationClass.UNSUPPORTED)
    nodes, children = graph
    if any(seed not in nodes or nodes[seed][0] != "round_manifest" for seed in seeds):
        evidence.add(WithdrawalEvidence.LINEAGE_INCOMPLETE)
        return report(RemediationClass.UNSUPPORTED)

    affected_set: set[str] = set()
    pending = list(seeds)
    while pending:
        current = pending.pop()
        if current in affected_set:
            continue
        affected_set.add(current)
        pending.extend(children.get(current, ()))
    by_kind: dict[str, list[str]] = {}
    for digest in sorted(affected_set):
        by_kind.setdefault(nodes[digest][0], []).append(digest)
    affected = {kind: tuple(items) for kind, items in sorted(by_kind.items())}
    restart = tuple(
        sorted(
            {
                parent
                for seed in seeds
                for parent in nodes[seed][1]
                if parent not in affected_set
            }
        )
    )

    if affected_set & uncontrolled:
        evidence.add(WithdrawalEvidence.ARTIFACT_BEYOND_CONTROL)
        limitations.add(WithdrawalLimitation.RELEASED_COPIES_NOT_RECALLED)
        return report(RemediationClass.UNSUPPORTED, affected, restart)
    if any(parent not in nodes for seed in seeds for parent in nodes[seed][1]):
        evidence.add(WithdrawalEvidence.LINEAGE_INCOMPLETE)
        return report(RemediationClass.UNSUPPORTED, affected, restart)

    limitations.add(WithdrawalLimitation.REMOVAL_AFFECTS_ALL_CONTRIBUTORS)
    reused = any(
        nodes[digest][0] == "round_manifest"
        and any(parent in affected_set for parent in nodes[digest][1])
        for digest in affected_set
    )
    if reused:
        evidence.add(WithdrawalEvidence.AFFECTED_ARTIFACT_REUSED_DOWNSTREAM)
        return report(RemediationClass.RETRAIN, affected, restart)
    if "released_adapter" not in affected:
        evidence.add(WithdrawalEvidence.CONTRIBUTION_NOT_RELEASED)
    evidence.add(WithdrawalEvidence.AFFECTED_ARTIFACTS_TERMINAL)
    return report(RemediationClass.ADAPTER_REMOVAL, affected, restart)


@dataclass(frozen=True, slots=True)
class _TombstoneDraft:
    scope: WithdrawalScope
    site_ref: str
    subject_ref: str | None
    consent_scope_fingerprint: str
    consent_revision_fingerprint: str | None
    effective_round: int
    evidence_digest: str | None
    sequence: int
    previous_digest: str | None

    def fields(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__slots__}

    def payload(self) -> dict[str, Any]:
        payload = {"schema_version": CONSENT_WITHDRAWAL_SCHEMA_VERSION}
        payload.update(self.fields())
        payload["scope"] = self.scope.value
        return payload


def _read_lineage(
    lineage: Iterable[Any],
) -> tuple[dict[str, tuple[str, tuple[str, ...]]], dict[str, list[str]]] | None:
    """Return nodes and children, or ``None`` when the lineage is invalid."""

    try:
        items = _bounded(lineage, MAX_LINEAGE_NODES)
    except ConsentWithdrawalError:
        return None
    nodes: dict[str, tuple[str, tuple[str, ...]]] = {}
    for item in items:
        try:
            digest = item.digest
            kind = item.kind
            parents = tuple(_bounded(item.parent_digests, MAX_LINEAGE_PARENTS))
        except Exception:  # noqa: BLE001 - lineage nodes are caller protocols.
            return None
        if (
            type(digest) is not str
            or _DIGEST_RE.fullmatch(digest) is None
            or kind not in LINEAGE_KINDS
            or digest in nodes
            or any(
                type(parent) is not str or _DIGEST_RE.fullmatch(parent) is None
                for parent in parents
            )
            or digest in parents
        ):
            return None
        nodes[digest] = (kind, tuple(sorted(set(parents))))
    children: dict[str, list[str]] = {}
    indegree = {digest: 0 for digest in nodes}
    for digest, (_, parents) in nodes.items():
        for parent in parents:
            if parent in nodes:
                children.setdefault(parent, []).append(digest)
                indegree[digest] += 1
    ready = [digest for digest, count in indegree.items() if count == 0]
    visited = 0
    while ready:
        current = ready.pop()
        visited += 1
        for child in children.get(current, ()):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if visited != len(nodes):
        return None
    return nodes, children


def _evidence_digest(evidence: Any) -> str:
    try:
        decision = evidence.decision
        signature = evidence.signature
        payload = dict(evidence.signing_payload())
    except Exception:  # noqa: BLE001 - receipts are caller-supplied protocols.
        raise ConsentWithdrawalError("invalid_evidence", "evidence") from None
    if getattr(decision, "value", decision) != "deny":
        raise ConsentWithdrawalError("evidence_not_a_withdrawal", "evidence")
    if type(signature) is not str or not signature:
        raise ConsentWithdrawalError("unsigned_evidence", "evidence")
    try:
        return _digest(_EVIDENCE_DOMAIN, {"payload": payload, "signature": signature})
    except (TypeError, ValueError):
        raise ConsentWithdrawalError("invalid_evidence", "evidence") from None


def _fingerprint(function: Any, value: Any) -> str:
    try:
        return function(value)
    except (TypeError, ValueError):
        raise ConsentWithdrawalError("invalid_consent_scope", "consent_scope") from None


def _revision_matches(
    tombstone: ConsentWithdrawalTombstone, revision_fingerprint: str | None
) -> bool:
    """Return whether a tombstone covers data from a consent revision.

    A tombstone for every revision always matches. When the caller does not
    know the revision, a revision-specific tombstone matches too: an unknown
    revision cannot be shown to differ from the withdrawn one.
    """

    withdrawn = tombstone.consent_revision_fingerprint
    return (
        withdrawn is None
        or revision_fingerprint is None
        or withdrawn == revision_fingerprint
    )


def _sorted_digests(
    tombstones: Iterable[ConsentWithdrawalTombstone],
) -> tuple[str, ...]:
    return tuple(sorted({tombstone.digest for tombstone in tombstones}))


def _bounded(values: Any, maximum: int) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)):
        raise ConsentWithdrawalError("invalid_collection", "collection")
    try:
        items: list[Any] = []
        for item in values:
            items.append(item)
            if len(items) > maximum:
                raise ConsentWithdrawalError("collection_too_large", "collection")
    except ConsentWithdrawalError:
        raise
    except Exception:  # noqa: BLE001 - iterables are caller-supplied.
        raise ConsentWithdrawalError("invalid_collection", "collection") from None
    return tuple(items)


def _enum_value(value: Any, enum_type: type[Enum], field: str) -> Any:
    if isinstance(value, enum_type):
        return value
    if type(value) is not str:
        raise ConsentWithdrawalError("unknown_value", field)
    try:
        return enum_type(value)
    except ValueError:
        raise ConsentWithdrawalError("unknown_value", field) from None


def _digest_value(value: Any, field: str) -> str:
    if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
        raise ConsentWithdrawalError("invalid_digest", field)
    return value


def _optional_digest(value: Any, field: str) -> str | None:
    return None if value is None else _digest_value(value, field)


def _round(value: Any, field: str) -> int:
    if type(value) is not int or not 0 <= value <= MAX_WITHDRAWAL_ROUND:
        raise ConsentWithdrawalError("invalid_integer", field)
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _digest(domain: bytes, value: Any) -> str:
    encoded = _canonical_json(value).encode("utf-8")
    return "sha256:" + hashlib.sha256(domain + encoded).hexdigest()


__all__ = [
    "CONSENT_WITHDRAWAL_SCHEMA_VERSION",
    "LINEAGE_KINDS",
    "MAX_TOMBSTONES",
    "WITHDRAWAL_IMPACT_SCHEMA_VERSION",
    "ConsentWithdrawalError",
    "ConsentWithdrawalRegister",
    "ConsentWithdrawalTombstone",
    "LineageNode",
    "ParticipationDecision",
    "ParticipationReason",
    "RemediationClass",
    "RoundContribution",
    "WithdrawalEvidence",
    "WithdrawalEvidenceReceipt",
    "WithdrawalImpactReport",
    "WithdrawalLimitation",
    "WithdrawalScope",
    "assess_withdrawal_impact",
    "with_withdrawal_tags",
]
