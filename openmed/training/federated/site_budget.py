"""Allocate privacy budgets across the sites of a private-training federation.

Each site that joins private training carries its own privacy-budget ceiling,
set by its consent and governance constraints. :class:`SiteBudgetAllocator`
keeps one ceiling per opaque site reference and reserves, for every candidate
round, the epsilon that participation would add for each participating site.
A reservation is all-or-nothing across the round's sites, is checked against
the site's consumed budget plus every other pending reservation, and is later
committed, released or expired. Concurrent rounds therefore cannot reserve the
same remaining budget twice.

How much a round costs a site is the job of a privacy accountant. The
round-aware Renyi accountant (#2826) is not part of this module, so the
allocator consumes it through the small :class:`SiteRoundAccountant` protocol:
the composed epsilon a site has already spent, and the composed epsilon it
would reach if it also took part in a set of further rounds. Pending rounds
and the candidate are projected together, so the reservation follows the
accountant's joint composition instead of adding per-round epsilons.

Ceilings reuse :class:`~openmed.risk.privacy_budget.ReleaseContextPrivacyBudget`
for validation, and :meth:`SiteBudgetAllocator.to_budget_snapshot` exports the
ledger as a :class:`~openmed.risk.budget_migration.BudgetLedgerSnapshot`, so
:func:`~openmed.risk.budget_migration.verify_budget_migration` can check that
consumed budget never decreases and ceilings never grow between snapshots.

Every operation emits a hash-chained, value-free :class:`SiteBudgetReceipt`
holding opaque site and round references, round numbers, reserved epsilon and
closed codes. No site name, population size, record count or sampling rate is
accepted or reported, errors carry codes and counts only, accounting uses exact
decimal sums, and no network call is made.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from enum import Enum
from threading import RLock
from typing import Any, Final, Protocol, runtime_checkable

from openmed.core.errors import LegacyRootedError
from openmed.risk.budget_migration import BudgetEntry, BudgetLedgerSnapshot
from openmed.risk.privacy_budget import ReleaseContextPrivacyBudget
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

SITE_BUDGET_RECEIPT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.site_budget_receipt.v1"
)
SITE_BUDGET_SNAPSHOT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.site_budget_ledger.v1"
)
SITE_BUDGET_COMPOSITION: Final = "accountant-projected"
MAX_SITE_BUDGET_SITES: Final = 4_096
MAX_SITE_BUDGET_RECEIPTS: Final = 100_000
MAX_SITE_BUDGET_ROUND: Final = 1_000_000

_RECEIPT_DOMAIN: Final = b"openmed.training.federated.site_budget_receipt.v1\0"
_CEILING_DOMAIN: Final = b"openmed.training.federated.site_budget_ceiling.v1\0"
_SITE_REF_DOMAIN: Final = b"openmed.training.federated.site_ref.v1\0"
_DIGEST_RE: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_ACCOUNTING_PRECISION: Final = 400
# Accountants recompute composed curves; tolerate float noise, not lost rounds.
_SYNC_RELATIVE_TOLERANCE: Final = 1e-9
_SYNC_ABSOLUTE_TOLERANCE: Final = 1e-12


class SiteBudgetEvent(str, Enum):
    """Ledger events recorded by a receipt."""

    RESERVED = "reserved"
    COMMITTED = "committed"
    RELEASED = "released"
    EXPIRED = "expired"
    REFUSED = "refused"


class SiteBudgetReason(str, Enum):
    """Closed per-site reason codes recorded on a receipt."""

    RESERVED = "reserved"
    CONSUMED = "consumed"
    RETURNED = "returned"
    CHARGED_ON_EXPIRY = "charged_on_expiry"
    NOT_CHARGED = "not_charged"
    UNKNOWN_SITE = "unknown_site"
    CEILING_EXPIRED = "ceiling_expired"
    ROUND_INDEX_REUSED = "round_index_reused"
    ACCOUNTANT_FAILED = "accountant_failed"
    ACCOUNTANT_INVALID = "accountant_invalid"
    ACCOUNTANT_OUT_OF_SYNC = "accountant_out_of_sync"
    ACCOUNTANT_NON_MONOTONIC = "accountant_non_monotonic"
    DELTA_EXCEEDS_CEILING = "delta_exceeds_ceiling"
    EPSILON_EXCEEDS_CEILING = "epsilon_exceeds_ceiling"


class SiteBudgetRefusalCode(str, Enum):
    """Round-level refusal codes."""

    NO_PARTICIPANTS = "no_participants"
    DUPLICATE_ROUND = "duplicate_round"
    SITE_REFUSED = "site_refused"


class SiteBudgetError(ValueError, LegacyRootedError):
    """Raised when an allocator input or operation is invalid.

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
        super().__init__(f"site budget refused: {code}{suffix}")


class SiteBudgetRefused(PermissionError, LegacyRootedError):
    """Raised by :meth:`SiteBudgetAllocator.reserve` when a round is refused.

    Attributes:
        receipt: The value-free refusal receipt appended to the ledger.
    """

    def __init__(self, receipt: SiteBudgetReceipt) -> None:
        self.receipt = receipt
        refused = sum(
            1
            for entry in receipt.entries
            if entry.reason is not SiteBudgetReason.NOT_CHARGED
        )
        code = "unknown" if receipt.refusal_code is None else receipt.refusal_code.value
        super().__init__(
            f"site budget reservation refused: {code} "
            f"({refused} of {len(receipt.entries)} sites)"
        )


@runtime_checkable
class SiteRoundAccountant(Protocol):
    """Privacy accountant for one site's participation schedule.

    The round-aware Renyi accountant (#2826) plugs in through an adapter that
    composes the site's completed rounds, plus the projected ones, and converts
    the curve at :attr:`delta`.
    """

    @property
    def delta(self) -> float:
        """Return the delta at which epsilon is reported."""

    def epsilon_spent(self) -> float:
        """Return the composed epsilon of the rounds the site completed."""

    def epsilon_projected(self, round_indices: Sequence[int]) -> float:
        """Return the composed epsilon if the site also joins these rounds."""


@dataclass(frozen=True, slots=True)
class SiteBudgetCeiling:
    """Cumulative epsilon and delta ceiling for one site.

    Attributes:
        site_ref: Opaque ``sha256:`` site reference, for example from
            :func:`derive_site_ref`.
        epsilon: Lifetime epsilon ceiling.
        delta: Largest delta at which the site accepts accounting.
        valid_until_round: Last round sequence the ceiling covers, or
            ``None`` for no expiry.
    """

    site_ref: str
    epsilon: float
    delta: float
    valid_until_round: int | None = None

    def __post_init__(self) -> None:
        _digest_value(self.site_ref, "site_ref")
        try:
            budget = ReleaseContextPrivacyBudget(epsilon=self.epsilon, delta=self.delta)
        except (TypeError, ValueError):
            raise SiteBudgetError("invalid_ceiling", "ceiling") from None
        object.__setattr__(self, "epsilon", budget.epsilon)
        object.__setattr__(self, "delta", budget.delta)
        if self.valid_until_round is not None:
            _round(self.valid_until_round, "valid_until_round")

    @property
    def budget(self) -> ReleaseContextPrivacyBudget:
        """Return the ceiling as a release-context privacy budget."""

        return ReleaseContextPrivacyBudget(epsilon=self.epsilon, delta=self.delta)

    @property
    def digest(self) -> str:
        """Return the domain-separated digest of the ceiling."""

        return _digest(
            _CEILING_DOMAIN,
            {
                "site_ref": self.site_ref,
                "epsilon": self.epsilon,
                "delta": self.delta,
                "valid_until_round": self.valid_until_round,
            },
        )


@dataclass(frozen=True, slots=True)
class SiteBudgetReceiptEntry:
    """One site's line on a receipt.

    Attributes:
        site_ref: Opaque ``sha256:`` site reference.
        epsilon: Epsilon reserved, consumed or returned by the event.
        reason: Closed per-site reason code.
    """

    site_ref: str
    epsilon: float
    reason: SiteBudgetReason

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible entry."""

        return {
            "site_ref": self.site_ref,
            "epsilon": self.epsilon,
            "reason": self.reason.value,
        }


@dataclass(frozen=True, slots=True)
class SiteBudgetReceipt:
    """Hash-chained, value-free evidence of one ledger event.

    Attributes:
        sequence: One-based position in the ledger.
        event: Ledger event.
        round_ref: Opaque ``sha256:`` round reference.
        round_index: Round sequence.
        entries: One entry per participating site, sorted by reference.
        refusal_code: Round-level refusal code for a refused event.
        previous_digest: Digest of the previous receipt, or ``None``.
        digest: Domain-separated digest of every field above.
    """

    sequence: int
    event: SiteBudgetEvent
    round_ref: str
    round_index: int
    entries: tuple[SiteBudgetReceiptEntry, ...]
    refusal_code: SiteBudgetRefusalCode | None
    previous_digest: str | None
    digest: str = field(default="")

    def __post_init__(self) -> None:
        expected = _digest(_RECEIPT_DOMAIN, self._payload())
        if not self.digest:
            object.__setattr__(self, "digest", expected)
        elif self.digest != expected:
            raise SiteBudgetError("receipt_digest_mismatch", "digest")

    @property
    def total_epsilon(self) -> float:
        """Return the summed epsilon of every entry."""

        return float(_sum(entry.epsilon for entry in self.entries))

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": SITE_BUDGET_RECEIPT_SCHEMA_VERSION,
            "sequence": self.sequence,
            "event": self.event.value,
            "round_ref": self.round_ref,
            "round_index": self.round_index,
            "entries": [entry.to_dict() for entry in self.entries],
            "refusal_code": (
                None if self.refusal_code is None else self.refusal_code.value
            ),
            "previous_digest": self.previous_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible receipt with its digest."""

        payload = self._payload()
        payload["digest"] = self.digest
        return payload

    def to_json(self) -> str:
        """Return the canonical compact JSON receipt."""

        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SiteBudgetReceipt:
        """Load a stored receipt and verify its digest.

        Raises:
            SiteBudgetError: If the mapping is malformed or does not match its
                digest.
        """

        expected = {
            "schema_version",
            "sequence",
            "event",
            "round_ref",
            "round_index",
            "entries",
            "refusal_code",
            "previous_digest",
            "digest",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise SiteBudgetError("unsupported_field", "receipt")
        if payload["schema_version"] != SITE_BUDGET_RECEIPT_SCHEMA_VERSION:
            raise SiteBudgetError("unsupported_schema_version", "schema_version")
        raw_entries = payload["entries"]
        if isinstance(raw_entries, (str, bytes, Mapping)):
            raise SiteBudgetError("invalid_collection", "entries")
        try:
            entries = tuple(
                SiteBudgetReceiptEntry(
                    site_ref=_digest_value(item["site_ref"], "site_ref"),
                    epsilon=_epsilon(item["epsilon"], "epsilon"),
                    reason=SiteBudgetReason(item["reason"]),
                )
                for item in _bounded(raw_entries, MAX_SITE_BUDGET_SITES)
            )
            event = SiteBudgetEvent(payload["event"])
            refusal = (
                None
                if payload["refusal_code"] is None
                else SiteBudgetRefusalCode(payload["refusal_code"])
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, SiteBudgetError):
                raise
            raise SiteBudgetError("invalid_receipt", "receipt") from None
        sequence = payload["sequence"]
        if type(sequence) is not int or not 1 <= sequence <= MAX_SITE_BUDGET_RECEIPTS:
            raise SiteBudgetError("invalid_integer", "sequence")
        return cls(
            sequence=sequence,
            event=event,
            round_ref=_digest_value(payload["round_ref"], "round_ref"),
            round_index=_round(payload["round_index"], "round_index"),
            entries=entries,
            refusal_code=refusal,
            previous_digest=_optional_digest(
                payload["previous_digest"], "previous_digest"
            ),
            digest=_digest_value(payload["digest"], "digest"),
        )


def verify_receipt_chain(receipts: Iterable[SiteBudgetReceipt]) -> str | None:
    """Verify that receipts form one unbroken chain and return its head.

    Args:
        receipts: Receipts in ledger order.

    Returns:
        The digest of the last receipt, or ``None`` for an empty chain.

    Raises:
        SiteBudgetError: If a receipt is missing, reordered or edited.
    """

    previous: str | None = None
    for index, receipt in enumerate(_bounded(receipts, MAX_SITE_BUDGET_RECEIPTS)):
        if not isinstance(receipt, SiteBudgetReceipt):
            raise SiteBudgetError("invalid_receipt", "receipts")
        if receipt.sequence != index + 1 or receipt.previous_digest != previous:
            raise SiteBudgetError("invalid_chain", "receipts")
        previous = receipt.digest
    return previous


def derive_site_ref(key: bytes, local_label: str) -> str:
    """Derive an opaque site reference from a federation-held key.

    The reference is an HMAC-SHA256 of the label, so it cannot be reversed or
    enumerated without the key. Keep the key and the label at the coordinator.

    Args:
        key: Secret federation key of at least 16 bytes.
        local_label: Local site label; it never leaves this function.

    Returns:
        A ``sha256:`` site reference.

    Raises:
        SiteBudgetError: If the key or label is invalid.
    """

    if type(key) is not bytes or len(key) < 16:
        raise SiteBudgetError("invalid_key", "key")
    if type(local_label) is not str or not local_label:
        raise SiteBudgetError("invalid_label", "local_label")
    mac = hmac.new(key, _SITE_REF_DOMAIN + local_label.encode("utf-8"), hashlib.sha256)
    return "sha256:" + mac.hexdigest()


@dataclass(slots=True)
class _Reservation:
    round_ref: str
    round_index: int
    expires_after_round: int
    amounts: dict[str, Decimal]
    deltas: dict[str, float]


@dataclass(slots=True)
class _SiteState:
    ceiling: SiteBudgetCeiling
    consumed: Decimal = Decimal(0)
    observed_spent: Decimal = Decimal(0)
    spent_delta: float = 0.0
    pending: dict[str, Decimal] = field(default_factory=dict)
    pending_rounds: dict[str, int] = field(default_factory=dict)
    charged_rounds: set[int] = field(default_factory=set)

    @property
    def baseline(self) -> Decimal:
        return max(self.consumed, self.observed_spent)

    @property
    def exposure(self) -> Decimal:
        return self.baseline + _sum(self.pending.values())


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class SiteBudgetAllocator:
    """Deterministic, thread-safe privacy-budget ledger for federation sites.

    Every reservation, commit, release, expiry and refusal appends a receipt.
    A reservation that is neither committed nor released by its deadline is
    charged in full on expiry, because the ledger cannot prove the round did
    not run; record that round in the site's accountant too. A round index a
    site was charged for cannot be reserved for that site again.

    Each reservation records the increase over the site's consumed and pending
    epsilon at the time it was made. Releasing a reservation while a later
    one of the same site is still pending leaves the later amount computed
    against the released round, so the ledger can under-report the site's
    consumed epsilon until its next reservation refreshes the baseline from
    the accountant. Admission is unaffected: every reservation is checked
    against the accountant's joint projection.
    """

    def __init__(self, ceilings: Iterable[SiteBudgetCeiling]) -> None:
        self._lock = RLock()
        self._sites: dict[str, _SiteState] = {}
        for ceiling in _bounded(ceilings, MAX_SITE_BUDGET_SITES):
            if not isinstance(ceiling, SiteBudgetCeiling):
                raise SiteBudgetError("invalid_ceiling", "ceilings")
            if ceiling.site_ref in self._sites:
                raise SiteBudgetError("duplicate_site", "ceilings")
            self._sites[ceiling.site_ref] = _SiteState(ceiling)
        if not self._sites:
            raise SiteBudgetError("no_ceilings", "ceilings")
        self._reservations: dict[str, _Reservation] = {}
        self._settled: set[str] = set()
        self._receipts: list[SiteBudgetReceipt] = []

    @property
    def receipts(self) -> tuple[SiteBudgetReceipt, ...]:
        """Return every receipt in ledger order."""

        with self._lock:
            return tuple(self._receipts)

    @property
    def site_refs(self) -> tuple[str, ...]:
        """Return the registered site references in sorted order."""

        return tuple(sorted(self._sites))

    def pending_rounds(self) -> tuple[str, ...]:
        """Return the round references with an open reservation."""

        with self._lock:
            return tuple(sorted(self._reservations))

    def consumed_epsilon(self, site_ref: str) -> float:
        """Return the epsilon a site has consumed, as the ledger knows it."""

        with self._lock:
            return float(self._state(site_ref).baseline)

    def reserved_epsilon(self, site_ref: str) -> float:
        """Return the epsilon held by a site's open reservations."""

        with self._lock:
            return float(_sum(self._state(site_ref).pending.values()))

    def remaining_epsilon(self, site_ref: str) -> float:
        """Return the epsilon a site can still reserve."""

        with self._lock:
            state = self._state(site_ref)
            remaining = Decimal(state.ceiling.epsilon) - state.exposure
            return max(0.0, float(remaining))

    def reserve(
        self,
        *,
        round_ref: str,
        round_index: int,
        participants: Mapping[str, SiteRoundAccountant],
        expires_after_round: int | None = None,
    ) -> SiteBudgetReceipt:
        """Reserve one round's epsilon for every participating site at once.

        For each site the accountant projects the site's pending rounds plus
        this one; the reservation is the increase over the site's consumed and
        pending epsilon, and the projection must stay within the site's
        ceiling. If any site fails, nothing is reserved.

        Args:
            round_ref: Opaque ``sha256:`` reference of the round, such as its
                manifest digest. Each round reference is reserved once.
            round_index: Round sequence.
            participants: Accountant for each participating site reference.
            expires_after_round: Last round sequence before the reservation
                lapses; defaults to ``round_index``.

        Returns:
            The ``reserved`` receipt.

        Raises:
            SiteBudgetRefused: If the round is refused; the refusal receipt is
                appended to the ledger.
            SiteBudgetError: If an argument is malformed.
        """

        _digest_value(round_ref, "round_ref")
        _round(round_index, "round_index")
        expiry = round_index if expires_after_round is None else expires_after_round
        _round(expiry, "expires_after_round")
        if expiry < round_index:
            raise SiteBudgetError("invalid_expiry", "expires_after_round")
        if not isinstance(participants, Mapping):
            raise SiteBudgetError("invalid_participants", "participants")
        accountants = dict(_bounded(participants.items(), MAX_SITE_BUDGET_SITES))
        for site_ref in accountants:
            _digest_value(site_ref, "participants")

        with self._lock:
            if not accountants:
                self._refuse(
                    round_ref, round_index, {}, SiteBudgetRefusalCode.NO_PARTICIPANTS
                )
            if round_ref in self._reservations or round_ref in self._settled:
                self._refuse(
                    round_ref,
                    round_index,
                    dict.fromkeys(accountants, SiteBudgetReason.NOT_CHARGED),
                    SiteBudgetRefusalCode.DUPLICATE_ROUND,
                )
            amounts: dict[str, Decimal] = {}
            deltas: dict[str, float] = {}
            observed: dict[str, Decimal] = {}
            reasons: dict[str, SiteBudgetReason] = {}
            for site_ref in sorted(accountants):
                outcome = self._evaluate(site_ref, accountants[site_ref], round_index)
                if isinstance(outcome, SiteBudgetReason):
                    reasons[site_ref] = outcome
                    continue
                amounts[site_ref], deltas[site_ref], observed[site_ref] = outcome
                reasons[site_ref] = SiteBudgetReason.NOT_CHARGED
            if len(amounts) != len(accountants):
                self._refuse(
                    round_ref, round_index, reasons, SiteBudgetRefusalCode.SITE_REFUSED
                )
            for site_ref, amount in amounts.items():
                state = self._sites[site_ref]
                state.observed_spent = max(state.observed_spent, observed[site_ref])
                state.pending[round_ref] = amount
                state.pending_rounds[round_ref] = round_index
            self._reservations[round_ref] = _Reservation(
                round_ref, round_index, expiry, amounts, deltas
            )
            return self._append(
                SiteBudgetEvent.RESERVED,
                round_ref,
                round_index,
                {
                    ref: (amount, SiteBudgetReason.RESERVED)
                    for ref, amount in amounts.items()
                },
            )

    def commit(self, round_ref: str) -> SiteBudgetReceipt:
        """Mark a reserved round as run and consume its reservation.

        Raises:
            SiteBudgetError: If the round has no open reservation.
        """

        return self._settle(round_ref, SiteBudgetEvent.COMMITTED)

    def release(self, round_ref: str) -> SiteBudgetReceipt:
        """Return a reservation for a round that never ran.

        Only release a round when no participant computed an update for it.

        Raises:
            SiteBudgetError: If the round has no open reservation.
        """

        return self._settle(round_ref, SiteBudgetEvent.RELEASED)

    def expire(self, current_round: int) -> tuple[SiteBudgetReceipt, ...]:
        """Charge every reservation whose deadline is before ``current_round``.

        Args:
            current_round: The federation's current round sequence.

        Returns:
            One ``expired`` receipt per lapsed reservation, in round order.
        """

        _round(current_round, "current_round")
        with self._lock:
            lapsed = sorted(
                (
                    reservation
                    for reservation in self._reservations.values()
                    if reservation.expires_after_round < current_round
                ),
                key=lambda item: (item.round_index, item.round_ref),
            )
            return tuple(
                self._settle(reservation.round_ref, SiteBudgetEvent.EXPIRED)
                for reservation in lapsed
            )

    def to_budget_snapshot(self) -> BudgetLedgerSnapshot:
        """Export consumed budget per site as a migration-checkable snapshot.

        Pending reservations are not included, so consumed epsilon in later
        snapshots never decreases. Compare two snapshots with
        :func:`openmed.risk.budget_migration.verify_budget_migration`.
        """

        with self._lock:
            entries = tuple(
                BudgetEntry(
                    release_id=site_ref,
                    spent_epsilon=float(state.baseline),
                    spent_delta=min(state.spent_delta, state.ceiling.delta),
                    max_epsilon=state.ceiling.epsilon,
                    max_delta=state.ceiling.delta,
                    composition=SITE_BUDGET_COMPOSITION,
                    policy_fingerprint=state.ceiling.digest,
                )
                for site_ref, state in sorted(self._sites.items())
            )
        return BudgetLedgerSnapshot(
            entries=entries, schema_version=SITE_BUDGET_SNAPSHOT_SCHEMA_VERSION
        )

    def _state(self, site_ref: str) -> _SiteState:
        _digest_value(site_ref, "site_ref")
        state = self._sites.get(site_ref)
        if state is None:
            raise SiteBudgetError("unknown_site", "site_ref")
        return state

    def _evaluate(
        self, site_ref: str, accountant: Any, round_index: int
    ) -> tuple[Decimal, float, Decimal] | SiteBudgetReason:
        state = self._sites.get(site_ref)
        if state is None:
            return SiteBudgetReason.UNKNOWN_SITE
        ceiling = state.ceiling
        if (
            ceiling.valid_until_round is not None
            and round_index > ceiling.valid_until_round
        ):
            return SiteBudgetReason.CEILING_EXPIRED
        if (
            round_index in state.pending_rounds.values()
            or round_index in state.charged_rounds
        ):
            # A charged round index is already part of the site's spend; an
            # accountant that composes rounds by index would price a re-run
            # of it at zero.
            return SiteBudgetReason.ROUND_INDEX_REUSED
        rounds = tuple(sorted({*state.pending_rounds.values(), round_index}))
        try:
            delta = accountant.delta
            spent = accountant.epsilon_spent()
            projected = accountant.epsilon_projected(rounds)
        except Exception:  # noqa: BLE001 - accountants are caller protocols.
            return SiteBudgetReason.ACCOUNTANT_FAILED
        if not (_finite_number(delta) and 0.0 <= float(delta) < 1.0):
            return SiteBudgetReason.ACCOUNTANT_INVALID
        if not (_finite_number(spent) and _finite_number(projected)):
            return SiteBudgetReason.ACCOUNTANT_INVALID
        if float(spent) < 0.0 or float(projected) < 0.0:
            return SiteBudgetReason.ACCOUNTANT_INVALID
        if float(delta) > ceiling.delta:
            return SiteBudgetReason.DELTA_EXCEEDS_CEILING
        spent_dec = Decimal(float(spent))
        projected_dec = Decimal(float(projected))
        baseline = state.baseline
        tolerance = Decimal(
            max(
                _SYNC_ABSOLUTE_TOLERANCE,
                _SYNC_RELATIVE_TOLERANCE * float(baseline),
            )
        )
        if spent_dec + tolerance < baseline:
            # The accountant has forgotten rounds the ledger already charged.
            return SiteBudgetReason.ACCOUNTANT_OUT_OF_SYNC
        if projected_dec < spent_dec:
            return SiteBudgetReason.ACCOUNTANT_NON_MONOTONIC
        with localcontext() as context:
            context.prec = _ACCOUNTING_PRECISION
            pending = _sum(state.pending.values())
            exposure = max(baseline, spent_dec) + pending
            target = max(projected_dec, exposure)
            if target > Decimal(ceiling.epsilon):
                return SiteBudgetReason.EPSILON_EXCEEDS_CEILING
            amount = target - exposure
        return amount, float(delta), spent_dec

    def _settle(self, round_ref: str, event: SiteBudgetEvent) -> SiteBudgetReceipt:
        _digest_value(round_ref, "round_ref")
        with self._lock:
            reservation = self._reservations.pop(round_ref, None)
            if reservation is None:
                raise SiteBudgetError("round_not_pending", "round_ref")
            self._settled.add(round_ref)
            reason = {
                SiteBudgetEvent.COMMITTED: SiteBudgetReason.CONSUMED,
                SiteBudgetEvent.EXPIRED: SiteBudgetReason.CHARGED_ON_EXPIRY,
                SiteBudgetEvent.RELEASED: SiteBudgetReason.RETURNED,
            }[event]
            for site_ref, amount in reservation.amounts.items():
                state = self._sites[site_ref]
                state.pending.pop(round_ref, None)
                state.pending_rounds.pop(round_ref, None)
                if event is not SiteBudgetEvent.RELEASED:
                    state.charged_rounds.add(reservation.round_index)
                    with localcontext() as context:
                        context.prec = _ACCOUNTING_PRECISION
                        state.consumed += amount
                    state.spent_delta = max(
                        state.spent_delta, reservation.deltas[site_ref]
                    )
            return self._append(
                event,
                round_ref,
                reservation.round_index,
                {ref: (amount, reason) for ref, amount in reservation.amounts.items()},
            )

    def _refuse(
        self,
        round_ref: str,
        round_index: int,
        reasons: Mapping[str, SiteBudgetReason],
        code: SiteBudgetRefusalCode,
    ) -> None:
        receipt = self._append(
            SiteBudgetEvent.REFUSED,
            round_ref,
            round_index,
            {ref: (Decimal(0), reason) for ref, reason in reasons.items()},
            refusal_code=code,
        )
        raise SiteBudgetRefused(receipt)

    def _append(
        self,
        event: SiteBudgetEvent,
        round_ref: str,
        round_index: int,
        entries: Mapping[str, tuple[Decimal, SiteBudgetReason]],
        *,
        refusal_code: SiteBudgetRefusalCode | None = None,
    ) -> SiteBudgetReceipt:
        if len(self._receipts) >= MAX_SITE_BUDGET_RECEIPTS:
            raise SiteBudgetError("ledger_full", "receipts")
        receipt = SiteBudgetReceipt(
            sequence=len(self._receipts) + 1,
            event=event,
            round_ref=round_ref,
            round_index=round_index,
            entries=tuple(
                SiteBudgetReceiptEntry(ref, float(amount), reason)
                for ref, (amount, reason) in sorted(entries.items())
            ),
            refusal_code=refusal_code,
            previous_digest=self._receipts[-1].digest if self._receipts else None,
        )
        self._receipts.append(receipt)
        return receipt


def _sum(values: Iterable[Any]) -> Decimal:
    with localcontext() as context:
        context.prec = _ACCOUNTING_PRECISION
        total = Decimal(0)
        for value in values:
            total += value if isinstance(value, Decimal) else Decimal(float(value))
        return total


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _epsilon(value: Any, field: str) -> float:
    if not _finite_number(value) or float(value) < 0.0:
        raise SiteBudgetError("invalid_number", field)
    return float(value)


def _bounded(values: Any, maximum: int) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise SiteBudgetError("invalid_collection", "collection")
    try:
        items: list[Any] = []
        for item in values:
            items.append(item)
            if len(items) > maximum:
                raise SiteBudgetError("collection_too_large", "collection")
    except SiteBudgetError:
        raise
    except Exception:  # noqa: BLE001 - iterables are caller-supplied.
        raise SiteBudgetError("invalid_collection", "collection") from None
    return tuple(items)


def _digest_value(value: Any, field: str) -> str:
    if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
        raise SiteBudgetError("invalid_reference", field)
    return value


def _optional_digest(value: Any, field: str) -> str | None:
    return None if value is None else _digest_value(value, field)


def _round(value: Any, field: str) -> int:
    if type(value) is not int or not 0 <= value <= MAX_SITE_BUDGET_ROUND:
        raise SiteBudgetError("invalid_integer", field)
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
    "MAX_SITE_BUDGET_RECEIPTS",
    "MAX_SITE_BUDGET_SITES",
    "SITE_BUDGET_COMPOSITION",
    "SITE_BUDGET_RECEIPT_SCHEMA_VERSION",
    "SITE_BUDGET_SNAPSHOT_SCHEMA_VERSION",
    "SiteBudgetAllocator",
    "SiteBudgetCeiling",
    "SiteBudgetError",
    "SiteBudgetEvent",
    "SiteBudgetReason",
    "SiteBudgetReceipt",
    "SiteBudgetReceiptEntry",
    "SiteBudgetRefusalCode",
    "SiteBudgetRefused",
    "SiteRoundAccountant",
    "derive_site_ref",
    "verify_receipt_chain",
]
