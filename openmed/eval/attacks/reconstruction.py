"""Anchor-based reconstruction attack against shifted dates and surrogates.

A per-patient date shift hides true dates only while the offset stays
secret. An attacker who learns one true date for a patient, such as a
published admission date, can subtract it from the matching shifted date and
undo every other date of that patient. Format-preserving surrogates can leak
in a similar way when they keep the original issuer prefix or check digit.

This module measures both risks on evaluator-held data and reports aggregate
counts and rates only. Dates, offsets, keys, identifiers and surrogate values
never appear in results, errors or representations.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Final

ASSESSED: Final = "assessed"
NOT_ASSESSED: Final = "not_assessed"
DEFAULT_PREFIX_LENGTH: Final = 6


@dataclass(frozen=True)
class DateAnchor:
    """A caller-declared public fact: one patient's true date for one role.

    Anchors model auxiliary knowledge an attacker may hold, for example an
    admission date published in a news item or a registry. The representation
    omits every field.

    Attributes:
        group: Key of the shift unit the anchor belongs to: the patient key for
            per-patient shifts or the document key for per-document shifts.
        role: Caller label for the date the anchor describes, such as
            ``"admission"`` or a positional label. It matches
            :attr:`ShiftedDate.role`.
        true_date: The true calendar day, as a ``date`` or ISO 8601 string.

    Raises:
        ValueError: If a key is empty or the date is invalid. The message
            never contains the supplied values.
    """

    group: str = field(repr=False)
    role: str = field(repr=False)
    true_date: date = field(repr=False)

    def __post_init__(self) -> None:
        _require_key(self.group, "anchor group")
        _require_key(self.role, "anchor role")
        object.__setattr__(self, "true_date", _coerce_day(self.true_date, "anchor"))


@dataclass(frozen=True)
class ShiftedDate:
    """One date as emitted by de-identification, with its evaluator-held truth.

    ``shifted`` is the value in the de-identified output. ``original`` is the
    true value that the evaluator keeps in order to score the attack; the
    attack itself only uses it to check whether a reconstructed date is
    exact. The representation omits every field.

    Attributes:
        group: Key of the shift unit, matching :attr:`DateAnchor.group`.
        role: Caller label for this date, matching :attr:`DateAnchor.role`.
        shifted: The emitted day, as a ``date`` or ISO 8601 string.
        original: The true day, as a ``date`` or ISO 8601 string.

    Raises:
        ValueError: If a key is empty or a date is invalid. The message never
            contains the supplied values.
    """

    group: str = field(repr=False)
    role: str = field(repr=False)
    shifted: date = field(repr=False)
    original: date = field(repr=False)

    def __post_init__(self) -> None:
        _require_key(self.group, "shifted date group")
        _require_key(self.role, "shifted date role")
        object.__setattr__(self, "shifted", _coerce_day(self.shifted, "shifted"))
        object.__setattr__(self, "original", _coerce_day(self.original, "original"))


@dataclass(frozen=True)
class ReconstructionAttackResult:
    """Aggregate counts from :func:`reconstruction_attack`.

    A patient is any shift unit (patient or document key). A patient is
    assessed when at least one anchor matches one of its dates and it has at
    least one other date. It is recovered when the anchor-derived offset
    reproduces at least one of those other true dates exactly. Rates are
    ``None`` when their denominator is zero, so an unassessed part never reads
    as a zero rate.

    Attributes:
        anchors_declared: Anchors supplied by the caller.
        anchors_matched: Anchors whose group and role matched an emitted date.
        patients_assessed: Patients with a matched anchor and another date.
        patients_recovered: Assessed patients with a reconstructed true date.
        dates_assessed: Non-anchor dates of assessed patients.
        dates_recovered: Assessed dates reconstructed exactly.
        surrogates_assessed: Original and surrogate pairs compared.
        check_digits_assessed: Pairs whose original passed the validator.
        check_digits_preserved: Of those, pairs with the same check character.
        prefixes_preserved: Pairs with the same leading characters.
    """

    anchors_declared: int = 0
    anchors_matched: int = 0
    patients_assessed: int = 0
    patients_recovered: int = 0
    dates_assessed: int = 0
    dates_recovered: int = 0
    surrogates_assessed: int = 0
    check_digits_assessed: int = 0
    check_digits_preserved: int = 0
    prefixes_preserved: int = 0

    @property
    def shift_status(self) -> str:
        """``"assessed"`` when a patient was assessed, else ``"not_assessed"``."""

        return ASSESSED if self.patients_assessed else NOT_ASSESSED

    @property
    def surrogate_status(self) -> str:
        """``"assessed"`` when a surrogate pair was compared."""

        return ASSESSED if self.surrogates_assessed else NOT_ASSESSED

    @property
    def shift_recovery_rate(self) -> float | None:
        """Share of assessed patients whose shift was recovered."""

        return _rate(self.patients_recovered, self.patients_assessed)

    @property
    def date_recovery_rate(self) -> float | None:
        """Share of assessed non-anchor dates reconstructed exactly."""

        return _rate(self.dates_recovered, self.dates_assessed)

    @property
    def check_digit_preservation_rate(self) -> float | None:
        """Share of checksum-valid originals whose check character survived."""

        return _rate(self.check_digits_preserved, self.check_digits_assessed)

    @property
    def prefix_preservation_rate(self) -> float | None:
        """Share of surrogate pairs that kept the original prefix."""

        return _rate(self.prefixes_preserved, self.surrogates_assessed)

    def to_metric(self) -> dict[str, Any]:
        """Return a JSON-safe metric payload with counts, rates and statuses.

        Returns:
            A flat mapping for ``metrics["reconstruction_attack"]`` in a
            benchmark report. It contains no dates, offsets or values.
        """

        return {
            "shift_status": self.shift_status,
            "anchors_declared": int(self.anchors_declared),
            "anchors_matched": int(self.anchors_matched),
            "patients_assessed": int(self.patients_assessed),
            "patients_recovered": int(self.patients_recovered),
            "dates_assessed": int(self.dates_assessed),
            "dates_recovered": int(self.dates_recovered),
            "shift_recovery_rate": self.shift_recovery_rate,
            "date_recovery_rate": self.date_recovery_rate,
            "surrogate_status": self.surrogate_status,
            "surrogates_assessed": int(self.surrogates_assessed),
            "check_digits_assessed": int(self.check_digits_assessed),
            "check_digits_preserved": int(self.check_digits_preserved),
            "prefixes_preserved": int(self.prefixes_preserved),
            "check_digit_preservation_rate": self.check_digit_preservation_rate,
            "prefix_preservation_rate": self.prefix_preservation_rate,
        }


def reconstruction_attack(
    shifted_dates: Sequence[ShiftedDate] = (),
    *,
    anchors: Sequence[DateAnchor] = (),
    surrogate_pairs: Sequence[tuple[str, str]] = (),
    prefix_length: int = DEFAULT_PREFIX_LENGTH,
    check_digit_validator: Callable[[str], bool] | None = None,
) -> ReconstructionAttackResult:
    """Reconstruct shifted dates from public anchors and inspect surrogates.

    Shift recovery: for each patient, every anchor whose group and role match
    an emitted date implies an offset (shifted day minus anchored true day).
    The attacker uses the most common implied offset; ties go to the first
    declared anchor. Applying it to the patient's dates with other roles
    counts how many true dates are reconstructed exactly. Without a matching
    anchor the shift part reports ``"not_assessed"``.

    Surrogate structure: each ``(original, surrogate)`` pair is compared after
    removing separators and case. A prefix is preserved when the first
    ``prefix_length`` characters match. A check digit is assessed only when
    ``check_digit_validator`` accepts the original, and is preserved when the
    final characters match. The pairs stay in memory and are never sent
    anywhere.

    Args:
        shifted_dates: Emitted dates with their evaluator-held true values.
        anchors: Public true dates the attacker is assumed to know.
        surrogate_pairs: Aligned original and surrogate identifiers.
        prefix_length: Leading characters compared; 6 covers a payment-card
            issuer prefix, 3 a US SSN area number.
        check_digit_validator: Returns ``True`` for an original with a valid
            terminal check digit. Defaults to the repository Luhn validator
            (13 or more digits); pass another repository validator, such
            as ``openmed.core.pii_entity_merger.validate_npi``, for other
            formats.

    Returns:
        Aggregate counts with derived rates and statuses.

    Raises:
        ValueError: If an input has the wrong type, a surrogate pair is too
            short for the prefix, or the validator fails. Messages never
            contain the supplied values.
    """

    if type(prefix_length) is not int or prefix_length < 1:
        raise ValueError("prefix_length must be a positive integer")
    if check_digit_validator is not None and not callable(check_digit_validator):
        raise ValueError("check_digit_validator must be callable")
    observations = _items(shifted_dates, ShiftedDate, "shifted_dates")
    declared = _items(anchors, DateAnchor, "anchors")
    pairs = _surrogate_pairs(surrogate_pairs)

    shift_counts = _recover_shifts(observations, declared)
    surrogate_counts = _surrogate_structure(
        pairs,
        prefix_length=prefix_length,
        validator=check_digit_validator or _luhn_valid,
    )
    return ReconstructionAttackResult(
        anchors_declared=len(declared), **shift_counts, **surrogate_counts
    )


def _recover_shifts(
    observations: Sequence[ShiftedDate],
    anchors: Sequence[DateAnchor],
) -> dict[str, int]:
    by_group: defaultdict[str, list[ShiftedDate]] = defaultdict(list)
    for observation in observations:
        by_group[observation.group].append(observation)
    anchors_by_group: defaultdict[str, list[DateAnchor]] = defaultdict(list)
    for anchor in anchors:
        anchors_by_group[anchor.group].append(anchor)

    counts = dict.fromkeys(
        (
            "anchors_matched",
            "patients_assessed",
            "patients_recovered",
            "dates_assessed",
            "dates_recovered",
        ),
        0,
    )
    for group, group_anchors in anchors_by_group.items():
        emitted = by_group.get(group, [])
        offsets: Counter[int] = Counter()
        anchored_roles: set[str] = set()
        for anchor in group_anchors:
            matched = [item for item in emitted if item.role == anchor.role]
            if not matched:
                continue
            counts["anchors_matched"] += 1
            anchored_roles.add(anchor.role)
            offsets.update((item.shifted - anchor.true_date).days for item in matched)
        targets = [item for item in emitted if item.role not in anchored_roles]
        if not offsets or not targets:
            continue
        # most_common keeps first-seen order among equal counts.
        offset = offsets.most_common(1)[0][0]
        recovered = sum(
            (item.shifted - item.original).days == offset for item in targets
        )
        counts["patients_assessed"] += 1
        counts["patients_recovered"] += recovered > 0
        counts["dates_assessed"] += len(targets)
        counts["dates_recovered"] += recovered
    return counts


def _surrogate_structure(
    pairs: Sequence[tuple[str, str]],
    *,
    prefix_length: int,
    validator: Callable[[str], bool],
) -> dict[str, int]:
    counts = dict.fromkeys(
        (
            "surrogates_assessed",
            "check_digits_assessed",
            "check_digits_preserved",
            "prefixes_preserved",
        ),
        0,
    )
    for original, surrogate in pairs:
        source = _compact(original)
        replacement = _compact(surrogate)
        if len(source) <= prefix_length or len(replacement) <= prefix_length:
            raise ValueError("surrogate pair is too short for prefix_length")
        counts["surrogates_assessed"] += 1
        counts["prefixes_preserved"] += (
            source[:prefix_length] == replacement[:prefix_length]
        )
        if _accepts(validator, original):
            counts["check_digits_assessed"] += 1
            counts["check_digits_preserved"] += source[-1] == replacement[-1]
    return counts


def _items(values: Any, kind: type, name: str) -> tuple[Any, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of {kind.__name__}")
    if any(type(item) is not kind for item in values):
        raise ValueError(f"{name} must contain only {kind.__name__} items")
    return tuple(values)


def _surrogate_pairs(values: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError("surrogate_pairs must be a sequence of string pairs")
    pairs: list[tuple[str, str]] = []
    for pair in values:
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or not all(type(value) is str and value for value in pair)
        ):
            raise ValueError("surrogate_pairs must contain non-empty string pairs")
        pairs.append((pair[0], pair[1]))
    return tuple(pairs)


def _require_key(value: Any, name: str) -> None:
    if type(value) is not str or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _coerce_day(value: Any, name: str) -> date:
    if type(value) is date:
        return value
    if type(value) is not str:
        raise ValueError(f"{name} date must be a date or ISO 8601 string")
    # The parser message quotes the input, so raise outside the handler to
    # keep it out of the exception context.
    try:
        parsed: date | None = date.fromisoformat(value)
    except ValueError:
        parsed = None
    if parsed is None:
        raise ValueError(f"{name} date must be an ISO 8601 calendar day")
    return parsed


def _compact(value: str) -> str:
    return "".join(character for character in value if character.isalnum()).upper()


def _accepts(validator: Callable[[str], bool], value: str) -> bool:
    # Validator messages may quote the identifier, so raise outside the
    # handler to keep them out of the exception context.
    try:
        verdict = validator(value)
    except Exception:
        verdict = None
    if type(verdict) is not bool:
        raise ValueError("check_digit_validator failed or did not return a bool")
    return verdict


def _luhn_valid(value: str) -> bool:
    from openmed.core.anonymizer.providers.clinical_ids import validate_luhn

    return validate_luhn(value)


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


__all__ = [
    "ASSESSED",
    "DEFAULT_PREFIX_LENGTH",
    "NOT_ASSESSED",
    "DateAnchor",
    "ReconstructionAttackResult",
    "ShiftedDate",
    "reconstruction_attack",
]
