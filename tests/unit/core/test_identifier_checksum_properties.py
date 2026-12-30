"""Error-detection properties of the shared identifier checksum validators.

``test_identifier_vectors.py`` checks each validator against a few fixed
values. This module starts from the same valid values and checks what each
algorithm promises: every single-digit substitution is rejected, and, for the
schemes that guarantee it, so is every swap of two adjacent different digits.
A port that weakens a weight table can pass the fixed vectors and fail here.

Failures name the validator, the index of the valid value in the fixture and
the digit positions, never the value itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterator

import pytest

from openmed.core import pii_i18n
from openmed.core.anonymizer.providers import clinical_ids

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "parity"
    / "identifier_validators_v1.json"
)
VALID_VALUES: dict[str, list[str]] = {
    case["validator"]: case["valid"]
    for case in json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["cases"]
}

ASCII_DIGITS = "0123456789"

# SSN is the only validator in the fixture without a check digit.
WITHOUT_CHECKSUM = {"SSN"}

# Luhn catches every substitution but not every swap, so it is kept apart.
LUHN_BASED: dict[str, Callable[[str], bool]] = {
    "Luhn": clinical_ids.validate_luhn,
    "NPI": clinical_ids.validate_npi,
    "Canadian SIN": clinical_ids.validate_canadian_sin,
}
DETECTS_ADJACENT_SWAPS: dict[str, Callable[[str], bool]] = {
    "IBAN": clinical_ids.validate_iban,
    "Aadhaar": pii_i18n.validate_aadhaar,
    "UK NHS number": clinical_ids.validate_uk_nhs_number,
    "Dutch BSN": pii_i18n.validate_dutch_bsn,
    "Spanish DNI": pii_i18n.validate_spanish_dni,
    "French NIR": pii_i18n.validate_french_nir,
    "Chinese resident ID": pii_i18n.validate_chinese_resident_id,
}
CHECKSUM_VALIDATORS = {**LUHN_BASED, **DETECTS_ADJACENT_SWAPS}


def _digit_positions(value: str) -> list[int]:
    return [index for index, char in enumerate(value) if char in ASCII_DIGITS]


def _substitutions(value: str) -> Iterator[tuple[int, str]]:
    """Yield every value that differs from ``value`` in exactly one digit."""

    for position in _digit_positions(value):
        for digit in ASCII_DIGITS:
            if digit != value[position]:
                yield position, value[:position] + digit + value[position + 1 :]


def _adjacent_swaps(value: str) -> Iterator[tuple[int, str]]:
    """Yield ``value`` with each pair of neighboring, different digits swapped.

    Digits separated only by formatting count as neighbors.
    """

    positions = _digit_positions(value)
    for left, right in zip(positions, positions[1:]):
        if any(char.isalnum() for char in value[left + 1 : right]):
            continue
        if value[left] != value[right]:
            chars = list(value)
            chars[left], chars[right] = chars[right], chars[left]
            yield left, "".join(chars)


def _accepted(
    validate: Callable[[str], bool],
    values: list[str],
    mutate: Callable[[str], Iterator[tuple[int, str]]],
) -> list[str]:
    """Describe each mutation that ``validate`` accepts, without its value."""

    return [
        f"value {index}, digit position {position}"
        for index, value in enumerate(values, start=1)
        for position, mutated in mutate(value)
        if validate(mutated)
    ]


def test_every_checksum_validator_in_the_fixture_is_covered() -> None:
    assert set(CHECKSUM_VALIDATORS) == set(VALID_VALUES) - WITHOUT_CHECKSUM


@pytest.mark.parametrize("name", CHECKSUM_VALIDATORS)
def test_every_single_digit_substitution_is_rejected(name: str) -> None:
    validate, values = CHECKSUM_VALIDATORS[name], VALID_VALUES[name]

    assert all(map(validate, values)), f"{name}: a fixture value is not valid"
    accepted = _accepted(validate, values, _substitutions)
    assert not accepted, f"{name} accepted a substitution: {accepted}"


@pytest.mark.parametrize("name", DETECTS_ADJACENT_SWAPS)
def test_every_adjacent_swap_is_rejected(name: str) -> None:
    validate, values = DETECTS_ADJACENT_SWAPS[name], VALID_VALUES[name]

    assert any(True for value in values for _ in _adjacent_swaps(value)), name
    accepted = _accepted(validate, values, _adjacent_swaps)
    assert not accepted, f"{name} accepted a swap: {accepted}"


@pytest.mark.parametrize("name", LUHN_BASED)
def test_luhn_accepts_a_swap_of_zero_and_nine(name: str) -> None:
    """Record a known limit of Luhn: 09 and 90 add the same to the sum.

    Doubling 9 gives 18, whose digits add up to 9, so the pair is worth 9 in
    either order. The three validators follow the algorithm; this is not a bug.
    """

    validate, template = LUHN_BASED[name], VALID_VALUES[name][0]
    # Put 09 just before the check digit and keep the check digit that fits.
    with_09 = [template[:-3] + "09" + digit for digit in ASCII_DIGITS]
    valid = [value for value in with_09 if validate(value)]

    assert len(valid) == 1, name
    assert validate(valid[0][:-3] + "90" + valid[0][-1]), name


def test_the_checks_notice_a_weakened_checksum() -> None:
    """Guard the helpers: a plain digit sum misses swaps, and an even weight
    misses substitutions."""

    def digit_sum(value: str) -> bool:
        return sum(map(int, value)) % 10 == 0

    def even_weight(value: str) -> bool:
        return sum(2 * int(digit) for digit in value) % 10 == 0

    assert not _accepted(digit_sum, ["1234567895"], _substitutions)
    assert _accepted(digit_sum, ["1234567895"], _adjacent_swaps)
    assert _accepted(even_weight, ["1234567895"], _substitutions)
