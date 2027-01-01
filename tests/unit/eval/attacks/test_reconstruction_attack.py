"""Anchor-based reconstruction attack and its opt-in release-gate check."""

from __future__ import annotations

import json
import math
import random
from datetime import date, datetime
from pathlib import Path

import pytest

from openmed.core.anonymizer.format_preserve import preserve_id_pattern
from openmed.core.anonymizer.providers.clinical_ids import (
    generate_luhn_identifier,
    validate_luhn,
)
from openmed.core.date_shift import stable_offset_for
from openmed.core.surrogate_vault import SurrogateVault
from openmed.eval import evaluate_reconstruction_attack_gate as exported_gate
from openmed.eval.attacks import (
    DateAnchor,
    ReconstructionAttackResult,
    ShiftedDate,
    reconstruction_attack,
)
from openmed.eval.golden_journey import (
    JourneyPrivacyContext,
    JourneyPrivacySource,
    load_golden_journey_scenario,
)
from openmed.eval.release_gates import (
    ReleaseGate,
    evaluate_fixture_preservation_gate,
    evaluate_reconstruction_attack_gate,
)
from tests.fixtures.journey_release import privacy_control_processor

JOURNEY = Path(__file__).resolve().parents[3] / "fixtures" / "journey" / "v3"
SHIFT_SECRET = b"synthetic-reconstruction-shift-secret-32b"
VAULT_SECRET = b"synthetic-reconstruction-vault-secret-32b"
PATIENT_A = "synthetic-reconstruction-patient-alpha"
PATIENT_B = "synthetic-reconstruction-patient-beta"
MAX_DAYS = 365
ROLES = ("interval_start", "interval_end")
# The golden Journey has a single patient. A second synthetic patient is
# derived from the same payloads with its interval moved, so an anchor that
# carries the wrong patient's date is distinguishable from a correct one.
PATIENT_B_DATES = {
    "2026-01-02": "2026-02-10",
    "20260102": "20260210",
    "2026-01-07": "2026-02-15",
    "20260107": "20260215",
}
METRIC_KEYS = {
    "shift_status",
    "anchors_declared",
    "anchors_matched",
    "patients_assessed",
    "patients_recovered",
    "dates_assessed",
    "dates_recovered",
    "shift_recovery_rate",
    "date_recovery_rate",
    "surrogate_status",
    "surrogates_assessed",
    "check_digits_assessed",
    "check_digits_preserved",
    "prefixes_preserved",
    "check_digit_preservation_rate",
    "prefix_preservation_rate",
}


def _golden_sources(moved: dict[str, str] | None = None) -> list[JourneyPrivacySource]:
    scenario = load_golden_journey_scenario(JOURNEY / "scenario.json")
    sources = []
    for item in scenario["sources"]:
        text = (
            item["document_text"] if item["format"] == "dicom_sr" else item["payload"]
        )
        for old, new in (moved or {}).items():
            text = text.replace(old, new)
        sources.append(JourneyPrivacySource(item["format"], text))
    return sources


def _deidentify(
    patient_key: str, sources: list[JourneyPrivacySource]
) -> tuple[list[ShiftedDate], list[tuple[str, str]]]:
    """Run the Journey processor, which uses OpenMed's patient-keyed shift."""

    context = JourneyPrivacyContext(
        patient_key, SHIFT_SECRET, MAX_DAYS, SurrogateVault.in_memory(VAULT_SECRET)
    )
    dates: list[ShiftedDate] = []
    identifiers: list[tuple[str, str]] = []
    for source in sources:
        output = privacy_control_processor(source, context)
        spans = sorted(output.dates, key=lambda span: span.start)
        assert len(spans) == len(ROLES)
        for role, span in zip(ROLES, spans):
            dates.append(
                ShiftedDate(
                    patient_key,
                    role,
                    output.text[span.replacement_start : span.replacement_end],
                    source.text[span.start : span.end],
                )
            )
        identifiers.extend(
            (
                source.text[span.start : span.end],
                output.text[span.replacement_start : span.replacement_end],
            )
            for span in output.identifiers
        )
    return dates, identifiers


def _public_visit_start() -> date:
    golden = json.loads((JOURNEY / "golden.json").read_text(encoding="utf-8"))
    visit = golden["omop"]["projection"]["tables"]["visit_occurrence"][0]
    return date.fromisoformat(visit["visit_start_date"])


def _luhn_pairs() -> tuple[str, str, str]:
    """Return a synthetic Luhn original, a leaky surrogate and a safe surrogate."""

    original = generate_luhn_identifier(prefix="400000", rng=random.Random(5251))
    rng = random.Random(1)
    leaky = generate_luhn_identifier(prefix="400000", rng=rng)
    while leaky == original or leaky[-1] != original[-1]:
        leaky = generate_luhn_identifier(prefix="400000", rng=rng)
    safe = preserve_id_pattern(original, rng=random.Random(2))
    assert validate_luhn(original) and validate_luhn(leaky)
    assert safe[:6] != original[:6] and safe[-1] != original[-1]
    return original, leaky, safe


def _two_patient_result(**kwargs) -> ReconstructionAttackResult:
    dates_a, _ = _deidentify(PATIENT_A, _golden_sources())
    dates_b, _ = _deidentify(PATIENT_B, _golden_sources(PATIENT_B_DATES))
    visit_start = _public_visit_start()
    return reconstruction_attack(
        dates_a + dates_b,
        anchors=[
            DateAnchor(PATIENT_A, "interval_start", visit_start),
            # Patient A's public date wrongly attributed to patient B.
            DateAnchor(PATIENT_B, "interval_start", visit_start),
        ],
        **kwargs,
    )


def test_one_public_anchor_recovers_journey_shift_and_fails_gate_at_zero() -> None:
    dates, identifiers = _deidentify(PATIENT_A, _golden_sources())
    offset = stable_offset_for(PATIENT_A, max_days=MAX_DAYS, secret=SHIFT_SECRET)
    assert len(dates) == 10
    assert {(item.shifted - item.original).days for item in dates} == {offset}

    result = reconstruction_attack(
        dates,
        anchors=[DateAnchor(PATIENT_A, "interval_start", _public_visit_start())],
        surrogate_pairs=identifiers,
        prefix_length=3,
    )

    assert result.shift_status == "assessed"
    assert (result.anchors_declared, result.anchors_matched) == (1, 1)
    assert (result.patients_assessed, result.patients_recovered) == (1, 1)
    assert (result.dates_assessed, result.dates_recovered) == (5, 5)
    assert result.shift_recovery_rate == result.date_recovery_rate == 1.0
    # The subject surrogate keeps neither the prefix nor a check digit.
    assert (result.surrogates_assessed, result.prefixes_preserved) == (5, 0)
    assert result.check_digits_assessed == 0
    assert result.check_digit_preservation_rate is None

    metric = result.to_metric()
    check = evaluate_reconstruction_attack_gate(metric, ceiling=0)
    assert not check.passed and check.reason == "recovery_above_ceiling"
    assert check.details["shift_recovery_rate"] == 1.0
    assert check.details["ceiling"] == 0.0

    report = {"metrics": {"reconstruction_attack": metric}}
    default = ReleaseGate().preview(report).gate_results
    assert all(item.gate != "reconstruction_attack" for item in default)
    opted_in = ReleaseGate(reconstruction_attack_ceiling=0).preview(report)
    assert check in opted_in.gate_results
    assert exported_gate is evaluate_reconstruction_attack_gate


def test_without_anchors_the_shift_part_is_not_assessed() -> None:
    dates, identifiers = _deidentify(PATIENT_A, _golden_sources())
    visit_start = _public_visit_start()
    cases = {
        "no_anchor": [],
        "unknown_role": [DateAnchor(PATIENT_A, "discharge", visit_start)],
        "absent_patient": [DateAnchor(PATIENT_B, "interval_start", visit_start)],
    }
    for name, anchors in cases.items():
        result = reconstruction_attack(
            dates, anchors=anchors, surrogate_pairs=identifiers, prefix_length=3
        )
        metric = result.to_metric()
        assert metric["shift_status"] == "not_assessed", name
        assert metric["shift_recovery_rate"] is None, name
        assert metric["date_recovery_rate"] is None, name
        assert metric["patients_assessed"] == metric["dates_assessed"] == 0, name
        assert metric["anchors_matched"] == 0, name

        check = evaluate_reconstruction_attack_gate(metric, ceiling=1)
        assert not check.passed and check.reason == "not_assessed", name
        assert check.details["shift_recovery_rate"] is None, name

    # A patient whose only date is the anchored one has nothing to reconstruct.
    lone = [item for item in dates if item.role == "interval_start"]
    result = reconstruction_attack(
        lone, anchors=[DateAnchor(PATIENT_A, "interval_start", visit_start)]
    )
    assert result.anchors_matched == 1 and result.shift_status == "not_assessed"

    # Absent evidence and a fully unassessed attack both fail closed.
    missing = evaluate_reconstruction_attack_gate(None, ceiling=1)
    assert (missing.passed, missing.reason, dict(missing.details)) == (
        False,
        "not_assessed",
        {},
    )
    empty = reconstruction_attack(dates).to_metric()
    assert empty["surrogate_status"] == "not_assessed"
    check = evaluate_reconstruction_attack_gate(empty, ceiling=1)
    assert (check.passed, check.reason) == (False, "not_assessed")
    assert dict(check.details) == {**empty, "ceiling": 1.0}


def test_outputs_contain_only_rates_and_counts() -> None:
    dates, identifiers = _deidentify(PATIENT_A, _golden_sources())
    original, leaky, safe = _luhn_pairs()
    anchor = DateAnchor(PATIENT_A, "interval_start", _public_visit_start())
    result = reconstruction_attack(
        dates,
        anchors=[anchor],
        surrogate_pairs=[*identifiers, (original, leaky), (original, safe)],
        prefix_length=3,
    )
    metric = result.to_metric()
    check = evaluate_reconstruction_attack_gate(metric, ceiling=0)

    assert set(metric) == METRIC_KEYS
    for key, value in metric.items():
        if key.endswith("_status"):
            assert value in {"assessed", "not_assessed"}
        elif key.endswith("_rate"):
            assert value is None or (type(value) is float and 0 <= value <= 1)
        else:
            assert type(value) is int and 0 <= value <= len(dates) + 7

    offset = stable_offset_for(PATIENT_A, max_days=MAX_DAYS, secret=SHIFT_SECRET)
    assert abs(offset) > len(dates) + 7
    numbers = [v for v in check.details.values() if isinstance(v, (int, float))]
    assert offset not in numbers and -offset not in numbers

    rendered = " ".join(
        (
            json.dumps(metric),
            json.dumps(check.to_dict()),
            repr(result),
            repr(check),
            repr(anchor),
            repr(dates[0]),
        )
    )
    protected = {
        PATIENT_A,
        original,
        leaky,
        safe,
        original[:6],
        *(value for pair in identifiers for value in pair),
    }
    for item in dates:
        for day in (item.shifted, item.original):
            protected.update((day.isoformat(), day.strftime("%Y%m%d")))
    for value in protected:
        assert value not in rendered


def test_errors_never_contain_the_supplied_values() -> None:
    original, _leaky, _safe = _luhn_pairs()
    secret_day = "2026-02-30"

    def failing_validator(value: str) -> bool:
        raise RuntimeError(f"cannot validate {value}")

    attempts = [
        lambda: ShiftedDate(PATIENT_A, "role", secret_day, "2026-01-02"),
        lambda: DateAnchor(PATIENT_A, "role", secret_day),
        lambda: DateAnchor(PATIENT_A, "role", datetime(2026, 1, 2)),
        lambda: DateAnchor("", "role", date(2026, 1, 2)),
        lambda: reconstruction_attack(surrogate_pairs=[(original, "4000")]),
        lambda: reconstruction_attack(surrogate_pairs=[(original, "")]),
        lambda: reconstruction_attack(
            surrogate_pairs=[(original, original)],
            check_digit_validator=failing_validator,
        ),
        lambda: reconstruction_attack(
            surrogate_pairs=[(original, original)],
            check_digit_validator=lambda value: value,
        ),
    ]
    for attempt in attempts:
        with pytest.raises(ValueError) as caught:
            attempt()
        error = caught.value
        assert error.__cause__ is None and error.__context__ is None
        for value in (PATIENT_A, original, secret_day):
            assert value not in str(error)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shifted_dates": [{"group": "a"}]},
        {"shifted_dates": "2026-01-02"},
        {"anchors": [("a", "role", "2026-01-02")]},
        {"surrogate_pairs": [("4000001234567899",)]},
        {"surrogate_pairs": "4000001234567899"},
        {"prefix_length": 0},
        {"prefix_length": True},
        {"check_digit_validator": "luhn"},
    ],
)
def test_malformed_attack_inputs_are_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        reconstruction_attack(**kwargs)


def test_anchor_for_another_patient_does_not_recover_its_shift() -> None:
    result = _two_patient_result()
    assert (result.anchors_declared, result.anchors_matched) == (2, 2)
    assert (result.patients_assessed, result.patients_recovered) == (2, 1)
    assert (result.dates_assessed, result.dates_recovered) == (10, 5)
    assert result.shift_recovery_rate == result.date_recovery_rate == 0.5

    # One patient's anchor never transfers to another patient's dates.
    dates_a, _ = _deidentify(PATIENT_A, _golden_sources())
    dates_b, _ = _deidentify(PATIENT_B, _golden_sources(PATIENT_B_DATES))
    offset_a = stable_offset_for(PATIENT_A, max_days=MAX_DAYS, secret=SHIFT_SECRET)
    offset_b = stable_offset_for(PATIENT_B, max_days=MAX_DAYS, secret=SHIFT_SECRET)
    assert offset_a != offset_b
    anchor_a = DateAnchor(PATIENT_A, "interval_start", _public_visit_start())
    only_a = reconstruction_attack(dates_a + dates_b, anchors=[anchor_a])
    assert (only_a.patients_assessed, only_a.dates_assessed) == (1, 5)
    assert only_a.dates_recovered == 5


def test_surrogate_structure_flags_preserved_check_digit_and_prefix_only() -> None:
    original, leaky, safe = _luhn_pairs()

    flagged = reconstruction_attack(surrogate_pairs=[(original, leaky)])
    assert flagged.surrogate_status == "assessed"
    assert (flagged.check_digits_assessed, flagged.check_digits_preserved) == (1, 1)
    assert flagged.prefixes_preserved == 1
    assert flagged.check_digit_preservation_rate == 1.0
    assert flagged.prefix_preservation_rate == 1.0
    # Observed leakage outranks the unassessed shift part.
    leaked = evaluate_reconstruction_attack_gate(flagged.to_metric(), ceiling=0.5)
    assert (leaked.passed, leaked.reason) == (False, "recovery_above_ceiling")

    # OpenMed's digit-replacing generator breaks both the prefix and the
    # check digit, so it is not flagged.
    clean = reconstruction_attack(surrogate_pairs=[(original, safe)])
    assert (clean.check_digits_assessed, clean.check_digits_preserved) == (1, 0)
    assert clean.prefixes_preserved == 0
    assert clean.check_digit_preservation_rate == 0.0
    assert clean.prefix_preservation_rate == 0.0

    # An original without a valid check digit has no check digit to leak.
    invalid = original[:-1] + str((int(original[-1]) + 1) % 10)
    assert not validate_luhn(invalid)
    unchecked = reconstruction_attack(surrogate_pairs=[(invalid, invalid)])
    assert unchecked.check_digits_assessed == 0
    assert unchecked.check_digit_preservation_rate is None
    assert unchecked.prefix_preservation_rate == 1.0

    # Separators and case are ignored; a caller validator replaces Luhn.
    spaced = " ".join(original[i : i + 4] for i in range(0, len(original), 4))
    pairs = [(spaced, leaky), ("ab-123456-7", "AB 999999 7")]
    assert reconstruction_attack(surrogate_pairs=pairs).check_digits_assessed == 1
    custom = reconstruction_attack(
        surrogate_pairs=pairs, prefix_length=2, check_digit_validator=lambda _: True
    )
    assert custom.check_digits_assessed == custom.check_digits_preserved == 2
    assert custom.prefixes_preserved == 2


def test_gate_passes_when_every_rate_is_within_the_ceiling() -> None:
    original, _leaky, safe = _luhn_pairs()
    result = _two_patient_result(surrogate_pairs=[(original, safe)])
    metric = result.to_metric()

    passing = evaluate_reconstruction_attack_gate(metric, ceiling=0.5)
    assert passing.passed and passing.reason == "ok"
    assert passing.details["shift_recovery_rate"] == 0.5
    assert passing.details["check_digit_preservation_rate"] == 0.0
    assert passing.details["shift_status"] == "assessed"

    failing = evaluate_reconstruction_attack_gate(metric, ceiling=0.25)
    assert not failing.passed and failing.reason == "recovery_above_ceiling"

    round_tripped = json.loads(json.dumps(metric))
    assert evaluate_reconstruction_attack_gate(round_tripped, ceiling=0.5) == passing

    report = {"metrics": {"reconstruction_attack": metric}}
    gate = ReleaseGate(reconstruction_attack_ceiling=0.5)
    assert passing in gate.preview(report).gate_results


@pytest.mark.parametrize(
    "ceiling", [-0.01, 1.01, math.nan, math.inf, True, False, "0", None]
)
def test_invalid_ceilings_are_rejected_like_the_preservation_gate(ceiling) -> None:
    metric = reconstruction_attack().to_metric()
    with pytest.raises(ValueError, match="fixture_preservation_ceiling"):
        evaluate_fixture_preservation_gate(None, ceiling=ceiling)
    with pytest.raises(ValueError, match="reconstruction_attack_ceiling"):
        evaluate_reconstruction_attack_gate(metric, ceiling=ceiling)
    if ceiling is not None:
        with pytest.raises(ValueError, match="fixture_preservation_ceiling"):
            ReleaseGate(fixture_preservation_ceiling=ceiling)
        with pytest.raises(ValueError, match="reconstruction_attack_ceiling"):
            ReleaseGate(reconstruction_attack_ceiling=ceiling)


def test_malformed_or_inconsistent_evidence_fails_without_details() -> None:
    original, leaky, _safe = _luhn_pairs()
    metric = _two_patient_result(surrogate_pairs=[(original, leaky)]).to_metric()
    assert evaluate_reconstruction_attack_gate(metric, ceiling=1).passed

    invalid = [
        "not a mapping",
        {**metric, "raw_dates": ["2026-01-02"]},
        {key: value for key, value in metric.items() if key != "dates_assessed"},
        {**metric, "patients_assessed": True},
        {**metric, "dates_recovered": -1},
        {**metric, "dates_recovered": 11},
        {**metric, "anchors_matched": 3},
        {**metric, "check_digits_assessed": 2},
        {**metric, "shift_recovery_rate": 0.0},
        {**metric, "shift_recovery_rate": "0.5"},
        {**metric, "shift_recovery_rate": None},
        {**metric, "shift_status": "not_assessed"},
        {
            **reconstruction_attack().to_metric(),
            "shift_recovery_rate": 0.0,
        },
        {
            **reconstruction_attack().to_metric(),
            "surrogate_status": "assessed",
        },
    ]
    for candidate in invalid:
        check = evaluate_reconstruction_attack_gate(candidate, ceiling=1)
        assert not check.passed and check.reason == "invalid_evidence"
        assert not check.details
