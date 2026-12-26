"""Deterministic parsing of common trial criterion shapes."""

from __future__ import annotations

import pytest

from openmed.clinical.journey import JourneySnapshot
from openmed.clinical.journey_contracts import canonical_digest, derived_opaque_id
from openmed.clinical.trials import (
    JourneySignal,
    ParsedTrialCriteria,
    TrialContractError,
    TrialCriterion,
    TrialCriterionState,
    TrialLocation,
    TrialStudyRecord,
    evaluate_trial_eligibility,
    parse_trial_criteria,
)
from openmed.eval.suites.trial_eligibility import (
    TrialEligibilityBenchmarkCase,
    run_trial_eligibility_benchmark,
)

SNAPSHOT = JourneySnapshot.at(derived_opaque_id("patient", "criteriashapes"), 3)
EVALUATED_AT = "2026-09-21T10:00:00Z"


def _study(*lines: str, section: str = "Inclusion", number: int = 1):
    bullets = "\n".join(f"  - {line}" for line in lines)
    return TrialStudyRecord(
        study_id=f"NCT{number:08d}",
        overall_status="RECRUITING",
        brief_title="Synthetic asthma study",
        official_title=None,
        last_update_date="2026-09-20",
        conditions=("Asthma",),
        interventions=(),
        locations=(TrialLocation(country="France"),),
        eligibility_text=f"{section} Criteria:\r\n{bullets}\n",
        retrieved_at="2026-09-21T08:00:00Z",
        source_digest="sha256:" + "1" * 64,
    )


def _parse(line: str, section: str = "Inclusion") -> TrialCriterion:
    (criterion,) = parse_trial_criteria(_study(line, section=section)).criteria
    return criterion


def _signal(kind: str, concept: str, **values) -> JourneySignal:
    return JourneySignal(
        concept_kind=kind,
        concept=concept,
        snapshot_id=SNAPSHOT.snapshot_id,
        snapshot_digest=canonical_digest(SNAPSHOT.to_dict()),
        fact_ids=(derived_opaque_id("fact", concept),),
        evidence_ids=(derived_opaque_id("evidence", concept),),
        **values,
    )


def _state(line: str, signal: JourneySignal, section: str = "Inclusion"):
    result = evaluate_trial_eligibility(
        _study(line, section=section), SNAPSHOT, (signal,), evaluated_at=EVALUATED_AT
    )
    return result.criterion_results[0].state


@pytest.mark.parametrize(
    ("line", "concept", "operator", "value", "unit", "days"),
    [
        ("ALT <= 2.5 x ULN", "ALT", "lte", "2.5", "uln", None),
        ("ALT ≤ 3 times the upper limit of normal", "ALT", "lte", "3", "uln", None),
        ("AST < 5×ULN.", "AST", "lt", "5", "uln", None),
        ("Hemoglobin ≥ 9 g/dL", "Hemoglobin", "gte", "9", "g/dl", None),
        ("Hemoglobin of at least 9.0 g/dL", "Hemoglobin", "gte", "9", "g/dl", None),
        ("hba1c <= 7.5 %", "hba1c", "lte", "7.5", "percent", None),
        ("Serum creatinine no more than 130 µmol/L", "Serum creatinine")
        + ("lte", "130", "umol/l", None),
        ("Absolute neutrophil count (ANC) >= 1,500/mm3", "Absolute neutrophil count")
        + ("gte", "1500", "cells/mm3", None),
        ("Platelets >= 100 x 10^9/L", "Platelets", "gte", "100", "x10e9/l", None),
        ("Platelets ≥ 100 × 10⁹/L", "Platelets", "gte", "100", "x10e9/l", None),
        ("ALT < 3 x ULN within 2 weeks before randomization", "ALT")
        + ("lt", "3", "uln", 14),
    ],
)
def test_lab_thresholds(line, concept, operator, value, unit, days) -> None:
    criterion = _parse(line)
    assert criterion.supported
    assert (criterion.concept_kind, criterion.concept) == ("observation", concept)
    assert criterion.operator.value == operator
    assert criterion.value.to_dict() == {
        "normalized_value": value,
        "unit": unit,
        "value_type": "number",
    }
    assert (criterion.window and criterion.window.within_days) == days


@pytest.mark.parametrize(
    ("line", "section", "operator", "kind", "concept", "days"),
    [
        ("Chemotherapy within 4 weeks of enrollment", "Exclusion", "exists")
        + ("medication", "Chemotherapy", 28),
        ("Major surgery within the past 3 months", "Exclusion", "exists")
        + ("procedure", "Major surgery", 90),
        ("Treatment with warfarin within 14 days prior to screening", "Exclusion")
        + ("exists", "medication", "warfarin", 14),
        ("No radiotherapy within 21 days before the first dose", "Inclusion")
        + ("absent", "procedure", "radiotherapy", 21),
        ("At least 4 weeks since last chemotherapy", "Inclusion", "absent")
        + ("medication", "chemotherapy", 28),
        ("Washout of at least 14 days from prior systemic therapy", "Inclusion")
        + ("absent", "medication", "systemic therapy", 14),
        ("≥ 28 days have elapsed since completion of radiotherapy", "Inclusion")
        + ("absent", "procedure", "radiotherapy", 28),
        ("No prior chemotherapy", "Inclusion", "absent")
        + ("medication", "chemotherapy", None),
        ("No history of stroke", "Inclusion", "absent", "condition", "stroke", None),
        ("No known history of stroke in the past 6 months", "Inclusion", "absent")
        + ("condition", "stroke", 180),
        ("Absence of brain metastases", "Inclusion", "absent")
        + ("condition", "brain metastases", None),
        ("No active infection", "Inclusion", "absent")
        + ("condition", "active infection", None),
        ("Female participants", "Inclusion", "exists")
        + ("observation", "female sex", None),
        ("Men only", "Inclusion", "exists", "observation", "male sex", None),
        ("Pregnant women", "Exclusion", "exists", "condition", "pregnancy", None),
        ("Not pregnant", "Inclusion", "absent", "condition", "pregnancy", None),
    ],
)
def test_windows_absence_sex_and_pregnancy(
    line, section, operator, kind, concept, days
) -> None:
    criterion = _parse(line, section)
    assert criterion.supported
    assert criterion.operator.value == operator
    assert (criterion.concept_kind, criterion.concept) == (kind, concept)
    assert criterion.value is None
    assert (criterion.window and criterion.window.within_days) == days


@pytest.mark.parametrize(
    "line",
    [
        # Numbers that are not lab thresholds.
        "At least 2 prior lines of therapy",
        "ECOG performance status 0 to 1",
        "Grade 2 neuropathy",
        "Body weight of at least 50 kg",
        "ALT normal in 2024",
        # Thresholds one criterion cannot represent faithfully.
        "ALT and AST <= 2.5 x ULN",
        "ALT not > 3 x ULN",
        "ALT <= 2.5 x ULN or <= 5 x ULN with liver metastases",
        "Creatinine <= 1,5 mg/dL",
        "Hemoglobin of at least 9 widgets",
        "ALT <= 3 x ULN within 0 days",
        # Durations that are not a washout.
        "Life expectancy of at least 12 weeks",
        "Follow-up visit within 4 weeks",
        "At least 12 weeks since diagnosis",
        "Chemotherapy within 4 weeks after enrollment",
        "Chemotherapy for at least 4 weeks",
        # Negation that does not state an absent condition.
        "No more than 3 prior regimens",
        "No upper age limit",
        "No chemotherapy",
        "No history of stroke or seizure",
        "No history of cancer other than skin cancer",
        # Qualifiers that change when or how the condition or value applies.
        "No history of seizures since childhood",
        "No history of stroke during pregnancy",
        "No history of stroke last 5 years",
        "No evidence of progression after chemotherapy",
        "No evidence of infection requiring antibiotics",
        "No active infection at screening",
        "No known brain metastases by MRI",
        "No history of stroke on anticoagulants",
        "Hemoglobin after transfusion of at least 9 g/dL",
        "ALT during treatment <= 3 x ULN",
        "At least 4 weeks since treatment with aspirin during surgery",
        # Sex and pregnancy text without one single constraint.
        "Male or female",
        "Women of childbearing potential",
        "Pregnant or breastfeeding",
        "Non-pregnant women",
        "Negative pregnancy test",
    ],
)
def test_near_misses_stay_unsupported(line: str) -> None:
    criterion = _parse(line)
    assert criterion.unsupported_reason == "fragment_unsupported"
    assert criterion.part_offsets == ()


@pytest.mark.parametrize(
    "line",
    ["No prior chemotherapy", "No history of stroke", "Not pregnant"]
    + ["At least 4 weeks since last chemotherapy"],
)
def test_absence_in_an_exclusion_section_is_left_for_review(line: str) -> None:
    assert _parse(line, "Exclusion").unsupported_reason == "fragment_unsupported"


def test_offsets_point_into_the_public_eligibility_text() -> None:
    study = _study(
        "condition: Asthma",
        "Platelets ≥ 100 x 10^9/L within 14 days of screening",
        "No history of stroke",
        "At least 4 weeks since last chemotherapy",
    )
    parsed = parse_trial_criteria(study)
    parts = [
        {name: study.eligibility_text[a:b] for name, a, b in item.part_offsets}
        for item in parsed.criteria
    ]
    assert parts == [
        {"concept": "Asthma"},
        {
            "concept": "Platelets",
            "operator": "≥",
            "value": "100",
            "unit": "x 10^9/L",
            "window": "within 14 days of screening",
        },
        {"negation": "No history of", "concept": "stroke"},
        {"window": "At least 4 weeks since", "concept": "chemotherapy"},
    ]
    assert ParsedTrialCriteria.from_dict(parsed.to_dict()) == parsed


def test_artifacts_written_without_offsets_still_load() -> None:
    data = _parse("condition: Asthma").to_dict()
    del data["part_offsets"]
    criterion = TrialCriterion.from_dict(data)
    assert criterion.part_offsets == ()
    assert criterion.to_dict() == data


@pytest.mark.parametrize("offsets", [{"concept": [4, 4]}, {"concept": [-1, 2]}])
def test_invalid_offsets_are_rejected(offsets) -> None:
    data = _parse("condition: Asthma").to_dict() | {"part_offsets": offsets}
    with pytest.raises(TrialContractError):
        TrialCriterion.from_dict(data)


@pytest.mark.parametrize(
    "line",
    ["hba1c <= 7.5 percent within 0 days", "condition: Asthma; within 99999 days"],
)
def test_out_of_range_window_does_not_abort_the_study(line: str) -> None:
    assert _parse(line).unsupported_reason == "fragment_unsupported"


def test_absence_needs_explicit_negative_evidence() -> None:
    line = "No history of stroke"
    absent = _signal("condition", "stroke", present=False)
    present = _signal("condition", "stroke", present=True)
    unrelated = _signal("condition", "asthma", present=True)
    assert _state(line, absent) is TrialCriterionState.MET
    assert _state(line, present) is TrialCriterionState.NOT_MET
    assert _state(line, unrelated) is TrialCriterionState.UNKNOWN


def test_washout_uses_the_window_and_never_infers_absence() -> None:
    line = "At least 4 weeks since last chemotherapy"
    recent = _signal(
        "medication", "chemotherapy", present=True, observed_at="2026-09-10T10:00:00Z"
    )
    older = _signal(
        "medication", "chemotherapy", present=True, observed_at="2026-06-10T10:00:00Z"
    )
    assert _state(line, recent) is TrialCriterionState.NOT_MET
    assert _state(line, older) is TrialCriterionState.UNKNOWN


def test_uln_multiple_is_not_compared_with_a_raw_lab_value() -> None:
    line = "ALT <= 2.5 x ULN"
    raw = _signal("observation", "ALT", numeric_value=2.0, unit="u/l", present=True)
    multiple = _signal("observation", "ALT", numeric_value=2.0, unit="uln")
    assert _state(line, raw) is TrialCriterionState.UNKNOWN
    assert _state(line, multiple) is TrialCriterionState.MET


def test_unsupported_share_is_reported_per_protocol() -> None:
    first = _study("condition: Asthma", "Investigator judgment", number=1)
    second = _study("ALT <= 3 x ULN", "No history of stroke", number=2)
    third = _study("Grade 2 neuropathy", "Pregnant", "Women only", "Men", number=3)
    studies = (first, second, third)
    assert [parse_trial_criteria(item).unsupported_share for item in studies] == [
        0.5,
        0.0,
        0.25,
    ]
    case = TrialEligibilityBenchmarkCase(
        case_id="synthetic-shapes",
        snapshot=SNAPSHOT,
        signals=(_signal("condition", "Asthma", present=True),),
        expected_study_ids=(first.study_id,),
        expected_criterion_states={},
        evaluated_at=EVALUATED_AT,
    )
    report = run_trial_eligibility_benchmark(studies, (case,)).to_dict()
    assert report["unsupported_fragment_share"] == 0.25
    assert report["unsupported_share_by_study_version"] == {
        first.version_id: 0.5,
        second.version_id: 0.0,
        third.version_id: 0.25,
    }
    empty = run_trial_eligibility_benchmark((), ())
    assert empty.unsupported_fragment_share == 0.0
