"""Tests for deterministic radiology report parsing and stated RADS capture."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openmed.clinical import (
    RADIOLOGY_REPORT_ADVISORY,
    parse_radiology_report,
)
from openmed.clinical.radiology_report import FINDINGS, IMPRESSION, RECOMMENDATION

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "clinical"
    / "radiology_report.jsonl"
)


def _load_fixture() -> list[dict]:
    with FIXTURE.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _norm(value: str) -> str:
    return " ".join(value.split())


# ---------------------------------------------------------------------------
# Fixture-driven gold rows
# ---------------------------------------------------------------------------


def test_fixture_rows_are_synthetic():
    rows = _load_fixture()
    assert rows
    assert all(row["metadata"]["synthetic"] is True for row in rows)


def test_parser_matches_gold_row(subtests):
    for row in _load_fixture():
        with subtests.test(row=row):
            parsed = parse_radiology_report(row["text"])
            gold = row["gold"]
            for key in ("findings", "impression", "recommendation"):
                assert _norm(parsed[f"{key}_text"]) == _norm(gold[f"{key}_text"]), key
            assert parsed["assessment_system"] == gold["assessment_system"]
            assert parsed["assessment_category"] == gold["assessment_category"]


# ---------------------------------------------------------------------------
# Segmentation behavior
# ---------------------------------------------------------------------------


def test_own_line_headings_segment_and_strip_labels():
    parsed = parse_radiology_report(
        "FINDINGS:\nClear lungs.\n\nIMPRESSION:\nNormal.\n\n"
        "RECOMMENDATION:\nNo follow-up."
    )
    assert parsed["findings_text"] == "Clear lungs."
    assert parsed["impression_text"] == "Normal."
    assert parsed["recommendation_text"] == "No follow-up."


def test_inline_heading_content_on_same_line():
    parsed = parse_radiology_report(
        "FINDINGS: Stable scarring.\nIMPRESSION: Benign.\n"
        "RECOMMENDATION: Routine screening."
    )
    assert parsed["findings_text"] == "Stable scarring."
    assert parsed["impression_text"] == "Benign."
    assert parsed["recommendation_text"] == "Routine screening."


def test_cue_fallback_when_headings_absent():
    parsed = parse_radiology_report(
        "Solid 8 mm nodule right upper lobe. "
        "Impression: suspicious nodule. "
        "Recommendation: PET-CT."
    )
    assert parsed["findings_text"] == "Solid 8 mm nodule right upper lobe."
    assert parsed["impression_text"] == "suspicious nodule."
    assert parsed["recommendation_text"] == "PET-CT."


def test_inline_cues_complete_flattened_line_start_sections():
    parsed = parse_radiology_report(
        "FINDINGS: Stable scarring. IMPRESSION: Benign. "
        "RECOMMENDATION: Routine screening."
    )
    assert parsed["findings_text"] == "Stable scarring."
    assert parsed["impression_text"] == "Benign."
    assert parsed["recommendation_text"] == "Routine screening."


def test_inline_cue_requires_a_label_boundary():
    text = "This is not an impression: just a sentence."
    parsed = parse_radiology_report(text)
    assert parsed["findings_text"] == text
    assert parsed["impression_text"] == ""


def test_report_without_headings_or_cues_is_all_findings():
    text = "Frontal radiograph shows clear lungs without acute abnormality."
    parsed = parse_radiology_report(text)
    assert parsed["findings_text"] == text
    assert parsed["impression_text"] == ""
    assert parsed["recommendation_text"] == ""


def test_section_spans_index_into_original_text():
    text = "FINDINGS: A mass.\nIMPRESSION: Suspicious."
    parsed = parse_radiology_report(text)
    spans = parsed["section_spans"]
    assert text[slice(*spans[FINDINGS])] == "A mass."
    assert text[slice(*spans[IMPRESSION])] == "Suspicious."
    assert spans[RECOMMENDATION] is None


def test_empty_input_yields_empty_template():
    parsed = parse_radiology_report("")
    assert parsed["findings_text"] == ""
    assert parsed["impression_text"] == ""
    assert parsed["recommendation_text"] == ""
    assert parsed["assessment_system"] is None
    assert parsed["assessment_category"] is None
    assert all(span is None for span in parsed["section_spans"].values())


# ---------------------------------------------------------------------------
# Stated-only RADS capture (never inferred)
# ---------------------------------------------------------------------------


def test_captures_stated_category(subtests):
    for text, system, category in [
        ("IMPRESSION: Suspicious mass, BI-RADS category 4.", "BI-RADS", "4"),
        ("IMPRESSION: Incomplete. BI-RADS 0.", "BI-RADS", "0"),
        ("IMPRESSION: Known malignancy, BI-RADS category 6.", "BI-RADS", "6"),
        ("IMPRESSION: Suspicious nodule, Lung-RADS 4B.", "Lung-RADS", "4B"),
        ("IMPRESSION: Probably suspicious, Lung-RADS 4A.", "Lung-RADS", "4A"),
        ("IMPRESSION: Airway lesion, Lung-RADS 4X.", "Lung-RADS", "4X"),
        ("IMPRESSION: Benign nodule, Lung-RADS 2.", "Lung-RADS", "2"),
        # Punctuation/spelling variants that are still explicit statements.
        ("IMPRESSION: BIRADS 4.", "BI-RADS", "4"),
        ("IMPRESSION: BI RADS 4.", "BI-RADS", "4"),
        ("IMPRESSION: Lung RADS 2.", "Lung-RADS", "2"),
        ("IMPRESSION: Lung-RADS 4b.", "Lung-RADS", "4B"),
        ("IMPRESSION: BI-RADS: 5.", "BI-RADS", "5"),
        ("IMPRESSION: The BI-RADS category is 4.", "BI-RADS", "4"),
        ("IMPRESSION: BI-RADS final assessment category is 5.", "BI-RADS", "5"),
        ("IMPRESSION: Lung-RADS assessment category is 4A.", "Lung-RADS", "4A"),
    ]:
        with subtests.test(text=text, system=system, category=category):
            parsed = parse_radiology_report(text)
            assert parsed["assessment_system"] == system
            assert parsed["assessment_category"] == category


def test_does_not_capture_non_stated_or_invalid_category(subtests):
    for text in [
        "Findings are category 4 in severity.",  # no RADS token
        "We used the BI-RADS lexicon for reporting.",  # token, no number
        "ACR BI-RADS Atlas, fifth edition.",  # token + ordinal word
        "BI-RADS 2013 edition guidelines applied.",  # token + year
        "Lung-RADS version 1.1 criteria.",  # version number
        "The mass measures 4 cm; highly suspicious.",  # bare number
        "BI-RADS 7.",  # out of range
        "Lung-RADS 5.",  # out of range
        # Counts and scale legends adjacent to the token are NOT categories.
        "BI-RADS 4 lesions were identified.",  # count
        "The BI-RADS 0-6 assessment scale was used.",  # scale legend
        "Legend: BI-RADS 0 = incomplete, 1 = negative.",  # legend
        "The BI-RADS 5 point scale was applied.",  # scale
        "BI-RADS 6 categories exist in the lexicon.",  # count
        "Lung-RADS 3 nodules noted in both lobes.",  # count
        "Legend: BI-RADS 0: incomplete, 1: negative.",  # legend entry
        "Legend: BI-RADS category 0 means incomplete.",  # qualified legend
    ]:
        with subtests.test(text=text):
            parsed = parse_radiology_report(text)
            assert parsed["assessment_system"] is None
            assert parsed["assessment_category"] is None


def test_count_adjacent_to_token_does_not_shadow_real_category():
    # A count next to the token ("3 nodules") must not shadow the stated
    # assessment ("category 2") elsewhere in the report.
    parsed = parse_radiology_report(
        "FINDINGS: Two BI-RADS 3 nodules in the right breast.\n"
        "IMPRESSION: Benign, BI-RADS category 2."
    )
    assert parsed["assessment_system"] == "BI-RADS"
    assert parsed["assessment_category"] == "2"


def test_qualifier_form_captures_even_when_not_terminal():
    parsed = parse_radiology_report(
        "IMPRESSION: BI-RADS category 4 in the right breast, suspicious."
    )
    assert parsed["assessment_system"] == "BI-RADS"
    assert parsed["assessment_category"] == "4"


def test_no_category_is_inferred_when_absent():
    parsed = parse_radiology_report(
        "FINDINGS: Spiculated mass with suspicious morphology.\n"
        "IMPRESSION: Findings are concerning for malignancy."
    )
    # A suspicious description must NOT yield a category — only stated ones count.
    assert parsed["assessment_system"] is None
    assert parsed["assessment_category"] is None


def test_earliest_stated_category_wins_when_multiple_present():
    parsed = parse_radiology_report(
        "IMPRESSION: Right breast BI-RADS 4. Left breast BI-RADS 2."
    )
    assert parsed["assessment_system"] == "BI-RADS"
    assert parsed["assessment_category"] == "4"


# ---------------------------------------------------------------------------
# LI-RADS, PI-RADS, TI-RADS and O-RADS (stated only, never inferred)
# ---------------------------------------------------------------------------


def test_captures_stated_organ_system_category(subtests):
    for text, system, category in [
        # LI-RADS: LR-1 to LR-5, LR-M, LR-TIV and LR-NC.
        ("IMPRESSION: Segment VI observation, LI-RADS 4.", "LI-RADS", "4"),
        ("IMPRESSION: LI-RADS category 5.", "LI-RADS", "5"),
        ("IMPRESSION: LI-RADS 5, arterial phase hyperenhancement.", "LI-RADS", "5"),
        ("IMPRESSION: LI-RADS LR-5.", "LI-RADS", "5"),
        ("IMPRESSION: LI-RADS category LR-M.", "LI-RADS", "M"),
        ("IMPRESSION: LI-RADS: LR-TIV.", "LI-RADS", "TIV"),
        ("IMPRESSION: Not categorizable, LI-RADS NC.", "LI-RADS", "NC"),
        ("IMPRESSION: li-rads lr-m.", "LI-RADS", "M"),
        ("IMPRESSION: LIRADS 3.", "LI-RADS", "3"),
        ("IMPRESSION: LI RADS 2.", "LI-RADS", "2"),
        ("IMPRESSION: LI-RADS v2018 category LR-4.", "LI-RADS", "4"),
        # PI-RADS: 1 to 5.
        ("IMPRESSION: Left peripheral zone lesion, PI-RADS 3.", "PI-RADS", "3"),
        ("IMPRESSION: PIRADS 2.", "PI-RADS", "2"),
        ("IMPRESSION: The PI-RADS assessment category is 4.", "PI-RADS", "4"),
        ("IMPRESSION: PI-RADS v2.1 category 4.", "PI-RADS", "4"),
        ("IMPRESSION: PI-RADS v2.1: 4.", "PI-RADS", "4"),
        ("IMPRESSION: PI-RADS version 2.1 score: 5.", "PI-RADS", "5"),
        # TI-RADS: TR1 to TR5.
        ("IMPRESSION: Right lobe nodule, TI-RADS 4.", "TI-RADS", "4"),
        ("IMPRESSION: TI RADS 2.", "TI-RADS", "2"),
        ("IMPRESSION: TI-RADS: TR 4.", "TI-RADS", "4"),
        ("IMPRESSION: ACR TI-RADS category TR3.", "TI-RADS", "3"),
        ("IMPRESSION: ACR-TIRADS TR5.", "TI-RADS", "5"),
        # O-RADS: 0 to 5, with an optional ultrasound or MRI tag.
        ("IMPRESSION: Left adnexal lesion, O-RADS 4.", "O-RADS", "4"),
        ("IMPRESSION: Incomplete evaluation, O-RADS 0.", "O-RADS", "0"),
        ("IMPRESSION: O-RADS US 3.", "O-RADS", "3"),
        ("IMPRESSION: O-RADS MRI score 2.", "O-RADS", "2"),
        ("IMPRESSION: O-RADS-MRI score 4.", "O-RADS", "4"),
        ("IMPRESSION: ORADS ultrasound category 5.", "O-RADS", "5"),
        ("IMPRESSION: O-RADS US v2022 category 2.", "O-RADS", "2"),
    ]:
        with subtests.test(text=text, system=system, category=category):
            parsed = parse_radiology_report(text)
            assert parsed["assessment_system"] == system
            assert parsed["assessment_category"] == category


def test_code_prefix_is_left_out_of_the_category_only(subtests):
    findings = "Synthetic observation measuring 12 mm."
    for stated, system, category in [
        ("LI-RADS LR-4", "LI-RADS", "4"),
        ("TI-RADS TR4", "TI-RADS", "4"),
        ("LI-RADS category LR-M", "LI-RADS", "M"),
        ("li-rads lr-tiv", "LI-RADS", "TIV"),
    ]:
        with subtests.test(stated=stated):
            impression = f"{stated}."
            text = f"FINDINGS: {findings}\nIMPRESSION: {impression}"
            parsed = parse_radiology_report(text)

            # The short value and the system are recorded separately.
            assert parsed["assessment_system"] == system
            assert parsed["assessment_category"] == category
            # The report text and its offsets keep the prefix as written.
            assert parsed["findings_text"] == findings
            assert parsed["impression_text"] == impression
            start, end = parsed["section_spans"][IMPRESSION]
            assert (start, end) == (text.index(stated), len(text))
            assert text[start:end] == impression


def test_does_not_capture_organ_system_reference_text(subtests):
    for text in [
        # A legend that lists every category is reference material.
        "Legend: LI-RADS 1, 2, 3, 4, 5, M, TIV.",
        "Legend: LI-RADS 1 definitely benign, 2 probably benign, 5 definitely HCC.",
        "Legend: PI-RADS 1, 2, 3, 4, 5.",
        "Legend: TI-RADS TR1, TR2, TR3, TR4, TR5.",
        "Legend: O-RADS 0, 1, 2, 3, 4, 5.",
        "PI-RADS 1: very low; PI-RADS 2: low.",  # legend entries
        "PI-RADS categories 1 to 5 grade the likelihood of cancer.",  # range
        "The TI-RADS scale assigns TR1 to TR5.",  # scale
        "O-RADS categories 0-5 were reviewed.",  # range
        "We used the LI-RADS lexicon for reporting.",  # token, no category
        # An edition number is not a category.
        "Reported using PI-RADS 2.1.",
        "Reported using PI-RADS v2.1.",
        "Reported using PI-RADS version 2.1.",
        "LI-RADS v2018 criteria were applied.",
        "LI-RADS 2018 was used.",
        "O-RADS US v2022 lexicon.",
        # Out of range for the system.
        "LI-RADS 6.",
        "PI-RADS 0.",
        "PI-RADS 6.",
        "TI-RADS 0.",
        "TI-RADS 6.",
        "O-RADS 6.",
        # Counts next to the token are not categories.
        "PI-RADS 4 lesions were identified.",
        "LI-RADS 3 observations in the right lobe.",
        # Not a diagnostic category, or a word that starts like one.
        "LI-RADS LR-TR viable.",
        "LI-RADS major features were assessed.",
        # Other systems that share a suffix or reuse the digits.
        "EU-TIRADS 4.",
        "K-TIRADS 5.",
        "CO-RADS 4.",
        "NI-RADS 2.",
    ]:
        with subtests.test(text=text):
            parsed = parse_radiology_report(text)
            assert parsed["assessment_system"] is None
            assert parsed["assessment_category"] is None


def test_edition_or_count_does_not_shadow_stated_organ_system_category(subtests):
    for text, system, category in [
        (
            "FINDINGS: Reported per PI-RADS v2.1.\nIMPRESSION: PI-RADS category 4.",
            "PI-RADS",
            "4",
        ),
        (
            "FINDINGS: Two LI-RADS 3 observations in the right lobe.\n"
            "IMPRESSION: LI-RADS category 4.",
            "LI-RADS",
            "4",
        ),
    ]:
        with subtests.test(text=text):
            parsed = parse_radiology_report(text)
            assert parsed["assessment_system"] == system
            assert parsed["assessment_category"] == category


def test_earliest_stated_category_wins_across_systems():
    parsed = parse_radiology_report(
        "IMPRESSION: Prostate lesion, PI-RADS 4. Incidental liver observation, "
        "LI-RADS 3."
    )
    assert parsed["assessment_system"] == "PI-RADS"
    assert parsed["assessment_category"] == "4"


# ---------------------------------------------------------------------------
# Advisory
# ---------------------------------------------------------------------------


def test_advisory_states_category_is_read_not_computed():
    lowered = RADIOLOGY_REPORT_ADVISORY.lower()
    assert "read verbatim" in lowered
    assert "never computed" in lowered
    assert "makes no assessment decision" in lowered


def test_advisory_names_every_supported_system():
    for system in ("BI-RADS", "Lung-RADS", "LI-RADS", "PI-RADS", "TI-RADS", "O-RADS"):
        assert system in RADIOLOGY_REPORT_ADVISORY
