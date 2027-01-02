"""Tests for the CDI query wording lint. All query text is synthetic."""

from __future__ import annotations

import dataclasses
import logging

import pytest

from openmed.clinical.cdi import (
    ERROR,
    QUERY_LINT_RULE_IDS,
    QUERY_LINT_RULE_SET_VERSION,
    RULE_LEADING_PHRASING,
    RULE_PAYMENT_TERM,
    RULE_YES_NO_WITHOUT_OPTIONS,
    WARNING,
    lint_query_text,
)

NEUTRAL_QUERY = """\
Hemoglobin fell from 13.1 to 8.2 after surgery and two units were transfused.
Based on your clinical judgment, what diagnosis best explains these findings?
- Acute blood loss anemia
- Expected postoperative change
- Other (please specify)
- Unable to determine
"""


def _hits(text: str, rule_id: str) -> list[str]:
    return [
        text[finding.start : finding.end]
        for finding in lint_query_text(text)
        if finding.rule_id == rule_id
    ]


def test_reimbursement_is_reported_at_its_offsets() -> None:
    text = "Added specificity would improve reimbursement for this stay."

    (finding,) = lint_query_text(text)

    assert finding.rule_id == RULE_PAYMENT_TERM
    assert finding.severity == ERROR
    assert (finding.start, finding.end) == (32, 45)
    assert text[finding.start : finding.end] == "reimbursement"


@pytest.mark.parametrize(
    "term",
    [
        "DRG",
        "MS-DRG",
        "drgs",
        "reimbursed",
        "hierarchical condition category",
        "risk adjustment",
        "case-mix index",
        "payment",
        "revenue",
    ],
)
def test_payment_terms_are_errors(term: str) -> None:
    text = f"This affects the {term} of the stay."

    assert _hits(text, RULE_PAYMENT_TERM) == [term]
    assert lint_query_text(text)[0].severity == ERROR


@pytest.mark.parametrize("term", ["HCC", "HCCs", "RAF"])
def test_ambiguous_abbreviations_are_warnings(term: str) -> None:
    (finding,) = lint_query_text(f"The note lists {term} here.")

    assert finding.rule_id == RULE_PAYMENT_TERM
    assert finding.severity == WARNING


@pytest.mark.parametrize(
    "text", ["BRAF testing was sent.", "The raft was repaired.", "Repayments ended."]
)
def test_payment_terms_match_whole_words_only(text: str) -> None:
    assert lint_query_text(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "Please document sepsis.",
        "Please document acute kidney injury in the next note.",
        "please  document the malnutrition.",
        "Please document a diagnosis of sepsis.",
    ],
)
def test_please_document_with_a_diagnosis_is_leading(text: str) -> None:
    (hit,) = _hits(text, RULE_LEADING_PHRASING)

    assert hit.lower().split() == ["please", "document"]


@pytest.mark.parametrize(
    "text",
    [
        "Please document the clinical significance of this finding.",
        "Please document your clinical judgment.",
        "Please document whether a related condition was treated.",
        "Please document the type and acuity of the anemia.",
        "Please document the diagnosis being treated.",
        "Please document.",
    ],
)
def test_open_ended_requests_are_not_leading(text: str) -> None:
    assert lint_query_text(text) == []


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("Do you agree that the patient has sepsis?", "Do you agree"),
        ("Would you agree with malnutrition?", "Would you agree"),
        ("Don\u2019t you agree this is sepsis?", "Don\u2019t you agree"),
        ("Can you confirm that this is sepsis?", "Can you confirm that"),
        ("Please confirm that this is sepsis.", "Please confirm that"),
    ],
)
def test_requests_to_agree_are_leading(text: str, phrase: str) -> None:
    assert _hits(text, RULE_LEADING_PHRASING) == [phrase]
    assert _hits(text, RULE_YES_NO_WITHOUT_OPTIONS) == []


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("Does the patient have sepsis?", "Does the patient have sepsis?"),
        ("Lactate was 4.1. Is this sepsis?", "Is this sepsis?"),
        ("Given the labs, is this sepsis?", "is this sepsis?"),
        ("Is this sepsis, yes or no?", "Is this sepsis, yes or no?"),
        ("Is this sepsis?\n- Yes\n- No", "Is this sepsis?"),
        ("Is this sepsis?\n[ ] Yes\n[ ] No", "Is this sepsis?"),
        ("Does the patient\nhave sepsis?", "Does the patient\nhave sepsis?"),
    ],
)
def test_closed_questions_are_reported(text: str, question: str) -> None:
    assert _hits(text, RULE_YES_NO_WITHOUT_OPTIONS) == [question]


@pytest.mark.parametrize(
    "text",
    [
        "Is this sepsis?\n- Yes\n- No\n- Other\n- Unable to determine",
        "Is this sepsis? Yes / No / Clinically undetermined",
        "Is the anemia due to blood loss or chronic disease?",
        "Is a related diagnosis present?\n1. Sepsis\n2. Localized infection",
        "Can you clarify the type of anemia?",
        "What condition, if any, is being treated?",
    ],
)
def test_questions_with_options_are_clear(text: str) -> None:
    assert lint_query_text(text) == []


def test_options_belong_to_the_question_before_them() -> None:
    text = "Is this sepsis? Is it resolved?\n- Yes\n- No\n- Other"

    assert _hits(text, RULE_YES_NO_WITHOUT_OPTIONS) == ["Is this sepsis?"]


def test_neutral_multiple_choice_query_is_clear() -> None:
    assert lint_query_text(NEUTRAL_QUERY) == []


def test_findings_carry_rule_ids_and_version_in_text_order() -> None:
    text = "Is this sepsis? Please document sepsis to support the DRG."

    findings = lint_query_text(text)

    assert [finding.rule_id for finding in findings] == [
        RULE_YES_NO_WITHOUT_OPTIONS,
        RULE_LEADING_PHRASING,
        RULE_PAYMENT_TERM,
    ]
    assert {finding.rule_id for finding in findings} == set(QUERY_LINT_RULE_IDS)
    assert {finding.rule_set_version for finding in findings} == {
        QUERY_LINT_RULE_SET_VERSION
    }
    assert findings == lint_query_text(text)


def test_offsets_count_characters_not_bytes() -> None:
    text = "Se\u00f1or \U0001f600: the DRG changed."

    assert _hits(text, RULE_PAYMENT_TERM) == ["DRG"]


def test_query_text_is_not_logged_printed_or_echoed(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    with caplog.at_level(logging.DEBUG):
        (finding,) = lint_query_text("Zyxgloss changes the DRG.")

    assert caplog.records == []
    assert capsys.readouterr() == ("", "")
    assert "Zyxgloss" not in repr(finding)
    with pytest.raises(dataclasses.FrozenInstanceError):
        finding.start = 0  # type: ignore[misc]


@pytest.mark.parametrize("text", ["", "   \n"])
def test_blank_text_has_no_findings(text: str) -> None:
    assert lint_query_text(text) == []


def test_non_string_input_is_rejected() -> None:
    with pytest.raises(TypeError, match="text must be a string"):
        lint_query_text(None)  # type: ignore[arg-type]
