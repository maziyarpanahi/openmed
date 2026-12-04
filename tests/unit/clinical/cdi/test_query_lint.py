"""Tests for the read-only clinical query linter."""

from __future__ import annotations

import logging
import re

import pytest

from openmed.clinical.cdi import (
    ERROR,
    INFO,
    QUERY_LINT_RULE_IDS,
    RULE_CONTROL_CHARACTER,
    RULE_EMPTY_QUERY,
    RULE_INVISIBLE_CHARACTER,
    RULE_SURROUNDING_WHITESPACE,
    RULE_TEMPLATE_PLACEHOLDER,
    RULE_UNBALANCED_BRACKET,
    RULE_UNBALANCED_QUOTE,
    WARNING,
    QueryLintFinding,
    lint_query_text,
)


def _spans(findings: list[QueryLintFinding]) -> list[tuple[str, int, int]]:
    return [(finding.rule_id, finding.start, finding.end) for finding in findings]


# --------------------------------------------------------------------------
# Clean input and rule catalogue
# --------------------------------------------------------------------------


def test_clean_query_returns_empty_list():
    text = 'chest pain \u201cacute onset\u201d (left side) [ICD-10] "no fever"'

    assert lint_query_text(text) == []


def test_tabs_and_newlines_inside_query_are_clean():
    text = "dyspnea on exertion\n\twith orthopnea\r\nno edema"

    assert lint_query_text(text) == []


def test_rule_ids_are_versioned_and_unique():
    assert len(set(QUERY_LINT_RULE_IDS)) == len(QUERY_LINT_RULE_IDS)
    for rule_id in QUERY_LINT_RULE_IDS:
        assert re.fullmatch(r"ql/1/[a-z]+(?:-[a-z]+)*", rule_id)


# --------------------------------------------------------------------------
# Empty and whitespace-only queries
# --------------------------------------------------------------------------


def test_empty_string_is_an_error():
    findings = lint_query_text("")

    assert len(findings) == 1
    finding = findings[0]
    assert finding.rule_id == RULE_EMPTY_QUERY
    assert finding.severity == ERROR
    assert (finding.start, finding.end) == (0, 0)


def test_whitespace_only_query_spans_whole_text():
    text = " \t\n  "

    findings = lint_query_text(text)

    # Edge whitespace is not reported twice for a whitespace-only query.
    assert _spans(findings) == [(RULE_EMPTY_QUERY, 0, len(text))]
    assert findings[0].severity == ERROR


def test_whitespace_control_character_is_also_reported_as_control():
    # str.isspace() treats U+001F as whitespace, but it is still a control code.
    text = "\x1f"

    findings = lint_query_text(text)

    assert _spans(findings) == [
        (RULE_CONTROL_CHARACTER, 0, 1),
        (RULE_EMPTY_QUERY, 0, 1),
    ]


# --------------------------------------------------------------------------
# Control and invisible characters
# --------------------------------------------------------------------------


def test_control_characters_are_reported_as_one_run():
    text = "fever\x00\x07 chills"

    findings = lint_query_text(text)

    assert _spans(findings) == [(RULE_CONTROL_CHARACTER, 5, 7)]
    assert findings[0].severity == ERROR


def test_c1_control_character_is_reported():
    text = "cough\x85today"

    findings = lint_query_text(text)

    assert _spans(findings) == [(RULE_CONTROL_CHARACTER, 5, 6)]


def test_invisible_format_characters_are_warnings():
    text = "hyper\u200btension and \u202eoverride"

    findings = lint_query_text(text)

    assert _spans(findings) == [
        (RULE_INVISIBLE_CHARACTER, 5, 6),
        (RULE_INVISIBLE_CHARACTER, text.index("\u202e"), text.index("\u202e") + 1),
    ]
    assert {finding.severity for finding in findings} == {WARNING}


def test_joiner_characters_in_script_and_emoji_text_are_clean():
    # ZWNJ is required in Persian; ZWJ joins emoji sequences.
    text = "\u0645\u06cc\u200c\u0634\u0648\u062f \U0001f469\u200d\u2695\ufe0f"

    assert lint_query_text(text) == []


def test_trailing_whitespace_control_is_reported_once_as_control():
    text = "sepsis\x1f"

    findings = lint_query_text(text)

    assert _spans(findings) == [(RULE_CONTROL_CHARACTER, 6, 7)]


# --------------------------------------------------------------------------
# Quotes
# --------------------------------------------------------------------------


def test_unclosed_straight_quote_points_at_last_quote():
    text = 'history of "myocardial infarction'

    findings = lint_query_text(text)

    start = text.index('"')
    assert _spans(findings) == [(RULE_UNBALANCED_QUOTE, start, start + 1)]
    assert findings[0].severity == WARNING


def test_odd_straight_quotes_flag_only_the_unpaired_one():
    text = '"chest pain" and "fever'

    findings = lint_query_text(text)

    last = text.rindex('"')
    assert _spans(findings) == [(RULE_UNBALANCED_QUOTE, last, last + 1)]


def test_unclosed_curly_quote_is_reported():
    text = "rule out \u201cpulmonary embolism"

    findings = lint_query_text(text)

    start = text.index("\u201c")
    assert _spans(findings) == [(RULE_UNBALANCED_QUOTE, start, start + 1)]


def test_stray_closing_curly_quote_is_reported():
    text = "sepsis\u201d criteria"

    findings = lint_query_text(text)

    assert _spans(findings) == [(RULE_UNBALANCED_QUOTE, 6, 7)]


# --------------------------------------------------------------------------
# Brackets
# --------------------------------------------------------------------------


def test_unclosed_bracket_is_reported():
    text = "anemia (iron deficiency"

    findings = lint_query_text(text)

    start = text.index("(")
    assert _spans(findings) == [(RULE_UNBALANCED_BRACKET, start, start + 1)]
    assert findings[0].severity == WARNING


def test_unmatched_closing_bracket_is_reported():
    text = "CHF] exacerbation"

    findings = lint_query_text(text)

    assert _spans(findings) == [(RULE_UNBALANCED_BRACKET, 3, 4)]


def test_mismatched_bracket_reports_closer_and_unclosed_opener():
    text = "(pneumonia]"

    findings = lint_query_text(text)

    assert _spans(findings) == [
        (RULE_UNBALANCED_BRACKET, 0, 1),
        (RULE_UNBALANCED_BRACKET, 10, 11),
    ]


def test_angle_brackets_are_not_treated_as_brackets():
    text = "HbA1c > 7 and eGFR < 60"

    assert lint_query_text(text) == []


# --------------------------------------------------------------------------
# Template placeholders
# --------------------------------------------------------------------------


def test_double_brace_placeholder_is_an_error():
    text = "notes for {{ patient_name }} with sepsis"

    findings = lint_query_text(text)

    start = text.index("{{")
    end = text.index("}}") + 2
    assert _spans(findings) == [(RULE_TEMPLATE_PLACEHOLDER, start, end)]
    assert findings[0].severity == ERROR


def test_dollar_brace_placeholder_is_reported():
    text = "admitted on ${admit_date}"

    findings = lint_query_text(text)

    start = text.index("$")
    assert _spans(findings) == [(RULE_TEMPLATE_PLACEHOLDER, start, len(text))]


def test_angle_placeholder_is_reported():
    text = "<<DIAGNOSIS>> severity"

    findings = lint_query_text(text)

    assert _spans(findings) == [(RULE_TEMPLATE_PLACEHOLDER, 0, 13)]


def test_single_brace_format_field_is_reported():
    text = "creatinine trend for {mrn}"

    findings = lint_query_text(text)

    start = text.index("{")
    assert _spans(findings) == [(RULE_TEMPLATE_PLACEHOLDER, start, len(text))]


def test_unterminated_placeholder_is_left_to_bracket_rule():
    text = "visit {{encounter"

    rule_ids = {finding.rule_id for finding in lint_query_text(text)}

    assert rule_ids == {RULE_UNBALANCED_BRACKET}


# --------------------------------------------------------------------------
# Surrounding whitespace
# --------------------------------------------------------------------------


def test_leading_and_trailing_whitespace_are_info():
    text = "  sepsis \n"

    findings = lint_query_text(text)

    assert _spans(findings) == [
        (RULE_SURROUNDING_WHITESPACE, 0, 2),
        (RULE_SURROUNDING_WHITESPACE, 8, len(text)),
    ]
    assert {finding.severity for finding in findings} == {INFO}


# --------------------------------------------------------------------------
# Offset correctness with non-ASCII text
# --------------------------------------------------------------------------


def test_offsets_count_code_points_after_multibyte_characters():
    # Accented, CJK and astral (non-BMP) characters precede every span.
    text = "caf\u00e9 \u75bc\u75db \U0001fa7a \u201cna\u00efve {{dx}} (\x01"

    findings = lint_query_text(text)

    assert [text[finding.start : finding.end] for finding in findings] == [
        "\u201c",
        "{{dx}}",
        "(",
        "\x01",
    ]
    assert [finding.rule_id for finding in findings] == [
        RULE_UNBALANCED_QUOTE,
        RULE_TEMPLATE_PLACEHOLDER,
        RULE_UNBALANCED_BRACKET,
        RULE_CONTROL_CHARACTER,
    ]


def test_offsets_are_not_shifted_by_decomposed_characters():
    # NFD "e" + combining acute stays two code points; the text is not normalised.
    text = "cafe\u0301 ${x}"

    findings = lint_query_text(text)

    assert _spans(findings) == [(RULE_TEMPLATE_PLACEHOLDER, 6, 10)]
    assert text[6:10] == "${x}"


# --------------------------------------------------------------------------
# Ordering and determinism
# --------------------------------------------------------------------------


def test_findings_are_ordered_by_start_then_rule_id():
    text = ' "{{x}} (\x00\u200b '

    findings = lint_query_text(text)

    keys = [(finding.start, finding.rule_id) for finding in findings]
    assert keys == sorted(keys)
    assert findings[0].rule_id == RULE_SURROUNDING_WHITESPACE


def test_ties_on_start_are_broken_by_rule_id():
    findings = lint_query_text("\x1c")

    assert [finding.rule_id for finding in findings] == sorted(
        [RULE_CONTROL_CHARACTER, RULE_EMPTY_QUERY]
    )


def test_linting_is_deterministic():
    text = '\u200b(fever "{{x}}\x00 ]'

    first = lint_query_text(text)
    second = lint_query_text(text)

    assert first == second
    assert len(first) > 1


# --------------------------------------------------------------------------
# Read-only contract and boundary validation
# --------------------------------------------------------------------------


def test_input_text_is_unchanged_and_never_echoed(caplog, capsys):
    text = ' sentinel "probe {{mrn}} (\x00 '
    snapshot = "".join(list(text))
    caplog.set_level(logging.DEBUG)

    findings = lint_query_text(text)

    assert text == snapshot
    assert findings
    for finding in findings:
        assert "sentinel" not in finding.message
        assert "probe" not in finding.message
    assert caplog.records == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_findings_are_immutable():
    finding = lint_query_text("")[0]

    with pytest.raises(AttributeError):
        finding.start = 5  # type: ignore[misc]


def test_non_string_input_raises_type_error():
    with pytest.raises(TypeError, match="text must be a string"):
        lint_query_text(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="text must be a string"):
        lint_query_text(b"fever")  # type: ignore[arg-type]
