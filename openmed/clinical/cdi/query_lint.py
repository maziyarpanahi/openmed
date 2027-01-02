"""Deterministic lint for provider query wording (issue #4663).

A compliant clinical documentation integrity (CDI) query must not steer the
provider toward a diagnosis or mention payment, per the AHIMA/ACDIS compliant
query practice brief. This module reports wording that breaks those rules, using
a small versioned rule set:

* ``payment-term``: payment or risk-score vocabulary, such as ``DRG``.
* ``leading-phrasing``: wording that supplies the answer, such as
  ``please document`` followed by a diagnosis.
* ``yes-no-without-options``: a yes or no question with no other options.

The rules match surface wording only. They are a drafting aid and do not decide
whether a query is compliant. The text is never rewritten, logged or stored, and
findings carry offsets and fixed messages, never excerpts of the query.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

QUERY_LINT_RULE_SET_VERSION = "1.0.0"

Severity = str  # "error" | "warning"

ERROR: Severity = "error"
WARNING: Severity = "warning"

RULE_PAYMENT_TERM = "payment-term"
RULE_LEADING_PHRASING = "leading-phrasing"
RULE_YES_NO_WITHOUT_OPTIONS = "yes-no-without-options"

QUERY_LINT_RULE_IDS: tuple[str, ...] = (
    RULE_PAYMENT_TERM,
    RULE_LEADING_PHRASING,
    RULE_YES_NO_WITHOUT_OPTIONS,
)

_PAYMENT_RE = re.compile(
    r"\b(?:"
    r"(?:(?:MS|APR)-)?DRGs?"
    r"|diagnosis[- ]related\s+groups?"
    r"|reimburs(?:e|es|ed|able|ements?|ing)"
    r"|hierarchical\s+condition\s+categor(?:y|ies)"
    r"|risk[- ]adjustment"
    r"|case[- ]mix\s+index"
    r"|payments?"
    r"|revenue"
    r")\b",
    re.IGNORECASE,
)

# These abbreviations also have clinical meanings (HCC is hepatocellular
# carcinoma, RAF a kinase), so they match in upper case only and as a warning.
_AMBIGUOUS_PAYMENT_RE = re.compile(r"\b(?:HCCs?|RAF)\b")

_AGREEMENT_RE = re.compile(
    r"\b(?:"
    r"(?:do|would|don['\u2019]t|wouldn['\u2019]t)\s+you\s+(?:not\s+)?agree\b"
    r"|(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+)"
    r"confirm\s+that\b"
    r")",
    re.IGNORECASE,
)

# "Please document" is leading only when a diagnosis follows. Rather than bundle
# a diagnosis list, the rule skips the openings an open-ended request uses.
_PLEASE_DOCUMENT_RE = re.compile(
    r"\bplease\s+document\b(?=\s+(?:(?:the|a|an)\s+)?(?P<next>[^\W\d_]+))",
    re.IGNORECASE,
)
_DIAGNOSIS_OF_RE = re.compile(r"\s+(?:(?:the|a|an)\s+)?diagnosis\s+of\b", re.IGNORECASE)
_OPEN_REQUEST_WORDS: frozenset[str] = frozenset(
    """
    acuity additional all any appropriate as associated based below cause causes
    clarification clinical clinically condition conditions diagnoses diagnosis
    etiology findings further how if in indication more most one other rationale
    reason relevant response severity significance specificity stage status
    suspected type underlying what when whether which why your
    """.split()
)

_AUXILIARY = r"(?:is|are|was|were|does|do|did|has|have|had|can|could|should|would|will)"
# "Can you clarify ..." asks for free text, so it is not a yes or no question.
_OPEN_REQUEST = (
    r"(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:further\s+)?"
    r"(?:clarify|describe|document|explain|indicate|provide|specify)\b"
)
# "Do you agree" already has its own finding.
_YES_NO_OPENER_RE = re.compile(
    rf"(?:^|[,:;\n])\s*(?P<opener>(?!{_OPEN_REQUEST})(?!{_AGREEMENT_RE.pattern})"
    rf"{_AUXILIARY}\b)",
    re.IGNORECASE,
)
_WH_OPENER_RE = re.compile(
    r"\s*(?:what|when|where|which|who|whose|why|how)\b", re.IGNORECASE
)
_QUESTION_BREAK_RE = re.compile(r"[.!?](?=\s)|\n\s*\n")
_YES_OR_NO_RE = re.compile(r"\byes\s*(?:/|,|\bor\b)\s*no\b", re.IGNORECASE)
_OR_RE = re.compile(r"\bor\b", re.IGNORECASE)
_OTHER_OPTION_RE = re.compile(
    r"\b(?:other|undetermined|unable\s+to\s+determine|cannot\s+be\s+determined"
    r"|unknown|none\s+of\s+the\s+above)\b",
    re.IGNORECASE,
)
_LIST_ITEM_RE = re.compile(
    r"^[ \t]*(?:[-*\u2022\u2610]|\[[ xX]?\]|\(?[A-Za-z0-9][.)])[ \t]*(?P<item>\S.*)$",
    re.MULTILINE,
)
_YES_NO_ITEM_RE = re.compile(r"(?:\[[ xX]?\]\s*)?(?:yes|no)\b\W*$", re.IGNORECASE)


@dataclass(frozen=True)
class QueryLintFinding:
    """One wording problem found in a query.

    ``start`` and ``end`` are half-open character offsets into the exact string
    passed to :func:`lint_query_text`. ``message`` is fixed per rule and never
    contains query text.
    """

    rule_id: str
    severity: Severity
    start: int
    end: int
    message: str
    rule_set_version: str = QUERY_LINT_RULE_SET_VERSION


def _findings(
    matches: Iterable[re.Match[str]], rule_id: str, severity: Severity, message: str
) -> list[QueryLintFinding]:
    return [
        QueryLintFinding(rule_id, severity, match.start(), match.end(), message)
        for match in matches
    ]


def _check_payment_terms(text: str) -> list[QueryLintFinding]:
    return _findings(
        _PAYMENT_RE.finditer(text),
        RULE_PAYMENT_TERM,
        ERROR,
        "query mentions payment or risk scoring",
    ) + _findings(
        _AMBIGUOUS_PAYMENT_RE.finditer(text),
        RULE_PAYMENT_TERM,
        WARNING,
        "query uses an abbreviation that can refer to risk scoring",
    )


def _names_a_diagnosis(match: re.Match[str]) -> bool:
    return (
        match["next"].lower() not in _OPEN_REQUEST_WORDS
        or _DIAGNOSIS_OF_RE.match(match.string, match.end()) is not None
    )


def _check_leading_phrasing(text: str) -> list[QueryLintFinding]:
    requests = filter(_names_a_diagnosis, _PLEASE_DOCUMENT_RE.finditer(text))
    return _findings(
        _AGREEMENT_RE.finditer(text),
        RULE_LEADING_PHRASING,
        ERROR,
        "query asks the provider to agree with a stated conclusion",
    ) + _findings(
        requests,
        RULE_LEADING_PHRASING,
        ERROR,
        "query asks the provider to document a stated diagnosis",
    )


def _offers_other_options(question: str, following: str) -> bool:
    """Return whether a question offers any answer besides yes and no."""

    if _OR_RE.search(_YES_OR_NO_RE.sub(" ", question)):
        return True
    if _OTHER_OPTION_RE.search(following):
        return True
    return any(
        not _YES_NO_ITEM_RE.match(item["item"])
        for item in _LIST_ITEM_RE.finditer(following)
    )


def _check_yes_no_questions(text: str) -> list[QueryLintFinding]:
    findings: list[QueryLintFinding] = []
    marks = [index for index, char in enumerate(text) if char == "?"]
    for position, mark in enumerate(marks):
        sentence_start = marks[position - 1] + 1 if position else 0
        for boundary in _QUESTION_BREAK_RE.finditer(text, sentence_start, mark):
            sentence_start = boundary.end()
        sentence = text[sentence_start:mark]
        opener = _YES_NO_OPENER_RE.search(sentence)
        if opener is None or _WH_OPENER_RE.match(sentence):
            continue
        # Options for this question end where the next question begins.
        next_mark = marks[position + 1] if position + 1 < len(marks) else len(text)
        if _offers_other_options(sentence, text[mark + 1 : next_mark]):
            continue
        findings.append(
            QueryLintFinding(
                RULE_YES_NO_WITHOUT_OPTIONS,
                WARNING,
                sentence_start + opener.start("opener"),
                mark + 1,
                "yes or no question offers no other options",
            )
        )
    return findings


_CHECKS: tuple[Callable[[str], list[QueryLintFinding]], ...] = (
    _check_payment_terms,
    _check_leading_phrasing,
    _check_yes_no_questions,
)


def lint_query_text(text: str) -> list[QueryLintFinding]:
    """Report payment, leading and closed-question wording in a CDI query.

    Args:
        text: The query text to check. It is inspected exactly as given.

    Returns:
        Findings ordered by ``start``, then ``end``, then ``rule_id``. An empty
        list means no rule matched, not that the query is compliant.

    Raises:
        TypeError: If ``text`` is not a string.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    findings = [finding for check in _CHECKS for finding in check(text)]
    findings.sort(key=lambda finding: (finding.start, finding.end, finding.rule_id))
    return findings


__all__ = [
    "ERROR",
    "WARNING",
    "Severity",
    "QUERY_LINT_RULE_IDS",
    "QUERY_LINT_RULE_SET_VERSION",
    "RULE_LEADING_PHRASING",
    "RULE_PAYMENT_TERM",
    "RULE_YES_NO_WITHOUT_OPTIONS",
    "QueryLintFinding",
    "lint_query_text",
]
