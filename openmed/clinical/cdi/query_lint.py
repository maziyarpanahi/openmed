"""Read-only lint checks for clinical query text (issue #4663).

Clinical query text handed to retrieval or CDI helpers is used as-is, so a
caller cannot tell a clean query from one that still carries an unresolved
template placeholder, an unbalanced quote or a stray control character. This
module reports such problems as findings without touching the text: it never
rewrites, normalises, strips or logs the query, and every finding points back
into the original string with half-open character offsets.

Each rule has a versioned id of the form ``ql/1/<rule>``. The version segment
changes only when a rule's meaning changes, so callers can pin behaviour. The
checks are deterministic and offline, and findings never echo the query text.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass

Severity = str  # "error" | "warning" | "info"

ERROR: Severity = "error"
WARNING: Severity = "warning"
INFO: Severity = "info"

RULE_EMPTY_QUERY = "ql/1/empty-query"
RULE_CONTROL_CHARACTER = "ql/1/control-character"
RULE_INVISIBLE_CHARACTER = "ql/1/invisible-character"
RULE_UNBALANCED_QUOTE = "ql/1/unbalanced-quote"
RULE_UNBALANCED_BRACKET = "ql/1/unbalanced-bracket"
RULE_TEMPLATE_PLACEHOLDER = "ql/1/template-placeholder"
RULE_SURROUNDING_WHITESPACE = "ql/1/surrounding-whitespace"

QUERY_LINT_RULE_IDS: tuple[str, ...] = (
    RULE_EMPTY_QUERY,
    RULE_CONTROL_CHARACTER,
    RULE_INVISIBLE_CHARACTER,
    RULE_UNBALANCED_QUOTE,
    RULE_UNBALANCED_BRACKET,
    RULE_TEMPLATE_PLACEHOLDER,
    RULE_SURROUNDING_WHITESPACE,
)

# Tab, line feed and carriage return are ordinary layout in pasted notes.
_ALLOWED_CONTROL_CHARACTERS: frozenset[str] = frozenset({"\t", "\n", "\r"})

# Zero-width non-joiner and joiner are required in Persian, Indic scripts and
# emoji sequences, so they are not reported as invisible characters.
_ALLOWED_FORMAT_CHARACTERS: frozenset[str] = frozenset(
    {"\u200c", "\u200d"}
)

_BRACKET_PAIRS: dict[str, str] = {")": "(", "]": "[", "}": "{"}
_OPENING_BRACKETS: frozenset[str] = frozenset(_BRACKET_PAIRS.values())

_STRAIGHT_QUOTE = '"'
_CURLY_OPEN_QUOTE = "\u201c"
_CURLY_CLOSE_QUOTE = "\u201d"

# Unrendered template syntax: ``{{ name }}``, ``${name}``, ``<<NAME>>`` and a
# bare ``{name}`` format field. Alternatives are tried left to right at each
# offset, so the double-brace form wins over the single-brace field.
_PLACEHOLDER_RE = re.compile(
    r"\{\{[^{}\r\n]*\}\}"
    r"|\$\{[^{}\r\n]*\}"
    r"|<<\s*[A-Za-z_][\w.]*\s*>>"
    r"|\{[A-Za-z_][\w.]*\}"
)


@dataclass(frozen=True)
class QueryLintFinding:
    """One problem detected in a query string.

    ``start`` / ``end`` are half-open character offsets into the exact string
    passed to :func:`lint_query_text`. ``message`` is a fixed per-rule
    description and never contains any of the query text.
    """

    rule_id: str
    severity: Severity
    start: int
    end: int
    message: str


def _runs(text: str, predicate: Callable[[str], bool]) -> Iterator[tuple[int, int]]:
    """Yield ``(start, end)`` for each maximal run of matching characters."""

    run_start: int | None = None
    for index, char in enumerate(text):
        if predicate(char):
            if run_start is None:
                run_start = index
        elif run_start is not None:
            yield run_start, index
            run_start = None
    if run_start is not None:
        yield run_start, len(text)


def _is_disallowed_control(char: str) -> bool:
    return (
        unicodedata.category(char) == "Cc" and char not in _ALLOWED_CONTROL_CHARACTERS
    )


def _is_invisible_format(char: str) -> bool:
    return (
        unicodedata.category(char) == "Cf"
        and char not in _ALLOWED_FORMAT_CHARACTERS
    )


def _is_edge_whitespace(char: str) -> bool:
    # Whitespace-class control codes (e.g. U+001F) belong to the control rule.
    return char.isspace() and not _is_disallowed_control(char)


def _check_empty_query(text: str) -> list[QueryLintFinding]:
    """Empty or whitespace-only queries retrieve nothing meaningful."""

    if text and not text.isspace():
        return []
    return [
        QueryLintFinding(
            rule_id=RULE_EMPTY_QUERY,
            severity=ERROR,
            start=0,
            end=len(text),
            message="query is empty or contains only whitespace",
        )
    ]


def _check_control_characters(text: str) -> list[QueryLintFinding]:
    """C0/C1 control characters are invisible corruption, not clinical text."""

    return [
        QueryLintFinding(
            rule_id=RULE_CONTROL_CHARACTER,
            severity=ERROR,
            start=start,
            end=end,
            message="query contains control characters",
        )
        for start, end in _runs(text, _is_disallowed_control)
    ]


def _check_invisible_characters(text: str) -> list[QueryLintFinding]:
    """Zero-width and bidi format characters hide content and break matching."""

    return [
        QueryLintFinding(
            rule_id=RULE_INVISIBLE_CHARACTER,
            severity=WARNING,
            start=start,
            end=end,
            message="query contains invisible formatting characters",
        )
        for start, end in _runs(text, _is_invisible_format)
    ]


def _check_quotes(text: str) -> list[QueryLintFinding]:
    """Unclosed quotes usually mean a truncated or mis-built phrase query."""

    findings: list[QueryLintFinding] = []

    straight = [index for index, char in enumerate(text) if char == _STRAIGHT_QUOTE]
    if len(straight) % 2:
        # Quotes pair left to right, so the last one is the unpaired one.
        findings.append(
            QueryLintFinding(
                rule_id=RULE_UNBALANCED_QUOTE,
                severity=WARNING,
                start=straight[-1],
                end=straight[-1] + 1,
                message="double quote is not closed",
            )
        )

    open_curly: list[int] = []
    for index, char in enumerate(text):
        if char == _CURLY_OPEN_QUOTE:
            open_curly.append(index)
        elif char == _CURLY_CLOSE_QUOTE:
            if open_curly:
                open_curly.pop()
            else:
                findings.append(
                    QueryLintFinding(
                        rule_id=RULE_UNBALANCED_QUOTE,
                        severity=WARNING,
                        start=index,
                        end=index + 1,
                        message="closing quote has no matching opening quote",
                    )
                )
    findings.extend(
        QueryLintFinding(
            rule_id=RULE_UNBALANCED_QUOTE,
            severity=WARNING,
            start=index,
            end=index + 1,
            message="opening quote is not closed",
        )
        for index in open_curly
    )
    return findings


def _check_brackets(text: str) -> list[QueryLintFinding]:
    """Unbalanced brackets signal truncation or a broken boolean query."""

    findings: list[QueryLintFinding] = []
    stack: list[tuple[str, int]] = []
    for index, char in enumerate(text):
        if char in _OPENING_BRACKETS:
            stack.append((char, index))
        elif char in _BRACKET_PAIRS:
            if stack and stack[-1][0] == _BRACKET_PAIRS[char]:
                stack.pop()
            else:
                findings.append(
                    QueryLintFinding(
                        rule_id=RULE_UNBALANCED_BRACKET,
                        severity=WARNING,
                        start=index,
                        end=index + 1,
                        message="closing bracket has no matching opening bracket",
                    )
                )
    findings.extend(
        QueryLintFinding(
            rule_id=RULE_UNBALANCED_BRACKET,
            severity=WARNING,
            start=index,
            end=index + 1,
            message="opening bracket is not closed",
        )
        for _, index in stack
    )
    return findings


def _check_template_placeholders(text: str) -> list[QueryLintFinding]:
    """An unrendered template field means the caller sent a template, not a query."""

    return [
        QueryLintFinding(
            rule_id=RULE_TEMPLATE_PLACEHOLDER,
            severity=ERROR,
            start=match.start(),
            end=match.end(),
            message="query contains an unresolved template placeholder",
        )
        for match in _PLACEHOLDER_RE.finditer(text)
    ]


def _check_surrounding_whitespace(text: str) -> list[QueryLintFinding]:
    """Edge whitespace is harmless but splits cache keys and exact-match lookups."""

    if not text or text.isspace():
        # Already reported by the empty-query rule.
        return []
    findings: list[QueryLintFinding] = []
    # Scan inward from each edge; the text itself is never stripped or copied.
    leading = 0
    while leading < len(text) and _is_edge_whitespace(text[leading]):
        leading += 1
    if leading:
        findings.append(
            QueryLintFinding(
                rule_id=RULE_SURROUNDING_WHITESPACE,
                severity=INFO,
                start=0,
                end=leading,
                message="query has leading whitespace",
            )
        )
    trailing_start = len(text)
    while trailing_start > leading and _is_edge_whitespace(text[trailing_start - 1]):
        trailing_start -= 1
    if trailing_start < len(text):
        findings.append(
            QueryLintFinding(
                rule_id=RULE_SURROUNDING_WHITESPACE,
                severity=INFO,
                start=trailing_start,
                end=len(text),
                message="query has trailing whitespace",
            )
        )
    return findings


_CHECKS: tuple[Callable[[str], list[QueryLintFinding]], ...] = (
    _check_empty_query,
    _check_control_characters,
    _check_invisible_characters,
    _check_quotes,
    _check_brackets,
    _check_template_placeholders,
    _check_surrounding_whitespace,
)


def lint_query_text(text: str) -> list[QueryLintFinding]:
    """Report problems in clinical query text without modifying it.

    The text is inspected exactly as given: it is never rewritten, normalised,
    stripped, logged or stored, and findings carry offsets and fixed messages
    rather than excerpts of the query.

    Args:
        text: The query string to check.

    Returns:
        Findings ordered by ``start`` offset, then ``rule_id``, then ``end``.
        A clean query yields an empty list.

    Raises:
        TypeError: If ``text`` is not a string.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    findings = [finding for check in _CHECKS for finding in check(text)]
    findings.sort(key=lambda finding: (finding.start, finding.rule_id, finding.end))
    return findings


__all__ = [
    "ERROR",
    "WARNING",
    "INFO",
    "Severity",
    "QUERY_LINT_RULE_IDS",
    "RULE_EMPTY_QUERY",
    "RULE_CONTROL_CHARACTER",
    "RULE_INVISIBLE_CHARACTER",
    "RULE_UNBALANCED_QUOTE",
    "RULE_UNBALANCED_BRACKET",
    "RULE_TEMPLATE_PLACEHOLDER",
    "RULE_SURROUNDING_WHITESPACE",
    "QueryLintFinding",
    "lint_query_text",
]
