"""Property tests for the span invariants of the secret detector.

The generated text can hold token-shaped values, so a failure must not show it:
Hypothesis runs quietly, and every check reports offsets and categories only.
"""

from __future__ import annotations

import hashlib
import json
from typing import NamedTuple

import pytest
from hypothesis import Verbosity, given, settings
from hypothesis import strategies as st

from openmed.core.secrets import (
    ACCESS_KEY,
    ACCESS_TOKEN,
    API_KEY,
    PRIVATE_KEY,
    SecretDetector,
    SecretFinding,
)

pytestmark = pytest.mark.fuzz

_LOWER = "abcdefghijklmnopqrstuvwxyz"
_UPPER = _LOWER.upper()
_DIGITS = "0123456789"
_ALPHANUMERIC = _LOWER + _UPPER + _DIGITS

_quiet = settings(deadline=None, max_examples=200, verbosity=Verbosity.quiet)


class _Token(NamedTuple):
    """A synthetic token and the category the detector should give it."""

    value: str
    category: str


def _shape(
    prefix: str, category: str, *, alphabet: str = _ALPHANUMERIC, low: int, high: int
) -> st.SearchStrategy[_Token]:
    body = st.text(alphabet, min_size=low, max_size=high)
    return body.map(lambda value: _Token(prefix + value, category))


def _jwt(parts: list[str]) -> _Token:
    return _Token("eyJ" + ".".join(parts), ACCESS_TOKEN)


def _private_key(kind: str, lines: list[str]) -> _Token:
    body = "\n".join(lines)
    return _Token(f"-----BEGIN {kind}-----\n{body}\n-----END {kind}-----", PRIVATE_KEY)


# Prefixes are split so that the repository secret scan does not flag this file.
_tokens = st.one_of(
    _shape("gh" + "p_", ACCESS_TOKEN, low=20, high=60),
    _shape("xo" + "xb-", ACCESS_TOKEN, low=10, high=60),
    _shape("A" + "KIA", ACCESS_KEY, alphabet=_UPPER + _DIGITS, low=16, high=16),
    _shape("AI" + "za", API_KEY, low=30, high=40),
    _shape("s" + "k-", API_KEY, low=20, high=60),
    st.lists(
        st.text(_ALPHANUMERIC, min_size=8, max_size=24), min_size=3, max_size=3
    ).map(_jwt),
    st.builds(
        _private_key,
        st.sampled_from(["PRIVATE KEY", "RSA PRIVATE KEY", "PGP PRIVATE KEY BLOCK"]),
        st.lists(
            st.text(_ALPHANUMERIC + "+/=", min_size=1, max_size=64),
            min_size=1,
            max_size=4,
        ),
    ),
)

_words = st.lists(st.text(_LOWER, min_size=1, max_size=10), min_size=1, max_size=6).map(
    " ".join
)

# Plain random text almost never holds a candidate. These fragments make headers,
# assignments, tokens and unclosed key blocks meet and overlap.
_fragments = st.one_of(
    st.text(max_size=20),
    _words,
    _tokens.map(lambda token: token.value),
    st.sampled_from(
        [
            "Authorization: Bearer ",
            "Authorization: Digest ",
            "x-api-key: ",
            "API_KEY=",
            "password: ",
            "-----BEGIN PRIVATE KEY-----",
            "-----END PRIVATE KEY-----",
            '"',
            "'",
            " ",
            ", ",
            "\n",
        ]
    ),
)
_texts = st.one_of(st.text(), st.lists(_fragments, max_size=12).map("".join))


def _require(condition: bool, rule: str, findings: list[SecretFinding]) -> None:
    """Fail with offsets and categories, never with the scanned text."""
    if not condition:
        spans = [(finding.category, finding.offset) for finding in findings]
        pytest.fail(f"{rule}: {spans}", pytrace=False)


@_quiet
@given(text=_texts)
def test_findings_are_sorted_disjoint_and_inside_the_text(text: str) -> None:
    findings = SecretDetector().scan(text)

    _require(
        all(0 <= item.start < item.end <= len(text) for item in findings),
        "a span is empty or outside the text",
        findings,
    )
    _require(
        all(left.end <= right.start for left, right in zip(findings, findings[1:])),
        "spans overlap or are not sorted by start",
        findings,
    )


@_quiet
@given(text=_texts)
def test_scan_is_repeatable_and_fingerprints_match_the_slice(text: str) -> None:
    detector = SecretDetector()
    findings = detector.scan(text)

    _require(detector.scan(text) == findings, "a second scan differs", findings)
    for item in findings:
        digest = hashlib.sha256(text[item.start : item.end].encode("utf-8"))
        _require(
            item.fingerprint == "sha256:" + digest.hexdigest(),
            "a fingerprint is not the SHA-256 of its slice",
            [item],
        )


@_quiet
@given(before=_words, token=_tokens, after=_words)
def test_planted_token_is_covered_by_exactly_one_finding(
    before: str, token: _Token, after: str
) -> None:
    text = f"{before}\n{token.value}\n{after}"
    start = len(before) + 1
    end = start + len(token.value)

    findings = SecretDetector().scan(text)

    _require(
        [(item.category, item.offset) for item in findings]
        == [(token.category, (start, end))],
        f"expected one {token.category} finding at {(start, end)}",
        findings,
    )


@_quiet
@given(before=_fragments, token=_tokens, after=_fragments)
def test_findings_never_carry_the_planted_token(
    before: str, token: _Token, after: str
) -> None:
    findings = SecretDetector().scan(f"{before}\n{token.value}\n{after}")

    _require(bool(findings), "the planted token was not reported", findings)
    for item in findings:
        _require(
            token.value not in repr(item)
            and token.value not in str(item.to_dict())
            and json.dumps(token.value)[1:-1] not in json.dumps(item.to_dict()),
            "a finding carries the planted token",
            [item],
        )
