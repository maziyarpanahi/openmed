#!/usr/bin/env python3
"""Lint README.md and docs/**/*.md for regulatory and certification claims.

Flagged phrases would present OpenMed as FDA-cleared, FDA-approved, CE-marked,
clinically validated, or certified for clinical use. Wrapped prose lines are
joined into paragraphs first, so a negation on the previous line still covers
the phrase. Fenced code blocks and inline code spans are mentions, not claims,
and are skipped; Markdown emphasis markers are ignored.

A phrase is ignored when a negation (``not``, ``never``, ``no``, ``neither``,
``nor``, ``without``, ``cannot`` or ``n't``) precedes it in the same clause,
as in "has not been clinically validated" or "not FDA-cleared". Clauses split
on ``. ; : ! ? | ( )`` and on but, however, although, though, while, and
whereas, so "not a medical device, but CE-marked" still fails. A comma or
"and" starts a new clause too; a negation carries into it only while that
clause adds no new verb, so "not FDA-cleared, CE-marked, or clinically
validated" passes and "not a medical device and is FDA-cleared" fails. Exact
(relative path, stripped line) pairs in ``ALLOWED_LINES`` skip any remaining
false positive on that line.

Each violation prints as ``relative/path.md:LINE: phrase: text``, with the text
cut to 120 characters. The script exits 1 when any violation is found and 0
otherwise. It reads local files only and makes no network calls.
"""

from __future__ import annotations

import argparse
import bisect
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PHRASES = {
    "FDA-cleared": r"\bFDA[\s-]+cleared\b",
    "FDA-approved": r"\bFDA[\s-]+approved\b",
    "CE-marked": r"\bCE[\s-]+marked\b",
    "clinically validated": r"\bclinically[\s-]+validated\b",
    "certified for clinical use": r"\bcertified[\s-]+for[\s-]+clinical[\s-]+use\b",
}
NEGATION = re.compile(
    r"\b(?:not|never|neither|nor|no|without|cannot)\b|n't\b", re.IGNORECASE
)
HARD_BREAK = re.compile(
    r"[.;:!?|()]|\b(?:but|however|although|though|while|whereas)\b", re.IGNORECASE
)
SOFT_BREAK = re.compile(r",|\band\b", re.IGNORECASE)
PREDICATE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|am|has|have|had|does|do|did|can|could"
    r"|may|might|must|shall|should|will|would|remains?|becomes?|became|gets?"
    r"|got|seems?|appears?)\b",
    re.IGNORECASE,
)
FENCE = re.compile(r"^\s*(?:```|~~~)")
BLOCK_START = re.compile(r"^\s*(?:#|>|\||[-*+]\s|\d+[.)]\s)")
INLINE_CODE = re.compile(r"`[^`]*`")
EMPHASIS = re.compile(r"\*+|(?<!\w)_+|_+(?!\w)")
ALLOWED_LINES: tuple[tuple[str, str], ...] = ()


def _blank(match: re.Match[str]) -> str:
    return " " * len(match.group(0))


def _paragraphs(lines: list[str]) -> list[list[int]]:
    """Group prose line indexes into paragraphs, skipping fenced code."""

    paragraphs: list[list[int]] = []
    current: list[int] = []
    in_fence = False
    for index, line in enumerate(lines):
        if FENCE.match(line):
            in_fence = not in_fence
            if current:
                paragraphs.append(current)
                current = []
            continue
        if in_fence:
            continue
        if not line.strip() or BLOCK_START.match(line):
            if current:
                paragraphs.append(current)
                current = []
            if not line.strip():
                continue
        current.append(index)
    if current:
        paragraphs.append(current)
    return paragraphs


def _spans(pattern: re.Pattern[str], text: str, start: int, end: int):
    """Yield the (start, end) spans between ``pattern`` matches."""

    cursor = start
    for match in pattern.finditer(text, start, end):
        yield cursor, match.start()
        cursor = match.end()
    yield cursor, end


def _claims(text: str) -> list[tuple[int, str]]:
    """Return (offset, phrase) for each phrase no negation covers in ``text``."""

    claims: list[tuple[int, str]] = []
    for segment_start, segment_end in _spans(HARD_BREAK, text, 0, len(text)):
        carried = False
        for start, end in _spans(SOFT_BREAK, text, segment_start, segment_end):
            clause = text[start:end]
            if PREDICATE.search(clause):
                carried = False
            for phrase, pattern in PHRASES.items():
                for found in re.finditer(pattern, clause, re.IGNORECASE):
                    if carried or NEGATION.search(clause[: found.start()]):
                        continue
                    claims.append((start + found.start(), phrase))
            if NEGATION.search(clause):
                carried = True
    return claims


def find_violations(root: Path) -> list[str]:
    """Return a report line for each flagged phrase in the scanned Markdown.

    Args:
        root: Directory that holds ``README.md`` and ``docs/``.

    Returns:
        Lines formatted as ``relative/path.md:LINE: phrase: text``.
    """

    paths = sorted(p for p in (root / "docs").rglob("*.md") if p.is_file())
    if (root / "README.md").is_file():
        paths.append(root / "README.md")
    found: list[str] = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        lines = path.read_text(encoding="utf-8").splitlines()
        for paragraph in _paragraphs(lines):
            offsets: list[int] = []
            parts: list[str] = []
            position = 0
            for index in paragraph:
                cleaned = EMPHASIS.sub(_blank, INLINE_CODE.sub(_blank, lines[index]))
                offsets.append(position)
                parts.append(cleaned)
                position += len(cleaned) + 1
            for offset, phrase in sorted(set(_claims(" ".join(parts)))):
                index = paragraph[bisect.bisect_right(offsets, offset) - 1]
                text = lines[index].strip()
                if (rel, text) in ALLOWED_LINES:
                    continue
                found.append(f"{rel}:{index + 1}: {phrase}: {text[:120]}")
    return found


def main(argv: list[str] | None = None) -> int:
    """Run the lint, print each violation, and return the exit status.

    Args:
        argv: Command-line arguments, or ``None`` to read ``sys.argv``.

    Returns:
        ``0`` when the scanned docs are clean, ``1`` when any violation exists.
    """

    parser = argparse.ArgumentParser(description="Lint docs for regulatory claims.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root")
    args = parser.parse_args(argv)
    violations = find_violations(args.root.resolve())
    for violation in violations:
        print(violation)
    if violations:
        return 1
    print("Regulatory claim lint OK: no violations in README.md or docs/**/*.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
