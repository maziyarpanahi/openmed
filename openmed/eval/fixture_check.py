"""Offline structural validation for raw benchmark fixture rows."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from openmed.core.labels import OTHER, normalize_label

TEXT_MISSING = "text_missing"
DUPLICATE_ID = "duplicate_id"
SPAN_OUT_OF_BOUNDS = "span_out_of_bounds"
SPAN_EMPTY_OR_INVERTED = "span_empty_or_inverted"
SPAN_TEXT_MISMATCH = "span_text_mismatch"
LABEL_NOT_CANONICAL = "label_not_canonical"

FINDING_CODES: tuple[str, ...] = (
    TEXT_MISSING,
    DUPLICATE_ID,
    SPAN_OUT_OF_BOUNDS,
    SPAN_EMPTY_OR_INVERTED,
    SPAN_TEXT_MISMATCH,
    LABEL_NOT_CANONICAL,
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finding(
    *,
    row: int,
    fixture_id: str | None,
    span_index: int | None,
    code: str,
    start: int | None = None,
    end: int | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "row": row,
        "fixture_id": fixture_id,
        "span_index": span_index,
        "code": code,
    }
    if start is not None and end is not None:
        entry["start"] = start
        entry["end"] = end
    return entry


def load_fixture_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read raw JSON or JSONL benchmark fixture rows without normalizing spans.

    Accepted shapes mirror :func:`openmed.eval.harness.load_fixtures`:
    a ``.jsonl`` file with one JSON object per non-empty line, or a ``.json``
    file containing either a list of objects or a mapping with a ``fixtures``
    list.
    """

    fixture_path = Path(path)
    if not fixture_path.is_file():
        raise ValueError("fixture path must be an existing file")

    content = fixture_path.read_text(encoding="utf-8")
    if fixture_path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        for line in content.splitlines():
            if not line.strip():
                continue
            parsed = json.loads(line)
            if not isinstance(parsed, Mapping):
                raise ValueError("each JSONL fixture row must be a JSON object")
            rows.append(dict(parsed))
        return rows

    raw = json.loads(content)
    raw_rows = raw.get("fixtures") if isinstance(raw, Mapping) else raw
    if not isinstance(raw_rows, list):
        raise ValueError(
            "benchmark fixture JSON must be a list or contain a fixtures list"
        )
    if any(not isinstance(item, Mapping) for item in raw_rows):
        raise ValueError("each fixture row must be a JSON object")
    return [dict(item) for item in raw_rows]


def _extract_raw_label(span: Mapping[str, Any]) -> Any:
    for key in ("canonical_label", "label", "entity_type", "entity_group", "entity"):
        if key in span and span[key] is not None:
            return span[key]
    return None


def check_fixture_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate raw benchmark fixture rows and return content-free findings.

    Findings contain only 1-based row numbers, fixture identifiers, span
    indexes, integer offsets, and controlled finding codes — never fixture
    text or span surface text.
    """

    findings: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for row_index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            raise TypeError("each fixture row must be a mapping")

        raw_id = row.get("id")
        if raw_id is None or raw_id == "":
            raw_id = row.get("fixture_id")
        fixture_id = str(raw_id) if raw_id is not None and str(raw_id) != "" else None

        if fixture_id is not None:
            if fixture_id in seen_ids:
                findings.append(
                    _finding(
                        row=row_index,
                        fixture_id=fixture_id,
                        span_index=None,
                        code=DUPLICATE_ID,
                    )
                )
            else:
                seen_ids.add(fixture_id)

        raw_text = row.get("text")
        text = raw_text if isinstance(raw_text, str) else None
        if text is None or not text:
            findings.append(
                _finding(
                    row=row_index,
                    fixture_id=fixture_id,
                    span_index=None,
                    code=TEXT_MISSING,
                )
            )

        raw_spans = row.get("gold_spans")
        if raw_spans is None:
            raw_spans = row.get("entities")
        if not isinstance(raw_spans, list):
            raw_spans = []

        row_lang = str(row.get("language") or row.get("lang") or "en")

        for span_index, span in enumerate(raw_spans):
            if not isinstance(span, Mapping):
                findings.append(
                    _finding(
                        row=row_index,
                        fixture_id=fixture_id,
                        span_index=span_index,
                        code=SPAN_OUT_OF_BOUNDS,
                    )
                )
                continue

            start = span.get("start")
            end = span.get("end")
            valid_offsets = _is_int(start) and _is_int(end)

            is_empty_or_inverted = False
            is_out_of_bounds = False

            if valid_offsets:
                if end <= start:
                    is_empty_or_inverted = True
                    findings.append(
                        _finding(
                            row=row_index,
                            fixture_id=fixture_id,
                            span_index=span_index,
                            code=SPAN_EMPTY_OR_INVERTED,
                            start=start,
                            end=end,
                        )
                    )
                if text is not None and text:
                    if start < 0 or end < 0 or start > len(text) or end > len(text):
                        is_out_of_bounds = True
                        findings.append(
                            _finding(
                                row=row_index,
                                fixture_id=fixture_id,
                                span_index=span_index,
                                code=SPAN_OUT_OF_BOUNDS,
                                start=start,
                                end=end,
                            )
                        )
                    elif (
                        not is_empty_or_inverted
                        and not is_out_of_bounds
                        and "text" in span
                        and span["text"] is not None
                    ):
                        declared_text = span["text"]
                        if (
                            not isinstance(declared_text, str)
                            or declared_text != text[start:end]
                        ):
                            findings.append(
                                _finding(
                                    row=row_index,
                                    fixture_id=fixture_id,
                                    span_index=span_index,
                                    code=SPAN_TEXT_MISMATCH,
                                    start=start,
                                    end=end,
                                )
                            )
            else:
                findings.append(
                    _finding(
                        row=row_index,
                        fixture_id=fixture_id,
                        span_index=span_index,
                        code=SPAN_OUT_OF_BOUNDS,
                    )
                )

            raw_label = _extract_raw_label(span)
            raw_label_str = "" if raw_label is None else str(raw_label).strip()
            span_lang = str(span.get("language") or span.get("lang") or row_lang)
            if (
                raw_label_str.upper() != OTHER
                and normalize_label(raw_label_str, lang=span_lang) == OTHER
            ):
                findings.append(
                    _finding(
                        row=row_index,
                        fixture_id=fixture_id,
                        span_index=span_index,
                        code=LABEL_NOT_CANONICAL,
                        start=start if valid_offsets else None,
                        end=end if valid_offsets else None,
                    )
                )

    return findings


__all__ = [
    "DUPLICATE_ID",
    "FINDING_CODES",
    "LABEL_NOT_CANONICAL",
    "SPAN_EMPTY_OR_INVERTED",
    "SPAN_OUT_OF_BOUNDS",
    "SPAN_TEXT_MISMATCH",
    "TEXT_MISSING",
    "check_fixture_rows",
    "load_fixture_rows",
]
