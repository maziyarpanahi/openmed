"""Read caller-supplied ICD-11 MMS Simple Tabulation files offline."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from ..vocab import VocabLoaderError

__all__ = ["MMSCategory", "MMSLinearization", "read_icd11_mms"]


@dataclass(frozen=True)
class MMSCategory:
    """One coded category with its nearest coded parent and localized titles."""

    code: str
    parent_code: str | None
    titles: Mapping[str, str] = field(repr=False)


@dataclass(frozen=True)
class MMSLinearization:
    """In-memory category index for one caller-selected MMS release."""

    release: str
    languages: tuple[str, ...]
    categories: Mapping[str, MMSCategory] = field(repr=False)


def _categories(path: Path, release: str) -> Iterator[tuple[str, str | None, str]]:
    """Walk a single ordered table without treating block IDs as codes."""
    stack: list[str] = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(
            stream,
            delimiter="," if path.suffix.lower() == ".csv" else "\t",
            strict=True,
        )
        header = next(rows, [])
        required = {"Code", "Title", "ClassKind", "DepthInKind"}
        if not required.issubset(header) or len(set(header)) != len(header):
            raise VocabLoaderError("Invalid MMS header")
        for fields in rows:
            if not fields:
                continue
            if len(fields) != len(header):
                raise VocabLoaderError(f"Invalid MMS row at line {rows.line_num}")
            row = dict(zip(header, fields, strict=True))
            uri = row.get("Linearization URI") or row.get(
                "Linearization (release) URI", ""
            )
            if uri and not uri.startswith(
                f"http://id.who.int/icd/release/11/{release}/mms/"
            ):
                raise VocabLoaderError(f"MMS release mismatch at line {rows.line_num}")
            kind = row["ClassKind"].strip().lower()
            if kind in {"chapter", "block"}:
                stack.clear()
                continue
            code = row["Code"].strip()
            title = re.sub(r"^(?:-\s+)+", "", row["Title"].strip())
            if (
                kind != "category"
                or not re.fullmatch(r"[A-Z0-9]+(?:\.[A-Z0-9]+)?", code)
                or not title
                or "\x00" in title
            ):
                raise VocabLoaderError(f"Invalid MMS category at line {rows.line_num}")
            raw_depth = row["DepthInKind"].strip()
            if (
                not re.fullmatch(r"[1-9][0-9]{0,2}", raw_depth)
                or int(raw_depth) > len(stack) + 1
            ):
                raise VocabLoaderError(f"Invalid MMS depth at line {rows.line_num}")
            # DepthInKind counts category levels only, starting at one.
            del stack[int(raw_depth) - 1 :]
            yield code, stack[-1] if stack else None, title
            stack.append(code)


def read_icd11_mms(
    files: Mapping[str, str | Path], *, release: str
) -> MMSLinearization:
    """Combine local Simple Tabulation tables by code without caching source data.

    Args:
        files: Language tags mapped to extracted UTF-8 TSV or CSV files.
            Each table must retain hierarchy order.
        release: Pinned release identifier in YYYY-MM form.

    Returns:
        An immutable index containing only titles supplied for each code.

    Raises:
        VocabLoaderError: If files are unreadable, malformed or inconsistent.
    """
    if not re.fullmatch(r"[0-9]{4}-(?:0[1-9]|1[0-2])", release) or not files:
        raise VocabLoaderError("Expected a pinned MMS release and local tables")
    languages: set[str] = set()
    parents: dict[str, str | None] = {}
    titles: dict[str, dict[str, str]] = {}
    for tag, path in files.items():
        if (
            not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", tag)
            or tag.lower() in languages
        ):
            raise VocabLoaderError("Invalid or duplicate MMS language")
        language = tag.lower()
        languages.add(language)
        count = 0
        try:
            for code, parent, title in _categories(Path(path), release):
                if parents.setdefault(code, parent) != parent:
                    raise VocabLoaderError("Conflicting MMS hierarchy")
                translations = titles.setdefault(code, {})
                if language in translations:
                    raise VocabLoaderError("Duplicate MMS category")
                translations[language] = title
                count += 1
        except (OSError, csv.Error, ValueError):
            raise VocabLoaderError("Cannot read local MMS table") from None
        if not count:
            raise VocabLoaderError("Empty MMS category table")
    return MMSLinearization(
        release,
        tuple(sorted(languages)),
        MappingProxyType(
            {
                code: MMSCategory(code, parents[code], MappingProxyType(translations))
                for code, translations in sorted(titles.items())
            }
        ),
    )
