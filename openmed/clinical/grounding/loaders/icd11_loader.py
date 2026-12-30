"""Read caller-supplied ICD-11 MMS Simple Tabulation files offline."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from openmed.core.locale_tag import normalize_locale_tag

from ..systems import SYSTEM_URIS, system_uri
from ..vocab import VocabLoaderError

if TYPE_CHECKING:
    from openmed.clinical.terminology.package import VocabularyPackageManifest

__all__ = [
    "MMSCategory",
    "MMSLinearization",
    "read_icd11_mms",
    "build_icd11_package",
    "load_icd11_package",
]

_SYSTEM = SYSTEM_URIS["icd11"]
_CODE = re.compile(r"[A-Z0-9]+(?:\.[A-Z0-9]+)?")
_RELEASE = re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])")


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

    def lookup(
        self, code: str, *, display_language: str | None = None, system: str = _SYSTEM
    ) -> str | None:
        """Return the requested title or the first available language in tag order.

        Unknown systems and codes return None. A missing requested translation
        also returns None rather than silently substituting another language.
        """
        category = self.categories.get(code)
        if system_uri(system) != _SYSTEM or category is None:
            return None
        if display_language is None:
            return category.titles[min(category.titles)]
        return category.titles.get(normalize_locale_tag(display_language))

    def validate_code(
        self,
        code: str,
        *,
        system: str = _SYSTEM,
        display: str | None = None,
        display_language: str | None = None,
    ) -> bool:
        """Check membership and, if supplied, an exact localized display."""
        if system_uri(system) != _SYSTEM or code not in self.categories:
            return False
        if display is None:
            return True
        if display_language is None:
            return display in self.categories[code].titles.values()
        return self.lookup(code, display_language=display_language) == display

    def subsumes(
        self, ancestor: str, descendant: str, *, system: str = _SYSTEM
    ) -> bool:
        """Return whether both codes are known and the first contains or equals the second."""
        if system_uri(system) != _SYSTEM or ancestor not in self.categories:
            return False
        current = self.categories.get(descendant)
        while current is not None:
            if current.code == ancestor:
                return True
            if current.parent_code is None:
                return False
            current = self.categories.get(current.parent_code)
        return False


def _categories(
    data: bytes, delimiter: str, release: str
) -> Iterator[tuple[str, str | None, str]]:
    """Walk a single ordered table without treating block IDs as codes."""
    stack: list[str] = []
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(
            stream,
            delimiter=delimiter,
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
                or not _CODE.fullmatch(code)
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
    return _read_tables(files, release)[0]


def _read_tables(
    files: Mapping[str, str | Path], release: str
) -> tuple[MMSLinearization, dict[str, str]]:
    digests: dict[str, str] = {}
    if not _RELEASE.fullmatch(release) or not files:
        raise VocabLoaderError("Expected a pinned MMS release and local tables")
    languages: set[str] = set()
    parents: dict[str, str | None] = {}
    titles: dict[str, dict[str, str]] = {}
    for tag, source in sorted(files.items()):
        try:
            language = normalize_locale_tag(tag)
        except (TypeError, ValueError):
            raise VocabLoaderError("Invalid MMS language") from None
        if language in languages:
            raise VocabLoaderError("Duplicate MMS language")
        languages.add(language)
        count = 0
        try:
            path = Path(source)
            data = path.read_bytes()
            digests[language] = hashlib.sha256(data).hexdigest()
            delimiter = "," if path.suffix.lower() == ".csv" else "\t"
            for code, parent, title in _categories(data, delimiter, release):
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
                for code, translations in titles.items()
            }
        ),
    ), digests


def _manifest_type() -> type[VocabularyPackageManifest]:
    # Keep the standalone reader usable until the shared manifest lands.
    try:
        from openmed.clinical.terminology.package import VocabularyPackageManifest
    except ModuleNotFoundError as exc:
        if exc.name != "openmed.clinical.terminology.package":
            raise
        raise VocabLoaderError(
            "MMS packages require the vocabulary package manifest"
        ) from None
    return VocabularyPackageManifest


def _encode(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def build_icd11_package(
    files: Mapping[str, str | Path],
    destination: str | Path,
    *,
    release: str,
    effective_date: str,
    license_class: str = "user_licensed",
) -> VocabularyPackageManifest:
    """Build a private, non-redistributable package from local MMS files.

    Args:
        files: Language tags mapped to ordered Simple Tabulation files.
        destination: New directory under a caller-controlled private directory.
        release: Pinned YYYY-MM release.
        effective_date: Effective date from the supplied release (YYYY-MM-DD).
        license_class: Caller declaration of user_licensed or open_terms.

    Returns:
        Shared manifest with digests of the exact source and packaged bytes.

    Raises:
        VocabLoaderError: For invalid inputs or an unavailable destination.
    """
    manifest_type = _manifest_type()
    if license_class not in ("user_licensed", "open_terms"):
        raise VocabLoaderError("Invalid MMS license class")
    index, sources = _read_tables(files, release)
    # First occurrence in an ordered source always puts parents before children.
    rows = [
        [item.code, item.parent_code, dict(item.titles)]
        for item in index.categories.values()
    ]
    data = _encode({"release": release, "categories": rows})
    try:
        manifest = manifest_type(
            system_key="icd11",
            system_uri=_SYSTEM,
            release_version=release,
            effective_date=effective_date,
            expiry_date=None,
            license_class=license_class,
            redistributable=False,
            required_notice_files=(),
            builder_version="1.0.0",
            source_artifact_digests=sources,
            content_files={
                "concepts": {
                    "path": "concepts.json",
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            },
            languages=tuple(sorted({tag for _, _, titles in rows for tag in titles})),
        )
        root = Path(destination)
        root.mkdir(mode=0o700)
        for name, payload in (
            ("concepts.json", data),
            ("manifest.json", _encode(manifest.to_dict())),
        ):
            with (root / name).open("xb") as stream:
                stream.write(payload)
    except (OSError, ValueError, TypeError):
        raise VocabLoaderError("Cannot create local MMS package") from None
    return manifest


def _decode_categories(rows: object) -> dict[str, MMSCategory]:
    if not isinstance(rows, list) or not rows:
        raise ValueError
    categories: dict[str, MMSCategory] = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError
        code, parent, titles = row
        # Requiring an earlier parent rejects disconnected links and cycles.
        if (
            not _CODE.fullmatch(code)
            or code in categories
            or (parent is not None and parent not in categories)
            or not isinstance(titles, dict)
            or not titles
            or any(
                normalize_locale_tag(tag) != tag
                or not isinstance(title, str)
                or not title.strip()
                or "\x00" in title
                for tag, title in titles.items()
            )
        ):
            raise ValueError
        categories[code] = MMSCategory(code, parent, MappingProxyType(titles))
    return categories


def load_icd11_package(
    directory: str | Path,
    *,
    system: str = _SYSTEM,
    expected_manifest_sha256: str | None = None,
) -> MMSLinearization:
    """Verify a local MMS package before exposing any terminology data.

    Args:
        directory: Caller-controlled package directory.
        system: MMS system URI or registered alias.
        expected_manifest_sha256: Optional trusted SHA-256 pin for manifest.json.

    Returns:
        Verified local index with languages derived from actual designations.

    Raises:
        VocabLoaderError: On missing files, mismatched digests or invalid metadata.
    """
    manifest_type = _manifest_type()
    try:
        root = Path(directory)
        metadata = root / "manifest.json"
        concepts = root / "concepts.json"
        if any(p.is_symlink() or not p.is_file() for p in (metadata, concepts)):
            raise ValueError
        raw = metadata.read_bytes()
        if (
            expected_manifest_sha256 is not None
            and hashlib.sha256(raw).hexdigest() != expected_manifest_sha256
        ):
            raise ValueError
        manifest = manifest_type.from_dict(json.loads(raw))
        entry = manifest.content_files["concepts"]
        if (
            system_uri(system) != _SYSTEM
            or manifest.system_uri != _SYSTEM
            or manifest.system_key != "icd11"
            or not _RELEASE.fullmatch(manifest.release_version)
            or manifest.redistributable
            or manifest.license_class not in ("user_licensed", "open_terms")
            or manifest.required_notice_files
            or set(manifest.content_files) != {"concepts"}
            or entry["path"] != concepts.name
        ):
            raise ValueError
        data = concepts.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError
        content = json.loads(data)
        if content["release"] != manifest.release_version:
            raise ValueError
        categories = _decode_categories(content["categories"])
        languages = tuple(
            sorted({tag for category in categories.values() for tag in category.titles})
        )
        if (manifest.languages is not None and manifest.languages != languages) or set(
            manifest.source_artifact_digests
        ) != set(languages):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        raise VocabLoaderError("Invalid local MMS package") from None
    return MMSLinearization(
        manifest.release_version, languages, MappingProxyType(categories)
    )
