"""Read-only code tables for the PHI-free med-codes MCP server.

Vocabularies come from two places only: release files the operator supplies
and the small CC0 crosswalks OpenMed bundles under
``openmed/clinical/grounding/data``. Restricted-license systems (SNOMED CT,
CPT, UMLS) are refused; they stay behind user-controlled, out-of-process
integrations.

This module reads release formats directly instead of importing
``openmed.clinical.grounding``: that package's parent imports PHI-capable
modules, which a PHI-free server must not load.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from openmed.core.errors import ConfigurationError

__all__ = [
    "BUNDLED_CROSSWALKS",
    "CodeEntry",
    "CodeTable",
    "Crosswalk",
    "CrosswalkEntry",
    "MedCodesVocabularies",
    "RESTRICTED_SYSTEMS",
    "SUPPORTED_SYSTEMS",
    "TermMatch",
    "canonical_system",
    "load_bundled_crosswalks",
    "load_code_table",
    "load_vocabularies",
    "normalize_code",
]


@dataclass(frozen=True)
class _System:
    key: str
    uri: str
    title: str


# Free code systems a release file may be loaded for, keyed by canonical key.
SUPPORTED_SYSTEMS: Mapping[str, _System] = {
    system.key: system
    for system in (
        _System("icd10cm", "http://hl7.org/fhir/sid/icd-10-cm", "ICD-10-CM"),
        _System(
            "hpo", "http://human-phenotype-ontology.org", "Human Phenotype Ontology"
        ),
        _System("loinc", "http://loinc.org", "LOINC"),
        _System("rxnorm", "http://www.nlm.nih.gov/research/umls/rxnorm", "RxNorm"),
        _System("mesh", "https://www.nlm.nih.gov/mesh", "MeSH"),
        _System("cvx", "http://hl7.org/fhir/sid/cvx", "CVX"),
    )
}
# Systems that appear only as crosswalk sources or targets.
_CROSSWALK_SYSTEMS: Mapping[str, _System] = {
    system.key: system
    for system in (
        _System("icd10", "http://hl7.org/fhir/sid/icd-10", "ICD-10"),
        _System("icd10cn", "urn:openmed:code-system:icd-10-cn", "ICD-10 China"),
        _System("chpo", "urn:openmed:code-system:chpo", "Chinese HPO"),
        _System(
            "openmed-indic-alias",
            "urn:openmed:code-system:indic-alias",
            "OpenMed Indic clinical aliases",
        ),
    )
}
RESTRICTED_SYSTEMS = frozenset({"snomed", "cpt", "umls"})

_SYSTEM_ALIASES: Mapping[str, str] = {
    "icd10cm": "icd10cm",
    "icd-10-cm": "icd10cm",
    "icd_10_cm": "icd10cm",
    "hpo": "hpo",
    "hp": "hpo",
    "loinc": "loinc",
    "rxnorm": "rxnorm",
    "rx-norm": "rxnorm",
    "rx_norm": "rxnorm",
    "mesh": "mesh",
    "cvx": "cvx",
    "icd10": "icd10",
    "icd-10": "icd10",
    "icd10cn": "icd10cn",
    "icd-10-cn": "icd10cn",
    "chpo": "chpo",
    "openmed-indic-alias": "openmed-indic-alias",
    "snomed": "snomed",
    "snomed-ct": "snomed",
    "snomedct": "snomed",
    "snomed_ct": "snomed",
    "sct": "snomed",
    "cpt": "cpt",
    "cpt4": "cpt",
    "cpt-4": "cpt",
    "umls": "umls",
}

BUNDLED_CROSSWALKS = (
    "icd10cn_icd10.json",
    "chpo_hpo.json",
    "indic_hpo_aliases.json",
)
_CROSSWALK_SCHEMA_VERSION = 1
_MULTI_VALUE_SPLIT = re.compile(r"[|;]")
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_FIELD_NAME_RE = re.compile(r"[^0-9a-z]+")
_RXNORM_TTY_PREFERENCE = (
    "SCD",
    "SBD",
    "GPCK",
    "BPCK",
    "IN",
    "PIN",
    "MIN",
    "BN",
    "SCDC",
    "SBDC",
    "SCDF",
    "SBDF",
    "SCDG",
    "SBDG",
    "DF",
    "DFG",
)

_CODE_FIELDS = ("code", "id", "concept_code", "loinc_num", "rxcui", "hpo_id")
_DISPLAY_FIELDS = (
    "display",
    "long_common_name",
    "long_description",
    "description",
    "name",
    "label",
    "term",
    "str",
    "title",
    "short_description",
    "shortname",
)
_PARENT_FIELDS = ("parent", "parents", "parent_code", "parent_codes", "is_a")
_BILLABLE_FIELDS = ("billable", "is_billable")
_SYNONYM_FIELDS = ("synonyms", "synonym", "aliases", "alias")
_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y"})
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n"})


def canonical_system(value: object) -> str:
    """Return the canonical key for a code-system name or alias.

    Args:
        value: System key or alias, for example ``"ICD-10-CM"`` or ``"hp"``.

    Returns:
        The canonical lowercase key. Unknown names are returned normalized so
        callers can report them as unsupported.
    """

    if not isinstance(value, str):
        return ""
    key = value.strip().casefold().replace(" ", "-")
    return _SYSTEM_ALIASES.get(key, key)


def _system(key: str) -> _System | None:
    return SUPPORTED_SYSTEMS.get(key) or _CROSSWALK_SYSTEMS.get(key)


def normalize_code(system: str, code: object) -> str:
    """Return the canonical form of ``code`` within ``system``.

    ICD-10-CM and ICD-10 codes gain the dot after the category (``E119`` and
    ``e11.9`` both become ``E11.9``); HPO identifiers become ``HP:NNNNNNN``.
    Other systems are only trimmed.

    Args:
        system: Canonical system key.
        code: Code as supplied.

    Returns:
        The canonical code, or an empty string for a non-string value.
    """

    if not isinstance(code, str):
        return ""
    value = code.strip()
    if system in {"icd10cm", "icd10"}:
        compact = value.upper().replace(".", "")
        return compact if len(compact) <= 3 else f"{compact[:3]}.{compact[3:]}"
    if system in {"hpo", "chpo"}:
        return value.upper().replace("_", ":")
    if system == "icd10cn":
        return value[:3].upper() + value[3:]
    return value


@dataclass(frozen=True)
class CodeEntry:
    """One code in a loaded release.

    Attributes:
        code: Canonical code.
        display: Preferred display text from the release.
        parent_codes: Direct parents, empty for a root.
        billable: Whether the code is valid for billing, or ``None`` when the
            release does not say.
        synonyms: Other display strings from the release.
    """

    code: str
    display: str
    parent_codes: tuple[str, ...] = ()
    billable: bool | None = None
    synonyms: tuple[str, ...] = ()


@dataclass(frozen=True)
class CodeTable:
    """A code system loaded from one operator-supplied release file.

    Attributes:
        system: Canonical system key.
        entries: Entries keyed by canonical code.
        digest: ``sha256:`` digest of the release bytes, for provenance
            without exposing the path.
        version: Optional release label supplied by the operator.
        children: Direct children keyed by parent code.
    """

    system: str
    entries: Mapping[str, CodeEntry]
    digest: str
    version: str | None = None
    children: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def system_uri(self) -> str:
        """Return the FHIR system URI of this table."""

        return SUPPORTED_SYSTEMS[self.system].uri

    @property
    def hierarchy(self) -> bool:
        """Return whether the release declares or implies a hierarchy."""

        return any(entry.parent_codes for entry in self.entries.values())

    def describe(self) -> dict[str, Any]:
        """Return value-free metadata about the table."""

        return {
            "system": self.system,
            "system_uri": self.system_uri,
            "title": SUPPORTED_SYSTEMS[self.system].title,
            "source": "user_supplied",
            "version": self.version,
            "code_count": len(self.entries),
            "hierarchy": self.hierarchy,
            "digest": self.digest,
        }


@dataclass(frozen=True)
class CrosswalkEntry:
    """One exact mapping from a source code to a target code."""

    source_system: str
    source_code: str
    target_system: str
    target_code: str
    target_display: str
    locale: str | None
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class Crosswalk:
    """A bundled CC0 crosswalk resource."""

    name: str
    version: str
    license: str
    digest: str
    entries: tuple[CrosswalkEntry, ...]

    def describe(self) -> dict[str, Any]:
        """Return value-free metadata about the crosswalk."""

        source_systems = sorted({entry.source_system for entry in self.entries})
        target_systems = sorted({entry.target_system for entry in self.entries})
        return {
            "name": self.name,
            "version": self.version,
            "license": self.license,
            "source": "bundled",
            "source_systems": source_systems,
            "target_systems": target_systems,
            "entry_count": len(self.entries),
            "digest": self.digest,
        }


@dataclass(frozen=True)
class TermMatch:
    """One term-search hit."""

    system: str
    code: str
    display: str
    match: str
    maps_to: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form used by the ``search_terms`` tool."""

        payload: dict[str, Any] = {
            "system": self.system,
            "code": self.code,
            "display": self.display,
            "match": self.match,
        }
        if self.maps_to:
            payload["maps_to"] = [
                {"system": system, "code": code} for system, code in self.maps_to
            ]
        return payload


_MATCH_RANK = {"exact": 0, "prefix": 1, "contains": 2}


class MedCodesVocabularies:
    """Loaded code tables and crosswalks served by med-codes.

    Args:
        tables: Code tables keyed by canonical system key.
        crosswalks: Crosswalk resources; defaults to the bundled CC0 set.
    """

    def __init__(
        self,
        tables: Mapping[str, CodeTable] | Iterable[CodeTable] = (),
        crosswalks: Sequence[Crosswalk] | None = None,
    ) -> None:
        items = tables.values() if isinstance(tables, Mapping) else tables
        self._tables: dict[str, CodeTable] = {}
        for table in items:
            _require_supported(table.system)
            if table.system in self._tables:
                raise ConfigurationError(
                    "Load each code system once. Remove the duplicate release.",
                    details={"setting": "vocabulary", "system": table.system},
                )
            self._tables[table.system] = table
        self._crosswalks = tuple(
            load_bundled_crosswalks() if crosswalks is None else crosswalks
        )
        self._surfaces: dict[str, tuple[tuple[str, CodeEntry], ...]] = {}

    def _folded_surfaces(self, system: str) -> tuple[tuple[str, CodeEntry], ...]:
        # Fold every display and synonym once per table, on first search.
        cached = self._surfaces.get(system)
        if cached is None:
            cached = tuple(
                (folded, entry)
                for entry in self._tables[system].entries.values()
                for surface in (entry.display, *entry.synonyms)
                if (folded := _fold(surface))
            )
            self._surfaces[system] = cached
        return cached

    @property
    def systems(self) -> tuple[str, ...]:
        """Return the loaded code-system keys in sorted order."""

        return tuple(sorted(self._tables))

    @property
    def crosswalks(self) -> tuple[Crosswalk, ...]:
        """Return the loaded crosswalk resources."""

        return self._crosswalks

    def table(self, system: str) -> CodeTable | None:
        """Return the table for a canonical system key, if loaded."""

        return self._tables.get(system)

    def describe(self) -> dict[str, Any]:
        """Return value-free metadata about every loaded resource."""

        return {
            "vocabularies": [self._tables[key].describe() for key in self.systems],
            "crosswalks": [crosswalk.describe() for crosswalk in self._crosswalks],
        }

    def crosswalk_systems(self) -> frozenset[str]:
        """Return every system that appears as a crosswalk source."""

        return frozenset(
            entry.source_system
            for crosswalk in self._crosswalks
            for entry in crosswalk.entries
        )

    def map_code(
        self, source_system: str, code: str, target_system: str | None = None
    ) -> list[dict[str, Any]]:
        """Return the crosswalk mappings for one source code.

        Args:
            source_system: Canonical source system key.
            code: Source code in canonical form.
            target_system: Optional canonical target system to filter on.

        Returns:
            Mappings in crosswalk order.
        """

        mappings = []
        for crosswalk in self._crosswalks:
            for entry in crosswalk.entries:
                if entry.source_system != source_system or entry.source_code != code:
                    continue
                if target_system is not None and entry.target_system != target_system:
                    continue
                mappings.append(
                    {
                        "target_system": entry.target_system,
                        "target_code": entry.target_code,
                        "target_display": entry.target_display,
                        "crosswalk": crosswalk.name,
                        "crosswalk_version": crosswalk.version,
                    }
                )
        return mappings

    def ancestors(self, table: CodeTable, code: str) -> list[CodeEntry]:
        """Return every ancestor of ``code``, nearest first, without repeats."""

        seen: set[str] = {code}
        ordered: list[CodeEntry] = []
        frontier = list(table.entries[code].parent_codes)
        while frontier:
            next_frontier: list[str] = []
            for parent in frontier:
                if parent in seen:
                    continue
                seen.add(parent)
                entry = table.entries.get(parent)
                if entry is None:
                    continue
                ordered.append(entry)
                next_frontier.extend(entry.parent_codes)
            frontier = next_frontier
        return ordered

    def search(
        self, term: str, *, system: str | None = None, limit: int = 10
    ) -> tuple[list[TermMatch], bool]:
        """Search displays, synonyms and crosswalk aliases for ``term``.

        Matches rank exact over prefix over contains-every-word, then by
        system and code, so results are deterministic.

        Args:
            term: Short search term.
            system: Optional canonical system key to restrict the search.
            limit: Maximum number of results.

        Returns:
            The ranked matches and whether more matches were cut off.
        """

        needle = _fold(term)
        tokens = tuple(dict.fromkeys(_TOKEN_RE.findall(needle)))
        if not needle:
            return [], False
        best: dict[tuple[str, str], TermMatch] = {}

        def consider(candidate: TermMatch) -> None:
            key = (candidate.system, candidate.code)
            current = best.get(key)
            if current is None or (
                _MATCH_RANK[candidate.match] < _MATCH_RANK[current.match]
            ):
                best[key] = candidate

        for key in self.systems:
            if system is not None and key != system:
                continue
            for folded, entry in self._folded_surfaces(key):
                kind = _match_kind(needle, tokens, folded)
                if kind is not None:
                    consider(TermMatch(key, entry.code, entry.display, kind))
        for crosswalk in self._crosswalks:
            for entry in crosswalk.entries:
                if system is not None and entry.source_system != system:
                    continue
                for alias in entry.aliases:
                    kind = _match_kind(needle, tokens, _fold(alias))
                    if kind is not None:
                        consider(
                            TermMatch(
                                entry.source_system,
                                entry.source_code,
                                alias,
                                kind,
                                ((entry.target_system, entry.target_code),),
                            )
                        )
        ranked = sorted(
            best.values(),
            key=lambda item: (_MATCH_RANK[item.match], item.system, item.code),
        )
        return ranked[:limit], len(ranked) > limit


def _fold(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _match_kind(needle: str, tokens: tuple[str, ...], folded: str) -> str | None:
    if not folded:
        return None
    if folded == needle:
        return "exact"
    if folded.startswith(needle):
        return "prefix"
    if tokens and all(token in folded for token in tokens):
        return "contains"
    return None


def _require_supported(system: str) -> None:
    if system in RESTRICTED_SYSTEMS:
        raise ConfigurationError(
            "Restricted-license vocabularies are not served by med-codes. Keep "
            "them behind a user-controlled, out-of-process integration.",
            details={"setting": "vocabulary", "system": system},
        )
    if system not in SUPPORTED_SYSTEMS:
        raise ConfigurationError(
            "Unsupported code system for med-codes. Use one of: "
            + ", ".join(sorted(SUPPORTED_SYSTEMS))
            + ".",
            details={"setting": "vocabulary"},
        )


def load_code_table(
    system: str, path: str | Path, *, version: str | None = None
) -> CodeTable:
    """Load one operator-supplied release file as a code table.

    Supported formats: JSON (a list of rows, or an object with ``entries``,
    ``codes`` or ``concepts``), JSONL, CSV and TSV projections with ``code``,
    ``display``, ``parent``, ``billable`` and ``synonyms`` columns (common
    release column names such as ``LOINC_NUM`` and ``LONG_COMMON_NAME`` are
    recognized), the CMS ICD-10-CM order file (``.txt``), the HPO OBO file
    (``.obo``) and the RxNorm ``RXNCONSO.RRF`` file (``.rrf``, ``SAB=RXNORM``
    rows only).

    Args:
        system: System key or alias; restricted systems are refused.
        path: Release file on local storage. It is read once and never copied.
        version: Optional release label reported by ``list_vocabularies``.

    Returns:
        The loaded table.

    Raises:
        ConfigurationError: If the system is restricted or unsupported, or the
            file is missing, unreadable, empty or in an unknown format. Messages
            never include the path or file contents.
    """

    key = canonical_system(system)
    _require_supported(key)
    source = Path(path).expanduser()
    try:
        data = source.read_bytes()
    except OSError:
        raise ConfigurationError(
            "A vocabulary release file could not be read. Check the path and "
            "its permissions.",
            details={"setting": "vocabulary", "system": key},
        ) from None
    suffix = source.suffix.casefold()
    try:
        text = data.decode("utf-8-sig")
        if suffix == ".obo":
            entries = _entries_from_obo(key, text)
        elif suffix == ".rrf":
            entries = _entries_from_rrf(key, text)
        elif suffix == ".txt" and key == "icd10cm":
            entries = _entries_from_icd10cm_order(text)
        elif suffix in {".json", ".jsonl", ".csv", ".tsv"}:
            entries = _entries_from_rows(key, _rows(text, suffix))
        else:
            raise ValueError("unsupported_format")
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError, csv.Error):
        raise ConfigurationError(
            "A vocabulary release file is not in a supported format. Use a "
            "JSON, JSONL, CSV or TSV projection, the CMS ICD-10-CM order file, "
            "the HPO OBO file or the RxNorm RXNCONSO.RRF file.",
            details={"setting": "vocabulary", "system": key},
        ) from None
    if not entries:
        raise ConfigurationError(
            "A vocabulary release file contains no codes.",
            details={"setting": "vocabulary", "system": key},
        )
    if key == "icd10cm":
        entries = _derive_icd_parents(entries)
    return _table(key, entries, data, version)


def _table(
    system: str,
    entries: Mapping[str, CodeEntry],
    data: bytes,
    version: str | None,
) -> CodeTable:
    children: dict[str, list[str]] = {}
    for entry in entries.values():
        for parent in entry.parent_codes:
            if parent in entries:
                children.setdefault(parent, []).append(entry.code)
    return CodeTable(
        system=system,
        entries=dict(entries),
        digest="sha256:" + hashlib.sha256(data).hexdigest(),
        version=version,
        children={code: tuple(sorted(kids)) for code, kids in children.items()},
    )


def _rows(text: str, suffix: str) -> list[Mapping[str, Any]]:
    if suffix == ".json":
        payload = json.loads(text)
        if isinstance(payload, Mapping):
            for key in ("entries", "codes", "concepts"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise ValueError("unsupported_json")
        return [row for row in payload if isinstance(row, Mapping)]
    if suffix == ".jsonl":
        rows = []
        for line in text.splitlines():
            if line.strip():
                row = json.loads(line)
                if isinstance(row, Mapping):
                    rows.append(row)
        return rows
    delimiter = "\t" if suffix == ".tsv" else ","
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


def _normalized_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        _FIELD_NAME_RE.sub("_", str(key).casefold()).strip("_"): value
        for key, value in row.items()
    }


def _field(normalized: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        value = normalized.get(name)
        if value not in (None, ""):
            return value
    return None


def _values(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    items = value if isinstance(value, list) else _MULTI_VALUE_SPLIT.split(str(value))
    return tuple(text for text in (str(item).strip() for item in items) if text)


def _billable(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().casefold()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    return None


def _entries_from_rows(
    system: str, rows: Iterable[Mapping[str, Any]]
) -> dict[str, CodeEntry]:
    entries: dict[str, CodeEntry] = {}
    for raw in rows:
        row = _normalized_row(raw)
        code = normalize_code(system, _field(row, _CODE_FIELDS) or "")
        display = str(_field(row, _DISPLAY_FIELDS) or "").strip()
        if not code or not display:
            continue
        entries[code] = CodeEntry(
            code=code,
            display=display,
            parent_codes=tuple(
                normalize_code(system, parent)
                for parent in _values(_field(row, _PARENT_FIELDS))
            ),
            billable=_billable(_field(row, _BILLABLE_FIELDS)),
            synonyms=_values(_field(row, _SYNONYM_FIELDS)),
        )
    return entries


def _entries_from_icd10cm_order(text: str) -> dict[str, CodeEntry]:
    # CMS order file: order number (1-5), code without dot (7-13), header
    # flag (15, 1 = valid for submission), short description (17-76), long
    # description (78-end).
    entries: dict[str, CodeEntry] = {}
    for line in text.splitlines():
        if len(line) < 17 or not line[:5].strip().isdigit():
            continue
        code = normalize_code("icd10cm", line[6:13])
        long_description = line[77:].strip()
        display = long_description or line[16:76].strip()
        if code and display:
            entries[code] = CodeEntry(
                code=code, display=display, billable=line[14] == "1"
            )
    return entries


def _entries_from_obo(system: str, text: str) -> dict[str, CodeEntry]:
    entries: dict[str, CodeEntry] = {}
    for stanza in _obo_terms(text):
        code = normalize_code(system, stanza.get("id", [""])[0])
        names = stanza.get("name", [])
        if not code or not names or stanza.get("is_obsolete", [""])[0] == "true":
            continue
        synonyms = tuple(
            match.group(1)
            for raw in stanza.get("synonym", [])
            if (match := re.match(r'"((?:[^"\\]|\\.)*)"', raw))
        )
        parents = tuple(
            normalize_code(system, raw.split("!", 1)[0].strip())
            for raw in stanza.get("is_a", [])
        )
        entries[code] = CodeEntry(
            code=code,
            display=names[0].strip(),
            parent_codes=tuple(parent for parent in parents if parent),
            synonyms=synonyms,
        )
    return entries


def _obo_terms(text: str) -> Iterator[dict[str, list[str]]]:
    current: dict[str, list[str]] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("["):
            if current is not None:
                yield current
            current = {} if line == "[Term]" else None
            continue
        if current is None or ":" not in line:
            continue
        tag, _, value = line.partition(":")
        current.setdefault(tag.strip(), []).append(value.strip())
    if current is not None:
        yield current


def _entries_from_rrf(system: str, text: str) -> dict[str, CodeEntry]:
    if system != "rxnorm":
        raise ValueError("rrf_requires_rxnorm")
    names: dict[str, list[tuple[str, str]]] = {}
    for line in text.splitlines():
        fields = line.split("|")
        if len(fields) < 15:
            continue
        rxcui, language, source, term_type, name = (
            fields[0],
            fields[1],
            fields[11],
            fields[12],
            fields[14],
        )
        suppressed = len(fields) > 16 and fields[16] in {"O", "Y", "E"}
        if source != "RXNORM" or language != "ENG" or suppressed or not name:
            continue
        names.setdefault(rxcui.strip(), []).append((term_type, name.strip()))
    entries: dict[str, CodeEntry] = {}
    for rxcui, candidates in names.items():
        ordered = sorted(
            candidates,
            key=lambda item: (
                _RXNORM_TTY_PREFERENCE.index(item[0])
                if item[0] in _RXNORM_TTY_PREFERENCE
                else len(_RXNORM_TTY_PREFERENCE)
            ),
        )
        display = ordered[0][1]
        synonyms = tuple(
            dict.fromkeys(name for _, name in ordered[1:] if name != display)
        )
        entries[rxcui] = CodeEntry(code=rxcui, display=display, synonyms=synonyms)
    return entries


def _derive_icd_parents(entries: Mapping[str, CodeEntry]) -> dict[str, CodeEntry]:
    compact = {code.replace(".", ""): code for code in entries}
    derived: dict[str, CodeEntry] = {}
    for code, entry in entries.items():
        if entry.parent_codes:
            derived[code] = entry
            continue
        key = code.replace(".", "")
        parent = next(
            (
                compact[key[:length]]
                for length in range(len(key) - 1, 2, -1)
                if key[:length] in compact
            ),
            None,
        )
        derived[code] = (
            entry
            if parent is None
            else CodeEntry(
                code=entry.code,
                display=entry.display,
                parent_codes=(parent,),
                billable=entry.billable,
                synonyms=entry.synonyms,
            )
        )
    return derived


def load_bundled_crosswalks() -> tuple[Crosswalk, ...]:
    """Load the CC0 crosswalks OpenMed ships with the grounding package.

    The files are read as package data, without importing
    ``openmed.clinical``.

    Returns:
        The bundled crosswalks in a fixed order.

    Raises:
        ConfigurationError: If a bundled file is missing, malformed or not
            declared redistributable.
    """

    root = resources.files("openmed") / "clinical" / "grounding" / "data"
    return tuple(
        _crosswalk(name, (root / name).read_bytes()) for name in BUNDLED_CROSSWALKS
    )


def _crosswalk(resource: str, data: bytes) -> Crosswalk:
    payload = json.loads(data.decode("utf-8"))
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema_version") != _CROSSWALK_SCHEMA_VERSION
        or payload.get("redistributable") is not True
        or not isinstance(payload.get("entries"), list)
    ):
        raise ConfigurationError(
            "A bundled crosswalk is malformed or not redistributable.",
            details={"resource": resource},
        )
    entries = []
    for row in payload["entries"]:
        source_system = canonical_system(row.get("source_system"))
        target_system = canonical_system(row.get("target_system"))
        if _system(source_system) is None or _system(target_system) is None:
            raise ConfigurationError(
                "A bundled crosswalk names an unknown code system.",
                details={"resource": resource},
            )
        entries.append(
            CrosswalkEntry(
                source_system=source_system,
                source_code=normalize_code(source_system, row.get("source_code")),
                target_system=target_system,
                target_code=normalize_code(target_system, row.get("target_code")),
                target_display=str(row.get("target_display") or ""),
                locale=row.get("locale"),
                aliases=tuple(str(alias) for alias in row.get("aliases") or ()),
            )
        )
    return Crosswalk(
        name=str(payload.get("name") or resource),
        version=str(payload.get("version") or ""),
        license=str(payload.get("license") or ""),
        digest="sha256:" + hashlib.sha256(data).hexdigest(),
        entries=tuple(entries),
    )


def load_vocabularies(
    releases: Mapping[str, str | Path] | Iterable[tuple[str, str | Path]] = (),
) -> MedCodesVocabularies:
    """Load operator-supplied releases plus the bundled CC0 crosswalks.

    Args:
        releases: ``system -> path`` pairs. Each system may appear once.

    Returns:
        The vocabularies med-codes serves.

    Raises:
        ConfigurationError: See :func:`load_code_table`.
    """

    pairs = releases.items() if isinstance(releases, Mapping) else releases
    return MedCodesVocabularies(load_code_table(system, path) for system, path in pairs)
