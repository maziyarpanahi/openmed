"""Load caller-supplied CMS-HCC V28 ICD-10-CM mappings for a payment year.

CMS publishes public ICD-10-CM to CMS-HCC V28 mappings for each payment year.
This module reads a caller-supplied CSV export locally, validates mapped codes
against a supplied :class:`Icd10cmLoader`, and records opaque file metadata and
unmatched-code counts without downloading external assets or exposing private
filesystem paths in diagnostics.

This module intentionally owns only the ICD-10-CM to CMS-HCC V28 category
mapping loader.  It does not apply hierarchies, compute risk scores, or return
coefficients.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Protocol, runtime_checkable

from openmed.clinical.grounding.loaders.icd10cm_loader import (
    ICD10CM_SYSTEM_URI,
    Icd10cmLoaderError,
)
from openmed.core.errors import OpenMedError

__all__ = [
    "CMS_HCC_LICENSE_NOTE",
    "CMS_HCC_V28_MODEL_VERSION",
    "HCC_MAPPING_SCHEMA_VERSION",
    "SUPPORTED_HCC_MODEL_VERSIONS",
    "CmsHccMapping",
    "CmsHccMappingLoader",
    "HccCodeMapping",
    "HccMappingError",
    "HccMappingFormatError",
    "HccMappingMetadata",
    "HccModelVersionError",
    "HccPaymentYearMismatchError",
    "Icd10cmCodeValidator",
    "load_cms_hcc_v28_mapping",
    "normalize_hcc_category",
    "normalize_icd10cm_code",
]

CMS_HCC_V28_MODEL_VERSION: Final[str] = "V28"
SUPPORTED_HCC_MODEL_VERSIONS: Final[tuple[str, ...]] = (CMS_HCC_V28_MODEL_VERSION,)
HCC_MAPPING_SCHEMA_VERSION: Final[str] = "1.0.0"
CMS_HCC_LICENSE_NOTE: Final[str] = (
    "CMS-HCC V28 ICD-10-CM mappings are public files published by CMS. The "
    "caller must supply the CSV export; OpenMed does not bundle or redistribute "
    "CMS mapping files."
)

_MIN_PAYMENT_YEAR: Final[int] = 2000
_MAX_PAYMENT_YEAR: Final[int] = 2100

# Standard ICD-10-CM codes begin with a letter, a digit, and a digit-or-letter
# (covering alphanumeric third characters such as C7A.00, O9A.111, and Z3A.20),
# followed optionally by a dot and 1-4 alphanumeric extension characters.
_ICD10CM_CODE_RE: Final = re.compile(r"^[A-Z][0-9][A-Z0-9](?:\.[A-Z0-9]{1,4})?$")
_HCC_CATEGORY_RE: Final = re.compile(r"^(?:HCC[\s_-]*)?0*([1-9][0-9]{0,3})$")
_SAFE_RELEASE_LABEL_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_SYSTEM_URI_RE: Final = re.compile(
    r"^(?:https?://[A-Za-z0-9.-]+(?:/[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]*)?"
    r"|urn:[A-Za-z0-9][A-Za-z0-9._:-]{1,255})$"
)
_MODEL_VERSION_RE: Final = re.compile(r"^V[0-9]{1,3}$")
_OTHER_MODEL_VERSION_RE: Final = re.compile(r"\bv(?!28\b)[0-9]{1,3}\b")
_YEAR_RE: Final = re.compile(r"\b(20[0-9]{2})\b")
_BANNER_PAYMENT_YEAR_PATTERNS: Final = (
    re.compile(r"\bfor\s+(20[0-9]{2})\s+payment\s+year\b", re.IGNORECASE),
    re.compile(r"\bpayment\s+year\s+(20[0-9]{2})\b", re.IGNORECASE),
    re.compile(r"\bpy\s*[-:]?\s*(20[0-9]{2})\b", re.IGNORECASE),
    re.compile(
        r"\b(20[0-9]{2})\s+(?:initial|midyear(?:\s*/\s*final)?|final|"
        r"icd[\s-]*10(?:[\s-]*cm)?|cms[\s-]*hcc)\b",
        re.IGNORECASE,
    ),
)

_CODE_HEADER_KEYS: Final[frozenset[str]] = frozenset(
    {
        "diagnosiscode",
        "icd10cmcode",
        "icd10cm",
        "icd10code",
        "icdcode",
        "code",
    }
)
_PAYMENT_YEAR_DATA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "paymentyear",
        "py",
        "year",
    }
)
_MODEL_VERSION_DATA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "modelversion",
        "cmsmodelversion",
        "hccmodelversion",
        "hccversion",
        "model",
    }
)
_GENERIC_CATEGORY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "hcc",
        "hcccategory",
        "cmshcc",
        "cmshcccategory",
        "cmshccmodelcategory",
        "modelcategory",
        "category",
    }
)
_EXCLUDED_MODEL_MARKERS: Final[tuple[str, ...]] = (
    "esrd",
    "rxhcc",
    "rx hcc",
    "rx-hcc",
    "rx_hcc",
    "pace",
)
_NON_CATEGORY_COLUMN_MARKERS: Final[tuple[str, ...]] = (
    "score",
    "raf",
    "coeff",
    "weight",
    "factor",
    "description",
    "desc",
    "label",
    "name",
    "note",
    "comment",
)

_TEXT_FLAG_VALUES: Final[frozenset[str]] = frozenset(
    {"yes", "y", "true", "no", "n", "false"}
)
_ACTIVE_FLAG_VALUES: Final[frozenset[str]] = frozenset({"yes", "y", "true", "1"})
_INACTIVE_FLAG_VALUES: Final[frozenset[str]] = frozenset(
    {"no", "n", "false", "0", "--", "-", "\u2014", "n/a", "na", ""}
)
_EMPTY_CATEGORY_VALUES: Final[frozenset[str]] = frozenset(
    {"", "--", "-", "\u2014", "n/a", "na", "none"}
)


class HccMappingError(OpenMedError, ValueError):
    """Base typed error for CMS-HCC mapping loading and lookup failures."""

    code = "hcc_mapping_error"


class HccPaymentYearMismatchError(HccMappingError):
    """Raised when a requested payment year does not match the mapping source."""

    code = "hcc_payment_year_mismatch"


class HccModelVersionError(HccMappingError):
    """Raised when an unsupported or mismatched CMS-HCC model version is requested."""

    code = "hcc_model_version_error"


class HccMappingFormatError(HccMappingError):
    """Raised when a caller-supplied CMS-HCC CSV export cannot be read or parsed."""

    code = "hcc_mapping_format_error"


@runtime_checkable
class Icd10cmCodeValidator(Protocol):
    """Structural contract satisfied by :class:`Icd10cmLoader`."""

    def is_valid_code(self, code: object, *, billable_only: bool = False) -> bool:
        """Return whether ``code`` exists in the supplied ICD-10-CM release."""


@dataclass(frozen=True, slots=True)
class HccCodeMapping:
    """Validated CMS-HCC V28 categories mapped to one ICD-10-CM code."""

    code: str
    payment_year: int
    model_version: str
    categories: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return deterministic, PHI-free metadata for this code mapping."""

        return {
            "categories": list(self.categories),
            "code": self.code,
            "model_version": self.model_version,
            "payment_year": self.payment_year,
        }


@dataclass(frozen=True, slots=True)
class HccMappingMetadata:
    """Opaque provenance and validation counts for a loaded CMS-HCC CSV export.

    Raw filesystem paths, descriptions, and source payloads are intentionally
    excluded; callers identify the exact loaded file via ``source_digest``,
    ``source_ref``, ``release_stage``, and optional controlled ``release_label``.
    """

    payment_year: int
    model_version: str
    source_digest: str
    source_ref: str
    release_stage: str | None
    release_label: str | None
    icd10cm_system_uri: str
    require_billable: bool
    row_count: int
    active_row_count: int
    skipped_row_count: int
    distinct_code_count: int
    mapped_code_count: int
    multi_category_code_count: int
    unmatched_code_count: int
    unmatched_row_count: int
    schema_version: str = HCC_MAPPING_SCHEMA_VERSION
    license_note: str = CMS_HCC_LICENSE_NOTE

    def to_dict(self) -> dict[str, object]:
        """Return deterministic diagnostics containing only codes, counts, and digests."""

        return {
            "active_row_count": self.active_row_count,
            "distinct_code_count": self.distinct_code_count,
            "icd10cm_system_uri": self.icd10cm_system_uri,
            "license_note": self.license_note,
            "mapped_code_count": self.mapped_code_count,
            "model_version": self.model_version,
            "multi_category_code_count": self.multi_category_code_count,
            "payment_year": self.payment_year,
            "release_label": self.release_label,
            "release_stage": self.release_stage,
            "require_billable": self.require_billable,
            "row_count": self.row_count,
            "schema_version": self.schema_version,
            "skipped_row_count": self.skipped_row_count,
            "source_digest": self.source_digest,
            "source_ref": self.source_ref,
            "unmatched_code_count": self.unmatched_code_count,
            "unmatched_row_count": self.unmatched_row_count,
        }


@dataclass(frozen=True, slots=True)
class _ParsedColumns:
    header_row_index: int
    code_idx: int
    category_idx: int
    flag_columns_by_year: Mapping[int, int]
    payment_year_col_idx: int | None
    model_version_col_idx: int | None
    category_header_year: int | None
    banner_years: tuple[int, ...]
    release_stage: str | None


@dataclass(frozen=True, slots=True)
class CmsHccMapping:
    """Validated ICD-10-CM to CMS-HCC V28 mapping table for one payment year.

    ``mappings`` is keyed by ``(canonical_icd10cm_code, model_version)`` and
    stores the deduplicated ``frozenset`` of CMS-HCC V28 category codes
    collected across all active rows for that code.  No risk scores or
    coefficients are stored or computed.
    """

    payment_year: int
    model_version: str
    metadata: HccMappingMetadata
    mappings: Mapping[tuple[str, str], frozenset[str]]

    def __post_init__(self) -> None:
        normalized_year = _validate_payment_year(self.payment_year)
        normalized_model = _validate_model_version(self.model_version)
        frozen: dict[tuple[str, str], frozenset[str]] = {}
        for key, categories in self.mappings.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise HccMappingError(
                    "mapping keys must be (icd10cm_code, model_version) tuples"
                )
            code, version = key
            normalized_code = normalize_icd10cm_code(code)
            if normalized_code is None:
                raise HccMappingError("mapping key contains an invalid ICD-10-CM code")
            key_version = _validate_model_version(version)
            if key_version != normalized_model:
                raise HccModelVersionError(
                    "mapping key model version does not match table model version",
                    details={
                        "expected_model_version": normalized_model,
                        "key_model_version": key_version,
                    },
                )
            normalized_cats = frozenset(
                cat
                for raw in categories
                if (cat := normalize_hcc_category(raw)) is not None
            )
            if normalized_cats:
                frozen[(normalized_code, key_version)] = normalized_cats

        object.__setattr__(self, "payment_year", normalized_year)
        object.__setattr__(self, "model_version", normalized_model)
        object.__setattr__(self, "mappings", MappingProxyType(frozen))

    @property
    def codes(self) -> tuple[str, ...]:
        """Return sorted canonical ICD-10-CM codes present in the validated mapping."""

        return tuple(sorted(code for code, _ in self.mappings))

    @property
    def categories(self) -> tuple[str, ...]:
        """Return numerically sorted distinct V28 categories in the validated mapping."""

        all_categories: set[str] = set()
        for cats in self.mappings.values():
            all_categories.update(cats)
        return tuple(sorted(all_categories, key=_category_sort_key))

    @property
    def unmatched_code_count(self) -> int:
        """Return the count of distinct active codes absent from ICD-10-CM."""

        return self.metadata.unmatched_code_count

    @property
    def source_digest(self) -> str:
        """Return the SHA-256 digest of the loaded CSV bytes."""

        return self.metadata.source_digest

    @property
    def source_ref(self) -> str:
        """Return the opaque source reference derived from the file digest."""

        return self.metadata.source_ref

    def categories_for(
        self,
        code: object,
        *,
        payment_year: int | None = None,
        model_version: str | None = None,
    ) -> tuple[str, ...]:
        """Return sorted V28 categories for ``code`` (dotted or dotless).

        Raises:
            HccPaymentYearMismatchError: If ``payment_year`` is given and does
                not match :attr:`payment_year`.
            HccModelVersionError: If ``model_version`` is given and is
                unsupported or does not match :attr:`model_version`.
        """

        self._check_query_scope(payment_year=payment_year, model_version=model_version)
        normalized_code = normalize_icd10cm_code(code)
        if normalized_code is None:
            return ()
        cats = self.mappings.get((normalized_code, self.model_version))
        if not cats:
            return ()
        return tuple(sorted(cats, key=_category_sort_key))

    def lookup(
        self,
        code: object,
        *,
        payment_year: int | None = None,
        model_version: str | None = None,
    ) -> HccCodeMapping | None:
        """Return an :class:`HccCodeMapping` for ``code`` or ``None`` if unmapped."""

        categories = self.categories_for(
            code,
            payment_year=payment_year,
            model_version=model_version,
        )
        if not categories:
            return None
        normalized_code = normalize_icd10cm_code(code)
        assert normalized_code is not None
        return HccCodeMapping(
            code=normalized_code,
            payment_year=self.payment_year,
            model_version=self.model_version,
            categories=categories,
        )

    def categories_for_codes(
        self,
        codes: Iterable[object],
        *,
        payment_year: int | None = None,
        model_version: str | None = None,
    ) -> tuple[str, ...]:
        """Return deduplicated, sorted V28 categories across an iterable of codes."""

        self._check_query_scope(payment_year=payment_year, model_version=model_version)
        found: set[str] = set()
        for code in codes:
            normalized_code = normalize_icd10cm_code(code)
            if normalized_code is None:
                continue
            cats = self.mappings.get((normalized_code, self.model_version))
            if cats:
                found.update(cats)
        return tuple(sorted(found, key=_category_sort_key))

    def has_code(
        self,
        code: object,
        *,
        payment_year: int | None = None,
        model_version: str | None = None,
    ) -> bool:
        """Return whether ``code`` has at least one validated V28 mapping."""

        return bool(
            self.categories_for(
                code,
                payment_year=payment_year,
                model_version=model_version,
            )
        )

    def to_diagnostics_dict(self) -> dict[str, object]:
        """Return PHI-free, path-free diagnostics for auditing and logging."""

        return self.metadata.to_dict()

    def _check_query_scope(
        self,
        *,
        payment_year: int | None,
        model_version: str | None,
    ) -> None:
        if payment_year is not None:
            requested_year = _validate_payment_year(payment_year)
            if requested_year != self.payment_year:
                raise HccPaymentYearMismatchError(
                    f"Requested payment year {requested_year} does not match "
                    f"loaded CMS-HCC mapping payment year {self.payment_year}.",
                    details={
                        "available_payment_years": [self.payment_year],
                        "model_version": self.model_version,
                        "requested_payment_year": requested_year,
                    },
                )
        if model_version is not None:
            requested_model = _validate_model_version(model_version)
            if requested_model != self.model_version:
                raise HccModelVersionError(
                    f"Requested model version {requested_model!r} does not match "
                    f"loaded CMS-HCC model version {self.model_version!r}.",
                    details={
                        "loaded_model_version": self.model_version,
                        "requested_model_version": requested_model,
                    },
                )


class CmsHccMappingLoader:
    """Lazy, local-only loader for a caller-supplied CMS-HCC V28 CSV export.

    No source file is read during construction and no network calls are ever
    performed.  Diagnostics and error details never expose the local filesystem
    path.
    """

    license_note = CMS_HCC_LICENSE_NOTE

    def __init__(
        self,
        path: str | Path,
        *,
        payment_year: int,
        icd10cm_loader: Icd10cmCodeValidator,
        model_version: str = CMS_HCC_V28_MODEL_VERSION,
        release_label: str | None = None,
        require_billable: bool = False,
    ) -> None:
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise HccMappingFormatError(
                "CMS-HCC mapping loader requires a caller-supplied CSV file path."
            )
        if not isinstance(icd10cm_loader, Icd10cmCodeValidator):
            raise HccMappingError(
                "icd10cm_loader must provide an is_valid_code method."
            )
        if not isinstance(require_billable, bool):
            raise HccMappingError("require_billable must be a boolean.")

        self._path = Path(path).expanduser()
        self.payment_year = _validate_payment_year(payment_year)
        self.model_version = _validate_model_version(model_version)
        self.release_label = _validate_release_label(release_label)
        self.require_billable = require_billable
        self._icd10cm_loader = icd10cm_loader
        self._mapping: CmsHccMapping | None = None

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(payment_year={self.payment_year}, "
            f"model_version={self.model_version!r}, "
            f"release_label={self.release_label!r})"
        )

    def load(
        self,
        *,
        payment_year: int | None = None,
        model_version: str | None = None,
    ) -> CmsHccMapping:
        """Load and validate the CMS-HCC V28 mapping table from disk."""

        if payment_year is not None:
            requested_year = _validate_payment_year(payment_year)
            if requested_year != self.payment_year:
                raise HccPaymentYearMismatchError(
                    f"Requested payment year {requested_year} does not match "
                    f"configured CMS-HCC mapping payment year {self.payment_year}.",
                    details={
                        "available_payment_years": [self.payment_year],
                        "model_version": self.model_version,
                        "requested_payment_year": requested_year,
                    },
                )
        if model_version is not None:
            requested_model = _validate_model_version(model_version)
            if requested_model != self.model_version:
                raise HccModelVersionError(
                    f"Requested model version {requested_model!r} does not match "
                    f"configured CMS-HCC model version {self.model_version!r}.",
                    details={
                        "loaded_model_version": self.model_version,
                        "requested_model_version": requested_model,
                    },
                )

        if self._mapping is None:
            self._mapping = load_cms_hcc_v28_mapping(
                self._path,
                payment_year=self.payment_year,
                icd10cm_loader=self._icd10cm_loader,
                model_version=self.model_version,
                release_label=self.release_label,
                require_billable=self.require_billable,
            )
        return self._mapping

    def categories_for(
        self,
        code: object,
        *,
        payment_year: int | None = None,
        model_version: str | None = None,
    ) -> tuple[str, ...]:
        """Return sorted V28 categories for ``code`` using the loaded mapping."""

        mapping = self.load(payment_year=payment_year, model_version=model_version)
        return mapping.categories_for(
            code,
            payment_year=payment_year,
            model_version=model_version,
        )

    def lookup(
        self,
        code: object,
        *,
        payment_year: int | None = None,
        model_version: str | None = None,
    ) -> HccCodeMapping | None:
        """Return the :class:`HccCodeMapping` for ``code`` or ``None``."""

        mapping = self.load(payment_year=payment_year, model_version=model_version)
        return mapping.lookup(
            code,
            payment_year=payment_year,
            model_version=model_version,
        )


def load_cms_hcc_v28_mapping(
    path: str | Path,
    *,
    payment_year: int,
    icd10cm_loader: Icd10cmCodeValidator,
    model_version: str = CMS_HCC_V28_MODEL_VERSION,
    release_label: str | None = None,
    require_billable: bool = False,
) -> CmsHccMapping:
    """Read and validate a caller-supplied CMS ICD-10-CM to CMS-HCC V28 CSV file.

    Args:
        path: Caller-supplied path to a CSV export of the CMS mappings file.
        payment_year: Payment year to load (for example, ``2027``).  Requesting
            a payment year not present in the CSV raises
            :class:`HccPaymentYearMismatchError`.
        icd10cm_loader: Caller-supplied :class:`Icd10cmLoader` (or compatible
            validator) used to validate mapped ICD-10-CM codes.  Codes absent
            from the ICD-10-CM loader are excluded from the validated mapping
            and reported via ``metadata.unmatched_code_count``.
        model_version: CMS-HCC model version; currently ``"V28"``.
        release_label: Optional caller-supplied controlled label (for example,
            ``"2027-midyear-final"``) recorded in opaque metadata.
        require_billable: When ``True``, codes must also be marked billable in
            ``icd10cm_loader``.

    Returns:
        An immutable :class:`CmsHccMapping` keyed by ``(code, model_version)``
        to deduplicated V28 category sets.  No risk scores or coefficients are
        computed or returned.
    """

    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise HccMappingFormatError(
            "A caller-supplied CSV file path is required to load CMS-HCC mappings."
        )
    if not isinstance(icd10cm_loader, Icd10cmCodeValidator):
        raise HccMappingError("icd10cm_loader must provide an is_valid_code method.")
    if not isinstance(require_billable, bool):
        raise HccMappingError("require_billable must be a boolean.")

    requested_year = _validate_payment_year(payment_year)
    normalized_model = _validate_model_version(model_version)
    validated_label = _validate_release_label(release_label)

    resolved_path = Path(path).expanduser()
    try:
        raw_bytes = resolved_path.read_bytes()
    except OSError as exc:
        raise HccMappingFormatError(
            "Unable to read the caller-supplied CMS-HCC mapping CSV file.",
            details={
                "error_type": type(exc).__name__,
                "reason": "read_error",
            },
        ) from None

    digest_hex = hashlib.sha256(raw_bytes).hexdigest()
    source_digest = f"sha256:{digest_hex}"
    source_ref = f"cms_hcc_{digest_hex[:16]}"

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("utf-8-sig", errors="replace")

    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as exc:
        raise HccMappingFormatError(
            "Unable to parse the caller-supplied CMS-HCC mapping CSV file.",
            details={
                "error_type": type(exc).__name__,
                "reason": "csv_parse_error",
                "source_digest": source_digest,
            },
        ) from None

    columns = _detect_columns(rows, source_digest=source_digest)
    data_rows = rows[columns.header_row_index + 1 :]
    flag_col_idx = _resolve_payment_year_scope(
        columns=columns,
        data_rows=data_rows,
        requested_year=requested_year,
        model_version=normalized_model,
        source_digest=source_digest,
    )

    validated_map: dict[tuple[str, str], set[str]] = defaultdict(set)
    distinct_active_codes: set[str] = set()
    unmatched_codes: set[str] = set()
    seen_model_versions: set[str] = set()
    row_count = 0
    active_row_count = 0
    skipped_row_count = 0
    unmatched_row_count = 0

    for row in data_rows:
        if not any(cell.strip() for cell in row):
            continue
        row_count += 1

        if columns.payment_year_col_idx is not None:
            raw_year = _cell(row, columns.payment_year_col_idx)
            parsed_year = _parse_payment_year_cell(raw_year)
            if parsed_year is None or parsed_year != requested_year:
                skipped_row_count += 1
                continue

        if columns.model_version_col_idx is not None:
            raw_version = _cell(row, columns.model_version_col_idx)
            if not raw_version:
                skipped_row_count += 1
                continue
            normalized_row_version = _normalize_model_token(raw_version)
            if normalized_row_version:
                seen_model_versions.add(normalized_row_version)
            if normalized_row_version != normalized_model:
                skipped_row_count += 1
                continue

        if flag_col_idx is not None:
            flag_state = _parse_payment_year_flag(
                _cell(row, flag_col_idx),
                source_digest=source_digest,
            )
            if not flag_state:
                skipped_row_count += 1
                continue

        raw_category = _cell(row, columns.category_idx)
        if _is_empty_category_cell(raw_category):
            skipped_row_count += 1
            continue
        category = normalize_hcc_category(raw_category)
        if category is None:
            raise HccMappingFormatError(
                "CMS-HCC mapping CSV contains an invalid V28 category value.",
                details={
                    "model_version": normalized_model,
                    "payment_year": requested_year,
                    "reason": "invalid_category_value",
                    "source_digest": source_digest,
                },
            )

        raw_code = _cell(row, columns.code_idx)
        if not raw_code:
            skipped_row_count += 1
            continue

        active_row_count += 1
        normalized_code = normalize_icd10cm_code(raw_code)
        code_key = normalized_code or raw_code.strip().upper().replace(" ", "")
        distinct_active_codes.add(code_key)

        if normalized_code is None or not _is_code_valid_in_loader(
            icd10cm_loader,
            normalized_code,
            require_billable=require_billable,
            source_digest=source_digest,
        ):
            unmatched_codes.add(code_key)
            unmatched_row_count += 1
            continue

        validated_map[(normalized_code, normalized_model)].add(category)

    if (
        columns.model_version_col_idx is not None
        and seen_model_versions
        and normalized_model not in seen_model_versions
    ):
        raise HccModelVersionError(
            f"Requested model version {normalized_model!r} is not present in the "
            "CMS-HCC mapping CSV.",
            details={
                "available_model_versions": sorted(seen_model_versions),
                "requested_model_version": normalized_model,
                "source_digest": source_digest,
            },
        )

    frozen_mappings: dict[tuple[str, str], frozenset[str]] = {
        key: frozenset(categories) for key, categories in validated_map.items()
    }
    multi_category_count = sum(
        1 for categories in frozen_mappings.values() if len(categories) > 1
    )
    system_uri = _safe_system_uri(getattr(icd10cm_loader, "system_uri", None))

    metadata = HccMappingMetadata(
        payment_year=requested_year,
        model_version=normalized_model,
        source_digest=source_digest,
        source_ref=source_ref,
        release_stage=columns.release_stage,
        release_label=validated_label,
        icd10cm_system_uri=system_uri,
        require_billable=require_billable,
        row_count=row_count,
        active_row_count=active_row_count,
        skipped_row_count=skipped_row_count,
        distinct_code_count=len(distinct_active_codes),
        mapped_code_count=len(frozen_mappings),
        multi_category_code_count=multi_category_count,
        unmatched_code_count=len(unmatched_codes),
        unmatched_row_count=unmatched_row_count,
    )
    return CmsHccMapping(
        payment_year=requested_year,
        model_version=normalized_model,
        metadata=metadata,
        mappings=frozen_mappings,
    )


def normalize_icd10cm_code(code: object) -> str | None:
    """Normalize dotted or dotless ICD-10-CM codes to canonical dotted form.

    Accepts standard ICD-10-CM codes including alphanumeric third characters
    (for example, ``"E1122"`` -> ``"E11.22"``, ``"e083511"`` -> ``"E08.3511"``,
    ``"C7A00"`` -> ``"C7A.00"``).
    """

    if code is None or isinstance(code, bool):
        return None
    text = str(code).strip().upper().replace(" ", "")
    if not text:
        return None
    if "." not in text and len(text) > 3:
        text = f"{text[:3]}.{text[3:]}"
    if not _ICD10CM_CODE_RE.fullmatch(text):
        return None
    return text


def normalize_hcc_category(value: object) -> str | None:
    """Normalize a CMS-HCC category cell (e.g. ``"37"`` or ``"HCC37"``) to ``"HCC37"``."""

    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().upper()
    if not text or text.casefold() in _EMPTY_CATEGORY_VALUES:
        return None
    match = _HCC_CATEGORY_RE.fullmatch(text)
    if match is None:
        return None
    return f"HCC{int(match.group(1))}"


def _category_sort_key(category: str) -> tuple[int, str]:
    match = _HCC_CATEGORY_RE.fullmatch(category.strip().upper())
    if match is not None:
        return (int(match.group(1)), category)
    return (0, category)


def _validate_payment_year(payment_year: object) -> int:
    if isinstance(payment_year, bool) or not isinstance(payment_year, int):
        raise HccMappingError(
            "payment_year must be a four-digit integer calendar year."
        )
    if not (_MIN_PAYMENT_YEAR <= payment_year <= _MAX_PAYMENT_YEAR):
        raise HccMappingError(
            f"payment_year must be between {_MIN_PAYMENT_YEAR} and {_MAX_PAYMENT_YEAR}.",
            details={"requested_payment_year": payment_year},
        )
    return payment_year


def _validate_model_version(model_version: object) -> str:
    if not isinstance(model_version, str):
        raise HccModelVersionError("model_version must be a string (e.g. 'V28').")
    normalized = _normalize_model_token(model_version)
    if normalized not in SUPPORTED_HCC_MODEL_VERSIONS:
        label = normalized or "invalid"
        raise HccModelVersionError(
            f"Unsupported CMS-HCC model version ({label}); "
            f"supported versions: {', '.join(SUPPORTED_HCC_MODEL_VERSIONS)}.",
            details={
                "requested_model_version": label,
                "supported_model_versions": list(SUPPORTED_HCC_MODEL_VERSIONS),
            },
        )
    return normalized


def _normalize_model_token(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]", "", value).upper()
    if cleaned.isdigit():
        cleaned = f"V{cleaned}"
    return cleaned if _MODEL_VERSION_RE.fullmatch(cleaned) else ""


def _validate_release_label(release_label: object) -> str | None:
    if release_label is None:
        return None
    if not isinstance(release_label, str):
        raise HccMappingError("release_label must be a string or None.")
    stripped = release_label.strip()
    if not stripped:
        return None
    if not _SAFE_RELEASE_LABEL_RE.fullmatch(stripped) or ".." in stripped:
        raise HccMappingError(
            "release_label must be a controlled alphanumeric label without path "
            "separators or spaces."
        )
    return stripped


def _safe_system_uri(value: object) -> str:
    if isinstance(value, str):
        candidate = value.strip()
        if (
            candidate
            and ".." not in candidate
            and _SAFE_SYSTEM_URI_RE.fullmatch(candidate)
        ):
            return candidate
    return ICD10CM_SYSTEM_URI


def _is_code_valid_in_loader(
    loader: Icd10cmCodeValidator,
    code: str,
    *,
    require_billable: bool,
    source_digest: str,
) -> bool:
    try:
        if require_billable:
            return bool(loader.is_valid_code(code, billable_only=True))
        return bool(loader.is_valid_code(code))
    except (Icd10cmLoaderError, OSError) as exc:
        raise HccMappingError(
            "Unable to validate ICD-10-CM codes using the supplied ICD-10-CM loader.",
            details={
                "error_type": type(exc).__name__,
                "reason": "icd10cm_loader_error",
                "source_digest": source_digest,
            },
        ) from None


def _collapse_ws(value: str) -> str:
    return " ".join(value.replace("\r", " ").replace("\n", " ").split()).strip()


def _compact_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _cell(row: Sequence[str], idx: int) -> str:
    if idx < 0 or idx >= len(row):
        return ""
    return row[idx].strip()


def _is_excluded_model_header(collapsed_lower: str) -> bool:
    if any(marker in collapsed_lower for marker in _EXCLUDED_MODEL_MARKERS):
        return True
    return bool(_OTHER_MODEL_VERSION_RE.search(collapsed_lower))


def _is_non_category_column(collapsed_lower: str) -> bool:
    return any(
        re.search(rf"\b{re.escape(marker)}\b", collapsed_lower)
        for marker in _NON_CATEGORY_COLUMN_MARKERS
    )


def _is_flag_header(collapsed_lower: str) -> bool:
    return (
        "payment year" in collapsed_lower
        or "valid for" in collapsed_lower
        or "include for" in collapsed_lower
        or bool(re.search(r"\bfor\s+20[0-9]{2}\b", collapsed_lower))
    )


def _extract_header_year(collapsed: str) -> int | None:
    match = _YEAR_RE.search(collapsed)
    return int(match.group(1)) if match is not None else None


def _extract_banner_metadata(
    banner_rows: Sequence[Sequence[str]],
) -> tuple[tuple[int, ...], str | None]:
    years: list[int] = []
    stage: str | None = None
    for row in banner_rows:
        for cell in row:
            text = _collapse_ws(cell)
            if not text:
                continue
            for pattern in _BANNER_PAYMENT_YEAR_PATTERNS:
                for match in pattern.finditer(text):
                    year = int(match.group(1))
                    if year not in years:
                        years.append(year)
            lowered = text.casefold()
            if stage is None:
                if "midyear" in lowered and "final" in lowered:
                    stage = "midyear_final"
                elif "initial" in lowered:
                    stage = "initial"
                elif "midyear" in lowered:
                    stage = "midyear"
                elif "final" in lowered:
                    stage = "final"
    return tuple(sorted(years)), stage


def _column_looks_like_categories(
    data_rows: Sequence[Sequence[str]],
    col_idx: int,
) -> bool:
    saw_category = False
    for row in data_rows:
        val = _cell(row, col_idx)
        if not val or val.casefold() in _EMPTY_CATEGORY_VALUES:
            continue
        if val.casefold() in _TEXT_FLAG_VALUES:
            return False
        if normalize_hcc_category(val) is not None:
            saw_category = True
        else:
            return False
    return saw_category


def _v28_category_rank(header: str) -> tuple[int, int]:
    lowered = header.casefold()
    has_category = "category" in lowered or "hcc" in lowered
    return (0 if has_category else 1, len(header))


def _find_code_column(headers: Sequence[str]) -> int | None:
    preferred = ("diagnosiscode", "icd10cmcode", "icd10cm", "icd10code", "icdcode")
    compacted = [_compact_key(header) for header in headers]
    for target in preferred:
        for idx, key in enumerate(compacted):
            if key == target:
                return idx
    for idx, key in enumerate(compacted):
        if key in _CODE_HEADER_KEYS:
            return idx
    return None


def _detect_columns(
    rows: Sequence[Sequence[str]],
    *,
    source_digest: str,
) -> _ParsedColumns:
    header_row_index: int | None = None
    headers: list[str] = []

    for idx, row in enumerate(rows):
        if not any(cell.strip() for cell in row):
            continue
        collapsed = [_collapse_ws(cell) for cell in row]
        code_idx = _find_code_column(collapsed)
        if code_idx is None:
            continue
        has_hcc_like_header = any(
            col_idx != code_idx
            and (
                "v28" in header.casefold()
                or "hcc" in header.casefold()
                or _compact_key(header) in _GENERIC_CATEGORY_KEYS
            )
            for col_idx, header in enumerate(collapsed)
        )
        if has_hcc_like_header:
            header_row_index = idx
            headers = collapsed
            break

    if header_row_index is None:
        raise HccMappingFormatError(
            "Unable to locate a CMS-HCC mapping header row with Diagnosis Code "
            "and V28 category columns.",
            details={
                "reason": "missing_header_row",
                "source_digest": source_digest,
            },
        )

    code_idx = _find_code_column(headers)
    assert code_idx is not None
    data_rows = rows[header_row_index + 1 :]
    banner_years, release_stage = _extract_banner_metadata(rows[:header_row_index])

    payment_year_col_idx: int | None = None
    model_version_col_idx: int | None = None
    v28_category_candidates: list[int] = []
    v28_flag_candidates: list[tuple[int, int]] = []
    generic_flag_candidates: list[tuple[int, int]] = []
    generic_category_candidates: list[int] = []
    seen_other_hcc_models = False

    for idx, header in enumerate(headers):
        if idx == code_idx or not header:
            continue
        lowered = header.casefold()
        compact = _compact_key(header)

        if compact in _PAYMENT_YEAR_DATA_KEYS:
            payment_year_col_idx = idx
            continue
        if compact in _MODEL_VERSION_DATA_KEYS:
            model_version_col_idx = idx
            continue

        if _is_excluded_model_header(lowered):
            if "hcc" in lowered or _OTHER_MODEL_VERSION_RE.search(lowered):
                seen_other_hcc_models = True
            continue

        has_v28 = bool(re.search(r"\bv28\b", lowered)) or "v28" in compact
        is_flag = _is_flag_header(lowered)
        header_year = _extract_header_year(header)

        if has_v28 and is_flag:
            if header_year is not None:
                v28_flag_candidates.append((idx, header_year))
            continue
        if has_v28:
            if not _is_non_category_column(lowered):
                v28_category_candidates.append(idx)
            continue
        if is_flag:
            if header_year is not None:
                generic_flag_candidates.append((idx, header_year))
            continue
        if compact in _GENERIC_CATEGORY_KEYS and not _is_non_category_column(lowered):
            generic_category_candidates.append(idx)

    category_idx: int | None = None
    category_header_year: int | None = None
    flag_columns_by_year: dict[int, int] = {}

    if v28_category_candidates:
        v28_category_candidates.sort(key=lambda i: _v28_category_rank(headers[i]))
        category_idx = v28_category_candidates[0]
        category_header_year = _extract_header_year(headers[category_idx])
        for idx, year in v28_flag_candidates:
            flag_columns_by_year[year] = idx
    elif v28_flag_candidates:
        # Handle exports where the V28 category values sit directly in a column
        # titled e.g. "CMS-HCC Model Category V28 for 2027 Payment Year".
        for idx, year in v28_flag_candidates:
            if _column_looks_like_categories(data_rows, idx):
                category_idx = idx
                category_header_year = year
                break
        if category_idx is None:
            raise HccMappingFormatError(
                "CMS-HCC mapping CSV contains a V28 payment-year flag column "
                "without a V28 category column.",
                details={
                    "reason": "missing_v28_category_column",
                    "source_digest": source_digest,
                },
            )
    elif generic_category_candidates:
        category_idx = generic_category_candidates[0]
        category_header_year = _extract_header_year(headers[category_idx])
    elif seen_other_hcc_models:
        raise HccModelVersionError(
            "CMS-HCC mapping CSV does not contain a V28 model category column.",
            details={
                "reason": "missing_v28_model_column",
                "requested_model_version": CMS_HCC_V28_MODEL_VERSION,
                "source_digest": source_digest,
            },
        )
    else:
        raise HccMappingFormatError(
            "Unable to locate a CMS-HCC V28 category column in the CSV header.",
            details={
                "reason": "missing_v28_category_column",
                "source_digest": source_digest,
            },
        )

    if not flag_columns_by_year and generic_flag_candidates:
        generic_by_idx = dict(generic_flag_candidates)
        contiguous: list[tuple[int, int]] = []
        cursor = category_idx + 1
        while cursor in generic_by_idx:
            contiguous.append((cursor, generic_by_idx[cursor]))
            cursor += 1
        if contiguous:
            for idx, year in contiguous:
                flag_columns_by_year[year] = idx
        else:
            years_seen = {year for _, year in generic_flag_candidates}
            if len(generic_flag_candidates) == len(years_seen):
                for idx, year in generic_flag_candidates:
                    flag_columns_by_year[year] = idx

    return _ParsedColumns(
        header_row_index=header_row_index,
        code_idx=code_idx,
        category_idx=category_idx,
        flag_columns_by_year=MappingProxyType(flag_columns_by_year),
        payment_year_col_idx=payment_year_col_idx,
        model_version_col_idx=model_version_col_idx,
        category_header_year=category_header_year,
        banner_years=banner_years,
        release_stage=release_stage,
    )


def _resolve_payment_year_scope(
    *,
    columns: _ParsedColumns,
    data_rows: Sequence[Sequence[str]],
    requested_year: int,
    model_version: str,
    source_digest: str,
) -> int | None:
    if columns.flag_columns_by_year:
        if requested_year not in columns.flag_columns_by_year:
            available = sorted(columns.flag_columns_by_year)
            raise HccPaymentYearMismatchError(
                f"Requested payment year {requested_year} is not available in "
                f"this CMS-HCC mapping file (available: {available}).",
                details={
                    "available_payment_years": available,
                    "model_version": model_version,
                    "requested_payment_year": requested_year,
                    "source_digest": source_digest,
                },
            )
        return columns.flag_columns_by_year[requested_year]

    if columns.payment_year_col_idx is not None:
        available_years: set[int] = set()
        for row in data_rows:
            if not any(cell.strip() for cell in row):
                continue
            parsed = _parse_payment_year_cell(_cell(row, columns.payment_year_col_idx))
            if parsed is not None:
                available_years.add(parsed)
        if not available_years:
            raise HccMappingFormatError(
                "CMS-HCC mapping CSV payment_year column contains no valid years.",
                details={
                    "reason": "missing_payment_year_values",
                    "source_digest": source_digest,
                },
            )
        if requested_year not in available_years:
            available = sorted(available_years)
            raise HccPaymentYearMismatchError(
                f"Requested payment year {requested_year} is not available in "
                f"this CMS-HCC mapping file (available: {available}).",
                details={
                    "available_payment_years": available,
                    "model_version": model_version,
                    "requested_payment_year": requested_year,
                    "source_digest": source_digest,
                },
            )
        return None

    if (
        columns.category_header_year is not None
        and columns.banner_years
        and columns.category_header_year not in columns.banner_years
    ):
        raise HccMappingFormatError(
            "Conflicting payment years between CSV banner metadata and V28 header.",
            details={
                "banner_payment_years": list(columns.banner_years),
                "header_payment_year": columns.category_header_year,
                "reason": "conflicting_payment_years",
                "source_digest": source_digest,
            },
        )

    declared_years: set[int] = (
        {columns.category_header_year}
        if columns.category_header_year is not None
        else set(columns.banner_years)
    )

    if not declared_years:
        raise HccMappingFormatError(
            "CMS-HCC mapping CSV does not declare a payment year in its banner, "
            "column headers, or payment_year column.",
            details={
                "reason": "undeclared_payment_year",
                "source_digest": source_digest,
            },
        )
    if len(declared_years) > 1:
        raise HccMappingFormatError(
            "CMS-HCC mapping CSV banner declares multiple conflicting payment years "
            "without per-year columns.",
            details={
                "banner_payment_years": sorted(declared_years),
                "reason": "conflicting_payment_years",
                "source_digest": source_digest,
            },
        )
    if requested_year not in declared_years:
        available = sorted(declared_years)
        raise HccPaymentYearMismatchError(
            f"Requested payment year {requested_year} is not available in "
            f"this CMS-HCC mapping file (available: {available}).",
            details={
                "available_payment_years": available,
                "model_version": model_version,
                "requested_payment_year": requested_year,
                "source_digest": source_digest,
            },
        )
    return None


def _parse_payment_year_cell(value: str) -> int | None:
    stripped = value.strip()
    if not stripped or stripped.casefold() in _EMPTY_CATEGORY_VALUES:
        return None
    match = re.fullmatch(r"(?:PY[\s_-]*)?(20[0-9]{2})", stripped, re.IGNORECASE)
    if match is None:
        return None
    return int(match.group(1))


def _parse_payment_year_flag(value: str, *, source_digest: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in _ACTIVE_FLAG_VALUES:
        return True
    if normalized in _INACTIVE_FLAG_VALUES:
        return False
    raise HccMappingFormatError(
        "CMS-HCC mapping CSV contains an unrecognized payment-year flag value.",
        details={
            "reason": "invalid_payment_year_flag",
            "source_digest": source_digest,
        },
    )


def _is_empty_category_cell(value: str) -> bool:
    return value.strip().casefold() in _EMPTY_CATEGORY_VALUES
