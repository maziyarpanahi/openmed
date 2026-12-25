"""Locale-aware date and number format normalization helpers."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from typing import Final, Mapping

DateOrder = str

_SPACE_GROUP_SEPARATORS: Final = (" ", "\u00a0", "\u202f")
_ARABIC_DECIMAL_SEPARATOR: Final = "\u066b"
_ARABIC_GROUP_SEPARATOR: Final = "\u066c"
_NUMBER_SEPARATOR_CHARS: Final = frozenset(
    {".", ",", "'", *_SPACE_GROUP_SEPARATORS, _ARABIC_DECIMAL_SEPARATOR}
)
_ALL_NUMBER_SEPARATOR_CHARS: Final = _NUMBER_SEPARATOR_CHARS | {_ARABIC_GROUP_SEPARATOR}
_DATE_RE: Final = re.compile(
    r"^\s*(?P<a>\d{1,4})(?P<sep>[./\-\s])(?P<b>\d{1,2})"
    r"(?P=sep)(?P<c>\d{1,4})\s*$"
)
_CJK_DATE_RE: Final = re.compile(
    r"^\s*(?P<year>\d{2,4})\s*(?:\u5e74|\ub144)\s*"
    r"(?P<month>\d{1,2})\s*(?:\u6708|\uc6d4)\s*"
    r"(?P<day>\d{1,2})\s*(?:\u65e5|\uc77c)?\s*$"
)


@dataclass(frozen=True, eq=False)
class NumberSeparators:
    """Locale number separators.

    Args:
        decimal: Preferred decimal separator for the locale.
        thousands: Accepted thousands/grouping separators.
        decimal_alternates: Extra decimal separators accepted for the locale.
    """

    decimal: str
    thousands: tuple[str, ...]
    decimal_alternates: tuple[str, ...] = ()

    @property
    def decimal_separators(self) -> tuple[str, ...]:
        """Return preferred and alternate decimal separators without duplicates."""
        return _ordered_unique((self.decimal, *self.decimal_alternates))

    def __eq__(self, other: object) -> bool:
        """Compare with another instance or a ``(decimal, thousands)`` tuple."""
        if isinstance(other, NumberSeparators):
            return (
                self.decimal == other.decimal
                and self.thousands == other.thousands
                and self.decimal_alternates == other.decimal_alternates
            )
        if isinstance(other, tuple):
            return (self.decimal, self.thousands) == other
        return False

    def __getitem__(self, key: str) -> str | tuple[str, ...]:
        """Expose dictionary-style access for simple table consumers."""
        if key == "decimal":
            return self.decimal
        if key == "thousands":
            return self.thousands
        if key == "decimal_alternates":
            return self.decimal_alternates
        raise KeyError(key)


@dataclass(frozen=True)
class DateCandidate:
    """One valid interpretation of a numeric date."""

    year: int
    month: int
    day: int
    order: DateOrder

    @property
    def normalized(self) -> tuple[int, int, int]:
        """Return the normalized ``(year, month, day)`` tuple."""
        return self.year, self.month, self.day


@dataclass(frozen=True, eq=False)
class ParsedDate:
    """Result from :func:`parse_date`.

    Args:
        year: Four-digit Gregorian year when a single interpretation exists.
        month: Gregorian month when a single interpretation exists.
        day: Gregorian day when a single interpretation exists.
        ambiguous: True when multiple interpretations exist or the locale order
            does not cleanly resolve the input.
        order: Date order used for the normalized value, if any.
        candidates: Valid interpretations considered by the parser.
        reason: Machine-readable explanation for non-normalized results.
    """

    year: int | None
    month: int | None
    day: int | None
    ambiguous: bool = False
    order: DateOrder | None = None
    candidates: tuple[DateCandidate, ...] = ()
    reason: str | None = None

    @property
    def normalized(self) -> tuple[int, int, int] | None:
        """Return ``(year, month, day)`` when the date is unambiguous."""
        if self.year is None or self.month is None or self.day is None:
            return None
        return self.year, self.month, self.day

    def __eq__(self, other: object) -> bool:
        """Compare with another result or a normalized ``(year, month, day)``."""
        if isinstance(other, ParsedDate):
            return (
                self.year == other.year
                and self.month == other.month
                and self.day == other.day
                and self.ambiguous == other.ambiguous
                and self.order == other.order
                and self.candidates == other.candidates
                and self.reason == other.reason
            )
        if isinstance(other, tuple):
            return self.normalized == other
        return False


@dataclass(frozen=True, eq=False)
class NormalizedNumber:
    """Result from :func:`normalize_number`.

    Args:
        value: Canonical numeric string using ``.`` as the decimal separator.
        ambiguous: True when the input has no safe single interpretation.
        decimal_separator: Separator interpreted as the decimal separator.
        thousands_separators: Grouping separators stripped from the integer part.
        reason: Machine-readable explanation for non-normalized results.
    """

    value: str | None
    ambiguous: bool = False
    decimal_separator: str | None = None
    thousands_separators: tuple[str, ...] = ()
    reason: str | None = None

    def __eq__(self, other: object) -> bool:
        """Compare with another result or the canonical numeric string."""
        if isinstance(other, NormalizedNumber):
            return (
                self.value == other.value
                and self.ambiguous == other.ambiguous
                and self.decimal_separator == other.decimal_separator
                and self.thousands_separators == other.thousands_separators
                and self.reason == other.reason
            )
        if isinstance(other, str):
            return self.value == other
        return False

    def __str__(self) -> str:
        """Return the canonical value or an empty string when unresolved."""
        return self.value or ""


@dataclass(frozen=True, eq=False)
class LocaleFormatHint:
    """Formatting hints for one OpenMed language code."""

    lang: str
    date_order: DateOrder
    number: NumberSeparators

    @property
    def decimal_separator(self) -> str:
        """Return the preferred decimal separator."""
        return self.number.decimal

    @property
    def thousands_separators(self) -> tuple[str, ...]:
        """Return accepted thousands/grouping separators."""
        return self.number.thousands

    def __eq__(self, other: object) -> bool:
        """Compare with another hint or a minimal mapping shape."""
        if isinstance(other, LocaleFormatHint):
            return (
                self.lang == other.lang
                and self.date_order == other.date_order
                and self.number == other.number
            )
        if isinstance(other, Mapping):
            return (
                other.get("lang") == self.lang
                and other.get("date_order") == self.date_order
                and other.get("decimal_separator") == self.decimal_separator
                and other.get("thousands_separators") == self.thousands_separators
            )
        return False

    def __getitem__(self, key: str) -> str | tuple[str, ...] | NumberSeparators:
        """Expose dictionary-style access for simple pattern builders."""
        if key == "lang":
            return self.lang
        if key == "date_order":
            return self.date_order
        if key == "number":
            return self.number
        if key == "decimal_separator":
            return self.decimal_separator
        if key == "thousands_separators":
            return self.thousands_separators
        raise KeyError(key)


@dataclass(frozen=True)
class LocalePIIFormat:
    """Declarative deterministic PII format for a region-qualified locale.

    Args:
        name: Stable format identifier used to resolve optional validators.
        entity_type: Source entity label emitted by the deterministic detector.
        pattern: Regular expression used to locate the value in clinical text.
        examples: Synthetic samples that must be accepted by ``pattern``.
        priority: Pattern precedence when deterministic matches overlap.
        base_score: Confidence assigned without a nearby context word.
        context_words: Locale-specific terms that raise match confidence.
        context_boost: Confidence added when context is present.
        requires_context: Whether semantic merging rejects a bare match without
            a nearby context word.
        safety_sweep_requires_context: Whether the safety sweep rejects a bare
            match without a nearby context word.
        validator: Optional validator key resolved by :mod:`openmed.core.pii_i18n`.
        flags: ``re`` flags used when compiling the expression.
    """

    name: str
    entity_type: str
    pattern: str
    examples: tuple[str, ...]
    priority: int = 10
    base_score: float = 0.5
    context_words: tuple[str, ...] = ()
    context_boost: float = 0.35
    requires_context: bool = False
    safety_sweep_requires_context: bool = False
    validator: str | None = None
    flags: int = re.IGNORECASE


WIRED_LOCALES: Final = frozenset(
    {
        "ar",
        "as",
        "bn",
        "de",
        "en",
        "es",
        "fr",
        "gu",
        "he",
        "hi",
        "id",
        "it",
        "ja",
        "kn",
        "ko",
        "ml",
        "mr",
        "nl",
        "or",
        "pa",
        "pt",
        "ro",
        "ru",
        "ta",
        "te",
        "th",
        "tr",
    }
)
BACKLOG_LOCALES: Final = frozenset(
    {
        "am",
        "bn",
        "cs",
        "da",
        "el",
        "fa",
        "ms",
        "no",
        "pl",
        "sv",
        "tl",
        "uk",
        "vi",
        "zh",
    }
)

LOCALE_DATE_ORDER: Final[Mapping[str, DateOrder]] = {
    # Wired PII languages.
    "en": "mdy",
    "en-gb": "dmy",
    "en-in": "dmy",
    "en-za": "dmy",
    "fr": "dmy",
    "de": "dmy",
    "it": "dmy",
    "es": "dmy",
    "nl": "dmy",
    "hi": "dmy",
    "te": "dmy",
    "pt": "dmy",
    "ar": "dmy",
    "as": "dmy",
    "bn": "dmy",
    "gu": "dmy",
    "kn": "dmy",
    "ml": "dmy",
    "ne": "dmy",
    "mr": "dmy",
    "or": "dmy",
    "pa": "dmy",
    "ta": "dmy",
    "ja": "ymd",
    "ko": "ymd",
    "tr": "dmy",
    # Backlog and national-ID-only locales.
    "af": "dmy",
    "am": "dmy",
    "bg": "dmy",
    "cs": "dmy",
    "da": "dmy",
    "el": "dmy",
    "fa": "ymd",
    "fi": "dmy",
    "ha": "dmy",
    "he": "dmy",
    "hr": "dmy",
    "hu": "ymd",
    "id": "dmy",
    "ig": "dmy",
    "ms": "dmy",
    "no": "dmy",
    "pl": "dmy",
    "ro": "dmy",
    "rw": "dmy",
    "ru": "dmy",
    "si": "dmy",
    "sk": "dmy",
    "sr": "dmy",
    "sw": "dmy",
    "sv": "ymd",
    "th": "dmy",
    "tl": "dmy",
    "ur": "dmy",
    "lv": "dmy",
    "et": "dmy",
    "uk": "dmy",
    "vi": "dmy",
    "yo": "dmy",
    "xh": "dmy",
    "zh": "ymd",
    "zu": "dmy",
}

_DOT_DECIMAL_COMMA_GROUPS: Final = NumberSeparators(".", (",",))
_COMMA_DECIMAL_DOT_GROUPS: Final = NumberSeparators(",", (".",))
_COMMA_DECIMAL_SPACE_GROUPS: Final = NumberSeparators(
    ",",
    _SPACE_GROUP_SEPARATORS,
)
_ARABIC_NUMBER_SEPARATORS: Final = NumberSeparators(
    _ARABIC_DECIMAL_SEPARATOR,
    (_ARABIC_GROUP_SEPARATOR, ",", *_SPACE_GROUP_SEPARATORS),
    decimal_alternates=(".",),
)

LOCALE_NUMBER_SEP: Final[Mapping[str, NumberSeparators]] = {
    # Wired PII languages.
    "en": _DOT_DECIMAL_COMMA_GROUPS,
    "fr": _COMMA_DECIMAL_SPACE_GROUPS,
    "de": _COMMA_DECIMAL_DOT_GROUPS,
    "it": _COMMA_DECIMAL_DOT_GROUPS,
    "es": _COMMA_DECIMAL_DOT_GROUPS,
    "nl": _COMMA_DECIMAL_DOT_GROUPS,
    "hi": _DOT_DECIMAL_COMMA_GROUPS,
    "te": _DOT_DECIMAL_COMMA_GROUPS,
    "pt": _COMMA_DECIMAL_DOT_GROUPS,
    "ar": _ARABIC_NUMBER_SEPARATORS,
    "as": _DOT_DECIMAL_COMMA_GROUPS,
    "bn": _DOT_DECIMAL_COMMA_GROUPS,
    "gu": _DOT_DECIMAL_COMMA_GROUPS,
    "kn": _DOT_DECIMAL_COMMA_GROUPS,
    "ml": _DOT_DECIMAL_COMMA_GROUPS,
    "mr": _DOT_DECIMAL_COMMA_GROUPS,
    "ne": _DOT_DECIMAL_COMMA_GROUPS,
    "or": _DOT_DECIMAL_COMMA_GROUPS,
    "pa": _DOT_DECIMAL_COMMA_GROUPS,
    "ta": _DOT_DECIMAL_COMMA_GROUPS,
    "ja": _DOT_DECIMAL_COMMA_GROUPS,
    "ko": _DOT_DECIMAL_COMMA_GROUPS,
    "tr": _COMMA_DECIMAL_DOT_GROUPS,
    # Backlog and national-ID-only locales.
    "af": _COMMA_DECIMAL_SPACE_GROUPS,
    "am": _DOT_DECIMAL_COMMA_GROUPS,
    "bg": _COMMA_DECIMAL_SPACE_GROUPS,
    "cs": _COMMA_DECIMAL_SPACE_GROUPS,
    "da": _COMMA_DECIMAL_DOT_GROUPS,
    "el": _COMMA_DECIMAL_DOT_GROUPS,
    "fa": _ARABIC_NUMBER_SEPARATORS,
    "fi": _COMMA_DECIMAL_SPACE_GROUPS,
    "ha": _DOT_DECIMAL_COMMA_GROUPS,
    "he": _DOT_DECIMAL_COMMA_GROUPS,
    "hr": _COMMA_DECIMAL_DOT_GROUPS,
    "hu": _COMMA_DECIMAL_SPACE_GROUPS,
    "id": _COMMA_DECIMAL_DOT_GROUPS,
    "ig": _DOT_DECIMAL_COMMA_GROUPS,
    "ms": _DOT_DECIMAL_COMMA_GROUPS,
    "no": _COMMA_DECIMAL_SPACE_GROUPS,
    "pl": _COMMA_DECIMAL_SPACE_GROUPS,
    "ro": _COMMA_DECIMAL_DOT_GROUPS,
    "rw": _DOT_DECIMAL_COMMA_GROUPS,
    "ru": _COMMA_DECIMAL_SPACE_GROUPS,
    "si": _DOT_DECIMAL_COMMA_GROUPS,
    "sk": _COMMA_DECIMAL_SPACE_GROUPS,
    "sr": _COMMA_DECIMAL_DOT_GROUPS,
    "sw": _DOT_DECIMAL_COMMA_GROUPS,
    "sv": _COMMA_DECIMAL_SPACE_GROUPS,
    "th": _DOT_DECIMAL_COMMA_GROUPS,
    "tl": _DOT_DECIMAL_COMMA_GROUPS,
    "ur": _ARABIC_NUMBER_SEPARATORS,
    "lv": _COMMA_DECIMAL_SPACE_GROUPS,
    "et": _COMMA_DECIMAL_SPACE_GROUPS,
    "uk": _COMMA_DECIMAL_SPACE_GROUPS,
    "vi": _COMMA_DECIMAL_DOT_GROUPS,
    "yo": _DOT_DECIMAL_COMMA_GROUPS,
    "xh": _DOT_DECIMAL_COMMA_GROUPS,
    "zh": _DOT_DECIMAL_COMMA_GROUPS,
    "zu": _DOT_DECIMAL_COMMA_GROUPS,
}


_ARABIC_CLINICAL_NAME_FORMAT = LocalePIIFormat(
    name="labeled_arabic_clinical_name",
    entity_type="person",
    pattern=(
        r"(?<=اسم المريض: )[\u0621-\u064AÀ-ÖØ-öø-ÿA-Za-z]+"
        r"(?:[ -][\u0621-\u064AÀ-ÖØ-öø-ÿA-Za-z]+){1,3}"
        r"(?=\s+(?:اسم المريض|العنوان|الرقم القومي|رقم البطاقة الوطنية|الهاتف|التاريخ)|$)"
    ),
    examples=("اسم المريض: أحمد علي", "اسم المريض: Ahmed Hassan"),
    priority=13,
    base_score=0.99,
)
_ARABIC_CLINICAL_ADDRESS_FORMAT = LocalePIIFormat(
    name="labeled_arabic_clinical_address",
    entity_type="street_address",
    pattern=(
        r"(?<=العنوان: )[\u0600-\u06FF\d ,.،-]{3,80}?"
        r"(?=\s+(?:الرقم القومي|رقم البطاقة الوطنية|الهاتف|التاريخ)|$)"
    ),
    examples=(
        "العنوان: ١٢ شارع النيل، القاهرة",
        "العنوان: ١٥ زنقة الأطلس، الدار البيضاء",
    ),
    priority=12,
    base_score=0.99,
)
_ARABIC_GREGORIAN_DATE_FORMAT = LocalePIIFormat(
    name="arabic_gregorian_date",
    entity_type="date",
    pattern=r"(?<!\d)\d{1,2}[/-]\d{1,2}[/-]\d{4}\s*(?:م|ميلادي)?(?!\d)",
    examples=("15/03/2026 م", "١٥/٠٣/٢٠٢٦ م"),
    priority=10,
    base_score=0.65,
    context_words=("التاريخ الميلادي", "تاريخ الميلاد", "ميلادي"),
    context_boost=0.3,
)
_ARABIC_HIJRI_DATE_FORMAT = LocalePIIFormat(
    name="arabic_hijri_date",
    entity_type="date",
    pattern=r"(?<!\d)\d{1,2}[/-]\d{1,2}[/-]\d{4}\s*(?:هـ|هجر[يى]ة?)(?!\d)",
    examples=("15/09/1447 هـ", "١٥/٠٩/١٤٤٧ هـ"),
    priority=10,
    base_score=0.75,
    context_words=("التاريخ الهجري", "هجري", "هجرية"),
    context_boost=0.2,
)


# Region-qualified Arabic formats stay in data, separate from detector-engine
# code. ``pii_i18n`` converts these records to ``PIIPattern`` overlays.
LOCALE_PII_FORMATS: Final[Mapping[str, tuple[LocalePIIFormat, ...]]] = {
    "ar_eg": (
        _ARABIC_CLINICAL_NAME_FORMAT,
        _ARABIC_CLINICAL_ADDRESS_FORMAT,
        _ARABIC_GREGORIAN_DATE_FORMAT,
        _ARABIC_HIJRI_DATE_FORMAT,
        LocalePIIFormat(
            name="egyptian_national_id",
            entity_type="national_id",
            pattern=r"(?<!\d)[23٢٣۲۳]\d{13}(?!\d)",
            examples=("29801011234567", "٢٩٨٠١٠١١٢٣٤٥٦٧"),
            priority=15,
            base_score=0.8,
            context_words=(
                "الرقم القومي",
                "رقم قومي",
                "بطاقة الرقم القومي",
                "national id",
                "national id number",
                "egyptian id",
                "رقم الهوية",
            ),
            context_boost=0.15,
            validator="egyptian_national_id",
        ),
        LocalePIIFormat(
            name="egyptian_phone",
            entity_type="phone_number",
            pattern=(
                r"(?<![A-Za-z0-9])(?:\+|00)20[\s.-]?"
                r"(?:1[0125](?:[\s.-]?\d){8}|[2-9](?:[\s.-]?\d){7,8})"
                r"(?![A-Za-z0-9])"
            ),
            examples=("+20 10 1234 5678", "0020 10 1234 5678"),
            priority=12,
            base_score=0.65,
            context_words=("هاتف", "تليفون", "موبايل", "رقم الهاتف"),
            context_boost=0.3,
        ),
    ),
    "ar_ma": (
        _ARABIC_CLINICAL_NAME_FORMAT,
        _ARABIC_CLINICAL_ADDRESS_FORMAT,
        _ARABIC_GREGORIAN_DATE_FORMAT,
        _ARABIC_HIJRI_DATE_FORMAT,
        LocalePIIFormat(
            name="moroccan_cin",
            entity_type="national_id",
            pattern=r"(?<![A-Za-z0-9])[A-Z]{1,2}\d{5,7}(?![A-Za-z0-9])",
            examples=("AB123456", "B123456"),
            priority=14,
            base_score=0.5,
            context_words=(
                "cin number",
                "رقم البطاقة الوطنية",
                "البطاقة الوطنية",
                "cin",
                "carte nationale",
                "carte d'identité nationale",
                "carte d identite nationale",
                "بطاقة التعريف الوطنية",
                "بطاقة وطنية",
                "بيطاقة التعريف الوطنية",
                "bitaqa",
                "bitaqa watania",
            ),
            context_boost=0.45,
            requires_context=True,
            safety_sweep_requires_context=True,
            validator="moroccan_cin",
        ),
        LocalePIIFormat(
            name="moroccan_phone",
            entity_type="phone_number",
            pattern=(
                r"(?<![A-Za-z0-9])(?:\+|00)212[\s.-]?[5-7]"
                r"(?:[\s.-]?\d){8}(?![A-Za-z0-9])"
            ),
            examples=("+212 6 12 34 56 78", "00212 6 12 34 56 78"),
            priority=12,
            base_score=0.65,
            context_words=("هاتف", "الهاتف", "تيليفون", "رقم الهاتف"),
            context_boost=0.3,
        ),
    ),
}


def date_order_for_locale(locale: str | None) -> DateOrder | None:
    """Return the shared numeric-date order for a language or regional locale.

    Args:
        locale: Language or regional locale with a dash or underscore separator.

    Returns:
        The registered order, or ``None`` for an unknown locale.
    """
    normalized = str(locale or "").strip().lower().replace("_", "-")
    code = normalized if normalized in LOCALE_DATE_ORDER else _normalize_lang(locale)
    if code == "fil":
        code = "tl"
    return LOCALE_DATE_ORDER.get(code) if code else None


def parse_date(text: str, lang: str | None = None) -> ParsedDate:
    """Parse a numeric Gregorian date using locale day/month order.

    Args:
        text: Date text such as ``"03.04.2026"`` or ``"03/04/2026"``.
        lang: Optional OpenMed language code. When omitted or unknown, the
            parser returns ``ambiguous=True`` for cross-locale date traps rather
            than silently choosing a day/month order.

    Only Unicode decimal digits (ASCII, Arabic-Indic, fullwidth and so on) count
    as digits; superscripts, circled numbers and fractions do not.

    Returns:
        A :class:`ParsedDate` containing a normalized ``(year, month, day)``
        tuple when there is a single safe interpretation.
    """
    value = _normalize_digits(text).strip()
    cjk_match = _CJK_DATE_RE.match(value)
    if cjk_match:
        candidate = _date_candidate(
            (cjk_match.group("year"), cjk_match.group("month"), cjk_match.group("day")),
            "ymd",
        )
        if candidate is None:
            return ParsedDate(None, None, None, reason="invalid_date")
        return _parsed_date_from_candidate(candidate, (candidate,))

    match = _DATE_RE.match(value)
    if match is None:
        return ParsedDate(None, None, None, reason="unrecognized_date")

    parts = (match.group("a"), match.group("b"), match.group("c"))
    if len(parts[0]) == 4:
        candidate = _date_candidate(parts, "ymd")
        if candidate is None:
            return ParsedDate(None, None, None, reason="invalid_date")
        return _parsed_date_from_candidate(candidate, (candidate,))

    locale_order = date_order_for_locale(lang)
    if locale_order is not None:
        candidate = _date_candidate(parts, locale_order)
        candidates = _valid_date_candidates(parts)
        if candidate is not None:
            return _parsed_date_from_candidate(candidate, candidates or (candidate,))
        return ParsedDate(
            None,
            None,
            None,
            ambiguous=bool(candidates),
            order=locale_order,
            candidates=candidates,
            reason="locale_order_invalid" if candidates else "invalid_date",
        )

    candidates = _valid_date_candidates(parts)
    if not candidates:
        return ParsedDate(None, None, None, reason="invalid_date")

    unique_values = _unique_date_values(candidates)
    if len(unique_values) == 1:
        return _parsed_date_from_candidate(candidates[0], candidates)
    return ParsedDate(
        None,
        None,
        None,
        ambiguous=True,
        candidates=candidates,
        reason="ambiguous_date",
    )


def normalize_number(text: str, lang: str | None = None) -> NormalizedNumber:
    """Normalize a locale-formatted number to a canonical numeric string.

    Args:
        text: Numeric text with optional sign, decimal separator, and grouping
            separators.
        lang: Optional OpenMed language code. Known locales use their separator
            table. Unknown or omitted locales use conservative inference and
            flag genuinely ambiguous cases instead of guessing.

    Only Unicode decimal digits (ASCII, Arabic-Indic, fullwidth and so on) count
    as digits; superscripts, circled numbers and fractions do not.

    Returns:
        A :class:`NormalizedNumber` whose ``value`` uses ASCII digits and ``.``
        as the decimal separator when a single interpretation is safe.
    """
    raw = _normalize_digits(text).strip()
    if not raw:
        return NormalizedNumber(None, reason="empty")

    sign = ""
    if raw[0] in "+-":
        if raw[0] == "-":
            sign = "-"
        raw = raw[1:].strip()

    if not raw:
        return NormalizedNumber(None, reason="empty")

    lang_code = _normalize_lang(lang)
    separators = LOCALE_NUMBER_SEP.get(lang_code) if lang_code else None
    if separators is not None:
        return _normalize_number_with_locale(raw, sign, separators)
    return _normalize_number_without_locale(raw, sign)


def format_hint(lang: str) -> LocaleFormatHint:
    """Return date order and number separators for an OpenMed language code.

    Args:
        lang: OpenMed ISO 639-1 language code.

    Returns:
        Locale formatting hints for language-pack pattern builders.

    Raises:
        ValueError: If the language has no registered locale-format hint.
    """
    lang_code = _normalize_lang(lang)
    if not lang_code:
        raise ValueError("lang must be a non-empty OpenMed language code")
    try:
        date_order = LOCALE_DATE_ORDER[lang_code]
        number = LOCALE_NUMBER_SEP[lang_code]
    except KeyError as exc:
        raise ValueError(f"unsupported locale format language: {lang!r}") from exc
    return LocaleFormatHint(lang=lang_code, date_order=date_order, number=number)


def _normalize_lang(lang: str | None) -> str | None:
    if lang is None:
        return None
    normalized = str(lang).strip().lower().replace("_", "-")
    if not normalized:
        return None
    return normalized.split("-", 1)[0]


def _normalize_digits(text: str) -> str:
    normalized = []
    for char in text:
        try:
            normalized.append(str(unicodedata.decimal(char)))
        except (TypeError, ValueError):
            normalized.append(char)
    return "".join(normalized)


def _date_candidate(
    parts: tuple[str, str, str], order: DateOrder
) -> DateCandidate | None:
    values = tuple(int(part) for part in parts)
    if order == "mdy":
        month, day, year = values
        year_width = len(parts[2])
    elif order == "dmy":
        day, month, year = values
        year_width = len(parts[2])
    elif order == "ymd":
        year, month, day = values
        year_width = len(parts[0])
    else:
        return None

    year = _expand_year(year, year_width)
    try:
        date(year, month, day)
    except ValueError:
        return None
    return DateCandidate(year=year, month=month, day=day, order=order)


def _expand_year(year: int, width: int) -> int:
    if width <= 2:
        return 2000 + year if year < 50 else 1900 + year
    return year


def _valid_date_candidates(parts: tuple[str, str, str]) -> tuple[DateCandidate, ...]:
    candidates = []
    seen: set[tuple[int, int, int, DateOrder]] = set()
    for order in ("mdy", "dmy", "ymd"):
        candidate = _date_candidate(parts, order)
        if candidate is None:
            continue
        key = (*candidate.normalized, candidate.order)
        if key not in seen:
            candidates.append(candidate)
            seen.add(key)
    return tuple(candidates)


def _unique_date_values(
    candidates: tuple[DateCandidate, ...],
) -> tuple[tuple[int, int, int], ...]:
    values: list[tuple[int, int, int]] = []
    for candidate in candidates:
        if candidate.normalized not in values:
            values.append(candidate.normalized)
    return tuple(values)


def _parsed_date_from_candidate(
    candidate: DateCandidate,
    candidates: tuple[DateCandidate, ...],
) -> ParsedDate:
    return ParsedDate(
        candidate.year,
        candidate.month,
        candidate.day,
        order=candidate.order,
        candidates=candidates,
    )


def _normalize_number_with_locale(
    value: str,
    sign: str,
    separators: NumberSeparators,
) -> NormalizedNumber:
    decimal_positions = _separator_positions(value, separators.decimal_separators)
    if len(decimal_positions) > 1:
        return NormalizedNumber(None, ambiguous=True, reason="multiple_decimals")

    decimal_separator = None
    fraction = None
    integer = value
    if decimal_positions:
        position, decimal_separator = decimal_positions[0]
        integer = value[:position]
        fraction = value[position + len(decimal_separator) :]

    integer_clean = _remove_separators(integer, separators.thousands)
    if not integer_clean or not integer_clean.isdecimal():
        return _invalid_or_ambiguous_number(integer_clean)
    if fraction is not None and (not fraction or not fraction.isdecimal()):
        return _invalid_or_ambiguous_number(fraction)

    return NormalizedNumber(
        _canonical_number(sign, integer_clean, fraction),
        decimal_separator=decimal_separator,
        thousands_separators=separators.thousands,
    )


def _normalize_number_without_locale(value: str, sign: str) -> NormalizedNumber:
    if value.isdecimal():
        return NormalizedNumber(_canonical_number(sign, value, None))

    non_space_positions = _separator_positions(
        value,
        (".", ",", _ARABIC_DECIMAL_SEPARATOR),
    )
    if not non_space_positions:
        return _normalize_space_grouped_number(value, sign)

    separator_types = {separator for _, separator in non_space_positions}
    if len(separator_types) > 1:
        decimal_position, decimal_separator = max(
            non_space_positions, key=lambda item: item[0]
        )
        integer = value[:decimal_position]
        fraction = value[decimal_position + len(decimal_separator) :]
        grouping = tuple(
            separator
            for separator in _ALL_NUMBER_SEPARATOR_CHARS
            if separator != decimal_separator
        )
        integer_clean = _remove_separators(integer, grouping)
        if (
            not integer_clean
            or not integer_clean.isdecimal()
            or not fraction.isdecimal()
        ):
            return NormalizedNumber(None, reason="invalid_number")
        return NormalizedNumber(
            _canonical_number(sign, integer_clean, fraction),
            decimal_separator=decimal_separator,
            thousands_separators=grouping,
        )

    separator = next(iter(separator_types))
    positions = [position for position, _ in non_space_positions]
    if len(positions) > 1:
        if _has_valid_grouping(value, separator):
            clean = value.replace(separator, "")
            return NormalizedNumber(
                _canonical_number(sign, clean, None),
                thousands_separators=(separator,),
            )
        return NormalizedNumber(None, ambiguous=True, reason="ambiguous_number")

    position = positions[0]
    digits_before = _clean_valid_space_grouping(value[:position])
    digits_after = value[position + len(separator) :]
    if digits_before is None or not digits_after.isdecimal():
        return NormalizedNumber(None, reason="invalid_number")
    if len(digits_after) == 3 and 1 <= len(digits_before) <= 3:
        return NormalizedNumber(None, ambiguous=True, reason="ambiguous_number")
    return NormalizedNumber(
        _canonical_number(sign, digits_before, digits_after),
        decimal_separator=separator,
    )


def _normalize_space_grouped_number(value: str, sign: str) -> NormalizedNumber:
    for separator in _SPACE_GROUP_SEPARATORS:
        if separator in value:
            if not _has_valid_grouping(value, separator):
                return NormalizedNumber(None, ambiguous=True, reason="ambiguous_number")
            clean = value.replace(separator, "")
            if not clean.isdecimal():
                return NormalizedNumber(None, reason="invalid_number")
            return NormalizedNumber(
                _canonical_number(sign, clean, None),
                thousands_separators=(separator,),
            )
    return NormalizedNumber(None, reason="invalid_number")


def _clean_valid_space_grouping(value: str) -> str | None:
    if value.isdecimal():
        return value
    for separator in _SPACE_GROUP_SEPARATORS:
        if separator in value:
            if not _has_valid_grouping(value, separator):
                return None
            return value.replace(separator, "")
    return None


def _separator_positions(
    value: str,
    separators: tuple[str, ...],
) -> list[tuple[int, str]]:
    positions: list[tuple[int, str]] = []
    for separator in separators:
        start = 0
        while True:
            position = value.find(separator, start)
            if position == -1:
                break
            positions.append((position, separator))
            start = position + len(separator)
    return sorted(positions)


def _remove_separators(value: str, separators: tuple[str, ...]) -> str:
    cleaned = value
    for separator in separators:
        cleaned = cleaned.replace(separator, "")
    return cleaned


def _invalid_or_ambiguous_number(part: str) -> NormalizedNumber:
    if any(separator in part for separator in _ALL_NUMBER_SEPARATOR_CHARS):
        return NormalizedNumber(None, ambiguous=True, reason="unexpected_separator")
    return NormalizedNumber(None, reason="invalid_number")


def _has_valid_grouping(value: str, separator: str) -> bool:
    groups = value.split(separator)
    return (
        len(groups) > 1
        and all(group.isdecimal() for group in groups)
        and 1 <= len(groups[0]) <= 3
        and all(len(group) == 3 for group in groups[1:])
    )


def _canonical_number(sign: str, integer: str, fraction: str | None) -> str:
    canonical_integer = integer.lstrip("0") or "0"
    if fraction is None:
        return f"{sign}{canonical_integer}"
    return f"{sign}{canonical_integer}.{fraction}"


def _ordered_unique(values: tuple[str, ...]) -> tuple[str, ...]:
    unique: list[str] = []
    for value in values:
        if value and value not in unique:
            unique.append(value)
    return tuple(unique)


__all__ = [
    "BACKLOG_LOCALES",
    "LOCALE_DATE_ORDER",
    "LOCALE_NUMBER_SEP",
    "LOCALE_PII_FORMATS",
    "WIRED_LOCALES",
    "DateCandidate",
    "LocaleFormatHint",
    "LocalePIIFormat",
    "NormalizedNumber",
    "NumberSeparators",
    "ParsedDate",
    "format_hint",
    "normalize_number",
    "parse_date",
]
