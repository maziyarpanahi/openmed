"""Deterministic parsing of public trial eligibility criteria."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

from openmed.clinical.journey_contracts import canonical_digest, derived_opaque_id

from .contracts import TrialContractError, TrialStudyRecord

TRIAL_CRITERIA_SCHEMA_VERSION: Final = "1.1.0"
TRIAL_CRITERIA_COMPATIBILITY_POLICY: Final = "same_major"
TRIAL_CRITERIA_PARSER_VERSION: Final = "openmed.trial-criteria/1.1.0"

_CONTROLLED_RE = re.compile(r"^[a-z][a-z0-9_.:/-]{0,127}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_OPAQUE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}_[A-Za-z0-9_-]{16,128}$")
_NCT_ID_RE = re.compile(r"^NCT[0-9]{8}$")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|[0-9]+[.)])\s*")
_CONCEPT_RE = re.compile(
    r"^(?P<kind>condition|medication|procedure|observation)\s*:\s*"
    r"(?P<concept>[^;]+?)\s*(?:;\s*within\s+(?P<days>[0-9]+)\s+days?)?$",
    re.IGNORECASE,
)
_COMPARISON_RE = re.compile(
    r"^(?P<concept>[A-Za-z][A-Za-z0-9 _./-]{0,127}?)\s*"
    r"(?P<operator>>=|<=|!=|=|>|<)\s*"
    r"(?P<value>-?[0-9]+(?:\.[0-9]+)?)"
    r"(?:\s+(?P<unit>[A-Za-z%][A-Za-z0-9%_./-]{0,31}))?"
    r"(?:\s+within\s+(?P<days>[0-9]+)\s+days?)?$",
    re.IGNORECASE,
)
_AGE_OLDER_RE = re.compile(
    r"^age\s+(?P<value>[0-9]+(?:\.[0-9]+)?)\s*"
    r"(?P<unit>years?|months?)?\s+(?:or\s+)?older$",
    re.IGNORECASE,
)
_AGE_YOUNGER_RE = re.compile(
    r"^age\s+(?P<value>[0-9]+(?:\.[0-9]+)?)\s*"
    r"(?P<unit>years?|months?)?\s+(?:or\s+)?younger$",
    re.IGNORECASE,
)

_DAYS_PER_PERIOD: Final = {"day": 1, "week": 7, "month": 30, "year": 365}
_DURATION = r"(?P<amount>[0-9]{1,5})\s+(?P<period>day|week|month|year)s?"
_ANCHOR = (
    r"(?:the\s+)?(?:(?:study\s+)?(?:enroll?ment|entry|randomi[sz]ation|screening"
    r"|baseline|registration)|(?:first\s+dose|start)(?:\s+of\s+(?:the\s+)?"
    r"(?:study|trial)(?:\s+(?:drug|treatment|medication|intervention))?)?)"
)
_WINDOW = (
    r"(?P<window>(?:within(?:\s+the)?(?:\s+(?:last|past|previous|prior))?"
    r"|(?:in|during)\s+the\s+(?:last|past|previous|prior))\s+"
    + _DURATION
    + r"(?:\s+(?:of|before|prior\s+to)\s+"
    + _ANCHOR
    + r")?)"
)
_WORD_OPERATORS: Final = {
    "≤": "<=",
    "≥": ">=",
    "less than or equal to": "<=",
    "no more than": "<=",
    "not more than": "<=",
    "at most": "<=",
    "greater than or equal to": ">=",
    "no less than": ">=",
    "not less than": ">=",
    "at least": ">=",
    "less than": "<",
    "greater than": ">",
    "more than": ">",
}
_LAB_RE = re.compile(
    r"(?P<concept>[A-Za-z][A-Za-z0-9 -]{0,63}?)"
    r"(?:\s*\((?-i:[A-Z][A-Z0-9]{1,6}|eGFR|Hb|Hgb|HbA1c|CrCl)\))?"
    r"\s*(?:\b(?:of|is|must\s+be)\s+)?"
    r"(?P<operator><=|>=|<|>|"
    + "|".join(_WORD_OPERATORS).replace(" ", r"\s+")
    + r")\s*"
    r"(?P<value>[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)\s*"
    r"(?P<unit>[^\s0-9](?:.{0,62}?\S)?)(?:\s+" + _WINDOW + r")?",
    re.IGNORECASE,
)
_ULN_RE = re.compile(
    r"(?:the\s+)?(?:institutional\s+)?"
    r"(?:uln|upper\s+limits?\s+of\s+normal(?:\s+\(uln\))?)"
)
_COUNT_RE = re.compile(r"10(?:\^|\*|e)?(9|12)/l")
_LAB_UNITS: Final = frozenset(
    "percent g/dl mg/dl ug/dl ng/dl g/l mg/l ug/l ng/l ng/ml pg/ml mmol/l umol/l "
    "nmol/l pmol/l mmol/mol meq/l iu/l u/l iu/ml miu/ml ml/min ml/min/1.73m2 "
    "cells/mm3 cells/ul".split()
)
_LAB_UNIT_ALIASES: Final = {"%": "percent", "/mm3": "cells/mm3", "/ul": "cells/ul"}
_THERAPY_KINDS: Final = {
    **dict.fromkeys(
        (
            "antibiotics",
            "anticoagulants",
            "chemotherapy",
            "corticosteroids",
            "hormonal therapy",
            "hormone therapy",
            "immunotherapy",
            "investigational agent",
            "investigational drug",
            "investigational product",
            "live vaccine",
            "systemic corticosteroids",
            "systemic therapy",
            "targeted therapy",
        ),
        "medication",
    ),
    **dict.fromkeys(
        (
            "blood transfusion",
            "major surgery",
            "radiation therapy",
            "radiotherapy",
            "stem cell transplant",
            "stem cell transplantation",
            "surgery",
        ),
        "procedure",
    ),
}
_THERAPY = (
    r"(?:(?P<named>(?:treatment|therapy)\s+with\s+)|receipt\s+of\s+|received\s+)?"
    r"(?:any\s+|an?\s+)?(?:prior\s+|previous\s+)?(?P<concept>[A-Za-z][A-Za-z0-9 -]{0,63}?)"
)
_THERAPY_RES = (
    (re.compile(_THERAPY + r"\s+" + _WINDOW, re.IGNORECASE), False),
    (
        re.compile(r"(?P<negation>no)\s+" + _THERAPY + r"\s+" + _WINDOW, re.IGNORECASE),
        True,
    ),
    (
        re.compile(
            r"(?P<negation>no\s+(?:prior|previous))\s+" + _THERAPY, re.IGNORECASE
        ),
        True,
    ),
    (
        re.compile(
            r"(?:washout(?:\s+period)?\s+of\s+)?"
            r"(?P<window>(?:at\s+least|a\s+minimum\s+of|≥|>=)\s*"
            + _DURATION
            + r"(?:\s+(?:have|has|must\s+have)\s+(?:elapsed|passed))?"
            r"\s+(?:since|from|after))\s+"
            r"(?:the\s+)?(?:(?:last|most\s+recent)\s+)?"
            r"(?:(?:completion|end|last\s+dose|dose)\s+of\s+)?" + _THERAPY,
            re.IGNORECASE,
        ),
        True,
    ),
)
_ABSENT_CONDITION_RE = re.compile(
    r"(?P<negation>no\s+(?:(?:known|prior|previous)\s+)*"
    r"(?:history|evidence|diagnosis)\s+of"
    r"|no\s+known|absence\s+of"
    r"|no(?=\s+(?:active|uncontrolled|symptomatic|clinically\s+significant)\s))\s+"
    r"(?:any\s+)?(?P<concept>[A-Za-z][A-Za-z0-9' -]{0,63}?)(?:\s+" + _WINDOW + r")?",
    re.IGNORECASE,
)
_SEX_RE = re.compile(
    r"(?:(?P<female>females?|women)|(?P<male>males?|men))"
    r"(?:\s+(?:participants?|patients?|subjects?|sex))?(?:\s+only)?",
    re.IGNORECASE,
)
_PREGNANCY_RE = re.compile(
    r"(?:(?P<negation>not)\s+)?(?:currently\s+)?(?P<concept>pregnant|pregnancy)"
    r"(?:\s+(?:women|females|patients|participants))?",
    re.IGNORECASE,
)
# A concept containing one of these is a compound or qualified statement that a
# single criterion cannot represent.
_CONCEPT_STOP_WORDS: Final = frozenset(
    "after and at before but by despite due during except following for from if in "
    "last no not of on or other past per requiring since than that to under unless "
    "until using when which while who with within without".split()
)


class TrialCriterionKind(str, Enum):
    """Eligibility section semantics."""

    INCLUSION = "inclusion"
    EXCLUSION = "exclusion"


class TrialCriterionOperator(str, Enum):
    """Supported deterministic criterion operators."""

    EXISTS = "exists"
    ABSENT = "absent"
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LTE = "lte"
    GT = "gt"
    GTE = "gte"


_OPERATOR_MAP = {
    "=": TrialCriterionOperator.EQ,
    "!=": TrialCriterionOperator.NE,
    "<": TrialCriterionOperator.LT,
    "<=": TrialCriterionOperator.LTE,
    ">": TrialCriterionOperator.GT,
    ">=": TrialCriterionOperator.GTE,
}


@dataclass(frozen=True, slots=True)
class TrialCriterionValue:
    """Typed public threshold extracted from one criterion."""

    value_type: str
    normalized_value: str
    unit: str | None = None

    def __post_init__(self) -> None:
        _controlled(self.value_type, "value_type")
        _bounded_text(self.normalized_value, "normalized_value", 256)
        if self.unit is not None:
            _controlled(self.unit.casefold(), "unit")
            object.__setattr__(self, "unit", self.unit.casefold())

    def to_dict(self) -> dict[str, str | None]:
        """Return the typed public threshold."""

        return {
            "normalized_value": self.normalized_value,
            "unit": self.unit,
            "value_type": self.value_type,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TrialCriterionValue":
        """Parse one strict threshold."""

        data = _mapping(value, "criterion value")
        _exact_keys(data, {"normalized_value", "unit", "value_type"}, "criterion value")
        return cls(
            value_type=_text(data["value_type"], "value_type"),
            normalized_value=_text(data["normalized_value"], "normalized_value"),
            unit=_optional_text(data["unit"], "unit"),
        )


@dataclass(frozen=True, slots=True)
class TrialCriterionWindow:
    """Public recency constraint relative to the named Journey snapshot."""

    within_days: int

    def __post_init__(self) -> None:
        if type(self.within_days) is not int or not 1 <= self.within_days <= 36_500:
            raise TrialContractError("within_days must be between 1 and 36500")

    def to_dict(self) -> dict[str, int]:
        """Return the recency window."""

        return {"within_days": self.within_days}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TrialCriterionWindow":
        """Parse one strict recency window."""

        data = _mapping(value, "criterion window")
        _exact_keys(data, {"within_days"}, "criterion window")
        return cls(within_days=_integer(data["within_days"], "within_days"))


@dataclass(frozen=True, slots=True)
class TrialCriterion:
    """One parsed or explicitly unsupported public criterion fragment."""

    criterion_id: str
    kind: TrialCriterionKind
    source_fragment: str
    concept_kind: str | None
    concept: str | None
    operator: TrialCriterionOperator | None
    value: TrialCriterionValue | None
    window: TrialCriterionWindow | None
    unsupported_reason: str | None
    part_offsets: tuple[tuple[str, int, int], ...] = ()

    def __post_init__(self) -> None:
        _opaque_id(self.criterion_id, "criterion_id")
        for name, start, end in self.part_offsets:
            _controlled(name, "part name")
            if not 0 <= _integer(start, "start") < _integer(end, "end"):
                raise TrialContractError("part offsets must be a non-empty range")
        object.__setattr__(self, "kind", _kind(self.kind))
        _bounded_text(self.source_fragment, "source_fragment", 16_384)
        if self.unsupported_reason is not None:
            _controlled(self.unsupported_reason, "unsupported_reason")
            if any(
                item is not None
                for item in (
                    self.concept_kind,
                    self.concept,
                    self.operator,
                    self.value,
                    self.window,
                    self.part_offsets or None,
                )
            ):
                raise TrialContractError(
                    "unsupported criterion cannot declare executable semantics"
                )
            return
        if self.concept_kind is None or self.concept is None or self.operator is None:
            raise TrialContractError(
                "supported criterion requires concept and operator"
            )
        _controlled(self.concept_kind, "concept_kind")
        _bounded_text(self.concept, "concept", 2048)
        operator = _operator(self.operator)
        valueless = operator in {
            TrialCriterionOperator.EXISTS,
            TrialCriterionOperator.ABSENT,
        }
        if valueless and self.value is not None:
            raise TrialContractError(
                f"{operator.value} criterion cannot declare a value"
            )
        if not valueless and self.value is None:
            raise TrialContractError("comparison criterion requires a value")
        if self.value is not None and not isinstance(self.value, TrialCriterionValue):
            raise TypeError("value must be TrialCriterionValue")
        if self.value is not None and self.value.value_type != "number":
            raise TrialContractError("comparison criterion value_type is unsupported")
        if self.window is not None and not isinstance(
            self.window, TrialCriterionWindow
        ):
            raise TypeError("window must be TrialCriterionWindow")
        object.__setattr__(self, "operator", operator)

    @property
    def supported(self) -> bool:
        """Return whether the fragment has deterministic executable semantics."""

        return self.unsupported_reason is None

    def to_dict(self) -> dict[str, Any]:
        """Return the complete public criterion.

        ``part_offsets`` maps each parsed part to its ``[start, end)`` range in the
        study's eligibility text. It is omitted when no offsets were recorded.
        """

        offsets = {name: [start, end] for name, start, end in self.part_offsets}
        return {
            **({"part_offsets": offsets} if offsets else {}),
            "concept": self.concept,
            "concept_kind": self.concept_kind,
            "criterion_id": self.criterion_id,
            "kind": self.kind.value,
            "operator": self.operator.value if self.operator else None,
            "source_fragment": self.source_fragment,
            "supported": self.supported,
            "unsupported_reason": self.unsupported_reason,
            "value": self.value.to_dict() if self.value else None,
            "window": self.window.to_dict() if self.window else None,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TrialCriterion":
        """Parse one strict criterion and verify derived state."""

        data = _mapping(value, "trial criterion")
        offsets = _mapping(data.get("part_offsets", {}), "part_offsets")
        if any(len(_sequence(item, "offsets")) != 2 for item in offsets.values()):
            raise TrialContractError("part offsets must be [start, end]")
        _exact_keys(
            {key: item for key, item in data.items() if key != "part_offsets"},
            {
                "concept",
                "concept_kind",
                "criterion_id",
                "kind",
                "operator",
                "source_fragment",
                "supported",
                "unsupported_reason",
                "value",
                "window",
            },
            "trial criterion",
        )
        result = cls(
            criterion_id=_text(data["criterion_id"], "criterion_id"),
            kind=_kind(data["kind"]),
            source_fragment=_text(data["source_fragment"], "source_fragment"),
            concept_kind=_optional_text(data["concept_kind"], "concept_kind"),
            concept=_optional_text(data["concept"], "concept"),
            operator=None if data["operator"] is None else _operator(data["operator"]),
            value=None
            if data["value"] is None
            else TrialCriterionValue.from_dict(_mapping(data["value"], "value")),
            window=None
            if data["window"] is None
            else TrialCriterionWindow.from_dict(_mapping(data["window"], "window")),
            unsupported_reason=_optional_text(
                data["unsupported_reason"], "unsupported_reason"
            ),
            part_offsets=tuple((name, *item) for name, item in offsets.items()),
        )
        if data["supported"] is not result.supported:
            raise TrialContractError("persisted criterion support state differs")
        return result


@dataclass(frozen=True, slots=True)
class ParsedTrialCriteria:
    """Version-bound criteria parsed from one public study version."""

    study_id: str
    study_version_id: str
    study_version_digest: str
    criteria: tuple[TrialCriterion, ...]
    parser_version: str = TRIAL_CRITERIA_PARSER_VERSION
    schema_version: str = TRIAL_CRITERIA_SCHEMA_VERSION
    compatibility_policy: str = TRIAL_CRITERIA_COMPATIBILITY_POLICY

    def __post_init__(self) -> None:
        _contract(self.schema_version, self.compatibility_policy)
        _opaque_id(self.study_version_id, "study_version_id")
        _digest(self.study_version_digest, "study_version_digest")
        if (
            not isinstance(self.study_id, str)
            or _NCT_ID_RE.fullmatch(self.study_id) is None
        ):
            raise TrialContractError("study_id must be an NCT identifier")
        _bounded_text(self.parser_version, "parser_version", 128)
        criteria = tuple(self.criteria)
        if any(not isinstance(item, TrialCriterion) for item in criteria):
            raise TypeError("criteria must contain TrialCriterion")
        if len({item.criterion_id for item in criteria}) != len(criteria):
            raise TrialContractError("criterion identifiers must be unique")
        object.__setattr__(self, "criteria", criteria)

    @property
    def unsupported_share(self) -> float:
        """Return the share of fragments without executable semantics."""

        if not self.criteria:
            return 0.0
        return sum(not item.supported for item in self.criteria) / len(self.criteria)

    @property
    def parse_digest(self) -> str:
        """Return the exact parser output digest."""

        return canonical_digest(self._payload())

    def _payload(self) -> dict[str, Any]:
        return {
            "compatibility_policy": self.compatibility_policy,
            "criteria": [item.to_dict() for item in self.criteria],
            "parser_version": self.parser_version,
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "study_version_digest": self.study_version_digest,
            "study_version_id": self.study_version_id,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return deterministic parsed criteria with source custody."""

        return {**self._payload(), "parse_digest": self.parse_digest}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ParsedTrialCriteria":
        """Parse and verify a strict criteria artifact."""

        data = _mapping(value, "parsed trial criteria")
        expected = {
            "compatibility_policy",
            "criteria",
            "parse_digest",
            "parser_version",
            "schema_version",
            "study_id",
            "study_version_digest",
            "study_version_id",
        }
        _exact_keys(data, expected, "parsed trial criteria")
        result = cls(
            study_id=_text(data["study_id"], "study_id"),
            study_version_id=_text(data["study_version_id"], "study_version_id"),
            study_version_digest=_text(
                data["study_version_digest"], "study_version_digest"
            ),
            criteria=tuple(
                TrialCriterion.from_dict(_mapping(item, "criterion"))
                for item in _sequence(data["criteria"], "criteria")
            ),
            parser_version=_text(data["parser_version"], "parser_version"),
            schema_version=_text(data["schema_version"], "schema_version"),
            compatibility_policy=_text(
                data["compatibility_policy"], "compatibility_policy"
            ),
        )
        if data["parse_digest"] != result.parse_digest:
            raise TrialContractError("parsed criteria digest differs")
        return result


def parse_trial_criteria(study: TrialStudyRecord) -> ParsedTrialCriteria:
    """Parse supported fragments and retain every unsupported fragment."""

    if not isinstance(study, TrialStudyRecord):
        raise TypeError("study must be TrialStudyRecord")
    fragments = _criterion_fragments(study.eligibility_text)
    criteria = tuple(
        _parse_fragment(
            kind, fragment, index, offset=offset, study_version_id=study.version_id
        )
        for index, (kind, fragment, offset) in enumerate(fragments)
    )
    if not criteria:
        criteria = (
            _unsupported(
                TrialCriterionKind.INCLUSION,
                "Eligibility criteria not supplied",
                0,
                "criteria_missing",
                study_version_id=study.version_id,
            ),
        )
    return ParsedTrialCriteria(
        study_id=study.study_id,
        study_version_id=study.version_id,
        study_version_digest=study.version_digest,
        criteria=criteria,
    )


def _criterion_fragments(text: str) -> tuple[tuple[TrialCriterionKind, str, int], ...]:
    section = TrialCriterionKind.INCLUSION
    output: list[tuple[TrialCriterionKind, str, int]] = []
    line_start = 0
    for raw_line in text.splitlines(keepends=True):
        unbulleted = _BULLET_RE.sub("", raw_line)
        line = unbulleted.strip()
        offset = line_start + len(raw_line) - len(unbulleted.lstrip())
        line_start += len(raw_line)
        if not line:
            continue
        lowered = line.casefold().rstrip(":")
        if lowered in {"inclusion", "inclusion criteria"}:
            section = TrialCriterionKind.INCLUSION
            continue
        if lowered in {"exclusion", "exclusion criteria"}:
            section = TrialCriterionKind.EXCLUSION
            continue
        output.append((section, line, offset))
    return tuple(output)


def _parse_fragment(
    kind: TrialCriterionKind,
    fragment: str,
    index: int,
    *,
    offset: int,
    study_version_id: str,
) -> TrialCriterion:
    text = fragment.rstrip(" .;")
    for parse in (
        _parse_labelled_concept,
        _parse_lab_threshold,
        _parse_comparison,
        _parse_age,
        _parse_therapy,
        _parse_absent_condition,
        _parse_sex_or_pregnancy,
    ):
        parsed = parse(text)
        if parsed is None:
            continue
        match, fields = parsed
        # "Exclusion: no prior chemotherapy" may mean either direction.
        if (
            fields["operator"] is TrialCriterionOperator.ABSENT
            and kind is TrialCriterionKind.EXCLUSION
        ):
            break
        return _criterion(
            kind,
            fragment,
            index,
            **fields,
            part_offsets=_part_offsets(match, offset),
            study_version_id=study_version_id,
        )
    return _unsupported(
        kind,
        fragment,
        index,
        "fragment_unsupported",
        study_version_id=study_version_id,
    )


_Parsed = tuple[re.Match[str], dict[str, Any]]


def _fields(
    concept_kind: str,
    concept: str,
    operator: TrialCriterionOperator,
    value: TrialCriterionValue | None = None,
    window: TrialCriterionWindow | None = None,
) -> dict[str, Any]:
    return {
        "concept_kind": concept_kind,
        "concept": concept,
        "operator": operator,
        "value": value,
        "window": window,
    }


def _parse_labelled_concept(text: str) -> _Parsed | None:
    match = _CONCEPT_RE.fullmatch(text)
    if match is None or not _valid_window(match):
        return None
    return match, _fields(
        match["kind"].casefold(),
        match["concept"].strip(),
        TrialCriterionOperator.EXISTS,
        window=_window(match),
    )


def _parse_lab_threshold(text: str) -> _Parsed | None:
    match = _LAB_RE.fullmatch(text)
    if match is None or not _simple_concept(match["concept"]):
        return None
    unit = _lab_unit(match["unit"])
    if unit is None or not _valid_window(match):
        return None
    operator = " ".join(match["operator"].casefold().split())
    return match, _fields(
        "observation",
        match["concept"].strip(),
        _OPERATOR_MAP[_WORD_OPERATORS.get(operator, operator)],
        TrialCriterionValue(
            value_type="number",
            normalized_value=_normalize_number(match["value"].replace(",", "")),
            unit=unit,
        ),
        _window(match),
    )


def _parse_comparison(text: str) -> _Parsed | None:
    match = _COMPARISON_RE.fullmatch(text)
    if match is None or not _valid_window(match):
        return None
    unit = match["unit"]
    if unit is not None:
        unit = _LAB_UNIT_ALIASES.get(unit, unit.casefold())
        if _CONTROLLED_RE.fullmatch(unit) is None:
            return None
    return match, _fields(
        "observation",
        match["concept"].strip(),
        _OPERATOR_MAP[match["operator"]],
        TrialCriterionValue(
            value_type="number",
            normalized_value=_normalize_number(match["value"]),
            unit=unit,
        ),
        _window(match),
    )


def _parse_age(text: str) -> _Parsed | None:
    for pattern, operator in (
        (_AGE_OLDER_RE, TrialCriterionOperator.GTE),
        (_AGE_YOUNGER_RE, TrialCriterionOperator.LTE),
    ):
        match = pattern.fullmatch(text)
        if match:
            return match, _fields(
                "observation",
                "age",
                operator,
                TrialCriterionValue(
                    value_type="number",
                    normalized_value=_normalize_number(match["value"]),
                    unit=(match["unit"] or "years").casefold(),
                ),
            )
    return None


def _parse_therapy(text: str) -> _Parsed | None:
    for pattern, absent in _THERAPY_RES:
        match = pattern.fullmatch(text)
        if match is None or not _valid_window(match):
            continue
        concept_kind = _therapy_kind(match["concept"])
        if (
            concept_kind is None
            and match["named"]
            and _simple_concept(match["concept"])
        ):
            concept_kind = "medication"
        if concept_kind is None:
            continue
        return match, _fields(
            concept_kind,
            match["concept"],
            TrialCriterionOperator.ABSENT if absent else TrialCriterionOperator.EXISTS,
            window=_window(match),
        )
    return None


def _parse_absent_condition(text: str) -> _Parsed | None:
    match = _ABSENT_CONDITION_RE.fullmatch(text)
    if (
        match is None
        or not _simple_concept(match["concept"])
        or not _valid_window(match)
    ):
        return None
    return match, _fields(
        _therapy_kind(match["concept"]) or "condition",
        match["concept"],
        TrialCriterionOperator.ABSENT,
        window=_window(match),
    )


def _parse_sex_or_pregnancy(text: str) -> _Parsed | None:
    match = _SEX_RE.fullmatch(text)
    if match:
        concept = "female sex" if match["female"] else "male sex"
        return match, _fields("observation", concept, TrialCriterionOperator.EXISTS)
    match = _PREGNANCY_RE.fullmatch(text)
    if match is None:
        return None
    return match, _fields(
        "condition",
        "pregnancy",
        TrialCriterionOperator.ABSENT
        if match["negation"]
        else TrialCriterionOperator.EXISTS,
    )


def _simple_concept(concept: str) -> bool:
    words = concept.casefold().split()
    return len(words) <= 6 and _CONCEPT_STOP_WORDS.isdisjoint(words)


def _therapy_kind(concept: str) -> str | None:
    name = " ".join(concept.casefold().split())
    return _THERAPY_KINDS.get(name) or _THERAPY_KINDS.get(name.removesuffix("s"))


def _lab_unit(text: str) -> str | None:
    """Return the canonical lab unit, or ``None`` when it is not recognized."""

    unit = text.casefold().replace("μ", "u").replace("²", "2").replace("³", "3")
    unit = unit.replace("⁹", "^9").replace("¹2", "^12")
    unscaled = re.sub(r"^(?:times|x|×)\s*", "", unit)
    if _ULN_RE.fullmatch(unscaled):
        return "uln"
    count = _COUNT_RE.fullmatch(unscaled.replace(" ", ""))
    if count:
        return f"x10e{count[1]}/l"
    unit = unit.replace(" ", "")
    unit = _LAB_UNIT_ALIASES.get(unit, unit)
    return unit if unit in _LAB_UNITS else None


def _part_offsets(
    match: re.Match[str], offset: int
) -> tuple[tuple[str, int, int], ...]:
    names = {"days": "window", "female": "concept", "male": "concept"}
    parts = (
        (names.get(name, name), offset + match.start(name), offset + match.end(name))
        for name in match.re.groupindex
        if name not in {"amount", "kind", "named", "period"} and match[name]
    )
    return tuple(sorted(parts, key=lambda item: item[1]))


def _criterion(
    kind: TrialCriterionKind,
    fragment: str,
    index: int,
    *,
    concept_kind: str,
    concept: str,
    operator: TrialCriterionOperator,
    value: TrialCriterionValue | None,
    window: TrialCriterionWindow | None,
    part_offsets: tuple[tuple[str, int, int], ...],
    study_version_id: str,
) -> TrialCriterion:
    return TrialCriterion(
        criterion_id=derived_opaque_id(
            "trialcriterion", study_version_id, kind.value, index, fragment
        ),
        kind=kind,
        source_fragment=fragment,
        concept_kind=concept_kind,
        concept=concept,
        operator=operator,
        value=value,
        window=window,
        unsupported_reason=None,
        part_offsets=part_offsets,
    )


def _unsupported(
    kind: TrialCriterionKind,
    fragment: str,
    index: int,
    reason: str,
    *,
    study_version_id: str,
) -> TrialCriterion:
    return TrialCriterion(
        criterion_id=derived_opaque_id(
            "trialcriterion", study_version_id, kind.value, index, fragment
        ),
        kind=kind,
        source_fragment=fragment,
        concept_kind=None,
        concept=None,
        operator=None,
        value=None,
        window=None,
        unsupported_reason=reason,
    )


def _window_days(match: re.Match[str]) -> int | None:
    groups = match.groupdict()
    if groups.get("days"):
        return int(groups["days"])
    if groups.get("amount"):
        return int(groups["amount"]) * _DAYS_PER_PERIOD[groups["period"].casefold()]
    return None


def _valid_window(match: re.Match[str]) -> bool:
    days = _window_days(match)
    return days is None or 1 <= days <= 36_500


def _window(match: re.Match[str]) -> TrialCriterionWindow | None:
    days = _window_days(match)
    return None if days is None else TrialCriterionWindow(within_days=days)


def _normalize_number(value: str) -> str:
    return format(float(value), ".15g")


def _contract(schema_version: str, compatibility_policy: str) -> None:
    if compatibility_policy != TRIAL_CRITERIA_COMPATIBILITY_POLICY:
        raise TrialContractError("unsupported trial criteria compatibility policy")
    if not isinstance(schema_version, str) or not schema_version.startswith(
        f"{TRIAL_CRITERIA_SCHEMA_VERSION.split('.', 1)[0]}."
    ):
        raise TrialContractError("unsupported trial criteria schema version")


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TrialContractError(f"{name} must be an object")
    return value


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TrialContractError(f"{name} must be an array")
    return value


def _exact_keys(data: Mapping[str, Any], expected: set[str], name: str) -> None:
    if set(data) != expected:
        raise TrialContractError(f"{name} fields do not match the contract")


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TrialContractError(f"{name} must be non-empty text")
    return value


def _optional_text(value: Any, name: str) -> str | None:
    return None if value is None else _text(value, name)


def _bounded_text(value: Any, name: str, limit: int) -> str:
    text = _text(value, name)
    if len(text.encode("utf-8")) > limit:
        raise TrialContractError(f"{name} exceeds the byte limit")
    return text


def _integer(value: Any, name: str) -> int:
    if type(value) is not int:
        raise TrialContractError(f"{name} must be an integer")
    return value


def _controlled(value: Any, name: str) -> str:
    if not isinstance(value, str) or _CONTROLLED_RE.fullmatch(value) is None:
        raise TrialContractError(f"{name} must be controlled text")
    return value


def _opaque_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or _OPAQUE_ID_RE.fullmatch(value) is None:
        raise TrialContractError(f"{name} must be an opaque identifier")
    return value


def _digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or _DIGEST_RE.fullmatch(value) is None:
        raise TrialContractError(f"{name} must be a normalized SHA-256 digest")
    return value


def _kind(value: Any) -> TrialCriterionKind:
    try:
        return (
            value
            if isinstance(value, TrialCriterionKind)
            else TrialCriterionKind(value)
        )
    except (TypeError, ValueError):
        raise TrialContractError("criterion kind is unsupported") from None


def _operator(value: Any) -> TrialCriterionOperator:
    try:
        return (
            value
            if isinstance(value, TrialCriterionOperator)
            else TrialCriterionOperator(value)
        )
    except (TypeError, ValueError):
        raise TrialContractError("criterion operator is unsupported") from None
