"""Adapter between Amazon Comprehend Medical responses and OpenMed spans.

The adapter reads stored ``DetectEntitiesV2`` and ``DetectPHI`` response JSON and
renders OpenMed spans back in the same shape. It imports no cloud SDK and makes no
network call.

Offset ends are exclusive on both sides, but the units differ. Amazon documents code
points, but AWS's published DetectPHI tests show UTF-16 code units, where an emoji
takes two positions. OpenMed counts it as one. Passing the source text lets the adapter
convert and verify every offset.

Amazon's own category, type, traits and attribute links are kept in
``metadata["comprehend_medical"]``. Assertion status uses the
existing ``metadata["clinical_context"]`` shape. Anything without an exact OpenMed
equivalent is kept and flagged in ``metadata["conversion_notes"]``.

Results carry source text in memory, like the responses they come from. Error
messages name the failed field and its position only, never the text.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from enum import Enum
from itertools import accumulate
from typing import Any, Final, Literal

from openmed.clinical.context import (
    AFFIRMED,
    CERTAIN,
    FAMILY_EXPERIENCER,
    HISTORICAL,
    HYPOTHETICAL,
    NEGATED,
    PATIENT_EXPERIENCER,
    RECENT,
    UNCERTAIN,
    ClinicalAssertion,
)
from openmed.core.errors import InputError
from openmed.core.labels import normalize_label
from openmed.core.pii import PIIEntity
from openmed.interop._pii import make_entity

__all__ = ["ConversionNoteCode", "from_canonical", "to_canonical"]

Operation = Literal["DetectEntitiesV2", "DetectPHI"]

_SOURCE: Final = "comprehend_medical"
_PHI: Final = "PROTECTED_HEALTH_INFORMATION"
#: Version reported for spans that did not come from an Amazon model.
_NO_MODEL_VERSION: Final = "0.0.0"

# Keyed on category and type together, because a type name alone is ambiguous:
# ``normalize_label("AMOUNT")`` means money, but Amazon's AMOUNT is substance use.
_AMAZON_TO_OPENMED: Final[dict[tuple[str, str], str]] = {
    ("ANATOMY", "SYSTEM_ORGAN_SITE"): "BODY_SITE",
    ("ANATOMY", "DIRECTION"): "LATERALITY",
    ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "ALCOHOL_CONSUMPTION"): "SUBSTANCE",
    ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "ALLERGIES"): "ALLERGEN",
    ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "AMOUNT"): "USE_QUANTITY",
    ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "DURATION"): "DURATION",
    ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "FREQUENCY"): "FREQUENCY",
    ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "GENDER"): "GENDER",
    ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "RACE_ETHNICITY"): "ETHNICITY",
    ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "REC_DRUG_USE"): "SUBSTANCE",
    ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "TOBACCO_USE"): "SUBSTANCE",
    ("MEDICAL_CONDITION", "ACUITY"): "OTHER",
    ("MEDICAL_CONDITION", "DIRECTION"): "LATERALITY",
    ("MEDICAL_CONDITION", "DX_NAME"): "CONDITION",
    ("MEDICAL_CONDITION", "QUALITY"): "OTHER",
    ("MEDICAL_CONDITION", "SYSTEM_ORGAN_SITE"): "BODY_SITE",
    ("MEDICATION", "BRAND_NAME"): "MEDICATION",
    ("MEDICATION", "DOSAGE"): "DOSAGE",
    ("MEDICATION", "DURATION"): "DURATION",
    ("MEDICATION", "FORM"): "FORM",
    ("MEDICATION", "FREQUENCY"): "FREQUENCY",
    ("MEDICATION", "GENERIC_NAME"): "MEDICATION",
    # Not DOSAGE: how fast a drug runs must not be read as how much to give.
    ("MEDICATION", "RATE"): "OTHER",
    ("MEDICATION", "ROUTE_OR_MODE"): "ROUTE",
    ("MEDICATION", "STRENGTH"): "STRENGTH",
    (_PHI, "ADDRESS"): "LOCATION",
    (_PHI, "AGE"): "AGE",
    (_PHI, "DATE"): "DATE",
    (_PHI, "EMAIL"): "EMAIL",
    (_PHI, "ID"): "ID_NUM",
    (_PHI, "NAME"): "PERSON",
    (_PHI, "PHONE_OR_FAX"): "PHONE",
    (_PHI, "PROFESSION"): "OCCUPATION",
    (_PHI, "URL"): "URL",
    ("TEST_TREATMENT_PROCEDURE", "PROCEDURE_NAME"): "PROCEDURE",
    ("TEST_TREATMENT_PROCEDURE", "TEST_NAME"): "LAB_TEST",
    ("TEST_TREATMENT_PROCEDURE", "TEST_UNIT"): "UNIT",
    ("TEST_TREATMENT_PROCEDURE", "TEST_UNITS"): "UNIT",
    ("TEST_TREATMENT_PROCEDURE", "TEST_VALUE"): "LAB_VALUE",
    ("TEST_TREATMENT_PROCEDURE", "TREATMENT_NAME"): "PROCEDURE",
    ("TIME_EXPRESSION", "TIME_TO_DX_NAME"): "DATE",
    ("TIME_EXPRESSION", "TIME_TO_MEDICATION_NAME"): "DATE",
    ("TIME_EXPRESSION", "TIME_TO_PROCEDURE_NAME"): "DATE",
    ("TIME_EXPRESSION", "TIME_TO_TEST_NAME"): "DATE",
    ("TIME_EXPRESSION", "TIME_TO_TREATMENT_NAME"): "DATE",
}
_AMAZON_CATEGORIES: Final = frozenset(category for category, _ in _AMAZON_TO_OPENMED)

# Used for spans that did not come from Amazon. Labels missing here have no
# faithful Amazon equivalent.
_OPENMED_TO_AMAZON: Final[dict[str, tuple[str, str]]] = {
    "ACCOUNT_NUMBER": (_PHI, "ID"),
    "AGE": (_PHI, "AGE"),
    "ALLERGEN": ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "ALLERGIES"),
    "ANATOMY": ("ANATOMY", "SYSTEM_ORGAN_SITE"),
    "BODY_SITE": ("ANATOMY", "SYSTEM_ORGAN_SITE"),
    "BUILDING_NUMBER": (_PHI, "ADDRESS"),
    "CONDITION": ("MEDICAL_CONDITION", "DX_NAME"),
    "DATE": (_PHI, "DATE"),
    "DATE_OF_BIRTH": (_PHI, "DATE"),
    "DEVICE_IDENTIFIER": (_PHI, "ID"),
    "DISEASE": ("MEDICAL_CONDITION", "DX_NAME"),
    "DOSAGE": ("MEDICATION", "DOSAGE"),
    "DRUG": ("MEDICATION", "GENERIC_NAME"),
    "DURATION": ("MEDICATION", "DURATION"),
    "EMAIL": (_PHI, "EMAIL"),
    "ETHNICITY": ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "RACE_ETHNICITY"),
    "FIRST_NAME": (_PHI, "NAME"),
    "FORM": ("MEDICATION", "FORM"),
    "FREQUENCY": ("MEDICATION", "FREQUENCY"),
    "GENDER": ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "GENDER"),
    "ID_NUM": (_PHI, "ID"),
    "JOB_TITLE": (_PHI, "PROFESSION"),
    "LAB_TEST": ("TEST_TREATMENT_PROCEDURE", "TEST_NAME"),
    "LAB_VALUE": ("TEST_TREATMENT_PROCEDURE", "TEST_VALUE"),
    "LAST_NAME": (_PHI, "NAME"),
    "LATERALITY": ("ANATOMY", "DIRECTION"),
    "LOCATION": (_PHI, "ADDRESS"),
    "MEDICATION": ("MEDICATION", "GENERIC_NAME"),
    "MIDDLE_NAME": (_PHI, "NAME"),
    "OCCUPATION": (_PHI, "PROFESSION"),
    "PERSON": (_PHI, "NAME"),
    "PHONE": (_PHI, "PHONE_OR_FAX"),
    "PROBLEM": ("MEDICAL_CONDITION", "DX_NAME"),
    "PROCEDURE": ("TEST_TREATMENT_PROCEDURE", "PROCEDURE_NAME"),
    "ROUTE": ("MEDICATION", "ROUTE_OR_MODE"),
    "SSN": (_PHI, "ID"),
    "STREET_ADDRESS": (_PHI, "ADDRESS"),
    "STRENGTH": ("MEDICATION", "STRENGTH"),
    "UNIT": ("TEST_TREATMENT_PROCEDURE", "TEST_UNIT"),
    "URL": (_PHI, "URL"),
    "USE_QUANTITY": ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "AMOUNT"),
    "VEHICLE_REGISTRATION": (_PHI, "ID"),
    "VIN": (_PHI, "ID"),
    "ZIPCODE": (_PHI, "ADDRESS"),
}
# Amazon reports these only as attributes, never as entities of their own.
_ATTRIBUTE_ONLY: Final = frozenset(
    {
        ("ANATOMY", "DIRECTION"),
        ("BEHAVIORAL_ENVIRONMENTAL_SOCIAL", "AMOUNT"),
        ("MEDICATION", "DOSAGE"),
        ("MEDICATION", "DURATION"),
        ("MEDICATION", "FORM"),
        ("MEDICATION", "FREQUENCY"),
        ("MEDICATION", "ROUTE_OR_MODE"),
        ("MEDICATION", "STRENGTH"),
        ("TEST_TREATMENT_PROCEDURE", "TEST_UNIT"),
        ("TEST_TREATMENT_PROCEDURE", "TEST_VALUE"),
    }
)

_ASSERTION_TRAITS: Final = frozenset(
    {
        "FUTURE",
        "HYPOTHETICAL",
        "LOW_CONFIDENCE",
        "NEGATION",
        "PAST_HISTORY",
        "PERTAINS_TO_FAMILY",
    }
)
# DIAGNOSIS, SIGN and SYMPTOM say what kind of finding it is, not whether it is
# asserted. FUTURE is only approximated.
_TRAITS_WITHOUT_EQUIVALENT: Final = frozenset(
    {"DIAGNOSIS", "FUTURE", "SIGN", "SYMPTOM"}
)
_ASSERTED_CATEGORIES: Final = frozenset(
    {
        "BEHAVIORAL_ENVIRONMENTAL_SOCIAL",
        "MEDICAL_CONDITION",
        "MEDICATION",
        "TEST_TREATMENT_PROCEDURE",
    }
)


# Amazon documents no traits for these, so an assertion status would be invented.
_UNASSERTED_TYPES: Final = frozenset({"GENDER", "RACE_ETHNICITY"})


class ConversionNoteCode(str, Enum):
    """Stable codes used in ``metadata["conversion_notes"]``.

    Each note is a mapping with a ``code`` from this enum and the Amazon
    ``field`` it concerns. Notes never contain source text.
    """

    NO_EQUIVALENT_LABEL = "no_equivalent_label"
    NO_EQUIVALENT_TRAIT = "no_equivalent_trait"
    UNKNOWN_CATEGORY = "unknown_category"
    UNKNOWN_TYPE = "unknown_type"
    UNKNOWN_TRAIT = "unknown_trait"


def to_canonical(
    response: Mapping[str, Any],
    *,
    text: str | None = None,
) -> list[PIIEntity]:
    """Convert one stored Comprehend Medical response to OpenMed spans.

    Every entity, attribute and unmapped attribute becomes its own span. An
    attribute records its parents in ``metadata["comprehend_medical"]["links"]``.
    An attribute repeated under several parents, or also listed as an entity,
    becomes one span with several links. Amazon lists a time expression once per
    link, sometimes with a different type each time: these become one span per type.

    Args:
        response: Parsed ``DetectEntitiesV2`` or ``DetectPHI`` response.
        text: Original input text. When given, every span is checked against it and
            its offsets are converted to code points. Without it, offsets stay as
            stored and are wrong after an emoji or other character outside the
            Basic Multilingual Plane.

    Returns:
        Entities in response order, then attributes, then unmapped attributes.

    Raises:
        InputError: If a field is missing or invalid, different entities share an
            ID, or offsets disagree with the text. The error never contains text.
    """

    if not isinstance(response, Mapping):
        raise InputError("response must be a mapping")
    if text is not None and not isinstance(text, str):
        raise InputError("text must be a string")
    if text is None or not _has_wide_characters(text):
        return _convert(response, text, None)
    code_points = {unit: point for point, unit in enumerate(_utf16_offsets(text))}
    try:
        return _convert(response, text, code_points)
    except InputError:
        # Accept the documented unit too, but only if every span then matches.
        try:
            return _convert(response, text, None)
        except InputError:
            pass
        raise


def _convert(
    response: Mapping[str, Any],
    text: str | None,
    code_points: Mapping[int, int] | None,
) -> list[PIIEntity]:
    model_version = response.get("ModelVersion")
    if model_version is not None:
        _require_name(model_version, "ModelVersion")
    if "Entities" not in response:
        raise InputError("response must contain Entities")

    spans: list[PIIEntity] = []
    parents: list[tuple[Mapping[str, Any], PIIEntity, str]] = []
    first_by_id: dict[int, PIIEntity] = {}
    by_key: dict[tuple[int, str], PIIEntity] = {}
    for index, raw in enumerate(_sequence(response["Entities"], "Entities")):
        path = f"Entities[{index}]"
        span = _read_span(
            raw,
            path,
            text=text,
            code_points=code_points,
            model_version=model_version,
        )
        details = _amazon(span)
        first = first_by_id.setdefault(details["id"], span)
        if _identity(first, any_type=True) != _identity(span, any_type=True):
            raise InputError(f"{path}.Id is used by more than one entity")
        parent = by_key.setdefault((details["id"], details["type"]), span)
        if parent is span:
            details["top_level"] = True
            spans.append(span)
        parents.append((raw, parent, path))

    known = {_identity(span): span for span in spans}
    for raw, parent, path in parents:
        attributes = _sequence(raw.get("Attributes"), f"{path}.Attributes")
        for index, attribute in enumerate(attributes):
            attribute_path = f"{path}.Attributes[{index}]"
            span = _read_span(
                attribute,
                attribute_path,
                text=text,
                code_points=code_points,
                model_version=model_version,
                default_category=_attribute_category(attribute, by_key, parent),
            )
            existing = known.setdefault(_identity(span), span)
            if existing is span:
                spans.append(span)
            _amazon(existing)["links"].append(
                _read_link(attribute, parent, attribute_path)
            )

    unmapped = _sequence(response.get("UnmappedAttributes"), "UnmappedAttributes")
    for index, raw in enumerate(unmapped):
        path = f"UnmappedAttributes[{index}]"
        if not isinstance(raw, Mapping):
            raise InputError(f"{path} must be a mapping")
        category = _require_name(raw.get("Type"), f"{path}.Type")
        span = _read_span(
            raw.get("Attribute"),
            f"{path}.Attribute",
            text=text,
            code_points=code_points,
            model_version=model_version,
            default_category=category,
        )
        # Amazon can list one detection both as linked and as unmapped.
        existing = known.setdefault(_identity(span), span)
        if existing is span:
            spans.append(span)
        _amazon(existing)["unmapped_category"] = category

    for span in spans:
        _set_assertion(span)
    return spans


def from_canonical(
    entities: Sequence[PIIEntity],
    *,
    text: str | None = None,
    operation: Operation = "DetectEntitiesV2",
    model_version: str | None = None,
    skip_unmapped: bool = False,
) -> dict[str, Any]:
    """Render OpenMed spans in the Comprehend Medical response shape.

    Spans from :func:`to_canonical` keep their Amazon IDs, types, traits and
    links. If the label or assertion was changed since, the new value wins. Other
    spans are mapped from their OpenMed label and get new IDs. Attribute types
    without a parent, such as a lone dosage, become ``UnmappedAttributes``.

    Args:
        entities: Spans of one document.
        text: Original input text, used to verify or fill in each ``Text`` and to
            convert offsets to the UTF-16 units Amazon returns. Pass it whenever
            the text may contain an emoji.
        operation: Response to render. ``DetectPHI`` accepts only spans that map
            to protected health information.
        model_version: Value for ``ModelVersion``. Defaults to the version stored
            on the spans, or ``"0.0.0"`` when they hold none or disagree.
        skip_unmapped: Leave out spans that the requested response cannot express
            instead of raising.

    Returns:
        A JSON-compatible response.

    Raises:
        InputError: If a span has no usable offsets, text or score, or cannot be
            expressed in the requested response. The error never contains text.
    """

    if operation not in ("DetectEntitiesV2", "DetectPHI"):
        raise InputError("operation must be DetectEntitiesV2 or DetectPHI")
    if text is not None and not isinstance(text, str):
        raise InputError("text must be a string")
    if model_version is not None:
        _require_name(model_version, "model_version")

    units = _utf16_offsets(text) if text is not None else None
    items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    versions: set[str | None] = set()
    for index, entity in enumerate(entities):
        path = f"entities[{index}]"
        details = _render_details(entity)
        if details is None:
            if skip_unmapped:
                continue
            raise InputError(
                f"{path} has a label with no Comprehend Medical equivalent"
            )
        if operation == "DetectPHI":
            if details["category"] != _PHI:
                if skip_unmapped:
                    continue
                raise InputError(f"{path} is not protected health information")
            # This response has no attributes, so every identifier is an entity.
            details.update(top_level=True, links=[])
        items.append(
            (_render_span(entity, details, path, text=text, units=units), details)
        )
        versions.add(details.get("model_version"))

    _assign_ids(items)
    parents: dict[int, dict[str | None, dict[str, Any]]] = {}
    for body, details in items:
        if details["top_level"]:
            same_id = parents.setdefault(body["Id"], {})
            offsets = (body["BeginOffset"], body["EndOffset"])
            if details["linked_type"] in same_id or any(
                (other["BeginOffset"], other["EndOffset"]) != offsets
                for other in same_id.values()
            ):
                raise InputError("two entities share a Comprehend Medical ID")
            same_id[details["linked_type"]] = dict(body)

    unmapped: list[dict[str, Any]] = []
    for body, details in items:
        linked = False
        for link in details["links"]:
            same_id = parents.get(link["entity_id"], {})
            parent = same_id.get(link.get("entity_type"))
            if parent is not None:
                linked = True
                parent.setdefault("Attributes", []).append(
                    _render_attribute(body, link)
                )
        category = details.get("unmapped_category")
        if category or (not linked and not details["top_level"]):
            category = category or details["category"]
            unmapped.append({"Type": category, "Attribute": body})
    unmapped.sort(key=lambda item: _text_order(item["Attribute"]))

    rendered: list[dict[str, Any]] = []
    for body in (parent for same_id in parents.values() for parent in same_id.values()):
        attributes = sorted(body.pop("Attributes", []), key=_text_order)
        if body["Category"] == "TIME_EXPRESSION" and attributes:
            # Amazon repeats a time expression for each thing it dates.
            rendered.extend(
                {**copy.deepcopy(body), "Attributes": [item]} for item in attributes
            )
        elif attributes:
            rendered.append({**body, "Attributes": attributes})
        else:
            rendered.append(body)

    if model_version is None:
        stored = versions.pop() if len(versions) == 1 else None
        model_version = stored or _NO_MODEL_VERSION
    response: dict[str, Any] = {"Entities": rendered}
    if operation == "DetectEntitiesV2":
        response["UnmappedAttributes"] = unmapped
    response["ModelVersion"] = model_version
    return response


def _label_for(category: str, type_: str) -> tuple[str, dict[str, str] | None]:
    label = _AMAZON_TO_OPENMED.get((category, type_))
    if label is None and category == _PHI:
        # OTHER counts as a clinical concept, so privacy filters would keep it.
        return "ID_NUM", _note(ConversionNoteCode.UNKNOWN_TYPE, "Type")
    if label is None and category in _AMAZON_CATEGORIES:
        return "OTHER", _note(ConversionNoteCode.UNKNOWN_TYPE, "Type")
    if label is None:
        return "OTHER", _note(ConversionNoteCode.UNKNOWN_CATEGORY, "Category")
    if label == "OTHER":
        return label, _note(ConversionNoteCode.NO_EQUIVALENT_LABEL, "Type")
    return label, None


def _note(code: ConversionNoteCode, field: str) -> dict[str, str]:
    return {"code": code.value, "field": field}


def _assertion_for(names: set[str]) -> dict[str, str]:
    temporality = RECENT
    if "PAST_HISTORY" in names:
        temporality = HISTORICAL
    # OpenMed has no "planned" value. HYPOTHETICAL is the one that keeps a future
    # event from being recorded as something that already happened.
    if names & {"HYPOTHETICAL", "FUTURE"}:
        temporality = HYPOTHETICAL
    uncertain = names & {"HYPOTHETICAL", "LOW_CONFIDENCE"}
    family = "PERTAINS_TO_FAMILY" in names
    return ClinicalAssertion(
        temporality=temporality,
        certainty=UNCERTAIN if uncertain else CERTAIN,
        negation=NEGATED if "NEGATION" in names else AFFIRMED,
        experiencer=FAMILY_EXPERIENCER if family else PATIENT_EXPERIENCER,
    ).to_dict()


def _set_assertion(span: PIIEntity) -> None:
    details = _amazon(span)
    names = {trait["Name"] for trait in details["traits"]}
    asserted = (
        details["top_level"]
        and details["category"] in _ASSERTED_CATEGORIES
        and details["type"] not in _UNASSERTED_TYPES
    )
    if asserted or names & _ASSERTION_TRAITS:
        assert span.metadata is not None
        span.metadata["clinical_context"] = _assertion_for(names)


def _amazon(span: PIIEntity) -> dict[str, Any]:
    assert span.metadata is not None
    details: dict[str, Any] = span.metadata[_SOURCE]
    return details


def _has_wide_characters(text: str) -> bool:
    return any(ord(character) > 0xFFFF for character in text)


def _utf16_offsets(text: str) -> list[int]:
    """Return the UTF-16 offset of every code point boundary in ``text``."""

    widths = (2 if ord(character) > 0xFFFF else 1 for character in text)
    return list(accumulate(widths, initial=0))


def _attribute_category(
    raw: Any, by_key: Mapping[tuple[int, str], PIIEntity], parent: PIIEntity
) -> str:
    """Return the category for an attribute that older responses left without one."""

    source = parent
    if isinstance(raw, Mapping):
        id_, type_ = raw.get("Id"), raw.get("Type")
        if type(id_) is int and isinstance(type_, str):
            source = by_key.get((id_, type_), parent)
    category: str = _amazon(source)["category"]
    return category


def _read_span(
    raw: Any,
    path: str,
    *,
    text: str | None,
    code_points: Mapping[int, int] | None,
    model_version: str | None,
    default_category: str | None = None,
) -> PIIEntity:
    if not isinstance(raw, Mapping):
        raise InputError(f"{path} must be a mapping")
    start = _require_offset(raw.get("BeginOffset"), f"{path}.BeginOffset")
    end = _require_offset(raw.get("EndOffset"), f"{path}.EndOffset")
    if code_points is not None:
        if start not in code_points or end not in code_points:
            raise InputError(
                f"{path} offsets do not fall on characters of the text",
                details={"start": start, "end": end},
            )
        start, end = code_points[start], code_points[end]
    surface = _check_surface(raw.get("Text"), start, end, path, text=text)
    category = _require_name(raw.get("Category", default_category), f"{path}.Category")
    type_ = _require_name(raw.get("Type"), f"{path}.Type")
    traits, notes = _read_traits(raw.get("Traits"), f"{path}.Traits")
    label, label_note = _label_for(category, type_)
    if label_note is not None:
        notes.insert(0, label_note)
    metadata: dict[str, Any] = {
        _SOURCE: {
            "id": _require_offset(raw.get("Id"), f"{path}.Id"),
            "category": category,
            "type": type_,
            "traits": traits,
            "top_level": False,
            "links": [],
            "model_version": model_version,
            "needs_text": text is not None and _has_wide_characters(text),
        }
    }
    if notes:
        metadata["conversion_notes"] = notes
    return make_entity(
        text=surface,
        label=label,
        confidence=_require_score(raw.get("Score"), f"{path}.Score"),
        start=start,
        end=end,
        source=_SOURCE,
        source_label_key="comprehend_medical_type",
        source_label=type_,
        metadata=metadata,
    )


def _read_traits(
    raw: Any, path: str
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    traits: list[dict[str, Any]] = []
    notes: list[dict[str, str]] = []
    for index, item in enumerate(_sequence(raw, path)):
        if not isinstance(item, Mapping):
            raise InputError(f"{path}[{index}] must be a mapping")
        name = _require_name(item.get("Name"), f"{path}[{index}].Name")
        trait: dict[str, Any] = {"Name": name}
        if item.get("Score") is not None:
            trait["Score"] = _require_score(item["Score"], f"{path}[{index}].Score")
        traits.append(trait)
        field = f"Traits[{index}]"
        if name in _TRAITS_WITHOUT_EQUIVALENT:
            notes.append(_note(ConversionNoteCode.NO_EQUIVALENT_TRAIT, field))
        elif name not in _ASSERTION_TRAITS:
            notes.append(_note(ConversionNoteCode.UNKNOWN_TRAIT, field))
    return traits, notes


def _read_link(raw: Mapping[str, Any], parent: PIIEntity, path: str) -> dict[str, Any]:
    details = _amazon(parent)
    link: dict[str, Any] = {
        "entity_id": details["id"],
        "entity_type": details["type"],
    }
    if raw.get("RelationshipType") is not None:
        link["relationship_type"] = _require_name(
            raw["RelationshipType"], f"{path}.RelationshipType"
        )
    if raw.get("RelationshipScore") is not None:
        link["relationship_score"] = _require_score(
            raw["RelationshipScore"], f"{path}.RelationshipScore"
        )
    return link


def _identity(span: PIIEntity, *, any_type: bool = False) -> tuple[Any, ...]:
    """Return a key equal only for repeats of the same Amazon detection."""

    details = _amazon(span)
    type_ = None if any_type else details["type"]
    traits = tuple((trait["Name"], trait.get("Score")) for trait in details["traits"])
    detection = (details["id"], details["category"], type_, traits)
    return (*detection, span.start, span.end, span.confidence)


def _render_details(entity: PIIEntity) -> dict[str, Any] | None:
    """Return Amazon's view of a span, or ``None`` without an equivalent."""

    metadata = entity.metadata or {}
    label = normalize_label(entity.entity_type or entity.label)
    stored = metadata.get(_SOURCE)
    details = dict(stored) if isinstance(stored, Mapping) else None
    # Links name their parent by its original type, even if it is relabelled below.
    linked_type = details["type"] if details is not None else None
    if details is not None:
        original = _label_for(details["category"], details["type"])[0]
        if label == original:
            # The label is stored twice, and an edit may have changed only one.
            label = normalize_label(entity.label)
    if details is None or label != original:
        # Not from Amazon, or relabelled since: map the current label. A relabelled
        # span keeps its ID and links so its relationships survive.
        pair = _OPENMED_TO_AMAZON.get(label)
        if pair is None:
            return None
        if details is None:
            details = {"id": None, "traits": [], "top_level": True, "links": []}
        details["category"], details["type"] = pair
        details["top_level"] = details["top_level"] and pair not in _ATTRIBUTE_ONLY
        details.pop("unmapped_category", None)
    details["linked_type"] = linked_type
    details["traits"] = _render_traits(metadata, details["traits"])
    return details


def _render_traits(
    metadata: Mapping[str, Any], stored: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    context = metadata.get("clinical_context")
    if isinstance(context, ClinicalAssertion):
        context = context.to_dict()
    if not isinstance(context, Mapping):
        return [dict(trait) for trait in stored]
    current = {
        "temporality": context.get("temporality") or RECENT,
        "certainty": context.get("certainty", context.get("uncertainty", CERTAIN)),
        "negation": context.get("negation") or AFFIRMED,
        "experiencer": context.get("experiencer") or PATIENT_EXPERIENCER,
    }
    if current == _assertion_for({trait["Name"] for trait in stored}):
        return [dict(trait) for trait in stored]
    names = []
    if current["negation"] == NEGATED:
        names.append("NEGATION")
    if current["temporality"] == HISTORICAL:
        names.append("PAST_HISTORY")
    if current["temporality"] == HYPOTHETICAL:
        names.append("HYPOTHETICAL")
    elif current["certainty"] == UNCERTAIN:
        names.append("LOW_CONFIDENCE")
    if current["experiencer"] == FAMILY_EXPERIENCER:
        names.append("PERTAINS_TO_FAMILY")
    kept = [dict(trait) for trait in stored if trait["Name"] not in _ASSERTION_TRAITS]
    # OpenMed's assertion axes are decisions without a model score.
    return kept + [{"Name": name, "Score": 1.0} for name in names]


def _render_span(
    entity: PIIEntity,
    details: Mapping[str, Any],
    path: str,
    *,
    text: str | None,
    units: Sequence[int] | None,
) -> dict[str, Any]:
    if units is None and details.get("needs_text"):
        raise InputError(f"{path} needs the source text to convert its offsets")
    start = _require_offset(entity.start, f"{path}.start")
    end = _require_offset(entity.end, f"{path}.end")
    surface = _check_surface(entity.text or None, start, end, path, text=text)
    return {
        "Id": details["id"],
        "BeginOffset": start if units is None else units[start],
        "EndOffset": end if units is None else units[end],
        "Score": _require_score(entity.confidence, f"{path}.confidence"),
        "Text": surface,
        "Category": details["category"],
        "Type": details["type"],
        "Traits": details["traits"],
    }


def _render_attribute(
    body: Mapping[str, Any], link: Mapping[str, Any]
) -> dict[str, Any]:
    attribute = {**body, "Traits": [dict(trait) for trait in body["Traits"]]}
    if "relationship_type" in link:
        attribute["RelationshipType"] = link["relationship_type"]
    if "relationship_score" in link:
        attribute["RelationshipScore"] = link["relationship_score"]
    return attribute


def _text_order(body: Mapping[str, Any]) -> tuple[int, int]:
    """Return the key by which Amazon orders attributes."""

    return body["BeginOffset"], body["Id"]


def _assign_ids(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> None:
    used = [body["Id"] for body, _ in items if body["Id"] is not None]
    next_id = max(used, default=-1) + 1
    for body, _ in items:
        if body["Id"] is None:
            body["Id"] = next_id
            next_id += 1


def _check_surface(
    surface: Any, start: int, end: int, path: str, *, text: str | None
) -> str:
    if surface is not None and not isinstance(surface, str):
        raise InputError(f"{path} text must be a string")
    offsets = {"start": start, "end": end}
    if end <= start:
        raise InputError(f"{path} must end after it starts", details=offsets)
    if text is not None:
        if end > len(text):
            raise InputError(f"{path} ends outside the text", details=offsets)
        if surface is not None and surface != text[start:end]:
            raise InputError(
                f"{path} does not match the text at its offsets", details=offsets
            )
        return text[start:end]
    if surface is None:
        raise InputError(f"{path} has no text", details=offsets)
    if len(surface) != end - start:
        raise InputError(
            f"{path} offsets do not match the length of its text", details=offsets
        )
    return surface


def _sequence(raw: Any, path: str) -> Sequence[Any]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise InputError(f"{path} must be a list")
    return raw


def _require_name(raw: Any, path: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise InputError(f"{path} must be a non-empty string")
    return raw


def _require_offset(raw: Any, path: str) -> int:
    if type(raw) is not int or raw < 0:
        raise InputError(f"{path} must be a non-negative integer")
    return raw


def _require_score(raw: Any, path: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise InputError(f"{path} must be a number from 0 to 1")
    if not math.isfinite(raw) or not 0 <= raw <= 1:
        raise InputError(f"{path} must be a number from 0 to 1")
    return float(raw)
