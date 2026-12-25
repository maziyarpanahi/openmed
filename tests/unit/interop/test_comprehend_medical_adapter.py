"""Comprehend Medical adapter tests. All clinical text here is synthetic."""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from openmed.core.errors import InputError
from openmed.core.labels import CANONICAL_LABELS, policy_label_for
from openmed.core.pii import PIIEntity
from openmed.interop import adapter_spec, comprehend_medical, get_adapter
from openmed.interop.comprehend_medical import from_canonical, to_canonical

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = json.loads(
    (
        Path(__file__).parent / "fixtures/comprehend_medical_response.schema.json"
    ).read_text(encoding="utf-8")
)
PHI = "PROTECTED_HEALTH_INFORMATION"
# The emoji and accents make UTF-8 bytes, UTF-16 units and code points disagree.
# Responses use UTF-16 units, as AWS's published DetectPHI tests do.
NOTE = (
    "🩺 José Núñez denies chest pain. Mother had diabetes. "
    "Saline 0.9% at 50 mL per hour. MRI planned."
)


def _units(prefix: str, encoding: str = "utf-16-le") -> int:
    return len(prefix.encode(encoding)) // (2 if encoding == "utf-16-le" else 1)


def _item(
    id_: int, surface: str, category: str, type_: str, *traits: str, **extra: Any
) -> dict[str, Any]:
    start = _units(NOTE[: NOTE.index(surface)])
    return {
        "Id": id_,
        "BeginOffset": start,
        "EndOffset": start + len(surface),
        "Score": 0.97,
        "Text": surface,
        "Category": category,
        "Type": type_,
        "Traits": [{"Name": name, "Score": 0.9} for name in traits],
        **extra,
    }


def _link(kind: str) -> dict[str, Any]:
    return {"RelationshipType": kind, "RelationshipScore": 0.88}


def _response() -> dict[str, Any]:
    return {
        "Entities": [
            _item(0, "José Núñez", PHI, "NAME"),
            _item(
                1,
                "pain",
                "MEDICAL_CONDITION",
                "DX_NAME",
                "SYMPTOM",
                "NEGATION",
                Attributes=[
                    _item(
                        2,
                        "chest",
                        "MEDICAL_CONDITION",
                        "SYSTEM_ORGAN_SITE",
                        **_link("SYSTEM_ORGAN_SITE"),
                    )
                ],
            ),
            _item(3, "diabetes", "MEDICAL_CONDITION", "DX_NAME", "PERTAINS_TO_FAMILY"),
            _item(
                4,
                "Saline",
                "MEDICATION",
                "GENERIC_NAME",
                Attributes=[
                    _item(5, "0.9%", "MEDICATION", "STRENGTH", **_link("STRENGTH")),
                    _item(6, "50 mL per hour", "MEDICATION", "RATE", **_link("RATE")),
                ],
            ),
            _item(7, "MRI", "TEST_TREATMENT_PROCEDURE", "TEST_NAME", "FUTURE"),
        ],
        "UnmappedAttributes": [],
        "ModelVersion": "2.4.0",
    }


def _by_text(spans: list[PIIEntity]) -> dict[str, PIIEntity]:
    return {span.text: span for span in spans}


def _codes(span: PIIEntity) -> list[str]:
    return [note["code"] for note in span.metadata.get("conversion_notes", [])]


def _assert_valid(response: dict[str, Any]) -> None:
    Draft202012Validator(SCHEMA).validate(response)
    json.dumps(response)


def test_fixture_follows_the_documented_shape() -> None:
    Draft202012Validator.check_schema(SCHEMA)
    _assert_valid(_response())


def test_offsets_labels_and_scores() -> None:
    spans = to_canonical(_response(), text=NOTE)

    assert all(NOTE[span.start : span.end] == span.text for span in spans)
    assert {span.confidence for span in spans} == {0.97}
    assert {span.text: span.label for span in spans} == {
        "José Núñez": "PERSON",
        "pain": "CONDITION",
        "diabetes": "CONDITION",
        "Saline": "MEDICATION",
        "MRI": "LAB_TEST",
        "chest": "BODY_SITE",
        "0.9%": "STRENGTH",
        "50 mL per hour": "OTHER",
    }


@pytest.mark.parametrize(
    ("traits", "expected"),
    [
        ([], {}),
        (["SIGN", "DIAGNOSIS"], {}),
        (["NEGATION"], {"negation": "negated"}),
        (["PAST_HISTORY"], {"temporality": "historical"}),
        (["PERTAINS_TO_FAMILY"], {"experiencer": "family"}),
        (["LOW_CONFIDENCE"], {"certainty": "uncertain"}),
        (["HYPOTHETICAL"], {"temporality": "hypothetical", "certainty": "uncertain"}),
        (["FUTURE"], {"temporality": "hypothetical"}),
        (
            ["PAST_HISTORY", "HYPOTHETICAL"],
            {"temporality": "hypothetical", "certainty": "uncertain"},
        ),
        (
            ["NEGATION", "PERTAINS_TO_FAMILY"],
            {"negation": "negated", "experiencer": "family"},
        ),
    ],
)
def test_traits_map_to_assertion_status(traits: list[str], expected: dict) -> None:
    raw = _item(0, "pain", "MEDICAL_CONDITION", "DX_NAME", *traits)
    response = {"Entities": [raw], "UnmappedAttributes": [], "ModelVersion": "2.4.0"}

    (span,) = to_canonical(response)

    assert span.metadata["clinical_context"] == {
        "temporality": "recent",
        "certainty": "certain",
        "negation": "affirmed",
        "experiencer": "patient",
        **expected,
    }
    assert from_canonical([span]) == response


def test_identifiers_and_attributes_get_no_assertion_status() -> None:
    spans = _by_text(to_canonical(_response()))

    assert "clinical_context" not in spans["José Núñez"].metadata
    assert "clinical_context" not in spans["chest"].metadata


def test_attributes_link_to_their_entity() -> None:
    rate = _by_text(to_canonical(_response()))["50 mL per hour"]

    assert rate.metadata["comprehend_medical"]["links"] == [
        {
            "entity_id": 4,
            "entity_type": "GENERIC_NAME",
            "relationship_type": "RATE",
            "relationship_score": 0.88,
        }
    ]
    assert _codes(rate) == ["no_equivalent_label"]


def test_shared_attribute_becomes_one_span_with_two_links() -> None:
    response = _response()
    shared = copy.deepcopy(response["Entities"][1]["Attributes"][0])
    shared["RelationshipScore"] = 0.5
    response["Entities"][2]["Attributes"] = [shared]

    spans = to_canonical(response)

    assert [span.text for span in spans].count("chest") == 1
    links = _by_text(spans)["chest"].metadata["comprehend_medical"]["links"]
    assert [link["entity_id"] for link in links] == [1, 3]
    assert from_canonical(spans) == response


def test_attribute_that_is_also_an_entity_is_not_duplicated() -> None:
    drug = _item(0, "Saline", "MEDICATION", "GENERIC_NAME")
    when = _item(1, "planned", "TIME_EXPRESSION", "TIME_TO_MEDICATION_NAME")
    when["Attributes"] = [{**copy.deepcopy(drug), **_link("OVERLAP")}]
    response = {
        "Entities": [drug, when],
        "UnmappedAttributes": [],
        "ModelVersion": "2.4.0",
    }

    spans = to_canonical(response)

    assert [span.text for span in spans] == ["Saline", "planned"]
    assert from_canonical(spans) == response


def test_attribute_without_category_uses_its_parent() -> None:
    response = _response()
    del response["Entities"][3]["Attributes"][0]["Category"]

    assert _by_text(to_canonical(response))["0.9%"].label == "STRENGTH"


def test_response_round_trips() -> None:
    response = _response()
    response["UnmappedAttributes"] = [
        {"Type": "MEDICATION", "Attribute": _item(8, "hour", "MEDICATION", "FREQUENCY")}
    ]
    before = copy.deepcopy(response)

    rendered = from_canonical(to_canonical(response, text=NOTE), text=NOTE)

    assert rendered == before
    assert response == before
    _assert_valid(rendered)


def test_detect_phi_round_trips() -> None:
    response = {
        "Entities": [_item(0, "José Núñez", PHI, "NAME")],
        "ModelVersion": "2.4.0",
    }

    spans = to_canonical(response)

    assert from_canonical(spans, operation="DetectPHI") == response
    _assert_valid(response)


def test_openmed_spans_render_and_round_trip() -> None:
    def span(surface: str, label: str, **context: str) -> PIIEntity:
        start = NOTE.index(surface)
        metadata = {"clinical_context": context} if context else None
        return PIIEntity(
            text=surface,
            label=label,
            confidence=0.8,
            start=start,
            end=start + len(surface),
            metadata=metadata,
        )

    entities = [
        span("José", "first_name"),
        span("pain", "CONDITION", negation="negated", uncertainty="uncertain"),
        span("Saline", "DRUG"),
        span("0.9%", "STRENGTH"),
    ]

    rendered = from_canonical(entities, text=NOTE)

    _assert_valid(rendered)
    assert rendered["ModelVersion"] == "0.0.0"
    assert [item["Type"] for item in rendered["Entities"]] == [
        "NAME",
        "DX_NAME",
        "GENERIC_NAME",
    ]
    assert [t["Name"] for t in rendered["Entities"][1]["Traits"]] == [
        "NEGATION",
        "LOW_CONFIDENCE",
    ]
    assert rendered["UnmappedAttributes"][0]["Attribute"]["Text"] == "0.9%"
    back = to_canonical(rendered, text=NOTE)
    assert [(s.start, s.end, s.text) for s in back] == [
        (e.start, e.end, e.text) for e in entities
    ]
    assert back[1].metadata["clinical_context"]["negation"] == "negated"
    assert from_canonical(back, text=NOTE) == rendered


@pytest.mark.parametrize(
    ("category", "type_", "code"),
    [
        ("WEARABLE_DEVICE", "PATCH_NAME", "unknown_category"),
        ("MEDICATION", "COLOR", "unknown_type"),
    ],
)
def test_unknown_names_are_kept_with_a_typed_note(
    category: str, type_: str, code: str
) -> None:
    raw = _item(0, "Saline", category, type_)
    response = {"Entities": [raw], "UnmappedAttributes": [], "ModelVersion": "9.0.0"}

    (span,) = to_canonical(response, text=NOTE)

    assert (span.text, span.label) == ("Saline", "OTHER")
    assert _codes(span) == [code]
    assert comprehend_medical.ConversionNoteCode(code).value == code
    assert from_canonical([span], text=NOTE) == response


def test_unknown_identifier_type_stays_a_direct_identifier() -> None:
    raw = _item(0, "José Núñez", PHI, "SOCIAL_HANDLE")

    (span,) = to_canonical({"Entities": [raw], "ModelVersion": "9.0.0"})

    assert policy_label_for(span.label) == "DIRECT_IDENTIFIER"
    assert _codes(span) == ["unknown_type"]


@pytest.mark.parametrize("trait", ["DIAGNOSIS", "SIGN", "SYMPTOM"])
def test_finding_traits_are_noted_and_kept(trait: str) -> None:
    raw = _item(0, "pain", "MEDICAL_CONDITION", "DX_NAME", "NEGATION", trait)
    response = {"Entities": [raw], "UnmappedAttributes": [], "ModelVersion": "2.4.0"}

    (span,) = to_canonical(response)

    assert span.metadata["conversion_notes"] == [
        {"code": "no_equivalent_trait", "field": "Traits[1]"}
    ]
    assert from_canonical([span]) == response


@pytest.mark.parametrize("type_", ["GENDER", "RACE_ETHNICITY"])
def test_demographics_get_no_assertion_status(type_: str) -> None:
    raw = _item(0, "Mother", "BEHAVIORAL_ENVIRONMENTAL_SOCIAL", type_)

    (span,) = to_canonical({"Entities": [raw], "ModelVersion": "2.4.0"})

    assert "clinical_context" not in span.metadata


def test_unknown_and_future_traits_are_noted() -> None:
    raw = _item(0, "MRI", "TEST_TREATMENT_PROCEDURE", "TEST_NAME", "FUTURE", "NEW")
    response = {"Entities": [raw], "UnmappedAttributes": [], "ModelVersion": "9.0.0"}

    (span,) = to_canonical(response)

    assert _codes(span) == ["no_equivalent_trait", "unknown_trait"]
    assert from_canonical([span]) == response


def test_edits_made_in_openmed_win_over_stored_amazon_values() -> None:
    spans = to_canonical(_response())
    pain = _by_text(spans)["pain"]
    pain.metadata["clinical_context"]["negation"] = "affirmed"
    pain.label = pain.entity_type = "PROCEDURE"

    entity = from_canonical(spans)["Entities"][1]

    assert (entity["Id"], entity["Type"]) == (1, "PROCEDURE_NAME")
    assert [trait["Name"] for trait in entity["Traits"]] == ["SYMPTOM"]
    assert entity["Attributes"][0]["Text"] == "chest"


@pytest.mark.parametrize("field", ["label", "entity_type"])
def test_changing_either_label_field_is_enough(field: str) -> None:
    spans = to_canonical(_response())
    setattr(_by_text(spans)["pain"], field, "PROCEDURE")

    assert from_canonical(spans)["Entities"][1]["Type"] == "PROCEDURE_NAME"


def test_attribute_survives_when_its_entity_is_removed() -> None:
    spans = [s for s in to_canonical(_response()) if s.text != "Saline"]

    rendered = from_canonical(spans)

    _assert_valid(rendered)
    assert [u["Attribute"]["Text"] for u in rendered["UnmappedAttributes"]] == [
        "0.9%",
        "50 mL per hour",
    ]


def test_new_ids_do_not_reuse_stored_ids() -> None:
    spans = to_canonical(_response())
    start = NOTE.index("Mother")
    spans.append(PIIEntity("Mother", "PERSON", 0.9, start, start + 6))

    ids = [entity["Id"] for entity in from_canonical(spans)["Entities"]]

    assert ids == [0, 1, 3, 4, 7, 8]


def test_spans_without_an_equivalent_raise_unless_skipped() -> None:
    entity = PIIEntity("Saline", "SUBSTANCE", 0.9, 0, 6)

    with pytest.raises(InputError, match=r"entities\[0\]"):
        from_canonical([entity])
    assert from_canonical([entity], skip_unmapped=True)["Entities"] == []


def test_detect_phi_rejects_or_skips_clinical_spans() -> None:
    spans = to_canonical(_response())

    with pytest.raises(InputError, match="not protected health information"):
        from_canonical(spans, operation="DetectPHI")
    rendered = from_canonical(spans, operation="DetectPHI", skip_unmapped=True)
    assert [entity["Text"] for entity in rendered["Entities"]] == ["José Núñez"]


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("BeginOffset", None),
        ("BeginOffset", -1),
        ("BeginOffset", 1.5),
        ("BeginOffset", True),
        ("EndOffset", "15"),
        ("EndOffset", 0),
        ("EndOffset", 10_000),
        ("Id", None),
        ("Score", None),
        ("Score", 1.2),
        ("Score", float("nan")),
        ("Score", "0.9"),
        ("Category", None),
        ("Type", " "),
        ("Text", 7),
        ("Text", None),
        ("Traits", "NEGATION"),
        ("Traits", [{"Score": 0.9}]),
        ("Attributes", [None]),
    ],
)
def test_malformed_entities_name_the_position_without_text(
    field: str, bad: Any
) -> None:
    raw = _item(0, "José Núñez", PHI, "NAME")
    raw[field] = bad

    with pytest.raises(InputError, match=r"Entities\[0\]") as caught:
        to_canonical({"Entities": [raw], "ModelVersion": "2.4.0"})

    rendered = f"{caught.value} {caught.value.details}"
    assert "José" not in rendered
    assert "NEGATION" not in rendered


def _recounted(encoding: str) -> dict[str, Any]:
    raw = _item(0, "diabetes", "MEDICAL_CONDITION", "DX_NAME")
    start = NOTE.index("diabetes")
    raw["BeginOffset"] = _units(NOTE[:start], encoding)
    raw["EndOffset"] = raw["BeginOffset"] + len("diabetes")
    return {"Entities": [raw], "UnmappedAttributes": [], "ModelVersion": "2.4.0"}


# AWS's DetectPHI tests count UTF-16 units; the API reference says code points.
@pytest.mark.parametrize("unit", ["utf-16", "code point"])
def test_both_amazon_offset_units_become_code_points(unit: str) -> None:
    response = _recounted("utf-16-le")
    if unit == "code point":
        raw = response["Entities"][0]
        raw["BeginOffset"] = NOTE.index("diabetes")
        raw["EndOffset"] = raw["BeginOffset"] + len("diabetes")

    (span,) = to_canonical(response, text=NOTE)

    assert NOTE[span.start : span.end] == "diabetes"
    assert from_canonical([span], text=NOTE) == _recounted("utf-16-le")


def test_entity_containing_an_emoji_round_trips() -> None:
    text = "Ana 🩺 Paz seen."
    raw = {**_item(0, "José Núñez", PHI, "NAME"), "Text": "Ana 🩺 Paz"}
    raw.update(BeginOffset=0, EndOffset=10)
    response = {"Entities": [raw], "UnmappedAttributes": [], "ModelVersion": "2.4.0"}

    (span,) = to_canonical(response, text=text)

    assert (span.start, span.end) == (0, 9)
    assert from_canonical([span], text=text) == response


def test_offsets_counted_in_bytes_are_rejected() -> None:
    with pytest.raises(InputError, match=r"Entities\[0\]") as caught:
        to_canonical(_recounted("utf-8"), text=NOTE)

    assert "diabetes" not in str(caught.value)


def test_offsets_inside_an_emoji_are_rejected() -> None:
    raw = {**_item(0, "José", PHI, "NAME"), "BeginOffset": 1, "EndOffset": 5}

    with pytest.raises(InputError, match=r"Entities\[0\]"):
        to_canonical({"Entities": [raw]}, text=NOTE)


def test_converted_offsets_cannot_be_rendered_without_the_text() -> None:
    spans = to_canonical(_response(), text=NOTE)

    with pytest.raises(InputError, match="needs the source text"):
        from_canonical(spans)


def _repeated_time(*types: str) -> dict[str, Any]:
    """Return a time expression that dates two conditions, as Amazon lists it."""

    conditions = [
        _item(0, "pain", "MEDICAL_CONDITION", "DX_NAME"),
        _item(1, "diabetes", "MEDICAL_CONDITION", "DX_NAME"),
    ]
    conditions.sort(key=lambda item: item["BeginOffset"])
    times = [
        {
            **_item(2, "planned", "TIME_EXPRESSION", type_),
            "Attributes": [{**copy.deepcopy(condition), **_link("OVERLAP")}],
        }
        for type_, condition in zip(types, conditions, strict=True)
    ]
    return {
        "Entities": [*conditions, *times],
        "UnmappedAttributes": [],
        "ModelVersion": "2.4.0",
    }


def test_time_expression_listed_once_per_link_is_one_span() -> None:
    response = _repeated_time("TIME_TO_DX_NAME", "TIME_TO_DX_NAME")

    spans = to_canonical(response, text=NOTE)

    assert [span.text for span in spans].count("planned") == 1
    assert from_canonical(spans, text=NOTE) == response


def test_time_expression_with_two_types_becomes_one_span_per_type() -> None:
    response = _repeated_time("TIME_TO_DX_NAME", "TIME_TO_TEST_NAME")

    spans = to_canonical(response, text=NOTE)

    details = [span.metadata["comprehend_medical"] for span in spans]
    times = ["TIME_TO_DX_NAME", "TIME_TO_TEST_NAME"]
    assert [item["type"] for item in details[2:]] == times
    assert [item["links"][0]["entity_type"] for item in details[:2]] == times
    assert from_canonical(spans, text=NOTE) == response


def test_attribute_both_linked_and_unmapped_is_one_span() -> None:
    site = _item(1, "planned", "ANATOMY", "DIRECTION")
    entity = _item(0, "pain", "MEDICAL_CONDITION", "DX_NAME")
    entity["Attributes"] = [{**copy.deepcopy(site), **_link("DIRECTION")}]
    response = {
        "Entities": [entity],
        "UnmappedAttributes": [{"Type": "ANATOMY", "Attribute": site}],
        "ModelVersion": "2.4.0",
    }

    spans = to_canonical(response, text=NOTE)

    assert [span.text for span in spans] == ["pain", "planned"]
    assert from_canonical(spans, text=NOTE) == response


def test_attributes_are_rendered_in_text_order() -> None:
    # The later attribute is also an entity, so its span comes first.
    links = [
        {**_item(id_, surface, "ANATOMY", "SYSTEM_ORGAN_SITE"), **_link("OVERLAP")}
        for id_, surface in ((1, "pain"), (2, "diabetes"))
    ]
    links.sort(key=lambda item: item["BeginOffset"])
    shared = {key: links[1][key] for key in _item(0, "pain", "ANATOMY", "DIRECTION")}
    parent = _item(0, "planned", "MEDICAL_CONDITION", "DX_NAME")
    parent["Attributes"] = links
    response = {
        "Entities": [parent, shared],
        "UnmappedAttributes": [],
        "ModelVersion": "2.4.0",
    }

    assert from_canonical(to_canonical(response, text=NOTE), text=NOTE) == response


def test_attribute_without_category_uses_the_entity_with_its_id() -> None:
    entity = _item(0, "pain", "MEDICAL_CONDITION", "DX_NAME")
    attribute = {**copy.deepcopy(entity), "RelationshipScore": 0.8}
    del attribute["Category"]
    when = _item(1, "planned", "TIME_EXPRESSION", "TIME_TO_DX_NAME")
    when["Attributes"] = [attribute]

    spans = to_canonical({"Entities": [entity, when]})

    assert [(span.text, span.label) for span in spans] == [
        ("pain", "CONDITION"),
        ("planned", "DATE"),
    ]


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        {},
        {"Entities": "x"},
        {"Entities": [], "ModelVersion": 2},
        {"Entities": [], "UnmappedAttributes": [None]},
        {"Entities": [], "UnmappedAttributes": [{"Type": "MEDICATION"}]},
    ],
)
def test_malformed_responses_are_rejected(response: Any) -> None:
    with pytest.raises(InputError):
        to_canonical(response)


def test_duplicate_entity_ids_are_rejected() -> None:
    raw = _item(0, "Saline", "MEDICATION", "GENERIC_NAME")

    with pytest.raises(InputError, match="more than one entity"):
        to_canonical({"Entities": [raw, _item(0, "José", PHI, "NAME")]})
    spans = to_canonical({"Entities": [raw]})
    with pytest.raises(InputError, match="share"):
        from_canonical([*spans, *spans])


@pytest.mark.parametrize(
    "changes",
    [{"start": None}, {"end": None}, {"end": 3}, {"confidence": 2.0}, {"text": ""}],
)
def test_rendering_rejects_unusable_spans(changes: dict[str, Any]) -> None:
    values = {"text": "Saline", "label": "DRUG", "confidence": 0.9}
    entity = PIIEntity(**{**values, "start": 0, "end": 6, **changes})

    with pytest.raises(InputError, match=r"entities\[0\]") as caught:
        from_canonical([entity])

    assert "Saline" not in str(caught.value)


def test_unknown_operation_is_rejected() -> None:
    with pytest.raises(InputError, match="operation"):
        from_canonical([], operation="DetectEntities")  # type: ignore[arg-type]


def test_empty_response() -> None:
    assert to_canonical({"Entities": [], "ModelVersion": "2.4.0"}) == []
    _assert_valid(from_canonical([]))


def test_mapping_tables_use_real_names() -> None:
    forward = comprehend_medical._AMAZON_TO_OPENMED
    reverse = comprehend_medical._OPENMED_TO_AMAZON

    assert set(forward.values()) | set(reverse) <= CANONICAL_LABELS
    for category, type_ in set(forward) | set(reverse.values()):
        assert category in SCHEMA["$defs"]["category"]["enum"]
        assert type_ in SCHEMA["$defs"]["type"]["enum"]
    assert set(reverse.values()) <= set(forward)


def test_documentation_table_matches_the_code() -> None:
    page = (ROOT / "docs/interop/comprehend-medical.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `(\w+)` \| `(\w+)` \| `(\w+)` \|", page, re.MULTILINE)

    assert {
        (category, type_): label for category, type_, label in rows
    } == comprehend_medical._AMAZON_TO_OPENMED
    assert len(rows) == len(comprehend_medical._AMAZON_TO_OPENMED)


def test_adapter_is_registered() -> None:
    assert adapter_spec("comprehend_medical").extra == ""
    assert get_adapter("comprehend_medical") is comprehend_medical


def test_import_needs_no_cloud_sdk() -> None:
    code = (
        "import sys; import openmed.interop.comprehend_medical; "
        "assert not {'boto3', 'botocore'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
