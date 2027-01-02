# Amazon Comprehend Medical Responses

`openmed.interop.comprehend_medical` converts stored `DetectEntitiesV2` and
`DetectPHI` response JSON into OpenMed spans, and renders OpenMed spans in the
same response shape. It works on JSON you already have: it imports no cloud SDK
and makes no network call.

```python
from openmed.interop.comprehend_medical import from_canonical, to_canonical

note = "No cough."
response = {
    "Entities": [
        {
            "Id": 0,
            "BeginOffset": 3,
            "EndOffset": 8,
            "Score": 0.98,
            "Text": "cough",
            "Category": "MEDICAL_CONDITION",
            "Type": "DX_NAME",
            "Traits": [{"Name": "NEGATION", "Score": 0.95}],
        }
    ],
    "UnmappedAttributes": [],
    "ModelVersion": "2.4.0",
}

spans = to_canonical(response, text=note)
assert spans[0].label == "CONDITION"
assert spans[0].metadata["clinical_context"]["negation"] == "negated"
assert from_canonical(spans, text=note) == response
```

Pass `text` whenever you have the note. Every span is then compared with the text
at its offsets, and offsets after an emoji are converted correctly.

## Offsets

Both sides count from zero with an exclusive end, but an emoji can be counted
differently. OpenMed spans use Unicode code points, where an emoji is one position.
Amazon's API reference says the same, but AWS's published
[DetectPHI test](https://github.com/aws/aws-emulator-evaluation-suite/blob/main/behavioral/comprehendmedical/check_detect_phi_offsets_count_utf16_code_units.py)
shows UTF-16 code units, where an emoji is two positions. Accented letters count as
one position in both.

- With `text`, `to_canonical` reads offsets as UTF-16 units. If a span then does not
  match the text, it tries code points for the whole response. Offsets that match
  neither, such as UTF-8 byte offsets, are rejected.
- With `text`, `from_canonical` writes UTF-16 units. Spans converted from a note with
  an emoji cannot be rendered without it.
- Without `text`, offsets are copied as they are. They are wrong after an emoji or
  any other character outside the Basic Multilingual Plane.

## What a span holds

| Location | Content |
| --- | --- |
| `label`, `confidence`, `start`, `end`, `text` | OpenMed label, Amazon score, offsets and surface text |
| `metadata["comprehend_medical"]` | Amazon ID, category, type, traits with scores, and links to parent entities |
| `metadata["clinical_context"]` | Assertion status |
| `metadata["conversion_notes"]` | Typed notes, present only when something needs attention |

Each attribute, such as a dosage, becomes its own span. Its `links` list holds the
parent `entity_id` and `entity_type`, `relationship_type` and `relationship_score`.
An attribute that belongs to several entities becomes one span with several links.

Amazon lists a time expression once for each thing it dates, always with the same ID
but sometimes with different types. For example, one date can be both a
`TIME_TO_DX_NAME` and a `TIME_TO_TEST_NAME`. These entries become one span per type,
and `from_canonical` lists them once per link again.

## Category and type mapping

"Closest" marks an OpenMed label that is narrower or broader than Amazon's type.
"None" marks a type without an OpenMed equivalent: the span is kept as `OTHER` with
a `no_equivalent_label` note. Amazon's own names are always kept in the metadata.

| Amazon category | Amazon type | OpenMed label | Match |
| --- | --- | --- | --- |
| `ANATOMY` | `SYSTEM_ORGAN_SITE` | `BODY_SITE` | Exact |
| `ANATOMY` | `DIRECTION` | `LATERALITY` | Closest; also covers upper, lower, anterior and similar |
| `BEHAVIORAL_ENVIRONMENTAL_SOCIAL` | `ALCOHOL_CONSUMPTION` | `SUBSTANCE` | Closest; the substance is not named separately |
| `BEHAVIORAL_ENVIRONMENTAL_SOCIAL` | `ALLERGIES` | `ALLERGEN` | Exact |
| `BEHAVIORAL_ENVIRONMENTAL_SOCIAL` | `AMOUNT` | `USE_QUANTITY` | Exact |
| `BEHAVIORAL_ENVIRONMENTAL_SOCIAL` | `DURATION` | `DURATION` | Exact |
| `BEHAVIORAL_ENVIRONMENTAL_SOCIAL` | `FREQUENCY` | `FREQUENCY` | Exact |
| `BEHAVIORAL_ENVIRONMENTAL_SOCIAL` | `GENDER` | `GENDER` | Exact |
| `BEHAVIORAL_ENVIRONMENTAL_SOCIAL` | `RACE_ETHNICITY` | `ETHNICITY` | Exact |
| `BEHAVIORAL_ENVIRONMENTAL_SOCIAL` | `REC_DRUG_USE` | `SUBSTANCE` | Closest; the substance is not named separately |
| `BEHAVIORAL_ENVIRONMENTAL_SOCIAL` | `TOBACCO_USE` | `SUBSTANCE` | Closest; the substance is not named separately |
| `MEDICAL_CONDITION` | `ACUITY` | `OTHER` | **None**; onset or course, not severity |
| `MEDICAL_CONDITION` | `DIRECTION` | `LATERALITY` | Closest; also covers upper, lower, anterior and similar |
| `MEDICAL_CONDITION` | `DX_NAME` | `CONDITION` | Exact |
| `MEDICAL_CONDITION` | `QUALITY` | `OTHER` | **None**; any description, such as stage or grade |
| `MEDICAL_CONDITION` | `SYSTEM_ORGAN_SITE` | `BODY_SITE` | Exact |
| `MEDICATION` | `BRAND_NAME` | `MEDICATION` | Exact |
| `MEDICATION` | `DOSAGE` | `DOSAGE` | Exact |
| `MEDICATION` | `DURATION` | `DURATION` | Exact |
| `MEDICATION` | `FORM` | `FORM` | Exact |
| `MEDICATION` | `FREQUENCY` | `FREQUENCY` | Exact |
| `MEDICATION` | `GENERIC_NAME` | `MEDICATION` | Exact |
| `MEDICATION` | `RATE` | `OTHER` | **None**; not `DOSAGE`: speed is not amount |
| `MEDICATION` | `ROUTE_OR_MODE` | `ROUTE` | Exact |
| `MEDICATION` | `STRENGTH` | `STRENGTH` | Exact |
| `PROTECTED_HEALTH_INFORMATION` | `ADDRESS` | `LOCATION` | Closest; also covers facilities and wards |
| `PROTECTED_HEALTH_INFORMATION` | `AGE` | `AGE` | Exact |
| `PROTECTED_HEALTH_INFORMATION` | `DATE` | `DATE` | Exact |
| `PROTECTED_HEALTH_INFORMATION` | `EMAIL` | `EMAIL` | Exact |
| `PROTECTED_HEALTH_INFORMATION` | `ID` | `ID_NUM` | Closest; also covers biometric values |
| `PROTECTED_HEALTH_INFORMATION` | `NAME` | `PERSON` | Exact |
| `PROTECTED_HEALTH_INFORMATION` | `PHONE_OR_FAX` | `PHONE` | Exact |
| `PROTECTED_HEALTH_INFORMATION` | `PROFESSION` | `OCCUPATION` | Closest; also covers employers |
| `PROTECTED_HEALTH_INFORMATION` | `URL` | `URL` | Exact |
| `TEST_TREATMENT_PROCEDURE` | `PROCEDURE_NAME` | `PROCEDURE` | Exact |
| `TEST_TREATMENT_PROCEDURE` | `TEST_NAME` | `LAB_TEST` | Closest; also covers imaging and rating scales |
| `TEST_TREATMENT_PROCEDURE` | `TEST_UNIT` | `UNIT` | Exact |
| `TEST_TREATMENT_PROCEDURE` | `TEST_UNITS` | `UNIT` | Exact |
| `TEST_TREATMENT_PROCEDURE` | `TEST_VALUE` | `LAB_VALUE` | Closest; also covers non-laboratory results |
| `TEST_TREATMENT_PROCEDURE` | `TREATMENT_NAME` | `PROCEDURE` | Closest; also covers therapies and drug groups |
| `TIME_EXPRESSION` | `TIME_TO_DX_NAME` | `DATE` | Closest; may be relative, such as "yesterday" |
| `TIME_EXPRESSION` | `TIME_TO_MEDICATION_NAME` | `DATE` | Closest; may be relative, such as "yesterday" |
| `TIME_EXPRESSION` | `TIME_TO_PROCEDURE_NAME` | `DATE` | Closest; may be relative, such as "yesterday" |
| `TIME_EXPRESSION` | `TIME_TO_TEST_NAME` | `DATE` | Closest; may be relative, such as "yesterday" |
| `TIME_EXPRESSION` | `TIME_TO_TREATMENT_NAME` | `DATE` | Closest; may be relative, such as "yesterday" |

## Trait mapping

Assertion status starts as `recent`, `certain`, `affirmed` and `patient`. Traits
change it as follows. It is set on conditions, medications, tests, allergies and
substance use, and on any other span whose traits change it.

| Amazon trait | Assertion status |
| --- | --- |
| `NEGATION` | `negation="negated"` |
| `PAST_HISTORY` | `temporality="historical"` |
| `HYPOTHETICAL` | `temporality="hypothetical"`, `certainty="uncertain"` |
| `LOW_CONFIDENCE` | `certainty="uncertain"` |
| `PERTAINS_TO_FAMILY` | `experiencer="family"` |
| `FUTURE` | **No equivalent.** Set to `temporality="hypothetical"` so a planned event is not read as one that happened, with a `no_equivalent_trait` note |
| `SIGN`, `SYMPTOM`, `DIAGNOSIS` | **No equivalent:** they describe the kind of finding. Status is unchanged; the trait is kept in the metadata with a `no_equivalent_trait` note |

`HYPOTHETICAL` and `FUTURE` win over `PAST_HISTORY`.

## Conversion notes

Each note is a mapping with a stable `code` from `ConversionNoteCode` and the
Amazon `field` it concerns, such as `Type` or `Traits[0]`. Notes never contain
source text.

| Code | Meaning |
| --- | --- |
| `no_equivalent_label` | Known type without an OpenMed label |
| `no_equivalent_trait` | Known trait without an exact assertion status |
| `unknown_category` | Category this adapter does not know; kept as `OTHER` |
| `unknown_type` | Unknown type in a known category; kept as `OTHER` |
| `unknown_trait` | Unknown trait; kept in the metadata |

An unknown type in `PROTECTED_HEALTH_INFORMATION` becomes `ID_NUM` rather than
`OTHER`, because privacy policies treat `OTHER` as a clinical concept and would
leave the identifier in place.

## Rendering OpenMed results

`from_canonical` keeps the Amazon IDs, types, traits and links of converted spans.
If you change a label or assertion status first, your value wins.

- Spans from OpenMed models are mapped by label. Amazon has no type for some labels:
  these raise an error, or are left out with `skip_unmapped=True`.
- A dosage, strength or similar span without a parent goes to
  `UnmappedAttributes`, because Amazon never reports these as entities.
- Traits made from OpenMed assertion status get a score of `1.0`, because
  OpenMed's assertion status has no score.
- `ModelVersion` is `"0.0.0"` unless you set it or all spans share a stored one. A
  response without entities has no span to store it, so set it yourself.
- Use `operation="DetectPHI"` for a response with identifiers only.

## Limits

- `PaginationToken` is not kept. Convert every page of a truncated result.
- Response fields that are not in Amazon's documented shape are ignored.
- An attribute stored without a `Category` takes the category of the entity with its
  ID, or else its parent's. The rendered response includes it.
- The repeated entries of a time expression may be listed in a different order.
- Different entities that share an ID are rejected. This happens when results of
  several operations, such as `InferICD10CM`, were merged into one list.
- Spans hold source text in memory, like the response they came from. Errors name
  the field and position only.

Converted spans keep Amazon's predictions as they are. They are not reviewed
findings and must not trigger clinical decisions on their own.

Field names and types follow the Amazon Comprehend Medical
[API reference](https://docs.aws.amazon.com/comprehend-medical/latest/api/API_DetectEntitiesV2.html)
and [developer guide](https://docs.aws.amazon.com/comprehend-medical/latest/dev/textanalysis-entitiesv2.html).
