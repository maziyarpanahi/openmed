from __future__ import annotations

from dataclasses import dataclass

import pytest

from openmed.core.pii import PIIEntity
from openmed.interop import get_adapter, presidio


@dataclass
class RecognizerResultLike:
    entity_type: str
    start: int
    end: int
    score: float
    recognizer_name: str = "fake-recognizer"


GOLDEN_TEXT = "John Doe emailed jane@example.com from 123 Main Street on 2024-01-02."
GOLDEN_RESULTS = [
    RecognizerResultLike("PERSON", 0, 8, 0.98),
    RecognizerResultLike("EMAIL_ADDRESS", 17, 33, 0.99),
    RecognizerResultLike("LOCATION", 39, 54, 0.91),
    RecognizerResultLike("DATE_TIME", 58, 68, 0.88),
]


def test_registry_loads_presidio_adapter_lazily():
    adapter = get_adapter("presidio")

    assert adapter is presidio
    assert hasattr(adapter, "to_canonical")


def test_to_canonical_preserves_offsets_and_uses_canonical_labels():
    entities = presidio.to_canonical(GOLDEN_RESULTS, text=GOLDEN_TEXT)

    assert [entity.label for entity in entities] == [
        "PERSON",
        "EMAIL",
        "LOCATION",
        "DATE",
    ]
    assert [entity.text for entity in entities] == [
        "John Doe",
        "jane@example.com",
        "123 Main Street",
        "2024-01-02",
    ]
    assert [(entity.start, entity.end) for entity in entities] == [
        (item.start, item.end) for item in GOLDEN_RESULTS
    ]
    assert all(entity.metadata["adapter"] == "presidio" for entity in entities)


def test_from_canonical_round_trip_preserves_presidio_labels():
    entities = presidio.to_canonical(GOLDEN_RESULTS, text=GOLDEN_TEXT)

    round_tripped = presidio.from_canonical(
        entities,
        result_cls=RecognizerResultLike,
    )

    assert [item.entity_type for item in round_tripped] == [
        item.entity_type for item in GOLDEN_RESULTS
    ]
    assert [
        entity.label
        for entity in presidio.to_canonical(round_tripped, text=GOLDEN_TEXT)
    ] == [entity.label for entity in entities]


def test_merge_with_openmed_routes_through_merger_and_resolves_overlaps(monkeypatch):
    calls = []

    def fake_merge(entities, text, **kwargs):
        calls.append((entities, text, kwargs))
        return entities

    monkeypatch.setattr(presidio, "merge_entities_with_semantic_units", fake_merge)
    openmed_entity = PIIEntity(
        text="John",
        label="PERSON",
        entity_type="PERSON",
        start=0,
        end=4,
        confidence=0.70,
    )
    presidio_entity = RecognizerResultLike("PERSON", 0, 8, 0.95)

    merged = presidio.merge_with_openmed(
        [openmed_entity],
        [presidio_entity],
        text=GOLDEN_TEXT,
    )

    assert calls
    assert len(merged) == 1
    assert merged[0].text == "John Doe"
    assert merged[0].label == "PERSON"
    assert merged[0].start == 0
    assert merged[0].end == 8


COUNTRY_TYPES = {
    "ID_NUM": (
        "AU_ABN",
        "AU_ACN",
        "AU_MEDICARE",
        "AU_TFN",
        "CA_SIN",
        "DE_HANDELSREGISTER",
        "DE_HEALTH_INSURANCE",
        "DE_ID_CARD",
        "DE_PASSPORT",
        "DE_SOCIAL_SECURITY",
        "DE_TAX_ID",
        "DE_TAX_NUMBER",
        "ES_NIE",
        "ES_NIF",
        "ES_PASSPORT",
        "FI_PERSONAL_IDENTITY_CODE",
        "IN_AADHAAR",
        "IN_GSTIN",
        "IN_PAN",
        "IN_PASSPORT",
        "IN_VOTER",
        "IT_DRIVER_LICENSE",
        "IT_FISCAL_CODE",
        "IT_IDENTITY_CARD",
        "IT_PASSPORT",
        "IT_VAT_CODE",
        "KR_BRN",
        "KR_DRIVER_LICENSE",
        "KR_FRN",
        "KR_PASSPORT",
        "KR_RRN",
        "NG_NIN",
        "PH_PASSPORT",
        "PH_TIN",
        "PH_UMID",
        "PL_PESEL",
        "SE_ORGANISATIONSNUMMER",
        "SE_PERSONNUMMER",
        "SG_NRIC_FIN",
        "SG_UEN",
        "TH_TNIN",
        "TR_NATIONAL_ID",
        "UK_DRIVING_LICENCE",
        "UK_NHS",
        "UK_NINO",
        "UK_PASSPORT",
        "US_CLAIM_NUMBER",
        "US_HEALTH_INSURANCE_MEMBER_ID",
        "US_ITIN",
        "US_MBI",
        "US_NPI",
        "US_PRESCRIPTION_NUMBER",
        "US_PRIOR_AUTHORIZATION_NUMBER",
        "US_PROVIDER_TAX_ID",
        "US_REFERRAL_NUMBER",
        "ZA_COMPANY_REGISTRATION",
        "ZA_DRIVER_LICENSE",
        "ZA_ID_NUMBER",
        "ZA_INCOME_TAX_NUMBER",
        "ZA_PASSPORT",
        "ZA_TRAFFIC_REGISTER_NUMBER",
        "ZA_VAT_NUMBER",
    ),
    "ZIPCODE": (
        "CA_POSTAL_CODE",
        "DE_PLZ",
        "UK_POSTCODE",
    ),
    "VEHICLE_REGISTRATION": (
        "DE_KFZ",
        "IN_VEHICLE_REGISTRATION",
        "NG_VEHICLE_REGISTRATION",
        "TR_LICENSE_PLATE",
        "UK_VEHICLE_REGISTRATION",
        "ZA_LICENSE_PLATE",
    ),
    "PHONE": (
        "ZA_MOBILE_NUMBER",
        "ZA_TELEPHONE_NUMBER",
    ),
}


@pytest.mark.parametrize(
    ("entity_type", "label"),
    [(item, label) for label, items in COUNTRY_TYPES.items() for item in items],
)
def test_country_specific_types_round_trip_through_canonical_labels(entity_type, label):
    result = {"entity_type": entity_type, "start": 0, "end": 3, "score": 0.5}

    entities = presidio.to_canonical(result, text="abc")
    round_tripped = presidio.from_canonical(entities, result_cls=RecognizerResultLike)

    assert [entity.label for entity in entities] == [label]
    assert [item.entity_type for item in round_tripped] == [entity_type]


def test_nrp_has_no_canonical_label():
    result = {"entity_type": "NRP", "start": 0, "end": 3, "score": 0.5}

    assert presidio.to_canonical(result)[0].label == "OTHER"
