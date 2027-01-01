# Rule-based de-identification adapters

OpenMed ships offline span-conversion adapters for three rule-based de-identification libraries: **PHILTER** (`openmed.interop.philter`), **pyDeid** (`openmed.interop.pydeid`), and **scrubadub** (`openmed.interop.scrubadub`).

Each module exposes the same three functions and accepts plain Python dictionaries, so no optional third-party package is required for span conversion or merging:

- `to_canonical(result, *, text=None, config=None)`
- `from_canonical(entities, *, config=None)`
- `merge_with_openmed(openmed_entities, external_output, *, text, config=None, use_semantic_patterns=True)`

Note that PHILTER and pyDeid currently have no in-process comparator runner in `openmed.eval.comparators`; use these adapters directly to convert or merge offline predictions.

## PHILTER (`openmed.interop.philter`)

- **Config dataclass:** `PhilterAdapterConfig(source="philter", default_confidence=1.0, preserve_philter_labels=True, allow_semantic_only_matches=False)`
- **Accepted record shapes and key aliases:** a mapping with `"phi"` (or nested `"phi"` lists), a single record, or an iterable of records/objects using `"start"` / `"beg"` / `"begin"`, `"stop"` / `"end"`, `"phi_type"` / `"type"` / `"label"` / `"entity_type"`, and `"word"` / `"text"` / `"surface"`.

### Label mapping (`_PHILTER_TO_CANONICAL` and `_CANONICAL_TO_PHILTER`)

| PHILTER label | Canonical OpenMed label |
| --- | --- |
| `AGE` | `AGE` |
| `CONTACT` | `PHONE` |
| `DATE` | `DATE` |
| `DOCTOR` | `PERSON` |
| `EMAIL` | `EMAIL` |
| `HOSPITAL` | `ORGANIZATION` |
| `ID` | `ID_NUM` |
| `LOCATION` | `LOCATION` |
| `NAME` | `PERSON` |
| `PATIENT` | `PERSON` |
| `PHONE` | `PHONE` |
| `PROFESSION` | `OCCUPATION` |
| `SSN` | `SSN` |
| `STREET` | `STREET_ADDRESS` |
| `URL` | `URL` |
| `ZIP` | `ZIPCODE` |

Reverse mapping (`_CANONICAL_TO_PHILTER`): `AGE` → `AGE`, `DATE` → `DATE`, `DATE_OF_BIRTH` → `DATE`, `EMAIL` → `EMAIL`, `ID_NUM` → `ID`, `LOCATION` → `LOCATION`, `OCCUPATION` → `PROFESSION`, `ORGANIZATION` → `HOSPITAL`, `PERSON` / `FIRST_NAME` / `LAST_NAME` → `NAME`, `PHONE` → `PHONE`, `SSN` → `SSN`, `STREET_ADDRESS` → `STREET`, `URL` → `URL`, `ZIPCODE` → `ZIP`.

```python
from openmed.interop.philter import PhilterAdapterConfig, from_canonical, merge_with_openmed, to_canonical

text = "Patient Alex Rivera lives in Boston."
philter_output = {"phi": [{"start": 8, "stop": 19, "word": "Alex Rivera", "phi_type": "PATIENT"}]}
entities = to_canonical(philter_output, text=text, config=PhilterAdapterConfig())
roundtrip = from_canonical(entities)
merged = merge_with_openmed([], philter_output, text=text)
```

## pyDeid (`openmed.interop.pydeid`)

- **Config dataclass:** `PyDeidAdapterConfig(source="pydeid", default_confidence=1.0, preserve_pydeid_types=True, allow_semantic_only_matches=False)`
- **Accepted record shapes and key aliases:** a mapping with `"phi"` (or nested `"phi"` lists), a single record, or an iterable of records/objects using `"phi_start"` / `"start"` / `"begin"`, `"phi_end"` / `"end"` / `"stop"`, `"types"` / `"type"` / `"label"` / `"entity_type"`, and `"entity"` / `"text"`.

### Label mapping (`_canonical_type` and `_CANONICAL_TO_PYDEID`)

`to_canonical` maps pyDeid type substrings (`email`, `telephone`/`phone`/`fax`, `postal`/`zip`, `address`/`street`, `hospital`/`clinic`/`facility`, `date`/`month`/`year`/`day`, `time`, `age`, `medical record`/`mrn`/`ohip`/`sin`/`identifier`/`id`, `ssn`/`social security`, `name`/`patient`/`doctor`) to `EMAIL`, `PHONE`, `ZIPCODE`, `STREET_ADDRESS`, `ORGANIZATION`, `DATE`, `TIME`, `AGE`, `ID_NUM`, `SSN`, and `PERSON`.

Reverse mapping (`_CANONICAL_TO_PYDEID`): `AGE` → `Age`, `DATE` / `DATE_OF_BIRTH` → `Date`, `EMAIL` → `Email`, `ID_NUM` → `Medical Record Number`, `LOCATION` → `Location`, `ORGANIZATION` → `Hospital Name`, `PERSON` / `FIRST_NAME` / `LAST_NAME` → `Name`, `PHONE` → `Telephone/Fax`, `SSN` → `SIN/SSN`, `STREET_ADDRESS` → `Address`, `ZIPCODE` → `Postal Code`.

```python
from openmed.interop.pydeid import PyDeidAdapterConfig, from_canonical, merge_with_openmed, to_canonical

text = "Contact Jordan Lee at 555-0100."
pydeid_output = {"phi": [{"phi_start": 8, "phi_end": 18, "entity": "Jordan Lee", "types": ["Name"]}]}
entities = to_canonical(pydeid_output, text=text, config=PyDeidAdapterConfig())
roundtrip = from_canonical(entities)
merged = merge_with_openmed([], pydeid_output, text=text)
```

## scrubadub (`openmed.interop.scrubadub`)

- **Config dataclass:** `ScrubadubAdapterConfig(source="scrubadub", default_confidence=0.0, preserve_scrubadub_types=True, allow_semantic_only_matches=False)`
- **Accepted record shapes and key aliases:** a single `Filth` object or dict, an iterable of `Filth` records, or an object/mapping with nested `"filths"` using `"beg"` / `"start"` / `"begin"`, `"end"` / `"stop"`, `"type"`, and `"text"`.
- **Credential split and recombination:** when a `credential` match carries a `match` object with named `username` and `password` regex groups, `to_canonical` emits separate `USERNAME` and `PASSWORD` entities tagged with `scrubadub_credential_field`, `scrubadub_credential_beg`, `scrubadub_credential_end`, and `scrubadub_credential_text` in `metadata`. Calling `from_canonical` recombines paired `USERNAME` and `PASSWORD` entities sharing the same credential span back into a single `"credential"` record.

### Label mapping (`_SCRUBADUB_TO_CANONICAL` and `_CANONICAL_TO_SCRUBADUB`)

| scrubadub type | Canonical OpenMed label |
| --- | --- |
| `address` | `STREET_ADDRESS` |
| `credential` | `PASSWORD` |
| `credit_card` | `CREDIT_CARD` |
| `date_of_birth` | `DATE_OF_BIRTH` |
| `drivers_licence` | `ID_NUM` |
| `email` | `EMAIL` |
| `location` | `LOCATION` |
| `name` | `PERSON` |
| `national_insurance_number` | `ID_NUM` |
| `organization` | `ORGANIZATION` |
| `phone` | `PHONE` |
| `postalcode` | `ZIPCODE` |
| `skype` | `USERNAME` |
| `social_security_number` | `SSN` |
| `tax_reference_number` | `ID_NUM` |
| `twitter` | `USERNAME` |
| `url` | `URL` |
| `vehicle_licence_plate` | `VEHICLE_REGISTRATION` |

Reverse mapping (`_CANONICAL_TO_SCRUBADUB`): `STREET_ADDRESS` → `address`, `PASSWORD` → `credential`, `CREDIT_CARD` → `credit_card`, `DATE_OF_BIRTH` → `date_of_birth`, `ID_NUM` → `drivers_licence`, `EMAIL` → `email`, `LOCATION` → `location`, `PERSON` / `FIRST_NAME` / `LAST_NAME` → `name`, `SSN` → `social_security_number`, `ORGANIZATION` → `organization`, `PHONE` → `phone`, `ZIPCODE` → `postalcode`, `USERNAME` → `twitter`, `URL` → `url`, `VEHICLE_REGISTRATION` → `vehicle_licence_plate`.

```python
from openmed.interop.scrubadub import ScrubadubAdapterConfig, from_canonical, merge_with_openmed, to_canonical

text = "Reach Samira Patel at samira@example.org."
filths = [{"beg": 22, "end": 40, "text": "samira@example.org", "type": "email"}]
entities = to_canonical(filths, text=text, config=ScrubadubAdapterConfig())
roundtrip = from_canonical(entities)
merged = merge_with_openmed([], filths, text=text)
```
