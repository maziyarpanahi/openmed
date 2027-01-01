# Microsoft Presidio adapter

`openmed.interop.presidio` converts between Microsoft Presidio
`RecognizerResult` objects and canonical OpenMed `PIIEntity` records. It also
merges Presidio findings with OpenMed detections through OpenMed's PII merger.
The adapter is local-only: it performs no network calls and never imports
Presidio unless `from_canonical` is called without `result_cls`.

Install the optional extra when you need Presidio's `RecognizerResult` type:

```bash
pip install "openmed[presidio]"
```

The adapter works without the extra when you pass your own result class or use
mapping or attribute-based result objects.

## Public API

| Name | Purpose |
| --- | --- |
| `to_canonical(result, *, text=None, config=None)` | Convert one result, a sequence of results, or any result-like object into a list of `PIIEntity` records. |
| `from_canonical(entities, *, result_cls=None, config=None)` | Convert canonical `PIIEntity` records back to Presidio result objects. Pass `result_cls` to avoid importing Presidio. |
| `merge_with_openmed(openmed_entities, presidio_results, *, text, config=None, use_semantic_patterns=True)` | Convert both sources to canonical entities and merge overlapping spans through the OpenMed merger. |
| `PresidioAdapterConfig` | Frozen dataclass with runtime conversion options. |
| `create_tool_definitions()` | Return Presidio-facing OpenMed tool definitions from the registry. |

### `PresidioAdapterConfig`

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | `"presidio"` | Value written to `metadata["adapter"]` and `metadata["source"]`. |
| `preserve_presidio_labels` | `True` | Keep the original `presidio_entity_type` when converting OpenMed entities back to Presidio results. |
| `allow_semantic_only_matches` | `False` | Passed to the OpenMed merger to permit semantic-only matches. |

## Label mapping

`to_canonical` maps these Presidio entity types to canonical OpenMed labels:

| Presidio | OpenMed |
| --- | --- |
| `PERSON` | `PERSON` |
| `PHONE_NUMBER` | `PHONE` |
| `EMAIL_ADDRESS` | `EMAIL` |
| `LOCATION` | `LOCATION` |
| `DATE_TIME` | `DATE` |
| `IP_ADDRESS` | `IP_ADDRESS` |
| `URL` | `URL` |
| `US_SSN` | `SSN` |
| `CREDIT_CARD` | `CREDIT_CARD` |
| `CRYPTO` | `BITCOIN_ADDRESS` |
| `IBAN_CODE` | `IBAN` |
| `US_DRIVER_LICENSE` | `ID_NUM` |
| `US_PASSPORT` | `ID_NUM` |
| `US_BANK_NUMBER` | `ACCOUNT_NUMBER` |
| `MEDICAL_LICENSE` | `ID_NUM` |

`from_canonical` maps canonical OpenMed labels back with these entries:

| OpenMed | Presidio |
| --- | --- |
| `PERSON`, `FIRST_NAME`, `LAST_NAME`, `MIDDLE_NAME` | `PERSON` |
| `EMAIL` | `EMAIL_ADDRESS` |
| `PHONE` | `PHONE_NUMBER` |
| `LOCATION`, `STREET_ADDRESS`, `ZIPCODE` | `LOCATION` |
| `DATE`, `DATE_OF_BIRTH`, `TIME` | `DATE_TIME` |
| `SSN` | `US_SSN` |
| `CREDIT_CARD` | `CREDIT_CARD` |
| `IBAN` | `IBAN_CODE` |
| `IP_ADDRESS` | `IP_ADDRESS` |
| `URL` | `URL` |
| `ACCOUNT_NUMBER` | `US_BANK_NUMBER` |
| `ID_NUM` | `MEDICAL_LICENSE` |

Labels without an entry are normalized with `normalize_label` and kept as is.
When `preserve_presidio_labels` is true, the original
`metadata["presidio_entity_type"]` wins over the reverse table.

## Synthetic example

The example uses invented text and a small result-like class, so it runs
without installing Presidio:

```python
from openmed.interop.presidio import (
    PresidioAdapterConfig,
    from_canonical,
    to_canonical,
)

text = "Aisha Rao"
result = {
    "entity_type": "PERSON",
    "start": 0,
    "end": 9,
    "score": 0.95,
    "text": "Aisha Rao",
}

entities = to_canonical(
    result,
    text=text,
    config=PresidioAdapterConfig(source="presidio"),
)
print([(entity.label, entity.text, entity.start, entity.end) for entity in entities])
# [('PERSON', 'Aisha Rao', 0, 9)]


class RecognizerResultLike:
    def __init__(self, entity_type, start, end, score):
        self.entity_type = entity_type
        self.start = start
        self.end = end
        self.score = score


round_trip = from_canonical(entities, result_cls=RecognizerResultLike)
print([(item.entity_type, item.start, item.end) for item in round_trip])
# [('PERSON', 0, 9)]
```

Each canonical entity carries `metadata["adapter"]`,
`metadata["source"]`, `metadata["presidio_entity_type"]`, and optional
`recognition_metadata` and `recognizer_name` values from the source result.

## Support evidence

The capability matrix row for `presidio` records the optional extra, policy,
documentation, and offline tests: [Integration Capability Matrix](matrix.md).
