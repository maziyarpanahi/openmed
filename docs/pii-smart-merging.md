# PII Smart Entity Merging

## Overview

OpenMed's PII detection includes **Smart Entity Merging** to solve the common problem where tokenizers split semantic units (dates, SSN, phone numbers, etc.) into multiple fragmented tokens, resulting in incomplete entity predictions.

### The Problem

Token-level classification models often split meaningful units:

```python
# WITHOUT smart merging
result = extract_pii("DOB: 01/15/1970", use_smart_merging=False)
# Result:
# - [date] '01' (confidence: 0.711)
# - [date_of_birth] '/15/1970' (confidence: 0.751)
```

This produces **unusable fragments** for production de-identification.

### The Solution

Smart merging uses regex patterns to identify semantic units and merges fragmented predictions:

```python
# WITH smart merging (DEFAULT)
result = extract_pii("DOB: 01/15/1970", use_smart_merging=True)
# Result:
# - [date_of_birth] '01/15/1970' (confidence: 0.731)
```

Now fragmented predictions are merged into complete semantic entities for
downstream validation.

---

## How It Works

### 1. Regex-Based Semantic Unit Detection

The system uses comprehensive regex patterns to identify PII entities:

```python
from openmed import find_semantic_units

text = "Patient: John Doe, DOB: 01/15/1970, SSN: 123-45-6789, Phone: (555) 123-4567"
units = find_semantic_units(text)

# Output:
# [(17, 27, 'date'),       # '01/15/1970'
#  (34, 45, 'ssn'),        # '123-45-6789'
#  (54, 68, 'phone_number')] # '(555) 123-4567'
```

**Supported Patterns:**
- **Dates**: `MM/DD/YYYY`, `YYYY-MM-DD`, `DD-MM-YYYY`, `Month DD, YYYY`
- **SSN**: `XXX-XX-XXXX`, `XXX XX XXXX`
- **Phone**: `(XXX) XXX-XXXX`, `XXX-XXX-XXXX`, `XXXXXXXXXX`
- **Email**: Standard email format
- **Credit Card**: `XXXX-XXXX-XXXX-XXXX`
- **IP Addresses**: IPv4 and IPv6
- **MAC Addresses**: `XX:XX:XX:XX:XX:XX`
- **URLs**: Web addresses
- **Street Addresses**: Number + Street Name
- **ZIP Codes**: `XXXXX` or `XXXXX-XXXX`
- **Medical Record Numbers**: Common MRN formats

### 2. Model Prediction Aggregation

For each semantic unit, the system:
1. Finds all model predictions that overlap with the unit
2. Calculates the **dominant label** (most frequently predicted)
3. If there's a tie, selects the label with **highest average confidence**
4. Merges all fragments into a single entity

```python
from openmed import calculate_dominant_label

# Example: Date split into 3 tokens
predictions = [
    {'entity_type': 'date', 'score': 0.7},
    {'entity_type': 'date_of_birth', 'score': 0.9},
    {'entity_type': 'date_of_birth', 'score': 0.8}
]

dominant_label, avg_conf = calculate_dominant_label(predictions)
# Result: ('date_of_birth', 0.8)
# Reason: date_of_birth appears 2 times vs date 1 time
```

### 3. Label Specificity Hierarchy

When choosing between labels, the system prefers **more specific** labels:

```python
# Hierarchy examples:
'date_of_birth' > 'date'          # date_of_birth is more specific
'first_name' > 'name'             # first_name is more specific
'ssn' > 'id'                      # ssn is more specific
'street_address' > 'address'      # street_address is more specific
'phone_number' > 'phone'          # phone_number is more specific
```

---

## API Reference

### `extract_pii()` with Smart Merging

```python
from openmed import extract_pii

result = extract_pii(
    text="Patient: John Doe, DOB: 01/15/1970, SSN: 123-45-6789",
    model_name="pii_superclinical_large",
    confidence_threshold=0.5,
    use_smart_merging=True  # DEFAULT: True (recommended)
)

for entity in result.entities:
    print(f"{entity.label}: {entity.text} (confidence: {entity.confidence:.3f})")
```

**Parameters:**
- `use_smart_merging` (bool): Enable regex-based semantic unit merging
  - **Default**: `True` (recommended for production)
  - Set to `False` to get raw model predictions

### `deidentify()` with Smart Merging

```python
from openmed import deidentify

result = deidentify(
    text="Patient: Jane Doe, DOB: 01/15/1970, SSN: 987-65-4321",
    method="mask",
    model_name="pii_superclinical_large",
    confidence_threshold=0.7,
    use_smart_merging=True  # DEFAULT: True
)

print(result.deidentified_text)
# Output: "Patient: [first_name] [last_name], DOB: [date_of_birth], SSN: [ssn]"
```

**Without smart merging:**
```
"Patient: [first_name] [last_name], DOB: [date][date_of_birth], SSN: [ssn]"
#                                          ^^^^^ Fragmented!
```

### Merging adjacent name and address fragments (opt-in)

Token classifiers often return one span for each fragment of an identifier:
`first_name` and `last_name`, or `city`, `state` and `postcode`. Pass
`merge_adjacent_spans=True` to `extract_pii()`, `deidentify()` or `Pipeline` to
join such fragments into one span. The option is off by default and is a
smart-merging step, so it needs `use_smart_merging=True`.

```python
from openmed import extract_pii

text = (
    "Seen by Dr. Maria J. Delgado-Ruiz.\n"
    "Next visit with Ravi Menon. Lena Fischer will call."
)

result = extract_pii(text)
# first_name 'Maria'      last_name 'Delgado-Ruiz'
# first_name 'Ravi'       last_name 'Menon'
# first_name 'Lena'       last_name 'Fischer'

result = extract_pii(text, merge_adjacent_spans=True)
# first_name 'Maria J. Delgado-Ruiz'
# last_name  'Ravi Menon'
# last_name  'Lena Fischer'
```

Two neighbouring spans are joined only when all of these hold:

- Both labels are in the same family: names (`PERSON`, `FIRST_NAME`,
  `LAST_NAME`, `MIDDLE_NAME`, `PREFIX`), street address (`STREET_ADDRESS`,
  `BUILDING_NUMBER`) or geographic subdivision (`LOCATION`, `ZIPCODE`). A
  family never crosses a policy class, so a street address is not joined with
  the city and ZIP code next to it.
- The text between them is at most four characters of whitespace around at
  most one of `, . - /`, or, for names, one capital initial such as ` J. `.
- The text between them has no line break and no sentence end. `!`, `?` and a
  full stop followed by whitespace end a sentence. The full stop after a single
  capital letter is read as an initial. So `Maria J. Ruiz` is joined, and the
  two names in `Seen by John. Mary came later.` stay separate.
- Neither span overlaps another span.

The joined span keeps the label of its highest-scoring fragment and records
`adjacent_span_merge` (`family` and `fragments`) in `entity.metadata`.

With `deidentify()` the whole identifier is redacted as one span, so the text
between two fragments is no longer left in the output:

```python
from openmed import deidentify

text = "Patient seen by Maria J. Delgado-Ruiz today.\nAttending: Omar Haddad"

print(deidentify(text).deidentified_text)
# Patient seen by [FIRST_NAME] J. [LAST_NAME] today.
# Attending: [FIRST_NAME] [LAST_NAME]

print(deidentify(text, merge_adjacent_spans=True).deidentified_text)
# Patient seen by [PERSON] today.
# Attending: [PERSON]
```

- `method="mask"` writes one placeholder. A joined first name and last name
  is written as `[PERSON]`. Any other joined span uses the label of its
  highest-scoring fragment.
- `method="replace"` draws one surrogate for the joined span instead of one
  for each fragment. A joined first name and last name gets a full person
  name.
- `keep_mapping=True` stores one entry for the joined span.
- With a `policy`, two fragments are joined only when the policy gives both
  labels the same action. Every bundled profile does.

The merge is the last step on both paths. It runs after every detector, after
thresholds and, in the pipeline, after arbitration and the safety sweep. So it
never changes which fragments are detected. It only adds the text between
joined fragments to the span.

The gap is always read from the text that you pass in. The de-identification
pipeline collapses each whitespace run to one space before detection, but the
merge step reads the gap from the original text through the offset map. A line
break or a long run of spaces in your text stops the merge in `deidentify()`
the same way as in `extract_pii()`.

Known limits:

- Two different people in a comma list on one line, such as
  `John Smith, Mary Jones`, are joined when the detector returns `Smith` and
  `Mary` as neighbouring name fragments. The text has no line break and no
  sentence end there. Keep the option off for such lists.
- The merge step joins the spans that the detector returns. It does not split
  them. If the model returns one span that already crosses a line break, the
  span stays as it is, with the option on or off.

### Advanced: Custom Patterns

You can define custom PII patterns:

```python
from openmed import PIIPattern, merge_entities_with_semantic_units

# Define custom patterns
custom_patterns = [
    PIIPattern(
        pattern=r'\b\d{6}-\d{4}\b',  # Custom employee ID format
        entity_type='employee_id',
        priority=10
    ),
    PIIPattern(
        pattern=r'\bPID-\d{8}\b',  # Patient ID format
        entity_type='patient_id',
        priority=9
    ),
]

# Use with merging
entities = [...]  # Your model predictions
merged = merge_entities_with_semantic_units(
    entities,
    text,
    patterns=custom_patterns
)
```

### Pattern Priority

Patterns are checked in **priority order** (highest first). If multiple patterns match overlapping text, the **higher priority** pattern wins:

```python
PIIPattern(r'\b\d{4}-\d{2}-\d{2}\b', 'date', priority=10)  # Checked first
PIIPattern(r'\b\d{1,2}/\d{1,2}/\d{4}\b', 'date', priority=9)  # Checked second
PIIPattern(r'\b\d{5}\b', 'postcode', priority=7)  # Lower priority
```

---

## Examples

### Example 1: Clinical Note De-identification

```python
from openmed import deidentify

clinical_note = """
Patient Name: Dr. Sarah Johnson
Date of Birth: 03/15/1975
Social Security: 123-45-6789
Medical Record #: MRN-87654321
Contact: (555) 987-6543
Email: sarah.johnson@email.com
Address: 456 Oak Avenue, Boston, MA 02115
Appointment: 12/20/2024 at 2:30 PM
"""

result = deidentify(
    clinical_note,
    method="mask",
    model_name="pii_superclinical_large",
    confidence_threshold=0.6,
    use_smart_merging=True  # Ensures dates and SSN are not fragmented
)

print(result.deidentified_text)
```

**Output:**
```
Patient Name: [occupation] [first_name] [last_name]
Date of Birth: [date_of_birth]
Social Security: [ssn]
Medical Record #: [medical_record_number]
Contact: [phone_number]
Email: [email]
Address: [street_address], [city], [state] [postcode]
Appointment: [date] at [time]
```

### Example 2: Batch Processing with Smart Merging

```python
from openmed import BatchProcessor

processor = BatchProcessor(
    operation="extract_pii",
    model_name="pii_superclinical_large",
    confidence_threshold=0.6,
    use_smart_merging=True  # Will be applied to all texts
)

texts = [
    "Patient: John Doe, DOB: 01/15/1970",
    "SSN: 123-45-6789, Phone: (555) 123-4567",
    "Email: john@example.com, Address: 123 Main St"
]

results = processor.process_texts(texts)

for i, item in enumerate(results.items):
    if item.success:
        print(f"Text {i+1}: {len(item.result.entities)} complete entities extracted")
```

### Example 3: Comparing With and Without Smart Merging

```python
from openmed import extract_pii

text = "Appointment on 01/15/2024 for patient with SSN 123-45-6789"

# WITHOUT smart merging
result_old = extract_pii(text, use_smart_merging=False)
print("Without smart merging:")
for e in result_old.entities:
    print(f"  {e.label}: '{e.text}'")
# Output:
#   date: '01'
#   date: '/15/2024'  ← FRAGMENTED!
#   ssn: '123-45-6789'

# WITH smart merging
result_new = extract_pii(text, use_smart_merging=True)
print("\nWith smart merging:")
for e in result_new.entities:
    print(f"  {e.label}: '{e.text}'")
# Output:
#   date: '01/15/2024'  ← COMPLETE!
#   ssn: '123-45-6789'
```

---

## Performance Considerations

### Computational Cost

Smart merging adds minimal overhead:
- **Regex matching**: O(n) where n = text length
- **Entity merging**: O(m) where m = number of entities
- **Total overhead**: ~5-10% additional processing time

For a 1000-word clinical note:
- Without smart merging: ~1.2 seconds
- With smart merging: ~1.3 seconds (+8%)

**Recommendation**: The performance cost is negligible compared to the production value of complete entities.

### When to Disable

Consider disabling smart merging (`use_smart_merging=False`) only when:
1. You need **raw token-level** predictions for analysis
2. You're building a **custom post-processor**
3. You're **debugging** model predictions

For **production de-identification**, always use `use_smart_merging=True` (default).

---

## Troubleshooting

### Issue: Date still fragmented

**Cause**: The date format is not covered by default patterns.

**Solution**: Add custom pattern:

```python
from openmed import PIIPattern, merge_entities_with_semantic_units

custom_patterns = [
    PIIPattern(r'\b\d{2}\.\d{2}\.\d{4}\b', 'date', priority=10),  # DD.MM.YYYY
]

result = extract_pii(text, use_smart_merging=True)
# Then manually apply custom patterns
```

### Issue: Wrong label selected

**Cause**: Dominant label selection picked the wrong type.

**Solution**: Adjust `prefer_model_labels` parameter:

```python
from openmed import merge_entities_with_semantic_units

merged = merge_entities_with_semantic_units(
    entities,
    text,
    prefer_model_labels=False  # Prefer regex pattern labels over model
)
```

### Issue: Entities merged incorrectly

**Cause**: Regex pattern is too broad.

**Solution**: Make pattern more specific or increase priority of other patterns:

```python
# Bad: Too broad
PIIPattern(r'\b\d+\b', 'number', priority=5)  # Matches everything!

# Good: Specific
PIIPattern(r'\b\d{3}-\d{2}-\d{4}\b', 'ssn', priority=10)
```

---

## Best Practices

### ✅ DO

1. **Use smart merging by default** for production de-identification
2. **Test with representative data** to ensure patterns cover your use cases
3. **Monitor merged entities** to verify label selection is correct
4. **Add custom patterns** for domain-specific PII formats

### ❌ DON'T

1. **Don't disable** smart merging for production without good reason
2. **Don't use overly broad** regex patterns
3. **Don't forget to validate** date formats specific to your region
4. **Don't rely solely** on regex - the model provides valuable context

---

## Technical Details

### Merging Algorithm

```
1. IDENTIFY semantic units using regex patterns
   ├─ Sort patterns by priority (highest first)
   ├─ Check for overlaps (higher priority wins)
   └─ Store units: [(start, end, entity_type), ...]

2. AGGREGATE model predictions
   ├─ For each semantic unit:
   │   ├─ Find overlapping model predictions
   │   ├─ Calculate dominant label (most frequent)
   │   ├─ If tie: select highest avg confidence
   │   └─ Create merged entity with full span
   └─ Add non-overlapping predictions as-is

3. FINALIZE
   ├─ Sort merged entities by start position
   └─ Return complete entity list
```

### Label Selection Logic

```python
def select_label(predictions):
    # Count frequency
    label_counts = Counter(p.label for p in predictions)
    max_count = max(label_counts.values())

    # Get candidates with max count
    candidates = [l for l, c in label_counts.items() if c == max_count]

    if len(candidates) == 1:
        return candidates[0]

    # Tie-breaker: highest average confidence
    avg_confidences = {
        label: mean(p.confidence for p in predictions if p.label == label)
        for label in candidates
    }
    return max(avg_confidences, key=avg_confidences.get)
```

---

## Related Documentation

- [Model Registry](./model-registry.md)
- [Analyze Text Helper](./analyze-text.md)
- [REST Service (MVP)](./rest-service.md)
- [Batch Processing](./batch-processing.md)
- [Examples & Recipes](./examples.md)

---

## Changelog

### v0.5.0 (2026-01-12)
- ✨ **NEW**: Smart entity merging with regex-based semantic unit detection
- ✨ Added `use_smart_merging` parameter to `extract_pii()` and `deidentify()` (default: True)
- ✨ Added `merge_entities_with_semantic_units()` function
- ✨ Added `find_semantic_units()` and `calculate_dominant_label()` utilities
- ✨ Added comprehensive PII regex patterns (dates, SSN, phone, email, etc.)
- ✨ Exported merging utilities from `openmed` package
- 🐛 **FIXED**: Fragmented date entities (e.g., '01' + '/15/1970' → '01/15/1970')
- 🐛 **FIXED**: Incorrect de-identification output with multiple placeholders per entity
- 🐛 **FIXED**: Entity position mismatch when input text has leading/trailing whitespace
- ✅ **TESTED**: All five documented fixture cases pass
- 📚 Added comprehensive documentation and examples
