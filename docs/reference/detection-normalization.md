# Detection normalization: NFKC, digit folding and the offset map

Detection patterns in OpenMed's language packs stay ASCII-oriented by default.
Normalization is **opt-in**: callers that want to match native decimal digits or
compatibility characters normalize their text first, run the existing patterns on
the returned text, and project every match back to the original string.

Offsets in `openmed.core.text_normalize` are Python code-point indexes, not UTF-8
byte offsets, matching the rest of the core package. Every example below uses
invented, synthetic text only.

## Which helper to use

| Function | Returns | When to use it |
|---|---|---|
| `normalize_unicode(text, form="NFKC")` | `str` | Fold compatibility forms (fullwidth letters, ligatures) when no source map is needed. |
| `normalize_digits(text)` | `str` | Fold the seven supported native digit sets to ASCII; length-preserving. |
| `normalize_unicode_with_offsets(text, form="NFKC")` | `(str, OffsetMap)` | Unicode fold plus a map from every output code point back to source offsets. |
| `normalize_for_detection(text, form="NFKC")` | `(str, OffsetMap)` | Recommended detection boundary: Unicode fold, then digit fold, with a map. |

`normalize_for_detection` calls `normalize_unicode_with_offsets` first and
`normalize_digits` last. Digit folding replaces one code point at a time, so it
is length-preserving and the Unicode offset map remains valid after that final
stage.

## Digit systems folded by `normalize_digits`

Read from `_DIGIT_TRANSLATION` in `openmed/core/text_normalize.py`:

| Script | Zero | Code point of zero |
|---|---|---|
| Arabic-Indic | `٠` | `U+0660` |
| Eastern Arabic-Indic (Persian) | `۰` | `U+06F0` |
| Devanagari | `०` | `U+0966` |
| Bengali | `০` | `U+09E6` |
| Thai | `๐` | `U+0E50` |
| Fullwidth | `０` | `U+FF10` |
| Telugu | `౦` | `U+0C66` |

Each system's ten decimal digits map to `0` through `9`. Letters, punctuation,
whitespace, and digits from other scripts are left unchanged. To use a different
Unicode normalization form, pass `form=` to `normalize_unicode_with_offsets` or
`normalize_for_detection`.

## Example 1: fullwidth digits

```python
from openmed.core.text_normalize import normalize_for_detection

original = "REF-０１２３"
normalized, offset_map = normalize_for_detection(original)
start = normalized.index("0123")
source_start, source_end = offset_map.to_original_span(start, start + 4)
print("normalized:", normalized)
print("source span:", (source_start, source_end), repr(original[source_start:source_end]))
```

```text
normalized: REF-0123
source span: (4, 8) '０１２３'
```

## Example 2: a ligature that changes text length

`NFKC` expands `ﬁ` (U+FB01) into two code points, `fi`. Lengths differ, so a
match offset in the normalized string cannot be used directly on the original
string. `OffsetMap.to_original_span` recovers the smallest source span covering
every source character that contributed to the match.

```python
from openmed.core.text_normalize import normalize_for_detection

original = "prefix ﬁle suffix"
normalized, offset_map = normalize_for_detection(original)
start = normalized.index("file")
source_start, source_end = offset_map.to_original_span(start, start + len("file"))
print("lengths:", len(original), "->", len(normalized))
print("normalized:", normalized)
print("source span:", (source_start, source_end), repr(original[source_start:source_end]))
print("index map:", offset_map[start : start + 2])
```

```text
lengths: 17 -> 18
normalized: prefix file suffix
source span: (7, 10) 'ﬁle'
index map: (7, 7)
```

## Example 3: a native-digit identifier

```python
from openmed.core.text_normalize import normalize_digits, normalize_for_detection

original = "ident: ۱۲۳۴۵۶"
normalized, offset_map = normalize_for_detection(original)
start = normalized.index("123456")
source_start, source_end = offset_map.to_original_span(start, start + 6)
print("length preserving:", len(normalize_digits(original)) == len(original))
print("normalized:", normalized)
print("source span:", (source_start, source_end), repr(original[source_start:source_end]))
```

```text
length preserving: True
normalized: ident: 123456
source span: (7, 13) '۱۲۳۴۵۶'
```

## Map spans back before redaction

**Always map a normalized match back to source offsets before redacting or
slicing the original text.** A detector returns `(start, end)` in the normalized
string; pass that half-open span to `offset_map.to_original_span(start, end)`
first. The result covers all contributing source characters, which is required
whenever normalization expands or composes characters. For the simple one-to-one
index form, use `offset_map[index]`; `map_span` and
`normalized_span_to_original_offsets` are aliases of `to_original_span`.
Out-of-range or reversed spans raise `ValueError`.

## How this differs from `fold_digits`

`openmed.core.anonymizer.digit_systems.fold_digits` is the anonymizer's broader
helper: it folds **every** Unicode general-category `Nd` decimal digit to ASCII
(including systems such as Myanmar that `normalize_digits` leaves alone), is
length-preserving, and pairs with `detect_digit_system` and
`render_in_source_digits` so a generated surrogate can be rendered back in the
source span's digit system, separators and grouping.

`text_normalize.normalize_digits` deliberately folds only the seven listed
scripts, keeping the detection boundary explicit and stable. Use
`normalize_for_detection` before matching; use the `digit_systems` helpers when
generating replacements for an already detected span.

## Related pages

- [Guarded Clinical Brief](../clinical/clinical-brief.md) — where detection normalization is referenced in the clinical workflow.
- [Cross-format Offset Properties](../structured/offset-properties.md) — the shared code-point offset contract across adapters.
- [Span Offset Projection](../training/synthetic/offset-projection.md) — projecting spans in synthetic data.
