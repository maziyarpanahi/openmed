# Offset Units: Scalar, UTF-8 and UTF-16

A span is a pair of offsets into a string, and the same span has different
numbers depending on what the runtime counts. OpenMed's cross-runtime contract
exchanges entity spans as half-open `[start, end)` **Unicode scalar** (code
point) offsets into the exact, unnormalized source text. Python and Swift use
that unit natively. Kotlin strings and JavaScript strings index by **UTF-16 code
units**, and byte-oriented APIs use **UTF-8 bytes**, so those runtimes convert at
the edge. The rules themselves live in the
[offset contract](https://github.com/maziyarpanahi/openmed/blob/master/openmed/core/decoding/OFFSET_CONTRACT.md).

## One sentence, three units

The synthetic sentence below has ASCII, an accented letter (`é`, precomposed
`U+00E9`), a Devanagari cluster (`क्षि`, four scalars: `U+0915 U+094D U+0937
U+093F`) and an emoji (`😀`, `U+1F600`):

```text
Patient José क्षि 😀 done
```

| Span text | Scalar | UTF-8 bytes | UTF-16 code units |
| --- | --- | --- | --- |
| `José` | `[8, 12)` | `[8, 13)` | `[8, 12)` |
| `क्षि` | `[13, 17)` | `[14, 26)` | `[13, 17)` |
| `😀` | `[18, 19)` | `[27, 31)` | `[18, 20)` |

The text before `José` is ASCII, so all three units agree there. After that they
drift apart: `é` is one scalar but two UTF-8 bytes, each Devanagari scalar is
three UTF-8 bytes but one UTF-16 unit, and the emoji is one scalar, four UTF-8
bytes and two UTF-16 units (a surrogate pair).

Only the scalar column is an OpenMed entity coordinate. UTF-8 and UTF-16 offsets
are never accepted as entity coordinates; convert them to scalar offsets first.

## Reproduce the table

This script uses the Python conversion helpers and prints the table above:

```python
from openmed.core.kit_parity import scalar_to_utf8_offset, scalar_to_utf16_offset

text = "Patient José क्षि 😀 done"

print(f"{'span':<6} {'scalar':<9} {'UTF-8':<9} {'UTF-16':<9}")
for needle in ("José", "क्षि", "😀"):
    start = text.index(needle)  # Python indexes by scalar
    end = start + len(needle)
    utf8 = (scalar_to_utf8_offset(text, start), scalar_to_utf8_offset(text, end))
    utf16 = (scalar_to_utf16_offset(text, start), scalar_to_utf16_offset(text, end))
    print(f"{needle:<6} {str((start, end)):<9} {str(utf8):<9} {str(utf16):<9}")
```

```text
span   scalar    UTF-8     UTF-16
José   (8, 12)   (8, 13)   (8, 12)
क्षि   (13, 17)  (14, 26)  (13, 17)
😀      (18, 19)  (27, 31)  (18, 20)
```

## Convert in each runtime

Each runtime below converts between scalar offsets and the unit its own strings
or byte buffers use.

### Python

Python strings already index by scalar, so entity offsets slice directly:
`text[8:12]` is `José`. Convert only when another system needs bytes or UTF-16
units. The helpers raise `KitParityError` for an offset outside the text or one
that does not fall on a scalar boundary.

```python
from openmed.core.kit_parity import (
    scalar_to_utf8_offset,
    scalar_to_utf16_offset,
    utf8_to_scalar_offset,
    utf16_to_scalar_offset,
)

scalar_to_utf8_offset(text, 18)    # 27
scalar_to_utf16_offset(text, 18)   # 18
utf8_to_scalar_offset(text, 27)    # 18
utf16_to_scalar_offset(text, 18)   # 18
```

### Swift

Swift `String` is not indexed by integers. `KitParity` converts scalar offsets to
UTF-8 and UTF-16 offsets and back; the throwing calls report an out-of-range
offset or one inside a multi-byte sequence or surrogate pair. `PostProcessing`
turns a scalar span into a Swift string range.

```swift
import OpenMedKit

let utf8 = try KitParity.utf8Offset(in: text, scalarOffset: 18)        // 27
let utf16 = try KitParity.utf16Offset(in: text, scalarOffset: 18)      // 18
let scalar = try KitParity.scalarOffset(in: text, utf8Offset: 27)      // 18
let fromUTF16 = try KitParity.scalarOffset(in: text, utf16Offset: 18)  // 18

let emoji = PostProcessing.scalarSubstring(text, start: 18, end: 19)   // "😀"
```

### Kotlin

Kotlin `String` indexes by UTF-16 code units. `UnicodeOffsetContract` converts at
the point where a JVM API needs UTF-16, and rejects an index inside a surrogate
pair or a UTF-8 byte offset inside a multi-byte sequence.

```kotlin
import com.openmed.openmedkit.UnicodeOffsetContract

val utf16 = UnicodeOffsetContract.scalarToUtf16Index(text, 18)    // 18
val utf8 = UnicodeOffsetContract.scalarToUtf8Offset(text, 18)     // 27
val scalar = UnicodeOffsetContract.utf16ToScalarOffset(text, 18)  // 18
val fromUtf8 = UnicodeOffsetContract.utf8ToScalarOffset(text, 27) // 18

val emoji = UnicodeOffsetContract.substring(text, 18, 19)         // "😀"
```

### JavaScript

The web kit works in UTF-16 code units: offsets it attaches to token output
(`alignTokenOffsets` in `js/openmedkit-web/src/offsets.ts`) are plain JavaScript
string indices, so `text.slice(start, end)` works on them. The web kit has no
scalar helper; use built-ins when you need a scalar or byte offset.

```js
const text = "Patient José क्षि 😀 done";

// UTF-16 index -> scalar offset. Do not pass an index inside a surrogate pair.
const scalarOffset = (utf16Index) => Array.from(text.slice(0, utf16Index)).length;
// Scalar offset -> UTF-16 index.
const utf16Index = (scalar) => Array.from(text).slice(0, scalar).join("").length;
// UTF-16 index -> UTF-8 byte offset.
const utf8Offset = (index) => new TextEncoder().encode(text.slice(0, index)).length;

utf16Index(19);  // 20: the end of the emoji
scalarOffset(18); // 18
utf8Offset(18);   // 27
```

## Common mistakes

- Slicing with a UTF-16 index from JavaScript or Kotlin on a scalar offset from
  Python or Swift, or the reverse. The two agree only on text where every
  character is in the Basic Multilingual Plane.
- Using UTF-8 byte offsets from a Rust, Go or database API as entity
  coordinates. Convert them first.
- Counting after normalization. Offsets always refer to the exact source text, so
  `é` written as `e` plus a combining accent is two scalars, not one.
