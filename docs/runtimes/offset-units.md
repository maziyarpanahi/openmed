# Span offset units: scalar, UTF-8 and UTF-16

OpenMed entity spans are half-open `[start, end)` offsets in **Unicode scalar
values** (code points) into the exact, unnormalized source string. The same
span has different numbers in UTF-8 byte units and in UTF-16 code units.
Python string indices and Swift `String.UnicodeScalarView` indices are scalar
indices. Kotlin `String` indices and JavaScript string indices are UTF-16 code
units.

Use scalar offsets in portable results and convert only at the runtime
boundary. Never mix units in one span, and never accept UTF-8 or UTF-16 offsets
as entity coordinates.

## One sentence in three units

Synthetic sentence:

```text
Dr. Rao saw क्षि at café 😀
```

The sentence has 26 Unicode scalars, 38 UTF-8 bytes, and 27 UTF-16 code units.
`क्षि` is four scalars in one grapheme cluster; `é` is two UTF-8 bytes; `😀` is
one scalar, four UTF-8 bytes, and two UTF-16 code units.

| Span | Scalar `[start, end)` | UTF-8 bytes `[start, end)` | UTF-16 code units `[start, end)` |
| --- | --- | --- | --- |
| `Dr. Rao` | `[0, 7)` | `[0, 7)` | `[0, 7)` |
| `क्षि` | `[12, 16)` | `[12, 24)` | `[12, 16)` |
| `café` | `[20, 24)` | `[28, 33)` | `[20, 24)` |
| `😀` | `[25, 26)` | `[34, 38)` | `[25, 27)` |

This Python script reproduces the table:

```python
from openmed.core.kit_parity import scalar_to_utf8_offset, scalar_to_utf16_offset

text = "Dr. Rao saw क्षि at café 😀"
print(len(text), len(text.encode("utf-8")), len(text.encode("utf-16-le")) // 2)
# 26 38 27

for surface in ("Dr. Rao", "क्षि", "café", "😀"):
    start = text.index(surface)
    end = start + len(surface)
    print(
        surface,
        (start, end),
        (scalar_to_utf8_offset(text, start), scalar_to_utf8_offset(text, end)),
        (scalar_to_utf16_offset(text, start), scalar_to_utf16_offset(text, end)),
    )
# Dr. Rao (0, 7) (0, 7) (0, 7)
# क्षि (12, 16) (12, 24) (12, 16)
# café (20, 24) (28, 33) (20, 24)
# 😀 (25, 26) (34, 38) (25, 27)
```

## Converting in each runtime

Each runtime exposes scalar-to-native and native-to-scalar helpers. A native
offset that falls inside a multi-byte sequence or between the halves of a
surrogate pair is rejected with `offset_not_scalar_boundary`.

### Python

Python `str` indices are already Unicode scalar offsets. The helpers in
`openmed.core.kit_parity` convert to and from native byte and UTF-16 units:

```python
from openmed.core.kit_parity import (
    scalar_to_utf8_offset,
    scalar_to_utf16_offset,
    utf8_to_scalar_offset,
    utf16_to_scalar_offset,
)

text = "Dr. Rao saw क्षि at café 😀"
scalar_span = (25, 26)  # "😀"

utf8_span = (
    scalar_to_utf8_offset(text, scalar_span[0]),
    scalar_to_utf8_offset(text, scalar_span[1]),
)  # (34, 38)
utf16_span = (
    scalar_to_utf16_offset(text, scalar_span[0]),
    scalar_to_utf16_offset(text, scalar_span[1]),
)  # (25, 27)

assert utf8_to_scalar_offset(text, 38) == 26
assert utf16_to_scalar_offset(text, 27) == 26
```

### Swift

Use `KitParity` from OpenMedKit:

```swift
let text = "Dr. Rao saw क्षि at café 😀"
let scalarStart = 25
let scalarEnd = 26

let utf16Start = try KitParity.utf16Offset(in: text, scalarOffset: scalarStart)
let utf16End = try KitParity.utf16Offset(in: text, scalarOffset: scalarEnd)
// utf16Start == 25, utf16End == 27

let utf8Start = try KitParity.utf8Offset(in: text, scalarOffset: scalarStart)
let utf8End = try KitParity.utf8Offset(in: text, scalarOffset: scalarEnd)
// utf8Start == 34, utf8End == 38

let backToScalar = try KitParity.scalarOffset(in: text, utf16Offset: utf16End)
// backToScalar == 26
```

`KitParity.scalarOffset(in:utf8Offset:)` performs the UTF-8 reverse
conversion. Both reverse helpers throw `KitParityError("offset_not_scalar_boundary")`
for an offset inside a character.

### Kotlin

Use `KitParity` or `UnicodeOffsetContract` from OpenMedKit:

```kotlin
val text = "Dr. Rao saw क्षि at café 😀"
val scalarStart = 25
val scalarEnd = 26

val utf16Start = KitParity.scalarToUtf16Offset(text, scalarStart)
val utf16End = KitParity.scalarToUtf16Offset(text, scalarEnd)
// utf16Start == 25, utf16End == 27

val utf8Start = KitParity.scalarToUtf8Offset(text, scalarStart)
val utf8End = KitParity.scalarToUtf8Offset(text, scalarEnd)
// utf8Start == 34, utf8End == 38

val backToScalar = KitParity.utf16ToScalarOffset(text, utf16End)
// backToScalar == 26
```

`UnicodeOffsetContract.scalarToUtf16Index(text, scalarOffset)`,
`UnicodeOffsetContract.scalarToUtf8Offset(text, scalarOffset)`,
`UnicodeOffsetContract.utf16ToScalarOffset(text, utf16Offset)`, and
`UnicodeOffsetContract.utf8ToScalarOffset(text, utf8Offset)` expose the same
conversions. `KitParity` adds bounds checks that throw
`KitParityException("offset_not_scalar_boundary")`.

### JavaScript and TypeScript

JavaScript string indices are UTF-16 code units. The web package exports the
conversion helpers from `openmed`:

```ts
import {
  scalarToUtf16Offset,
  scalarToUtf8Offset,
  utf16ToScalarOffset,
  utf8ToScalarOffset,
} from "openmed";

const text = "Dr. Rao saw क्षि at café 😀";
const scalarStart = 25;
const scalarEnd = 26;

const utf16Start = scalarToUtf16Offset(text, scalarStart); // 25
const utf16End = scalarToUtf16Offset(text, scalarEnd); // 27
const utf8Start = scalarToUtf8Offset(text, scalarStart); // 34
const utf8End = scalarToUtf8Offset(text, scalarEnd); // 38

const backToScalar = utf16ToScalarOffset(text, utf16End); // 26
```

Web kit spans keep UTF-16 offsets and convert only through these helpers. Use
`utf8ToScalarOffset(text, byteOffset)` for the UTF-8 reverse conversion.

## Replacing text with scalar spans

Apply replacements from the highest start offset to the lowest, so earlier
source offsets stay stable when replacement lengths differ. Convert each
scalar span to native indices first (or use the kit parity apply helper).

## Related pages

- [Cross-format Offset Properties](../structured/offset-properties.md)
- [Offset contract in the repository](https://github.com/maziyarpanahi/openmed/blob/master/openmed/core/decoding/OFFSET_CONTRACT.md)
- [Shared parity vectors](https://github.com/maziyarpanahi/openmed/blob/master/tests/fixtures/parity/offset_contract.json)
