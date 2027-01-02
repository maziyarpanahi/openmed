# Identifier checksum validators

Eleven identifier validators behave the same way in Python, Swift, Kotlin and
TypeScript. Each one takes a string and returns `true` or `false`. This page
lists the rule each validator applies, the input it accepts and the function to
call on each platform.

!!! warning "A pass means well formed, not real"
    A passing value has the right shape and check digits. It does not show that
    the identifier was issued or that it belongs to a person.

## Rules

"Any" means the validator keeps only the ASCII digits `0-9` and ignores every
other character, including letters, so it also passes a number with text around
it. The examples are synthetic values from the shared fixture described under
[Parity](#parity).

| Validator | Check | Accepted separators | Example |
| --- | --- | --- | --- |
| Luhn | Luhn (mod 10), at least 13 digits | Any | `4992737877893288` |
| SSN | No check digit: 9 digits, area not `000`, `666` or `9xx`, group not `00`, serial not `0000` | Any | `169-54-6850` |
| NPI | Luhn over the prefix `80840` and 10 digits | Any | `0716202185` |
| IBAN | ISO 7064 mod 97-10 and the length for the country | Whitespace, `-` | `DE46YVOKYS9RYAPB2JJUKQ` |
| Aadhaar | Verhoeff over 12 digits, first digit 2 to 9 | Single spaces, grouped 4-4-4 | `588233846871` |
| UK NHS number | Weighted mod 11 over 10 digits | Any | `9990000018` |
| Dutch BSN | Elfproef (weighted mod 11) over 9 digits; 8 digits get a leading zero | Any | `712345681` |
| Spanish DNI | 8 digits and a letter chosen by the number mod 23 | Whitespace | `12345678Z` |
| French NIR | 13-character body and a 2-digit key, `97 - (body mod 97)` | Whitespace, `.`, `-` | `185057500123475` |
| Chinese resident ID | ISO 7064 mod 11-2 over 18 characters, with a valid province prefix and a birth date not in the future | None | `336680194105058423` |
| Canadian SIN | Luhn over 9 digits, first digit not `0` | One space or `-`, the same both times, grouped 3-3-3 | `975886706` |

Aadhaar and Canadian SIN also ignore whitespace before and after the value.

## Function names

| Validator | Python | Swift | Kotlin | TypeScript |
| --- | --- | --- | --- | --- |
| Luhn | `validate_luhn` | `luhn` | `validateLuhn` | `validateLuhn` |
| SSN | `validate_ssn` | `ssn` | `validateSSN` | `validateSsn` |
| NPI | `validate_npi` | `npi` | `validateNPI` | `validateNpi` |
| IBAN | `validate_iban` | `iban` | `validateIBAN` | `validateIban` |
| Aadhaar | `validate_aadhaar` | `aadhaar` | `validateAadhaar` | `validateAadhaar` |
| UK NHS number | `validate_uk_nhs_number` | `ukNHSNumber` | `validateUKNHSNumber` | `validateUkNhsNumber` |
| Dutch BSN | `validate_dutch_bsn` | `dutchBSN` | `validateDutchBSN` | `validateDutchBsn` |
| Spanish DNI | `validate_spanish_dni` | `spanishDNI` | `validateSpanishDNI` | `validateSpanishDni` |
| French NIR | `validate_french_nir` | `frenchNIR` | `validateFrenchNIR` | `validateFrenchNir` |
| Chinese resident ID | `validate_chinese_resident_id` | `chineseResidentID` | `validateChineseResidentID` | `validateChineseResidentId` |
| Canadian SIN | `validate_canadian_sin` | `canadianSIN` | `validateCanadianSIN` | `validateCanadianSin` |

Where to find them:

- **Python:** `openmed.core.pii_i18n` holds the Aadhaar, Dutch BSN, Spanish DNI,
  French NIR and Chinese resident ID validators. The other six are in
  `openmed.core.anonymizer.providers.clinical_ids`.
- **Swift:** static functions on `OpenMedIdentifierValidators`.
- **Kotlin:** functions on `PiiValidators` in `com.openmed.openmedkit.merge`.
- **TypeScript:** named exports of the `openmed/validators` subpath.

```python
from openmed.core.anonymizer.providers.clinical_ids import validate_iban

validate_iban("DE46 YVOK YS9R YAPB 2JJU KQ")  # True
validate_iban("DE06YVOKYS9RYAPB2JJUKQ")  # False: wrong check digits
```

## Digits and letters

- **Aadhaar** reads Arabic-Indic (`٠`-`٩` and `۰`-`۹`) and Gurmukhi (`੦`-`੯`)
  digits as `0-9`.
- **IBAN** check digits, the third and fourth characters, accept any Unicode
  decimal digit. Digits in the rest of the IBAN must be ASCII.
- **Spanish DNI** accepts any Unicode decimal digit in the number.
- **French NIR** accepts any Unicode decimal digit after the first character,
  which must be an ASCII `1` or `2`. The Corsican department codes `2A` and `2B`
  count as `19` and `18`.
- The other seven validators count only ASCII digits.
- Letters in an IBAN, Spanish DNI, French NIR or Chinese resident ID can be
  upper or lower case.

## What is not ported

The Python modules contain many more validators for other countries. Only the
eleven on this page have Swift, Kotlin and TypeScript versions that are checked
against the shared fixture.

## Parity

`tests/fixtures/parity/identifier_validators_v1.json` lists valid and invalid
synthetic values for each validator. The tests on all four platforms replay it,
so a change to one version that gives a different answer fails.
