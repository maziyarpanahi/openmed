// Shared helpers for tests/fixtures/parity/identifier_validators_v1.json: the
// fixture's types, the named web validator for each Python reference, and the
// replay of one case's valid and invalid values through both the registry and
// the named export. Used by test_identifier_validators.spec.ts and the
// contract-gate reporter.
import * as validators from "../../js/openmedkit-web/src/validators";

export type Validator = (text: string) => boolean;

export const NAMED: Readonly<Record<string, Validator>> = {
  validate_aadhaar: validators.validateAadhaar,
  validate_canadian_sin: validators.validateCanadianSin,
  validate_chinese_resident_id: validators.validateChineseResidentId,
  validate_dutch_bsn: validators.validateDutchBsn,
  validate_french_nir: validators.validateFrenchNir,
  validate_iban: validators.validateIban,
  validate_luhn: validators.validateLuhn,
  validate_npi: validators.validateNpi,
  validate_spanish_dni: validators.validateSpanishDni,
  validate_ssn: validators.validateSsn,
  validate_uk_nhs_number: validators.validateUkNhsNumber,
};

export interface VectorCase {
  validator: string;
  reference: string;
  valid: string[];
  invalid: string[];
}

export interface Vectors {
  version: number;
  fixture: string;
  synthetic: boolean;
  cases: VectorCase[];
}

/** One value whose web result differs from the Python reference. */
export interface ValidatorMismatch {
  expected: boolean;
  index: number;
}

export function referenceName(reference: string): string {
  return reference.slice(reference.lastIndexOf(".") + 1);
}

/** The registry entry and the named export for a case, when both exist. */
export function webValidators(item: VectorCase): Validator[] | undefined {
  const name = referenceName(item.reference);
  const registry = Object.hasOwn(validators.IDENTIFIER_VALIDATORS, name)
    ? validators.IDENTIFIER_VALIDATORS[name]
    : undefined;
  const named = Object.hasOwn(NAMED, name) ? NAMED[name] : undefined;
  return registry === undefined || named === undefined ? undefined : [registry, named];
}

/** Run every value of a case through each web validator. */
export function validatorMismatches(item: VectorCase, checks: Validator[]) {
  const mismatches: ValidatorMismatch[] = [];
  let checked = 0;
  for (const [expected, values] of [
    [true, item.valid],
    [false, item.invalid],
  ] as const) {
    values.forEach((value, index) => {
      for (const validate of checks) {
        checked += 1;
        if (validate(value) !== expected) {
          mismatches.push({ expected, index });
        }
      }
    });
  }
  return { checked, mismatches };
}
