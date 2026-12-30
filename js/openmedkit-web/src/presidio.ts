import { utf16ToScalarOffset } from "./kit-parity";
import type { OpenMedDeidentifyResult } from "./types";

/**
 * One Presidio `RecognizerResult` in its JSON form. Offsets are half-open
 * Unicode code point offsets, as Python and Presidio count them.
 */
export interface PresidioAnalyzerResult {
  entity_type: string;
  start: number;
  end: number;
  score: number;
}

// Mirrors `_CANONICAL_TO_PRESIDIO` in `openmed/interop/presidio.py`.
const CANONICAL_TO_PRESIDIO: ReadonlyMap<string, string> = new Map([
  ["PERSON", "PERSON"],
  ["FIRST_NAME", "PERSON"],
  ["LAST_NAME", "PERSON"],
  ["MIDDLE_NAME", "PERSON"],
  ["EMAIL", "EMAIL_ADDRESS"],
  ["PHONE", "PHONE_NUMBER"],
  ["LOCATION", "LOCATION"],
  ["STREET_ADDRESS", "LOCATION"],
  ["ZIPCODE", "LOCATION"],
  ["DATE", "DATE_TIME"],
  ["DATE_OF_BIRTH", "DATE_TIME"],
  ["TIME", "DATE_TIME"],
  ["SSN", "US_SSN"],
  ["CREDIT_CARD", "CREDIT_CARD"],
  ["IBAN", "IBAN_CODE"],
  ["IP_ADDRESS", "IP_ADDRESS"],
  ["URL", "URL"],
  ["ACCOUNT_NUMBER", "US_BANK_NUMBER"],
  ["ID_NUM", "MEDICAL_LICENSE"],
]);

/**
 * Export detected spans as Presidio analyzer results, ordered by start.
 *
 * JavaScript span offsets are UTF-16 indices, so they are converted against
 * `result.text`. A canonical label without a Presidio equivalent is passed
 * through unchanged and a `null` score becomes `0`. The records hold no source
 * text; send `result.text` to the anonymizer alongside them.
 *
 * @throws KitParityError when a span offset is outside the text or splits a
 *   surrogate pair.
 */
export function toPresidioAnalyzerResults(
  result: OpenMedDeidentifyResult,
): PresidioAnalyzerResult[] {
  return [...result.spans]
    .sort((left, right) => left.start - right.start || left.end - right.end)
    .map((span) => ({
      entity_type:
        CANONICAL_TO_PRESIDIO.get(span.canonical_label) ?? span.canonical_label,
      start: utf16ToScalarOffset(result.text, span.start),
      end: utf16ToScalarOffset(result.text, span.end),
      score: span.score ?? 0,
    }));
}
