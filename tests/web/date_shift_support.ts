// Shared helpers for tests/fixtures/parity/date_shift_v1.json: the fixture's
// types, the digests each vector records, and the calls that replay a vector
// through the web date-shift helpers in every input form a caller may use.
// Used by test_date_shift.spec.ts and the contract-gate reporter.
import assert from "node:assert/strict";
import { createHash, createHmac } from "node:crypto";

import {
  stableDateShiftOffset,
  stableDateShiftOffsetFromSeed,
} from "../../js/openmedkit-web/src/index";

export interface Secret {
  id: string;
  test_only: boolean;
  utf8?: string;
  hex: string;
}

export interface PatientVector {
  id: string;
  patient_key: string;
  secret_id: string;
  max_days: number;
  digest_sha256_hex: string;
  offset_days: number;
}

export interface SeedVector {
  id: string;
  seed?: number;
  seed_decimal: string;
  max_days: number;
  digest_sha256_hex: string;
  offset_days: number;
}

/** A date vector takes its offset from a patient key or from a seed. */
export interface DateVector {
  id: string;
  patient_key?: string;
  secret_id?: string;
  seed_decimal?: string;
  max_days: number;
  offset_days: number;
  source_date: string;
  shifted_date: string;
}

export interface Vectors {
  synthetic_only: boolean;
  version: number;
  algorithm: { seed_domain_hex: string };
  secrets: Secret[];
  max_days_values: number[];
  patient_key_offsets: PatientVector[];
  seed_offsets: SeedVector[];
  date_shifts: DateVector[];
}

/** maxDays values beyond the fixture's, up to the largest safe integer. */
export const LARGE_MAX_DAYS = Object.freeze([2 ** 52 + 3, Number.MAX_SAFE_INTEGER]);

export function secretBytes(fixture: Vectors, id: string): Uint8Array {
  const secret = fixture.secrets.find((item) => item.id === id);
  assert.ok(secret?.test_only, id);
  return new Uint8Array(Buffer.from(secret.hex, "hex"));
}

/** Every form a caller may pass the secret in: bytes, and text when UTF-8. */
export function secretForms(fixture: Vectors, id: string): (string | Uint8Array)[] {
  const secret = fixture.secrets.find((item) => item.id === id)!;
  return secret.utf8 === undefined
    ? [secretBytes(fixture, id)]
    : [secret.utf8, secretBytes(fixture, id)];
}

/** The HMAC a patient vector's offset is reduced from. */
export function patientKeyDigest(fixture: Vectors, vector: PatientVector): string {
  return createHmac("sha256", secretBytes(fixture, vector.secret_id))
    .update(Buffer.from(vector.patient_key, "utf8"))
    .digest("hex");
}

/** The SHA-256 a seed vector's offset is reduced from. */
export function seedDigest(fixture: Vectors, seedDecimal: string): string {
  return createHash("sha256")
    .update(Buffer.from(fixture.algorithm.seed_domain_hex, "hex"))
    .update(seedDecimal, "ascii")
    .digest("hex");
}

/** The documented reduction of a digest to an offset, for any safe maxDays. */
export function offsetFromDigest(digestHex: string, maxDays: number): number {
  const limit = BigInt(maxDays);
  const bucket = BigInt(`0x${digestHex}`) % (limit * 2n);
  return Number(bucket < limit ? bucket - limit : bucket - limit + 1n);
}

/** The web offset for every secret form and patient-key form of a vector. */
export async function patientKeyOffsets(
  fixture: Vectors,
  vector: PatientVector,
  maxDays = vector.max_days,
): Promise<number[]> {
  const offsets: number[] = [];
  for (const secret of secretForms(fixture, vector.secret_id)) {
    for (const patientKey of [vector.patient_key, new TextEncoder().encode(vector.patient_key)]) {
      offsets.push(await stableDateShiftOffset({ patientKey, secret, maxDays }));
    }
  }
  return offsets;
}

/** The web offset for every seed form of a vector: text, bigint and number. */
export async function seedOffsets(vector: SeedVector, maxDays = vector.max_days): Promise<number[]> {
  const forms: (number | bigint | string)[] = [vector.seed_decimal, BigInt(vector.seed_decimal)];
  if (vector.seed !== undefined) {
    forms.push(vector.seed);
  }
  const offsets: number[] = [];
  for (const seed of forms) {
    offsets.push(await stableDateShiftOffsetFromSeed(seed, maxDays));
  }
  return offsets;
}

/** The web offset a date vector shifts by, from its patient key or its seed. */
export function dateVectorOffset(fixture: Vectors, vector: DateVector): Promise<number> {
  if (vector.seed_decimal !== undefined) {
    return stableDateShiftOffsetFromSeed(vector.seed_decimal, vector.max_days);
  }
  return stableDateShiftOffset({
    patientKey: vector.patient_key!,
    secret: secretBytes(fixture, vector.secret_id!),
    maxDays: vector.max_days,
  });
}
