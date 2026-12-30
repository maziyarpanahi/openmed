// Shared helpers for tests/fixtures/parity/receipt_verification_v1.json: the
// fixture's types, the verdict each vector must produce, and the extraction of
// each case's report exactly as the generator wrote it. Used by
// test_receipt_verification.spec.ts and the contract-gate reporter.
import assert from "node:assert/strict";

import type { AuditReportVerificationReason } from "../../js/openmedkit-web/src/index";

export interface Candidate {
  span_order: "sorted" | "stored";
  repro_payload_b64: string;
  expected_repro_hash: string;
  signing_payload_b64: string;
  expected_hmac: string;
}

export interface VectorCase {
  id: string;
  covers: string[];
  key_id: string;
  report: Record<string, unknown>;
  candidates: Candidate[];
  expected: {
    repro_hash_matches: boolean;
    verifies: boolean;
    matched_span_order: "sorted" | "stored" | null;
  };
}

export interface Vectors {
  schema: string;
  version: number;
  synthetic_only: boolean;
  signature_algorithm: string;
  test_keys: { key_id: string; test_only: boolean; encoding: string; material: string }[];
  cases: VectorCase[];
}

// The verdict each vector must produce, with the reason codes the Swift and
// Kotlin verifiers share.
export const EXPECTED_REASONS: Readonly<Record<string, AuditReportVerificationReason>> = {
  signed_baseline: "valid",
  unsigned: "signature_mismatch",
  tampered_offset: "hash_mismatch",
  tampered_label: "hash_mismatch",
  tampered_action: "hash_mismatch",
  tampered_signature_byte: "signature_mismatch",
  unknown_algorithm: "unsupported_algorithm",
  legacy_span_order: "valid",
  non_ascii_keys_and_values: "valid",
  float_edge_cases: "valid",
};

/** The exact source text of the JSON value at `path` (no re-encoding). */
export function rawJson(text: string, path: readonly (string | number)[]): string {
  let index = 0;
  const whitespace = () => {
    while (index < text.length && " \t\n\r".includes(text[index]!)) index += 1;
  };
  const skip = (): void => {
    whitespace();
    const char = text[index];
    if (char === '"') {
      index += 1;
      while (text[index] !== '"') index += text[index] === "\\" ? 2 : 1;
      index += 1;
      return;
    }
    if (char === "{" || char === "[") {
      const close = char === "{" ? "}" : "]";
      index += 1;
      whitespace();
      if (text[index] === close) {
        index += 1;
        return;
      }
      for (;;) {
        if (char === "{") {
          skip();
          whitespace();
          index += 1;
        }
        skip();
        whitespace();
        if (text[index++] === close) return;
      }
    }
    while (index < text.length && !",}] \t\n\r".includes(text[index]!)) index += 1;
  };
  for (const step of path) {
    whitespace();
    const container = text[index++];
    assert.ok(container === "{" || container === "[", "path leaves the document");
    for (let position = 0; ; position += 1) {
      whitespace();
      if (container === "{") {
        const keyStart = index;
        skip();
        const key = JSON.parse(text.slice(keyStart, index)) as string;
        whitespace();
        index += 1;
        if (key === step) break;
      } else if (position === step) {
        break;
      }
      skip();
      whitespace();
      assert.equal(text[index++], ",", "path not found");
    }
  }
  whitespace();
  const start = index;
  skip();
  return text.slice(start, index);
}

/** Each case's report exactly as the generator wrote it, float literals intact. */
export function reportTexts(text: string, vectors: Vectors): { item: VectorCase; raw: string }[] {
  return vectors.cases.map((item, index) => ({ item, raw: rawJson(text, ["cases", index, "report"]) }));
}

/** The published test-only key material a case is signed with. */
export function keyMaterial(vectors: Vectors, item: VectorCase): string {
  const key = vectors.test_keys.find((entry) => entry.key_id === item.key_id);
  assert.ok(key?.test_only, item.id);
  return key.material;
}
