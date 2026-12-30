import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  KitParityError,
  toPresidioAnalyzerResults,
  type OpenMedDeidentifyResult,
} from "../../js/openmedkit-web/src/index";
import { webSpan, type VectorSpan } from "./kit_parity_support";

const rootDir = fileURLToPath(new URL("../..", import.meta.url));

const template: VectorSpan = {
  label: "PERSON",
  canonical_label: "PERSON",
  action: "keep",
  start: 0,
  end: 1,
  utf8_start: 0,
  utf8_end: 1,
  utf16_start: 0,
  utf16_end: 1,
};

/** Build a result with native UTF-16 spans from `[label, surface, score]` rows. */
function detected(
  text: string,
  rows: ReadonlyArray<readonly [string, string, number | null]>,
): OpenMedDeidentifyResult {
  const spans = rows.map(([label, surface, score]) => {
    const start = text.indexOf(surface);
    assert.notEqual(start, -1);
    const span = webSpan(text, { ...template, label, canonical_label: label });
    return { ...span, start, end: start + surface.length, score };
  });
  return { text, deidentifiedText: text, spans };
}

test("offsets after astral characters are code points", () => {
  const text = "🩺👩‍⚕️ Ana Example, ana@example.test";
  const [person, email] = toPresidioAnalyzerResults(
    detected(text, [
      ["PERSON", "Ana Example", 0.9],
      ["EMAIL", "ana@example.test", 0.8],
    ]),
  );

  const codePoints = [...text];
  assert.equal(codePoints.slice(person.start, person.end).join(""), "Ana Example");
  assert.equal(codePoints.slice(email.start, email.end).join(""), "ana@example.test");
  assert.notEqual(person.start, text.indexOf("Ana Example"));
});

test("every label in the Python table maps to the same Presidio type", async () => {
  const source = await readFile(join(rootDir, "openmed", "interop", "presidio.py"), "utf8");
  const table = /^_CANONICAL_TO_PRESIDIO = \{\n(.*?)^\}/ms.exec(source)?.[1] ?? "";
  const rows = [...table.matchAll(/"(\w+)": "(\w+)"/g)];
  assert.ok(rows.length > 0);
  const python = new Map(rows.map(([, canonical, presidio]) => [canonical, presidio]));
  for (const label of ["PERSON", "EMAIL", "PHONE", "DATE", "SSN"]) {
    assert.ok(python.has(label), label);
  }

  for (const [canonical, presidio] of python) {
    const [record] = toPresidioAnalyzerResults(detected("x", [[canonical, "x", 1]]));
    assert.equal(record.entity_type, presidio, canonical);
  }
});

test("unmapped labels pass through and a null score becomes zero", () => {
  assert.deepEqual(toPresidioAnalyzerResults(detected("aged 47", [["AGE", "47", null]])), [
    { entity_type: "AGE", start: 5, end: 7, score: 0 },
  ]);
});

test("records are ordered by start and leave the input order alone", () => {
  const result = detected("Ana 555-0100", [
    ["PHONE", "555-0100", 0.7],
    ["PERSON", "Ana", 0.9],
  ]);

  const records = toPresidioAnalyzerResults(result);

  assert.deepEqual(records.map((record) => record.entity_type), ["PERSON", "PHONE_NUMBER"]);
  assert.equal(result.spans[0].canonical_label, "PHONE");
});

test("records hold the four Presidio fields and no source text", () => {
  const records = toPresidioAnalyzerResults(detected("Ana Example", [["PERSON", "Ana Example", 1]]));

  assert.deepEqual(Object.keys(records[0]).sort(), ["end", "entity_type", "score", "start"]);
  assert.ok(!JSON.stringify(records).includes("Ana"));
});

test("an offset inside a surrogate pair is refused without source text", () => {
  const result = detected("🩺 Ana", [["PERSON", "Ana", 1]]);
  result.spans[0].start = 1;

  assert.throws(
    () => toPresidioAnalyzerResults(result),
    (error: unknown) =>
      error instanceof KitParityError &&
      error.code === "offset_not_scalar_boundary" &&
      !error.message.includes("Ana"),
  );
});
