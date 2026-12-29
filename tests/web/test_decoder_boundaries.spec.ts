import assert from "node:assert/strict";
import test from "node:test";

import { decodeBioTokenSpans, normalizeLabel } from "../../js/openmedkit-web/src/index";

function decode(labels: string[], threshold = 0) {
  const tokens = labels.map((entity, index) => ({
    entity, index, start: index * 3, end: index * 3 + 2, score: 0.75,
  }));
  return decodeBioTokenSpans("aa bb cc", tokens, { threshold }).map(
    ({ entity_type, start, end, token_count }) => [entity_type, start, end, token_count],
  );
}

test("BIOES spans respect closing tags, outside tokens and label changes", () => {
  assert.deepEqual(decode(["B-NAME", "I-NAME", "E-NAME"]), [["NAME", 0, 8, 3]]);
  assert.deepEqual(decode(["S-NAME"]), [["NAME", 0, 2, 1]]);
  assert.deepEqual(decode(["I-NAME"]), [["NAME", 0, 2, 1]]);
  assert.deepEqual(decode(["B-NAME", "I-CITY"]), [
    ["NAME", 0, 2, 1],
    ["CITY", 3, 5, 1],
  ]);
  assert.deepEqual(decode(["B-NAME", "O", "I-NAME"]), [
    ["NAME", 0, 2, 1],
    ["NAME", 6, 8, 1],
  ]);
  assert.deepEqual(decode(["NAME"]), [["NAME", 0, 2, 1]]);
});

test("only uppercase BIOES tags followed by a hyphen act as boundaries", () => {
  for (const label of ["L-NAME", "U-NAME", "i-NAME", "I_NAME"]) {
    assert.deepEqual(decode(["B-NAME", label]), [
      ["NAME", 0, 2, 1],
      [label, 3, 5, 1],
    ]);
  }
});

test("the threshold includes a matching score and drops lower scores", () => {
  assert.deepEqual(decode(["S-NAME"], 0.75), [["NAME", 0, 2, 1]]);
  assert.deepEqual(decode(["S-NAME"], 0.76), []);
});

test("normalizeLabel resolves tagged aliases and falls back to OTHER", () => {
  assert.equal(normalizeLabel("B-NAME"), "PERSON");
  assert.equal(normalizeLabel("UNKNOWN_TAG"), "OTHER");
  assert.equal(normalizeLabel(""), "OTHER");
});
