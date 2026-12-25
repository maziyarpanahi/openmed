// Provider-token and private-key detection in the openmed web package, ported
// from `openmed/core/secrets.py`. Every token is synthetic and assembled at run
// time, so no credential-shaped literal is stored in the repository.
import assert from "node:assert/strict";
import test from "node:test";

import {
  detectSecretTokens,
  type SecretTokenCategory,
} from "../../js/openmedkit-web/src/index";

const fill = (length: number, char = "A"): string => char.repeat(length);
const marker = (action: "BEGIN" | "END", kind: string): string =>
  ["-----", action, " ", kind, "-----"].join("");

const TOKENS: ReadonlyArray<[name: string, token: string, category: SecretTokenCategory]> = [
  ["GitHub fine-grained", "github" + "_pat_" + fill(20), "access_token"],
  ...["p", "o", "u", "s", "r"].map(
    (kind): [string, string, SecretTokenCategory] => [
      `GitHub gh${kind}`,
      `gh${kind}` + "_" + fill(20),
      "access_token",
    ],
  ),
  ...["b", "a", "p", "r", "s"].map(
    (kind): [string, string, SecretTokenCategory] => [
      `Slack xox${kind}`,
      `xox${kind}` + "-" + fill(10),
      "access_token",
    ],
  ),
  ["Slack app", "xapp" + "-" + fill(10), "access_token"],
  ["Hugging Face", "hf" + "_" + fill(20), "access_token"],
  ["Google OAuth", "ya29" + "." + fill(20), "access_token"],
  ["JWT", ["eyJ" + fill(8), fill(8), fill(8)].join("."), "access_token"],
  ["AWS long-term", "AKIA" + fill(16), "access_key"],
  ["AWS temporary", "ASIA" + fill(16), "access_key"],
  ["Google API", "AIza" + fill(30), "api_key"],
  ["Stripe secret", ["sk", "live", fill(16)].join("_"), "api_key"],
  ["Stripe restricted", ["rk", "test", fill(16)].join("_"), "api_key"],
  ["sk- key", "sk" + "-" + fill(20), "api_key"],
  ["sk-proj- key", "sk" + "-proj-" + fill(20), "api_key"],
  ["sk-ant- key", "sk" + "-ant-" + fill(20), "api_key"],
  ["npm", "npm" + "_" + fill(20), "api_key"],
  ["PyPI", "pypi" + "-" + fill(20), "api_key"],
];

for (const [name, token, category] of TOKENS) {
  test(`${name} token yields one ${category} finding`, () => {
    const text = `key ${token} end`;
    assert.deepEqual(detectSecretTokens(text), [
      { category, start: 4, end: 4 + token.length },
    ]);
  });

  test(`${name} token inside a longer word is ignored`, () => {
    assert.deepEqual(detectSecretTokens(`x${token}`), []);
  });
}

test("a token shorter than its shape is ignored", () => {
  assert.deepEqual(detectSecretTokens("gh" + "p_" + fill(19)), []);
  assert.deepEqual(detectSecretTokens("AKIA" + fill(15)), []);
  assert.deepEqual(detectSecretTokens("AKIA" + fill(17)), []);
});

test("placeholders and ordinary text yield no finding", () => {
  for (const text of ["", "<TOKEN>", "[REDACTED]", "your-token", "sk-...", "Patient seen on 3 May."]) {
    assert.deepEqual(detectSecretTokens(text), []);
  }
});

test("offsets count UTF-16 code units", () => {
  const token = "hf" + "_" + fill(20);
  const text = `🔑 ${token}`;
  const finding = detectSecretTokens(text)[0]!;
  // The emoji is one code point but two code units; Python reports start 2.
  assert.deepEqual(finding, { category: "access_token", start: 3, end: 3 + token.length });
  assert.equal(text.slice(finding.start, finding.end), token);
});

test("findings are sorted by start and hold only category and offsets", () => {
  const api = "npm" + "_" + fill(20);
  const access = "AKIA" + fill(16);
  const findings = detectSecretTokens(`${api} ${access} ${api}`);
  assert.deepEqual(
    findings.map((finding) => finding.category),
    ["api_key", "access_key", "api_key"],
  );
  for (const finding of findings) {
    assert.deepEqual(Object.keys(finding).sort(), ["category", "end", "start"]);
  }
});

test("repeated calls return the same findings", () => {
  const text = "hf" + "_" + fill(20);
  assert.deepEqual(detectSecretTokens(text), detectSecretTokens(text));
});

for (const kind of [
  "PRIVATE KEY",
  "RSA PRIVATE KEY",
  "EC PRIVATE KEY",
  "DSA PRIVATE KEY",
  "OPENSSH PRIVATE KEY",
  "ENCRYPTED PRIVATE KEY",
  "PGP PRIVATE KEY BLOCK",
]) {
  test(`a ${kind} block is one finding`, () => {
    const block = [marker("BEGIN", kind), fill(16), marker("END", kind)].join("\n");
    assert.deepEqual(detectSecretTokens(`a\n${block}\nb`), [
      { category: "private_key", start: 2, end: 2 + block.length },
    ]);
  });
}

test("an unmatched BEGIN marker covers the rest of the text", () => {
  const text = `a\n${marker("BEGIN", "RSA PRIVATE KEY")}\n${fill(16)}\nlast line`;
  assert.deepEqual(detectSecretTokens(text), [
    { category: "private_key", start: 2, end: text.length },
  ]);
});

test("an END marker of another kind does not close a block", () => {
  const text = [
    marker("BEGIN", "RSA PRIVATE KEY"),
    marker("END", "EC PRIVATE KEY"),
    "tail",
  ].join("\n");
  assert.deepEqual(detectSecretTokens(text), [
    { category: "private_key", start: 0, end: text.length },
  ]);
});

test("a repeated BEGIN marker is covered from the first one", () => {
  const begin = marker("BEGIN", "PRIVATE KEY");
  const text = [begin, begin, fill(16), marker("END", "PRIVATE KEY")].join("\n");
  assert.deepEqual(detectSecretTokens(text), [
    { category: "private_key", start: 0, end: text.length },
  ]);
});

test("a lone END marker and a public key are not findings", () => {
  assert.deepEqual(detectSecretTokens(marker("END", "PRIVATE KEY")), []);
  const publicKey = [marker("BEGIN", "PUBLIC KEY"), fill(16), marker("END", "PUBLIC KEY")];
  assert.deepEqual(detectSecretTokens(publicKey.join("\n")), []);
});

test("a private-key block takes priority over a token inside it", () => {
  const kind = "PRIVATE KEY";
  const text = [marker("BEGIN", kind), "AKIA" + fill(16), marker("END", kind)].join("\n");
  assert.deepEqual(detectSecretTokens(text), [
    { category: "private_key", start: 0, end: text.length },
  ]);
});

test("non-string input throws a TypeError that does not echo the value", () => {
  const token = "hf" + "_" + fill(20);
  for (const value of [undefined, null, 7, [token], { token }]) {
    assert.throws(
      () => detectSecretTokens(value as unknown as string),
      (error: unknown) => error instanceof TypeError && !error.message.includes(token),
    );
  }
});

test("a long run of unfinished JWT prefixes is scanned in linear time", () => {
  const text = ("-" + "eyJ" + fill(8)).repeat(40_000);
  const started = performance.now();
  assert.deepEqual(detectSecretTokens(text), []);
  // Rescanning the run from every prefix takes tens of seconds here.
  assert.ok(performance.now() - started < 2_000);
});
