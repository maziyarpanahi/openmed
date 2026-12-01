// Offline checks for the packed `openmed` npm tarball, installed outside the
// source tree. Failures name fixture case ids, never fixture text.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

import * as openmed from "openmed";

const consumerRoot = new URL("../", import.meta.url);
const contract = JSON.parse(
  readFileSync(new URL("consumer_contract.json", consumerRoot), "utf8"),
);
// The npm package has no policy layer and canonicalizes into the PII label
// taxonomy, so it redacts every span and maps clinical labels to OTHER. The
// contract records that divergence instead of hiding it.
const divergence = contract.kit_divergences.npm_web;
const hipaaCase = contract.redaction_cases.find(
  (redactionCase) => redactionCase.id === divergence.redaction_case,
);
const webExpectedRedacted = divergence.expected_redacted;
const basicWasmProfile = {
  webgpu: false,
  wasm: true,
  wasmSimd: true,
  sharedArrayBuffer: false,
  crossOriginIsolated: false,
  hardwareConcurrency: 4,
};

const originalFetch = globalThis.fetch;
let fetchCalls = 0;
globalThis.fetch = () => {
  fetchCalls += 1;
  throw new Error("network is disabled for the installed consumer");
};

function fixtureTokens(redactionCase) {
  return redactionCase.entities.map((entity, index) => ({
    entity: `B-${entity.label}`,
    word: redactionCase.text.slice(entity.utf16_start, entity.utf16_end),
    start: entity.utf16_start,
    end: entity.utf16_end,
    score: entity.confidence,
    index,
  }));
}

test("resolves openmed from the consumer install, not the source tree", () => {
  const installUrl = new URL("node_modules/openmed/", consumerRoot);
  const resolved = fileURLToPath(import.meta.resolve("openmed"));
  assert.ok(resolved.startsWith(fileURLToPath(installUrl)), "resolved_outside_install");
  assert.ok(resolved.endsWith("index.js"), "esm_entry");
  for (const file of [
    "package.json",
    "LICENSE",
    "dist/index.js",
    "dist/index.cjs",
    "dist/index.d.ts",
    "dist/index.d.cts",
    "dist/catalog.js",
    "dist/catalog.cjs",
    "dist/catalog.d.ts",
    "dist/catalog.d.cts",
    "dist/multimodal/index.js",
    "dist/multimodal/index.cjs",
    "dist/multimodal/index.d.ts",
    "dist/multimodal/index.d.cts",
    "dist/speech/index.js",
    "dist/speech/index.cjs",
    "dist/speech/index.d.ts",
    "dist/speech/index.d.cts",
  ]) {
    assert.ok(existsSync(new URL(file, installUrl)), `missing:${file}`);
  }
});

test("installed public surface matches the committed snapshot", (t) => {
  const snapshotUrl = new URL("public-api.json", consumerRoot);
  if (!existsSync(snapshotUrl)) {
    t.skip("public API snapshot was not staged");
    return;
  }
  const snapshot = JSON.parse(readFileSync(snapshotUrl, "utf8"));
  assert.deepEqual(Object.keys(openmed).sort(), snapshot.exports);
  const installed = JSON.parse(
    readFileSync(new URL("node_modules/openmed/package.json", consumerRoot), "utf8"),
  );
  assert.deepEqual(installed.exports, snapshot.packageExports);
});

test("deidentify redacts a synthetic session with stable keyed hashes", async () => {
  const pipeline = () => fixtureTokens(hipaaCase);
  const options = { pipeline, hashSecret: "fixture-secret", docId: "consumer" };
  const first = await openmed.deidentify(hipaaCase.text, options);
  const second = await openmed.deidentify(hipaaCase.text, options);

  assert.equal(first.deidentifiedText, webExpectedRedacted, hipaaCase.id);
  assert.notEqual(webExpectedRedacted, hipaaCase.expected_redacted, "divergence_resolved");
  assert.deepEqual(
    first.spans.map((span) => [span.start, span.end, span.entity_type]),
    hipaaCase.entities.map((entity) => [entity.start, entity.end, entity.label]),
  );
  for (const span of first.spans) {
    assert.equal(span.schema_version, openmed.OPENMED_SPAN_SCHEMA_VERSION);
    assert.match(span.text_hash, /^hmac-sha256:[0-9a-f]{64}$/);
    assert.equal(span.action, "redact");
    const surface = hipaaCase.text.slice(
      openmed.scalarToUtf16Offset(hipaaCase.text, span.start),
      openmed.scalarToUtf16Offset(hipaaCase.text, span.end),
    );
    assert.ok(!JSON.stringify(span).includes(surface), "span_leaks_surface");
  }
  assert.deepEqual(
    second.spans.map((span) => span.text_hash),
    first.spans.map((span) => span.text_hash),
  );
});

test("Unicode scalar span offsets redact every contract case", () => {
  for (const offsetCase of contract.offset_cases) {
    assert.equal(offsetCase.text.length, offsetCase.utf16_length, `${offsetCase.id}:utf16_length`);
    const redacted = openmed.spansToRedactedText(offsetCase.text, [
      {
        start: offsetCase.start,
        end: offsetCase.end,
        replacement: offsetCase.replacement,
        canonical_label: "OTHER",
      },
    ]);
    assert.equal(redacted, offsetCase.expected_redacted, `${offsetCase.id}:redaction`);
  }
});

test("ORT Web loader runs from local assets and refuses remote ones", async () => {
  const createCalls = [];
  const runtime = {
    env: {},
    InferenceSession: {
      create: async (modelPath, options) => {
        createCalls.push({ modelPath, providers: options?.executionProviders });
        return { run: async () => ({ logits: { data: new Float32Array(0), dims: [0] } }) };
      },
    },
  };
  const pipeline = await openmed.loadOrtWebTokenClassificationPipeline({
    modelPath: "/models/installed-consumer/model.onnx",
    assetPath: "/models/installed-consumer/ort",
    runtime,
    capabilities: basicWasmProfile,
    cache: new Map(),
    tokenize: (text) => ({ text }),
    decode: ({ text }) =>
      fixtureTokens({ ...hipaaCase, text }).map(({ entity, word, start, end, score }) => ({
        entity,
        word,
        start,
        end,
        score,
      })),
  });
  const result = await openmed.deidentify(hipaaCase.text, {
    pipeline,
    hashSecret: "fixture-secret",
  });

  assert.equal(result.deidentifiedText, webExpectedRedacted);
  assert.equal(runtime.env.wasm.wasmPaths, "/models/installed-consumer/ort/");
  assert.deepEqual(createCalls.map((call) => call.providers), [["wasm"]]);
  await assert.rejects(
    openmed.loadOrtWebSession({
      modelPath: "https://models.invalid/installed-consumer/model.onnx",
      assetPath: "/models/installed-consumer/ort/",
      runtime,
      capabilities: basicWasmProfile,
      cache: new Map(),
    }),
    /local\/offline/,
  );
  assert.throws(
    () => openmed.assertOfflineAssetPath("https://models.invalid/ort/"),
    /local\/offline/,
  );
  assert.equal(createCalls.length, 1);
});

test("local model references load with local files only", async () => {
  const calls = [];
  const runtime = {
    env: {},
    pipeline: async (task, model, options) => {
      calls.push({ task, options: { ...options }, allowRemote: runtime.env.allowRemoteModels });
      return async () => fixtureTokens(hipaaCase);
    },
  };
  const pipeline = await openmed.loadTokenClassificationPipeline(
    "./models/installed-consumer",
    { runtime },
  );
  const spans = await openmed.extractPii(hipaaCase.text, {
    pipeline,
    hashSecret: "fixture-secret",
  });

  assert.equal(calls[0].task, "token-classification");
  assert.equal(calls[0].options.local_files_only, true);
  assert.equal(calls[0].allowRemote, false);
  assert.equal(spans.length, hipaaCase.entities.length);
  assert.equal(openmed.isLocalModelReference("./models/installed-consumer"), true);
  assert.equal(openmed.isLocalModelReference(openmed.DEFAULT_MODEL_ID), false);
});

test("openmed/catalog lists bundled ONNX models offline", async () => {
  const catalog = await import("openmed/catalog");
  const resolved = fileURLToPath(import.meta.resolve("openmed/catalog"));
  assert.ok(resolved.endsWith("catalog.js"), "esm_catalog_entry");
  const entries = catalog.listModels();
  assert.ok(entries.length > 0, "catalog_empty");
  for (const entry of entries) {
    assert.ok(entry.formats.length > 0, "catalog_formats");
    assert.ok(
      entry.formats.every((format) => format.toLowerCase().startsWith("onnx")),
      "catalog_non_onnx",
    );
  }
  const first = entries[0];
  assert.equal(catalog.getModel(first.repo_id), first);
  assert.equal(catalog.getModel("OpenMed/not-in-the-catalog"), undefined);
  assert.equal(Object.hasOwn(openmed, "listModels"), false, "catalog_in_main_entry");
});

test("openmed/multimodal admits packets offline from the installed build", async () => {
  const multimodal = await import("openmed/multimodal");
  const resolved = fileURLToPath(import.meta.resolve("openmed/multimodal"));
  assert.match(resolved, /multimodal[\\/]index\.js$/, "esm_multimodal_entry");
  assert.equal(multimodal.MULTIMODAL_PACKET_SCHEMA, "openmed.multimodal.apple.v1");
  await assert.rejects(multimodal.admitMultimodalPacket("{}"), (error) => {
    assert.ok(error instanceof multimodal.MultimodalContractError, "multimodal_error_type");
    assert.equal(error.code, "invalid_multimodal_contract");
    return true;
  });
  assert.equal(
    Object.hasOwn(openmed, "admitMultimodalPacket"),
    false,
    "multimodal_in_main_entry",
  );
});

test("openmed/speech validates token timings from the installed build", async () => {
  const speech = await import("openmed/speech");
  const resolved = fileURLToPath(import.meta.resolve("openmed/speech"));
  assert.match(resolved, /speech[\\/]index\.js$/, "esm_speech_entry");
  const token = new speech.SpeechTokenTiming({
    tokenIndex: 0,
    startMilliseconds: 500,
    endMilliseconds: 650,
    confidencePPM: 750000,
    text: "synthetic",
  });
  const result = new speech.SpeechRecognition({ text: "synthetic", tokenTimes: [token] });
  assert.equal(result.alignmentStatus, "aligned");
  assert.equal(JSON.stringify(result).includes("synthetic"), false, "speech_text_serialized");
  assert.throws(
    () =>
      new speech.SpeechTokenTiming({
        tokenIndex: 0,
        startMilliseconds: -1,
        endMilliseconds: 650,
        confidencePPM: 750000,
        text: "synthetic",
      }),
    (error) => error instanceof speech.SpeechContractError && error.code === "speech_hypothesis_invalid",
  );
  assert.equal(Object.hasOwn(openmed, "SpeechTokenTiming"), false, "speech_in_main_entry");
});

test("openmed/validators checks synthetic identifiers offline", async () => {
  const validators = await import("openmed/validators");
  const resolved = fileURLToPath(import.meta.resolve("openmed/validators"));
  assert.ok(resolved.endsWith("validators.js"), "esm_validators_entry");
  // Synthetic Luhn and NHS test-range values; never from a person.
  assert.equal(validators.validateLuhn("4992737877893288"), true);
  assert.equal(validators.validateLuhn("0992737877893288"), false);
  assert.equal(validators.validateUkNhsNumber("9990000018"), true);
  assert.equal(Object.hasOwn(openmed, "validateLuhn"), false, "validators_on_main_entry");
});

test("installed package made no network requests", () => {
  globalThis.fetch = originalFetch;
  assert.equal(fetchCalls, 0);
});
