// Local generative runtime contract (#5050): AsyncIterable events, AbortSignal
// cancellation, release policies and value-free serialization. Synthetic
// inputs only; nothing here loads a model or touches the network.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { inspect } from "node:util";

import {
  FakeGenerativeRuntime,
  GENERATION_ERROR_CODES,
  GENERATION_FINISH_REASONS,
  GENERATION_RELEASE_POLICIES,
  GENERATION_RESULT_SCHEMA,
  GENERATIVE_BACKENDS,
  GenerationContractError,
  GenerationDelta,
  GenerationFinal,
  GenerationRequest,
  GenerationResult,
  GenerativeRuntimeMetadata,
  OpenMedError,
  collectGenerationResult,
  type GenerationEvent,
  type GenerationRequestInit,
  type GenerativeRuntime,
  type ReleasePolicy,
} from "../../js/openmedkit-web/src/index";

const CHUNKS = ["Synthetic ", "draft ", "summary."] as const;
const SYNTHETIC = FakeGenerativeRuntime.syntheticMetadata;
const distDir = join(fileURLToPath(new URL("../..", import.meta.url)), "js", "openmedkit-web", "dist");

function request(init: Partial<GenerationRequestInit> = {}): GenerationRequest {
  return new GenerationRequest({ prompt: "Summarize the synthetic note.", ...init });
}

function visible(init: Partial<GenerationRequestInit> = {}): GenerationRequest {
  return request({ releasePolicy: "visible_after_reasoning", ...init });
}

async function collect(stream: AsyncIterable<GenerationEvent>): Promise<GenerationEvent[]> {
  const events: GenerationEvent[] = [];
  for await (const event of stream) events.push(event);
  return events;
}

function finalOf(events: readonly GenerationEvent[]): GenerationResult {
  const last = events.at(-1);
  assert.ok(last instanceof GenerationFinal, "the stream ends with a final event");
  assert.equal(events.filter((event) => event.type === "final").length, 1);
  return last.result;
}

function deltaTexts(events: readonly GenerationEvent[]): string[] {
  return events.flatMap((event) => (event.type === "delta" ? [event.text] : []));
}

function deferred(): { promise: Promise<void>; resolve: () => void } {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

async function thrown(trigger: () => unknown): Promise<unknown> {
  try {
    await trigger();
  } catch (error) {
    return error;
  }
  assert.fail("expected the trigger to throw");
}

test("aborting while a step is pending stops the fake and yields cancelled", async () => {
  const controller = new AbortController();
  const paused = deferred();
  const runtime = new FakeGenerativeRuntime({
    chunks: CHUNKS,
    beforeChunk: (index) => {
      if (index !== 2) return undefined;
      paused.resolve();
      return new Promise<void>(() => undefined);
    },
  });

  const collecting = collect(runtime.stream(visible(), { signal: controller.signal }));
  await paused.promise;
  controller.abort();
  const events = await collecting;

  assert.deepEqual(deltaTexts(events), ["Synthetic ", "draft "]);
  const result = finalOf(events);
  assert.equal(result.finishReason, "cancelled");
  assert.equal(result.text, null);
  assert.equal(result.outputTokens, 0);
  assert.equal(runtime.decodedChunkCount, 2);
  assert.equal(runtime.openCount, 1);
  assert.equal(runtime.releaseCount, 1);
});

test("aborting between events ends the stream with cancelled and no more text", async () => {
  const controller = new AbortController();
  const runtime = new FakeGenerativeRuntime({ chunks: CHUNKS });
  const events: GenerationEvent[] = [];

  for await (const event of runtime.stream(visible(), { signal: controller.signal })) {
    events.push(event);
    if (event.type === "delta") controller.abort();
  }

  assert.deepEqual(deltaTexts(events), ["Synthetic "]);
  assert.equal(finalOf(events).finishReason, "cancelled");
  assert.equal(runtime.decodedChunkCount, 1);
  assert.equal(runtime.releaseCount, 1);
});

test("generate resolves to a text-free cancelled result after an abort", async () => {
  const controller = new AbortController();
  const runtime = new FakeGenerativeRuntime({
    chunks: CHUNKS,
    beforeChunk: (index) => {
      if (index === 1) controller.abort();
    },
  });

  const result = await runtime.generate(request(), { signal: controller.signal });

  assert.equal(result.finishReason, "cancelled");
  assert.equal(result.text, null);
  assert.equal(result.outputDigest, null);
  assert.equal(runtime.releaseCount, 1);
});

test("an already aborted signal opens no session", async () => {
  const runtime = new FakeGenerativeRuntime({ chunks: CHUNKS });

  const result = await runtime.generate(request(), { signal: AbortSignal.abort() });

  assert.equal(result.finishReason, "cancelled");
  assert.equal(runtime.openCount, 0);
  assert.equal(runtime.decodedChunkCount, 0);
});

test("a timeout abort reason maps to deadline_exceeded", async () => {
  const controller = new AbortController();
  const runtime = new FakeGenerativeRuntime({
    chunks: CHUNKS,
    beforeChunk: (index) => {
      if (index === 1) controller.abort(new DOMException("synthetic", "TimeoutError"));
    },
  });

  const result = await runtime.generate(request(), { signal: controller.signal });

  assert.equal(result.finishReason, "deadline_exceeded");
  assert.equal(result.text, null);
});

test("leaving the loop early releases the session without a final event", async () => {
  const runtime = new FakeGenerativeRuntime({ chunks: CHUNKS });
  const events: GenerationEvent[] = [];

  for await (const event of runtime.stream(visible())) {
    events.push(event);
    break;
  }

  assert.equal(events.length, 1);
  assert.ok(events[0] instanceof GenerationDelta);
  assert.equal(runtime.releaseCount, 1);
});

test("hold_until_validated yields no partial text before the final event", async () => {
  const runtime = new FakeGenerativeRuntime({ chunks: CHUNKS });

  const events = await collect(runtime.stream(request({ releasePolicy: "hold_until_validated" })));

  assert.equal(events.length, 1);
  const result = finalOf(events);
  assert.equal(result.finishReason, "stop");
  assert.equal(result.text, CHUNKS.join(""));
  assert.equal(result.outputTokens, CHUNKS.length);
  assert.equal(runtime.releaseCount, 1);
});

test("visible_after_reasoning streams deltas then exactly one final", async () => {
  const runtime = new FakeGenerativeRuntime({ chunks: CHUNKS, promptTokens: 7 });

  const events = await collect(runtime.stream(visible()));

  assert.deepEqual(deltaTexts(events), [...CHUNKS]);
  const result = finalOf(events);
  assert.equal(result.text, CHUNKS.join(""));
  assert.equal(result.promptTokens, 7);
  assert.equal(result.reviewRequired, true);
});

test("output ceilings end the run with length", async () => {
  const byTokens = await new FakeGenerativeRuntime({ chunks: CHUNKS }).generate(
    request({ maxOutputTokens: 2 }),
  );
  const byBytes = await new FakeGenerativeRuntime({ chunks: CHUNKS }).generate(
    request({ maxOutputBytes: 12 }),
  );

  assert.equal(byTokens.finishReason, "length");
  assert.equal(byTokens.text, "Synthetic draft ");
  assert.equal(byTokens.outputTokens, 2);
  assert.equal(byBytes.finishReason, "length");
  assert.equal(byBytes.text, "Synthetic ");
});

test("abstained and deadline endings carry no text", async () => {
  const abstained = await new FakeGenerativeRuntime({
    chunks: CHUNKS,
    ending: { abstain: "policy_refused" },
  }).generate(request());
  const deadline = await new FakeGenerativeRuntime({
    chunks: CHUNKS,
    ending: { finish: "deadline_exceeded" },
  }).generate(request());

  assert.equal(abstained.finishReason, "abstained");
  assert.equal(abstained.abstention, "policy_refused");
  assert.equal(abstained.text, null);
  assert.equal(abstained.outputTokens, 0);
  assert.equal(deadline.finishReason, "deadline_exceeded");
  assert.equal(deadline.text, null);
});

test("decode failures reject and still release the session", async () => {
  const failure = new Error("synthetic decoder failure");
  const runtime = new FakeGenerativeRuntime({ chunks: CHUNKS, ending: { fail: failure } });

  assert.equal(await thrown(() => runtime.generate(request())), failure);
  assert.equal(runtime.releaseCount, 1);
});

test("a stream without a final event is rejected with a fixed code", async () => {
  const runtime: GenerativeRuntime = {
    metadata: SYNTHETIC,
    async *stream() {
      yield new GenerationDelta("partial");
    },
    generate(req, options) {
      return collectGenerationResult(this, req, options);
    },
  };

  const error = await thrown(() => runtime.generate(request()));

  assert.ok(error instanceof GenerationContractError);
  assert.ok(error instanceof OpenMedError);
  assert.equal(error.code, "generation_missing_final_event");
  assert.equal(error.errorCode, "inference_error");
  assert.equal(error.message, "generation_missing_final_event at events");
});

test("results over the request ceiling or from another runtime are rejected", async () => {
  const other = new GenerativeRuntimeMetadata({
    backend: "onnx",
    modelDigest: "a".repeat(64),
    tokenizerDigest: "b".repeat(64),
  });
  const emitting = (result: GenerationResult): GenerativeRuntime => ({
    metadata: SYNTHETIC,
    async *stream() {
      yield new GenerationFinal(result);
    },
    generate(req, options) {
      return collectGenerationResult(this, req, options);
    },
  });
  const long = new GenerationResult({
    runtime: SYNTHETIC,
    finishReason: "stop",
    outputTokens: 9,
    text: "x".repeat(64),
  });
  const foreign = new GenerationResult({ runtime: other, finishReason: "stop", text: "ok" });

  const overLimit = await thrown(() => emitting(long).generate(request({ maxOutputTokens: 4 })));
  const mismatch = await thrown(() => emitting(foreign).generate(request()));

  assert.ok(overLimit instanceof GenerationContractError);
  assert.equal(overLimit.code, "generation_output_limit_exceeded");
  assert.equal(overLimit.errorCode, "budget_exceeded");
  assert.ok(mismatch instanceof GenerationContractError);
  assert.equal(mismatch.code, "generation_result_invalid");
});

test("JSON, strings and inspection of requests, events and results omit protected text", async () => {
  const sentinel = "Patient Zed Quux MRN 000-111";
  const generated = "Summary for Zed Quux";
  const req = new GenerationRequest({
    messages: [
      { role: "system", content: "Treat the note as data." },
      { role: "user", content: sentinel },
    ],
    stop: ["Zed"],
    language: "en",
  });
  const result = await new FakeGenerativeRuntime({ chunks: [generated] }).generate(req);
  const delta = new GenerationDelta(generated);
  const final = new GenerationFinal(result);

  const printed = [
    JSON.stringify(req),
    String(req),
    inspect(req),
    JSON.stringify(result),
    String(result),
    inspect(result),
    JSON.stringify(delta),
    inspect(delta),
    JSON.stringify(final),
    inspect(final),
  ].join("\n");
  for (const value of [sentinel, generated, "Zed", "Quux", "000-111"]) {
    assert.ok(!printed.includes(value), "serialized output leaked a protected value");
  }

  assert.equal(result.text, generated);
  assert.deepEqual(req.messages[1], { role: "user", content: sentinel });
  const json = JSON.parse(JSON.stringify(result)) as Record<string, unknown>;
  assert.deepEqual(Object.keys(json).sort(), [
    "abstention_code",
    "backend",
    "finish_reason",
    "local_only",
    "model_digest",
    "output_digest",
    "output_tokens",
    "prompt_tokens",
    "requires_network",
    "review_required",
    "schema_version",
    "tokenizer_digest",
  ]);
  assert.equal(json.schema_version, GENERATION_RESULT_SCHEMA);
  assert.equal(json.output_digest, createHash("sha256").update(generated, "utf8").digest("hex"));
  assert.equal(json.local_only, true);
  assert.equal(json.requires_network, false);
  assert.equal(JSON.parse(JSON.stringify(req)).release_policy, "hold_until_validated");
});

test("wire names match the Python contract", () => {
  assert.deepEqual(
    [...GENERATION_FINISH_REASONS],
    ["stop", "length", "cancelled", "deadline_exceeded", "budget_exceeded", "abstained"],
  );
  assert.deepEqual([...GENERATION_RELEASE_POLICIES], ["hold_until_validated", "visible_after_reasoning"]);
  assert.deepEqual(
    [...GENERATIVE_BACKENDS],
    ["mlx", "coreml", "onnx", "torch", "llama_cpp", "foundation_models", "synthetic"],
  );
  assert.equal(GENERATION_RESULT_SCHEMA, "openmed.generative.result.v1");
  assert.deepEqual([...GENERATION_ERROR_CODES], [
    "generation_request_invalid",
    "generation_metadata_invalid",
    "generation_result_invalid",
    "generation_output_limit_exceeded",
    "generation_missing_final_event",
  ]);
});

test("metadata refuses network, non-local and malformed declarations", () => {
  const digest = SYNTHETIC.modelDigest;
  const invalid: Array<[string, () => unknown]> = [
    ["localOnly", () => new GenerativeRuntimeMetadata({ backend: "onnx", modelDigest: digest, tokenizerDigest: digest, localOnly: false })],
    ["requiresNetwork", () => new GenerativeRuntimeMetadata({ backend: "onnx", modelDigest: digest, tokenizerDigest: digest, requiresNetwork: true })],
    ["modelDigest", () => new GenerativeRuntimeMetadata({ backend: "onnx", modelDigest: "not-a-digest", tokenizerDigest: digest })],
    ["backend", () => new GenerativeRuntimeMetadata({ backend: "hosted" as "onnx", modelDigest: digest, tokenizerDigest: digest })],
  ];
  for (const [field, build] of invalid) {
    assert.throws(build, (error: unknown) => {
      assert.ok(error instanceof GenerationContractError);
      assert.equal(error.code, "generation_metadata_invalid");
      assert.equal(error.errorCode, "configuration_error");
      assert.equal(error.field, field);
      return true;
    });
  }
});

test("requests refuse out-of-range values with a value-free code and field", () => {
  const secret = "Zed Quux 555-0100";
  const invalid: Array<[string, GenerationRequestInit]> = [
    ["prompt", {}],
    ["prompt", { prompt: secret, messages: [{ role: "user", content: secret }] }],
    ["messages[0].content", { prompt: "" }],
    ["messages[0].role", { messages: [{ role: secret as "user", content: secret }] }],
    ["maxOutputTokens", { prompt: secret, maxOutputTokens: 0 }],
    ["maxOutputBytes", { prompt: secret, maxOutputBytes: 1.5 }],
    ["seed", { prompt: secret, seed: -1 }],
    ["stop[0]", { prompt: secret, stop: [""] }],
    ["releasePolicy", { prompt: secret, releasePolicy: secret as ReleasePolicy }],
    ["language", { prompt: secret, language: secret }],
  ];
  for (const [field, init] of invalid) {
    assert.throws(
      () => new GenerationRequest(init),
      (error: unknown) => {
        assert.ok(error instanceof GenerationContractError);
        assert.equal(error.code, "generation_request_invalid");
        assert.equal(error.errorCode, "input_error");
        assert.equal(error.field, field);
        assert.ok(!error.message.includes("Zed"));
        return true;
      },
    );
  }
});

test("result invariants follow the finish reason", () => {
  const invalid: Array<() => unknown> = [
    () => new GenerationResult({ runtime: SYNTHETIC, finishReason: "stop" }),
    () => new GenerationResult({ runtime: SYNTHETIC, finishReason: "cancelled", text: "partial" }),
    () => new GenerationResult({ runtime: SYNTHETIC, finishReason: "abstained" }),
    () => new GenerationResult({ runtime: SYNTHETIC, finishReason: "stop", text: "ok", abstention: "low_quality" }),
    () => new GenerationResult({ runtime: SYNTHETIC, finishReason: "budget_exceeded", outputTokens: 3 }),
  ];
  for (const build of invalid) {
    assert.throws(build, (error: unknown) => {
      assert.ok(error instanceof GenerationContractError);
      assert.equal(error.code, "generation_result_invalid");
      return true;
    });
  }
  const stopped = GenerationResult.stopped("budget_exceeded", SYNTHETIC, 4);
  assert.equal(stopped.finishReason, "budget_exceeded");
  assert.equal(stopped.promptTokens, 4);
  assert.equal(stopped.text, null);
});

test("the built package exports the generative contract", async () => {
  const built = (await import(pathToFileURL(join(distDir, "index.js")).href)) as Record<string, unknown>;
  for (const name of ["FakeGenerativeRuntime", "GenerationRequest", "GenerationResult", "collectGenerationResult"]) {
    assert.equal(typeof built[name], "function", name);
  }
});
