/**
 * The local generative runtime contract shared with `openmed.core.generative`
 * (Python), OpenMedKit's `OpenMedGenerativeRuntime` (Swift) and
 * `com.openmed.openmedkit.generative` (Kotlin).
 *
 * A runtime streams `GenerationEvent`s as an `AsyncIterable` and stops when the
 * caller's `AbortSignal` aborts. Wire names (`FinishReason`, `ReleasePolicy`,
 * `GenerativeBackend`) equal the Python values.
 *
 * Prompts, stop sequences and generated text are protected. They are readable
 * through accessors but are kept out of `JSON.stringify`, `String()`, Node's
 * `util.inspect` and every error message. Generated text is a draft for human
 * review and never triggers a clinical action. This module loads no model and
 * makes no network request.
 */
import { Sha256 } from "../bundle-cache";
import type { OpenMedErrorCode } from "../error-codes";
import { OpenMedError } from "../errors";
import { MULTIMODAL_ABSTENTION_CODES, type MultimodalAbstentionCode } from "../multimodal/packet";

/** Why a run ended, in the Python `FinishReason` order. */
export const GENERATION_FINISH_REASONS = Object.freeze([
  "stop",
  "length",
  "cancelled",
  "deadline_exceeded",
  "budget_exceeded",
  "abstained",
] as const);

export type FinishReason = (typeof GENERATION_FINISH_REASONS)[number];

/** Finish reasons whose result carries no text and no output tokens. */
export type StoppedFinishReason = "cancelled" | "deadline_exceeded" | "budget_exceeded";

/** When streamed text may reach the caller, in the Python `ReleasePolicy` order. */
export const GENERATION_RELEASE_POLICIES = Object.freeze([
  "hold_until_validated",
  "visible_after_reasoning",
] as const);

export type ReleasePolicy = (typeof GENERATION_RELEASE_POLICIES)[number];

/** Local runtime families, in the Python `GenerativeBackend` order. */
export const GENERATIVE_BACKENDS = Object.freeze([
  "mlx",
  "coreml",
  "onnx",
  "torch",
  "llama_cpp",
  "foundation_models",
  "synthetic",
] as const);

export type GenerativeBackend = (typeof GENERATIVE_BACKENDS)[number];

/** Message roles, matching the Python `GenerationMessage.role` values. */
export const GENERATION_ROLES = Object.freeze(["system", "user", "assistant"] as const);

export type GenerationRole = (typeof GENERATION_ROLES)[number];

/** Abstention codes an `abstained` result may name (the shared multimodal set). */
export const GENERATION_ABSTENTION_CODES: typeof MULTIMODAL_ABSTENTION_CODES =
  MULTIMODAL_ABSTENTION_CODES;

export type GenerationAbstentionCode = MultimodalAbstentionCode;

/** Stable contract error codes, matching the Swift and Kotlin runtime errors. */
export const GENERATION_ERROR_CODES = Object.freeze([
  "generation_request_invalid",
  "generation_metadata_invalid",
  "generation_result_invalid",
  "generation_output_limit_exceeded",
  "generation_missing_final_event",
] as const);

export type GenerationErrorCode = (typeof GENERATION_ERROR_CODES)[number];

/** Contract bounds shared with Swift and Kotlin. */
export const GENERATION_LIMITS = Object.freeze({
  /** Default output token ceiling. */
  defaultMaxOutputTokens: 512,
  /** Default output ceiling in UTF-8 bytes. */
  defaultMaxOutputBytes: 65_536,
  /** Largest token count a request or result may name. */
  maxTokens: 131_072,
  /** Largest prompt or output size in UTF-8 bytes. */
  maxTextBytes: 1_048_576,
  /** Most messages in one request. */
  maxMessages: 256,
  /** Most stop sequences in one request. */
  maxStopSequences: 64,
  /** Most UTF-8 bytes in one stop sequence. */
  maxStopBytes: 1_024,
  /** Largest sampling seed (2^32 - 1). */
  maxSeed: 4_294_967_295,
});

/** Schema of {@link GenerationResult.toJSON}, equal to the Python result JSON. */
export const GENERATION_RESULT_SCHEMA = "openmed.generative.result.v1";

const ERROR_CATEGORIES: Readonly<Record<GenerationErrorCode, OpenMedErrorCode>> = Object.freeze({
  generation_request_invalid: "input_error",
  generation_metadata_invalid: "configuration_error",
  generation_result_invalid: "inference_error",
  generation_output_limit_exceeded: "budget_exceeded",
  generation_missing_final_event: "inference_error",
});

/**
 * A refused generative value or a broken stream. The message names the code
 * and a field path only, never prompts, generated text or the rejected value.
 */
export class GenerationContractError extends OpenMedError {
  declare readonly code: GenerationErrorCode;
  /** Value-free field path, for example `maxOutputTokens` or `events`. */
  readonly field: string;

  constructor(code: GenerationErrorCode, field: string) {
    super(ERROR_CATEGORIES[code], `${code} at ${field}`, { code });
    this.name = "GenerationContractError";
    this.field = field;
  }
}

const INSPECT = Symbol.for("nodejs.util.inspect.custom");
const UTF8 = new TextEncoder();
const SHA256_HEX = /^[0-9a-f]{64}$/;
const LANGUAGE_TAG = /^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8}){0,4}$/;

function fail(code: GenerationErrorCode, field: string): never {
  throw new GenerationContractError(code, field);
}

function utf8Bytes(text: string): number {
  return UTF8.encode(text).length;
}

function boundedInteger(
  value: unknown,
  minimum: number,
  maximum: number,
  code: GenerationErrorCode,
  field: string,
): number {
  if (
    typeof value !== "number" ||
    !Number.isSafeInteger(value) ||
    value < minimum ||
    value > maximum
  ) {
    fail(code, field);
  }
  return value;
}

function member<T extends string>(
  values: readonly T[],
  value: unknown,
  code: GenerationErrorCode,
  field: string,
): T {
  if (typeof value !== "string" || !(values as readonly string[]).includes(value)) {
    fail(code, field);
  }
  return value as T;
}

// Node's util.inspect (console.log) shows the redacted string, not fields.
function redactInspection(type: { prototype: { toString(): string } }): void {
  Object.defineProperty(type.prototype, INSPECT, {
    value(this: { toString(): string }) {
      return this.toString();
    },
  });
}

/** One protected message. `content` may hold PHI and is untrusted data. */
export interface GenerationMessage {
  readonly role: GenerationRole;
  readonly content: string;
}

/** Construction input for {@link GenerationRequest}: `prompt` or `messages`. */
export interface GenerationRequestInit {
  /** One protected user prompt. Give this or `messages`, not both. */
  readonly prompt?: string;
  /** Protected messages in order. Give this or `prompt`, not both. */
  readonly messages?: readonly GenerationMessage[];
  /** Output token ceiling, 1 to 131,072. Defaults to 512. */
  readonly maxOutputTokens?: number;
  /** Output ceiling in UTF-8 bytes, 1 to 1,048,576. Defaults to 65,536. */
  readonly maxOutputBytes?: number;
  /** Sampling seed, 0 to 2^32 - 1, for seeded runtimes. */
  readonly seed?: number | null;
  /** Protected, non-empty stop sequences. */
  readonly stop?: readonly string[];
  /** Whether the runtime must decode greedily where it can. Defaults to `true`. */
  readonly deterministic?: boolean;
  /** When streamed text may reach the caller. Defaults to `hold_until_validated`. */
  readonly releasePolicy?: ReleasePolicy;
  /** BCP 47 language of the source text, or `null` when unknown. */
  readonly language?: string | null;
}

/**
 * A protected, bounded generation request. Structured tasks keep the default
 * `hold_until_validated` policy, which streams no partial text.
 */
export class GenerationRequest {
  readonly maxOutputTokens: number;
  readonly maxOutputBytes: number;
  readonly seed: number | null;
  readonly deterministic: boolean;
  readonly releasePolicy: ReleasePolicy;
  readonly language: string | null;
  /** Number of messages. */
  readonly messageCount: number;
  /** Total UTF-8 size of all message contents. */
  readonly promptBytes: number;
  /** Number of stop sequences. */
  readonly stopCount: number;
  readonly #messages: readonly GenerationMessage[];
  readonly #stop: readonly string[];

  /**
   * @throws GenerationContractError `generation_request_invalid` when both or
   *   neither of `prompt` and `messages` are given, a message is empty or has
   *   an unknown role, or a bound, the seed, a stop sequence or the language
   *   tag is out of range.
   */
  constructor(init: GenerationRequestInit) {
    const code: GenerationErrorCode = "generation_request_invalid";
    const limits = GENERATION_LIMITS;
    if ((init?.prompt === undefined) === (init?.messages === undefined)) {
      fail(code, "prompt");
    }
    const source =
      init.prompt !== undefined ? [{ role: "user", content: init.prompt }] : init.messages;
    if (!Array.isArray(source) || source.length === 0 || source.length > limits.maxMessages) {
      fail(code, "messages");
    }
    let promptBytes = 0;
    const messages = source.map((message: unknown, index: number) => {
      const item = (message ?? {}) as Partial<GenerationMessage>;
      const role = member(GENERATION_ROLES, item.role, code, `messages[${index}].role`);
      if (typeof item.content !== "string" || item.content.length === 0) {
        fail(code, `messages[${index}].content`);
      }
      promptBytes += utf8Bytes(item.content);
      return Object.freeze({ role, content: item.content });
    });
    if (promptBytes > limits.maxTextBytes) fail(code, "messages");
    const stop = init.stop ?? [];
    if (!Array.isArray(stop) || stop.length > limits.maxStopSequences) fail(code, "stop");
    stop.forEach((sequence: unknown, index: number) => {
      if (
        typeof sequence !== "string" ||
        sequence.length === 0 ||
        utf8Bytes(sequence) > limits.maxStopBytes
      ) {
        fail(code, `stop[${index}]`);
      }
    });
    this.maxOutputTokens = boundedInteger(
      init.maxOutputTokens ?? limits.defaultMaxOutputTokens,
      1,
      limits.maxTokens,
      code,
      "maxOutputTokens",
    );
    this.maxOutputBytes = boundedInteger(
      init.maxOutputBytes ?? limits.defaultMaxOutputBytes,
      1,
      limits.maxTextBytes,
      code,
      "maxOutputBytes",
    );
    this.seed =
      init.seed === undefined || init.seed === null
        ? null
        : boundedInteger(init.seed, 0, limits.maxSeed, code, "seed");
    if (init.deterministic !== undefined && typeof init.deterministic !== "boolean") {
      fail(code, "deterministic");
    }
    this.deterministic = init.deterministic ?? true;
    this.releasePolicy = member(
      GENERATION_RELEASE_POLICIES,
      init.releasePolicy ?? "hold_until_validated",
      code,
      "releasePolicy",
    );
    const language = init.language ?? null;
    if (language !== null && (typeof language !== "string" || !LANGUAGE_TAG.test(language))) {
      fail(code, "language");
    }
    this.language = language;
    this.#messages = Object.freeze(messages);
    this.#stop = Object.freeze([...stop] as string[]);
    this.messageCount = messages.length;
    this.promptBytes = promptBytes;
    this.stopCount = this.#stop.length;
    Object.freeze(this);
  }

  /** Protected messages. Route them only to a local runtime. */
  get messages(): readonly GenerationMessage[] {
    return this.#messages;
  }

  /** Protected stop sequences. */
  get stop(): readonly string[] {
    return this.#stop;
  }

  /** Value-free summary: counts, limits and policy codes. */
  toJSON() {
    return {
      message_count: this.messageCount,
      prompt_bytes: this.promptBytes,
      max_output_tokens: this.maxOutputTokens,
      max_output_bytes: this.maxOutputBytes,
      seeded: this.seed !== null,
      stop_count: this.stopCount,
      deterministic: this.deterministic,
      release_policy: this.releasePolicy,
      language: this.language,
    };
  }

  toString(): string {
    return (
      `GenerationRequest(messages=${this.messageCount}, promptBytes=${this.promptBytes}, ` +
      `maxOutputTokens=${this.maxOutputTokens}, maxOutputBytes=${this.maxOutputBytes}, ` +
      `releasePolicy=${this.releasePolicy})`
    );
  }
}

/** Construction input for {@link GenerativeRuntimeMetadata}. */
export interface GenerativeRuntimeMetadataInit {
  readonly backend: GenerativeBackend;
  /** Lowercase SHA-256 hex of the model artifact. */
  readonly modelDigest: string;
  /** Lowercase SHA-256 hex of the tokenizer artifact. */
  readonly tokenizerDigest: string;
  /** Must be `true` when given. */
  readonly localOnly?: boolean;
  /** Must be `false` when given. */
  readonly requiresNetwork?: boolean;
}

/**
 * Pinned declaration of a local runtime. It is not a qualification
 * certificate. No hosted backend or network-backed runtime can be declared.
 */
export class GenerativeRuntimeMetadata {
  readonly backend: GenerativeBackend;
  readonly modelDigest: string;
  readonly tokenizerDigest: string;
  readonly localOnly: true = true;
  readonly requiresNetwork: false = false;

  /**
   * @throws GenerationContractError `generation_metadata_invalid` for an
   *   unknown backend, a digest that is not lowercase SHA-256 hex,
   *   `localOnly: false` or `requiresNetwork: true`.
   */
  constructor(init: GenerativeRuntimeMetadataInit) {
    const code: GenerationErrorCode = "generation_metadata_invalid";
    this.backend = member(GENERATIVE_BACKENDS, init?.backend, code, "backend");
    if (typeof init.modelDigest !== "string" || !SHA256_HEX.test(init.modelDigest)) {
      fail(code, "modelDigest");
    }
    if (typeof init.tokenizerDigest !== "string" || !SHA256_HEX.test(init.tokenizerDigest)) {
      fail(code, "tokenizerDigest");
    }
    if (init.localOnly !== undefined && init.localOnly !== true) fail(code, "localOnly");
    if (init.requiresNetwork !== undefined && init.requiresNetwork !== false) {
      fail(code, "requiresNetwork");
    }
    this.modelDigest = init.modelDigest;
    this.tokenizerDigest = init.tokenizerDigest;
    Object.freeze(this);
  }

  /** Whether `other` declares the same backend and digests. */
  equals(other: GenerativeRuntimeMetadata): boolean {
    return (
      other.backend === this.backend &&
      other.modelDigest === this.modelDigest &&
      other.tokenizerDigest === this.tokenizerDigest
    );
  }

  toJSON() {
    return {
      backend: this.backend,
      model_digest: this.modelDigest,
      tokenizer_digest: this.tokenizerDigest,
      local_only: true,
      requires_network: false,
    };
  }

  toString(): string {
    return `GenerativeRuntimeMetadata(backend=${this.backend})`;
  }
}

/** Construction input for {@link GenerationResult}. */
export interface GenerationResultInit {
  readonly runtime: GenerativeRuntimeMetadata;
  readonly finishReason: FinishReason;
  readonly promptTokens?: number;
  readonly outputTokens?: number;
  /** Protected text; required for `stop` and `length`, absent otherwise. */
  readonly text?: string | null;
  /** Required exactly for `abstained`. */
  readonly abstention?: GenerationAbstentionCode | null;
}

/**
 * Protected generated text, or a text-free outcome.
 *
 * `stop` and `length` results carry text. `cancelled`, `deadline_exceeded`,
 * `budget_exceeded` and `abstained` results carry no text and zero output
 * tokens, and only `abstained` names an abstention code. Every result needs
 * human review before any clinical use.
 */
export class GenerationResult {
  readonly runtime: GenerativeRuntimeMetadata;
  readonly finishReason: FinishReason;
  readonly promptTokens: number;
  readonly outputTokens: number;
  /** Generated output size in UTF-8 bytes. */
  readonly outputBytes: number;
  readonly abstention: GenerationAbstentionCode | null;
  /** Always `true`: generated output is a draft for human review. */
  readonly reviewRequired: true = true;
  readonly #text: string | null;
  #digest: string | null | undefined;

  /**
   * @throws GenerationContractError `generation_result_invalid` when the text,
   *   token counts or abstention code break the finish-reason invariants.
   */
  constructor(init: GenerationResultInit) {
    const code: GenerationErrorCode = "generation_result_invalid";
    const limits = GENERATION_LIMITS;
    if (!(init?.runtime instanceof GenerativeRuntimeMetadata)) fail(code, "runtime");
    this.runtime = init.runtime;
    this.finishReason = member(GENERATION_FINISH_REASONS, init.finishReason, code, "finishReason");
    this.promptTokens = boundedInteger(init.promptTokens ?? 0, 0, limits.maxTokens, code, "promptTokens");
    this.outputTokens = boundedInteger(init.outputTokens ?? 0, 0, limits.maxTokens, code, "outputTokens");
    const text = init.text ?? null;
    const carriesText = this.finishReason === "stop" || this.finishReason === "length";
    if (carriesText) {
      if (typeof text !== "string") fail(code, "text");
      if (utf8Bytes(text) > limits.maxTextBytes) fail(code, "text");
    } else {
      if (text !== null) fail(code, "text");
      if (this.outputTokens !== 0) fail(code, "outputTokens");
    }
    const abstention = init.abstention ?? null;
    if (this.finishReason === "abstained") {
      this.abstention = member(GENERATION_ABSTENTION_CODES, abstention, code, "abstention");
    } else {
      if (abstention !== null) fail(code, "abstention");
      this.abstention = null;
    }
    this.#text = text;
    this.outputBytes = text === null ? 0 : utf8Bytes(text);
    Object.freeze(this);
  }

  /** A text-free `cancelled`, `deadline_exceeded` or `budget_exceeded` result. */
  static stopped(
    reason: StoppedFinishReason,
    runtime: GenerativeRuntimeMetadata,
    promptTokens = 0,
  ): GenerationResult {
    return new GenerationResult({ runtime, finishReason: reason, promptTokens });
  }

  /** A text-free `abstained` result with its abstention code. */
  static abstained(
    abstention: GenerationAbstentionCode,
    runtime: GenerativeRuntimeMetadata,
    promptTokens = 0,
  ): GenerationResult {
    return new GenerationResult({ runtime, finishReason: "abstained", promptTokens, abstention });
  }

  /** Protected generated text, or `null`. Route it only to a review step. */
  get text(): string | null {
    return this.#text;
  }

  /** Lowercase SHA-256 hex of the UTF-8 text, or `null` without text. */
  get outputDigest(): string | null {
    if (this.#digest === undefined) {
      this.#digest = this.#text
        ? new Sha256().update(UTF8.encode(this.#text)).digest().slice("sha256:".length)
        : null;
    }
    return this.#digest;
  }

  /**
   * Value-free JSON with the Python `GenerationResult.to_json()` fields plus
   * `abstention_code` and `review_required`; never the text.
   */
  toJSON() {
    return {
      schema_version: GENERATION_RESULT_SCHEMA,
      backend: this.runtime.backend,
      model_digest: this.runtime.modelDigest,
      tokenizer_digest: this.runtime.tokenizerDigest,
      local_only: true,
      requires_network: false,
      finish_reason: this.finishReason,
      prompt_tokens: this.promptTokens,
      output_tokens: this.outputTokens,
      output_digest: this.outputDigest,
      abstention_code: this.abstention,
      review_required: true,
    };
  }

  toString(): string {
    return (
      `GenerationResult(finishReason=${this.finishReason}, promptTokens=${this.promptTokens}, ` +
      `outputTokens=${this.outputTokens}, outputBytes=${this.outputBytes}, ` +
      `abstention=${this.abstention ?? "none"}, backend=${this.runtime.backend})`
    );
  }
}

/**
 * Newly visible protected text. Emitted only under `visible_after_reasoning`.
 */
export class GenerationDelta {
  readonly type = "delta" as const;
  /** Delta size in UTF-8 bytes. */
  readonly textBytes: number;
  readonly #text: string;

  constructor(text: string) {
    if (typeof text !== "string") fail("generation_result_invalid", "delta");
    this.#text = text;
    this.textBytes = utf8Bytes(text);
    Object.freeze(this);
  }

  /** Protected delta text. */
  get text(): string {
    return this.#text;
  }

  toJSON() {
    return { type: this.type, text_bytes: this.textBytes };
  }

  toString(): string {
    return `GenerationDelta(textBytes=${this.textBytes})`;
  }
}

/** The single terminal event of a run. Nothing follows it. */
export class GenerationFinal {
  readonly type = "final" as const;
  readonly result: GenerationResult;

  constructor(result: GenerationResult) {
    if (!(result instanceof GenerationResult)) fail("generation_result_invalid", "result");
    this.result = result;
    Object.freeze(this);
  }

  toJSON() {
    return { type: this.type, result: this.result.toJSON() };
  }

  toString(): string {
    return `GenerationFinal(${this.result.toString()})`;
  }
}

for (const type of [GenerationRequest, GenerationResult, GenerationDelta, GenerationFinal]) {
  redactInspection(type);
}

/** One streamed event. */
export type GenerationEvent = GenerationDelta | GenerationFinal;

/** Per-call options for {@link GenerativeRuntime}. */
export interface GenerationOptions {
  /**
   * Stops the run. An abort ends it as `cancelled`, or as `deadline_exceeded`
   * when the abort reason is a `TimeoutError` (as from `AbortSignal.timeout`).
   */
  readonly signal?: AbortSignal;
}

/**
 * A local generative runtime: a browser Maple build, an ONNX Runtime Web
 * session or a test fake.
 *
 * Contract rules every implementation follows:
 *
 * - `stream` returns an `AsyncIterable` that yields `delta` events only under
 *   `visible_after_reasoning` and ends with exactly one `final` event.
 * - Aborting `options.signal` stops decoding before the next step, releases
 *   the runtime's sessions and ends the stream with a text-free `cancelled`
 *   final event. Leaving the loop early (`break`) also releases them.
 * - `generate` resolves to the final result, including a `cancelled` one after
 *   an abort, instead of rejecting.
 * - Errors and `JSON.stringify`, `String()` or `util.inspect` output are
 *   value-free; generated text appears only in `GenerationDelta.text` and
 *   `GenerationResult.text`.
 */
export interface GenerativeRuntime {
  /** The pinned local-only declaration, read without I/O. */
  readonly metadata: GenerativeRuntimeMetadata;
  /** Streams the events of one run. */
  stream(request: GenerationRequest, options?: GenerationOptions): AsyncIterable<GenerationEvent>;
  /** Runs one request to completion and resolves to its final result. */
  generate(request: GenerationRequest, options?: GenerationOptions): Promise<GenerationResult>;
}

/** The finish reason an aborted signal maps to. */
export function abortFinishReason(signal: AbortSignal): "cancelled" | "deadline_exceeded" {
  const reason: unknown = signal.reason;
  return typeof reason === "object" &&
    reason !== null &&
    (reason as { name?: unknown }).name === "TimeoutError"
    ? "deadline_exceeded"
    : "cancelled";
}

/**
 * Collect `runtime.stream(...)` into its final result: the shared
 * implementation of {@link GenerativeRuntime.generate}.
 *
 * @throws GenerationContractError `generation_missing_final_event` when the
 *   stream ends without a final event and the signal did not abort,
 *   `generation_result_invalid` for a second final event, an event after it or
 *   a result from another runtime, and `generation_output_limit_exceeded` when
 *   the result exceeds the request's ceilings.
 */
export async function collectGenerationResult(
  runtime: GenerativeRuntime,
  request: GenerationRequest,
  options: GenerationOptions = {},
): Promise<GenerationResult> {
  const metadata = runtime.metadata;
  let final: GenerationResult | null = null;
  for await (const event of runtime.stream(request, options)) {
    if (final !== null) fail("generation_result_invalid", "events");
    if (event.type === "final") final = event.result;
  }
  if (final === null) {
    const signal = options.signal;
    if (signal?.aborted) return GenerationResult.stopped(abortFinishReason(signal), metadata);
    fail("generation_missing_final_event", "events");
  }
  if (!final.runtime.equals(metadata)) fail("generation_result_invalid", "runtime");
  if (final.outputTokens > request.maxOutputTokens) {
    fail("generation_output_limit_exceeded", "outputTokens");
  }
  if (final.outputBytes > request.maxOutputBytes) {
    fail("generation_output_limit_exceeded", "outputBytes");
  }
  return final;
}

// ---------------------------------------------------------------------------
// Stream driver for runtimes in this package. Not part of the root exports.

/** How a decode loop ended. */
export type GenerationEnding =
  | { readonly finish: FinishReason }
  | { readonly abstain: GenerationAbstentionCode };

/** One decoded piece of visible text and the tokens it counts as. */
export interface GenerationChunk {
  readonly text: string;
  readonly tokens?: number;
}

/** A native session for one run. `close` runs once, whatever the outcome. */
export interface GenerationSession {
  decode(signal: AbortSignal): AsyncIterator<GenerationChunk | string, GenerationEnding, undefined>;
  close(): void;
}

/** Input of {@link runGeneration}. */
export interface RunGenerationOptions {
  readonly request: GenerationRequest;
  readonly metadata: GenerativeRuntimeMetadata;
  readonly promptTokens?: number;
  readonly signal?: AbortSignal | undefined;
  readonly open: () => GenerationSession;
}

const ABORTED: unique symbol = Symbol("aborted");

function raceAbort<T>(
  pending: Promise<T>,
  signal: AbortSignal | undefined,
): Promise<T | typeof ABORTED> {
  if (signal === undefined) return pending;
  if (signal.aborted) {
    pending.catch(() => undefined);
    return Promise.resolve(ABORTED);
  }
  return new Promise((resolve, reject) => {
    const onAbort = () => resolve(ABORTED);
    signal.addEventListener("abort", onAbort, { once: true });
    pending.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (error: unknown) => {
        signal.removeEventListener("abort", onAbort);
        reject(error);
      },
    );
  });
}

function endingResult(
  ending: GenerationEnding,
  metadata: GenerativeRuntimeMetadata,
  promptTokens: number,
  text: string,
  outputTokens: number,
): GenerationResult {
  if ("abstain" in ending) return GenerationResult.abstained(ending.abstain, metadata, promptTokens);
  switch (ending.finish) {
    case "stop":
    case "length":
      return new GenerationResult({
        runtime: metadata,
        finishReason: ending.finish,
        promptTokens,
        outputTokens,
        text,
      });
    case "abstained":
      return fail("generation_result_invalid", "abstention");
    default:
      return GenerationResult.stopped(ending.finish, metadata, promptTokens);
  }
}

/**
 * Drive one run's decode loop as a contract-conforming event stream.
 *
 * It applies the release policy and output ceilings, opens the session only
 * when the signal has not already aborted, closes it before the final event
 * (or when the consumer leaves early or decoding throws), and turns an abort
 * into a text-free final event.
 */
export async function* runGeneration(
  options: RunGenerationOptions,
): AsyncGenerator<GenerationEvent, void, undefined> {
  const { request, metadata, signal } = options;
  const promptTokens = options.promptTokens ?? 0;
  if (signal?.aborted) {
    yield new GenerationFinal(
      GenerationResult.stopped(abortFinishReason(signal), metadata, promptTokens),
    );
    return;
  }
  const session = options.open();
  let loop: AsyncIterator<GenerationChunk | string, GenerationEnding, undefined> | undefined;
  let loopDone = false;
  let result: GenerationResult;
  try {
    loop = session.decode(signal ?? new AbortController().signal);
    const parts: string[] = [];
    let tokens = 0;
    let bytes = 0;
    let ending: GenerationEnding;
    for (;;) {
      const step = await raceAbort(loop.next(), signal);
      if (step === ABORTED) {
        ending = { finish: abortFinishReason(signal!) };
        break;
      }
      if (step.done) {
        loopDone = true;
        ending = step.value;
        break;
      }
      const chunk = typeof step.value === "string" ? { text: step.value } : step.value;
      if (typeof chunk?.text !== "string") fail("generation_result_invalid", "chunk");
      const count = boundedInteger(
        chunk.tokens ?? 1,
        0,
        GENERATION_LIMITS.maxTokens,
        "generation_result_invalid",
        "chunk.tokens",
      );
      const chunkBytes = utf8Bytes(chunk.text);
      if (tokens + count > request.maxOutputTokens || bytes + chunkBytes > request.maxOutputBytes) {
        ending = { finish: "length" };
        break;
      }
      tokens += count;
      bytes += chunkBytes;
      parts.push(chunk.text);
      if (request.releasePolicy === "visible_after_reasoning" && chunk.text.length > 0) {
        yield new GenerationDelta(chunk.text);
      }
      if (signal?.aborted) {
        ending = { finish: abortFinishReason(signal) };
        break;
      }
    }
    result = endingResult(ending, metadata, promptTokens, parts.join(""), tokens);
  } finally {
    if (loop !== undefined && !loopDone && typeof loop.return === "function") {
      // A pending step may never settle after an abort; do not wait for it.
      Promise.resolve()
        .then(() => loop?.return?.())
        .catch(() => undefined);
    }
    session.close();
  }
  yield new GenerationFinal(result);
}
