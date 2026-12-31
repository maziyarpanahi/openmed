/**
 * A deterministic, offline {@link GenerativeRuntime} for tests and previews.
 */
import { Sha256 } from "../bundle-cache";
import {
  GenerativeRuntimeMetadata,
  collectGenerationResult,
  runGeneration,
  type FinishReason,
  type GenerationAbstentionCode,
  type GenerationEnding,
  type GenerationEvent,
  type GenerationOptions,
  type GenerationRequest,
  type GenerationResult,
  type GenerationSession,
  type GenerativeRuntime,
} from "./runtime";

/** How a fake run ends after its chunks. */
export type FakeGenerationEnding =
  | { readonly finish: FinishReason }
  | { readonly abstain: GenerationAbstentionCode }
  | { readonly fail: unknown };

/** Options of {@link FakeGenerativeRuntime}. */
export interface FakeGenerativeRuntimeOptions {
  /** Visible text pieces, one token each. */
  readonly chunks: readonly string[];
  /** How the run ends after the chunks. Defaults to `{ finish: "stop" }`. */
  readonly ending?: FakeGenerationEnding;
  /** Prompt token count to report. Defaults to 0. */
  readonly promptTokens?: number;
  /** Declaration to report. Defaults to {@link FakeGenerativeRuntime.syntheticMetadata}. */
  readonly metadata?: GenerativeRuntimeMetadata;
  /** Runs before each chunk with its index, so a test can pause or abort mid-stream. */
  readonly beforeChunk?: (index: number, signal: AbortSignal) => void | Promise<void>;
}

const UTF8 = new TextEncoder();

function syntheticDigest(label: string): string {
  return new Sha256().update(UTF8.encode(label)).digest().slice("sha256:".length);
}

/**
 * "Decodes" its chunks through the shared stream driver, so it follows the
 * release policy, the output ceilings and the abort rules every runtime must.
 * Each run opens a simulated session that is closed when the run ends, aborts
 * or is left early. It never loads a model, reads files or uses the network.
 */
export class FakeGenerativeRuntime implements GenerativeRuntime {
  /** Synthetic declaration with digests of fixed placeholder strings. */
  static readonly syntheticMetadata: GenerativeRuntimeMetadata = new GenerativeRuntimeMetadata({
    backend: "synthetic",
    modelDigest: syntheticDigest("openmed-synthetic-generative-model"),
    tokenizerDigest: syntheticDigest("openmed-synthetic-generative-tokenizer"),
  });

  readonly metadata: GenerativeRuntimeMetadata;
  readonly #chunks: readonly string[];
  readonly #ending: FakeGenerationEnding;
  readonly #promptTokens: number;
  readonly #beforeChunk: FakeGenerativeRuntimeOptions["beforeChunk"];
  #opened = 0;
  #released = 0;
  #decoded = 0;

  constructor(options: FakeGenerativeRuntimeOptions) {
    this.#chunks = Object.freeze([...options.chunks]);
    this.#ending = options.ending ?? { finish: "stop" };
    this.#promptTokens = options.promptTokens ?? 0;
    this.#beforeChunk = options.beforeChunk;
    this.metadata = options.metadata ?? FakeGenerativeRuntime.syntheticMetadata;
  }

  /** Simulated sessions opened, one per run that started decoding. */
  get openCount(): number {
    return this.#opened;
  }

  /** Simulated sessions released; equals `openCount` once runs end. */
  get releaseCount(): number {
    return this.#released;
  }

  /** Chunks decoded across all runs. */
  get decodedChunkCount(): number {
    return this.#decoded;
  }

  stream(request: GenerationRequest, options: GenerationOptions = {}): AsyncIterable<GenerationEvent> {
    return runGeneration({
      request,
      metadata: this.metadata,
      promptTokens: this.#promptTokens,
      signal: options.signal,
      open: () => this.#open(),
    });
  }

  generate(request: GenerationRequest, options: GenerationOptions = {}): Promise<GenerationResult> {
    return collectGenerationResult(this, request, options);
  }

  toString(): string {
    return `FakeGenerativeRuntime(chunks=${this.#chunks.length}, backend=${this.metadata.backend})`;
  }

  #open(): GenerationSession {
    this.#opened += 1;
    let closed = false;
    return {
      decode: (signal) => this.#decode(signal),
      close: () => {
        if (!closed) {
          closed = true;
          this.#released += 1;
        }
      },
    };
  }

  async *#decode(signal: AbortSignal): AsyncGenerator<string, GenerationEnding, undefined> {
    for (const [index, chunk] of this.#chunks.entries()) {
      await this.#beforeChunk?.(index, signal);
      if (signal.aborted) return { finish: "cancelled" };
      this.#decoded += 1;
      yield chunk;
    }
    const ending = this.#ending;
    if ("fail" in ending) throw ending.fail;
    return ending;
  }
}
