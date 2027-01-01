/**
 * Hand-written runtime of the generated OpenMed REST client.
 *
 * `rest.generated.ts` holds one method per OpenAPI operation and calls the
 * protected helpers below. This module owns everything the OpenAPI document
 * cannot describe: the fetch transport, the service error envelope, the NDJSON
 * stream reader and the governed workflow custody runtime and polling.
 */
import {
  GovernedWorkflowClient,
  type WorkflowMutationOptions,
  type WorkflowPollOptions,
  type WorkflowReadOptions,
  type WorkflowSnapshot,
} from "./workflow-client.js";
import type {
  GovernedWorkflowMutation,
  GovernedWorkflowReference,
  GovernedWorkflowReview,
} from "./rest.generated.js";

/** A JSON object with unknown members. */
export type JsonObject = Record<string, unknown>;

/** The subset of `fetch` the client uses; inject one for tests or auth. */
export type FetchLike = (
  input: string,
  init?: RequestInit,
) => Promise<Response>;

/** Upper bound of one NDJSON event when none is configured (4 MiB). */
export const DEFAULT_MAX_STREAM_EVENT_BYTES = 4 * 1024 * 1024;

/** Options accepted by the `OpenMedClient` constructor. */
export interface OpenMedClientOptions {
  /** Service origin and optional base path, for example `http://localhost:8080`. */
  baseUrl: string;
  /** Fetch implementation; defaults to `globalThis.fetch`. */
  fetch?: FetchLike;
  /** Largest accepted NDJSON event in bytes; defaults to 4 MiB. */
  maxStreamEventBytes?: number;
}

/** Per-call options of the plain JSON and streaming methods. */
export interface RequestOptions {
  /** Aborts the request when signalled. */
  signal?: AbortSignal;
}

/** One request as the generated methods describe it. */
export interface RequestSpec {
  method: string;
  /** OpenAPI path template, for example `/jobs/{job_id}`. */
  path: string;
  pathParams?: Record<string, string>;
  query?: Record<string, string | number | boolean | null | undefined>;
  headers?: Record<string, string | null | undefined>;
  body?: unknown;
}

/** One field-level validation failure inside an error envelope. */
export interface OpenMedValidationDetail {
  field: string;
  message: string;
  type: string;
}

/** The service error envelope: `{"error": {"code", "message", "details"}}`. */
export interface OpenMedErrorEnvelope {
  error: {
    code: string;
    message: string;
    details: unknown;
  };
}

/** Rejection value of every non-2xx response outside the workflow routes. */
export class OpenMedApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: unknown;
  readonly envelope: OpenMedErrorEnvelope;
  readonly error: OpenMedErrorEnvelope["error"];

  constructor(status: number, envelope: OpenMedErrorEnvelope) {
    super(envelope.error.message);
    Object.setPrototypeOf(this, new.target.prototype);
    this.name = "OpenMedApiError";
    this.status = status;
    this.code = envelope.error.code;
    this.details = envelope.error.details;
    this.envelope = envelope;
    this.error = envelope.error;
  }
}

/** One decoded NDJSON event; `type` names the event kind. */
export interface StreamEvent {
  readonly type: string;
  readonly [key: string]: unknown;
}

/**
 * Single-use async iterator over the NDJSON events of a streaming route.
 *
 * Each event is bounded in bytes; the stream as a whole is consumed
 * incrementally. Breaking out of a `for await` loop cancels the body.
 */
export class EventStream implements AsyncIterable<StreamEvent> {
  private consumed = false;

  constructor(
    private readonly response: Response,
    private readonly label: string,
    private readonly maxEventBytes: number,
  ) {}

  /** Release the response body without reading the remaining events. */
  async cancel(): Promise<void> {
    this.consumed = true;
    await this.response.body?.cancel().catch(() => {});
  }

  async *[Symbol.asyncIterator](): AsyncIterator<StreamEvent> {
    if (this.consumed) {
      throw new Error(`OpenMed stream ${this.label} was already consumed.`);
    }
    this.consumed = true;
    const body = this.response.body;
    if (!body) {
      return;
    }
    const reader = body.getReader();
    const decoder = new TextDecoder();
    let pending: Uint8Array[] = [];
    let pendingBytes = 0;
    let finished = false;
    try {
      for (;;) {
        const part = await reader.read();
        if (part.done) {
          finished = true;
          break;
        }
        let chunk = part.value;
        for (let newline = chunk.indexOf(10); newline >= 0; newline = chunk.indexOf(10)) {
          pending.push(chunk.subarray(0, newline));
          pendingBytes += newline;
          this.checkBound(pendingBytes);
          const event = this.decode(decoder, pending, pendingBytes);
          pending = [];
          pendingBytes = 0;
          chunk = chunk.subarray(newline + 1);
          if (event !== undefined) {
            yield event;
          }
        }
        pending.push(chunk);
        pendingBytes += chunk.byteLength;
        this.checkBound(pendingBytes);
      }
      const last = this.decode(decoder, pending, pendingBytes);
      if (last !== undefined) {
        yield last;
      }
    } finally {
      if (!finished) {
        void reader.cancel().catch(() => {});
      }
      reader.releaseLock();
    }
  }

  private checkBound(bytes: number): void {
    if (bytes > this.maxEventBytes) {
      throw new Error(`OpenMed stream ${this.label} event exceeds ${this.maxEventBytes} bytes.`);
    }
  }

  private decode(
    decoder: TextDecoder,
    parts: Uint8Array[],
    length: number,
  ): StreamEvent | undefined {
    const line = new Uint8Array(length);
    let offset = 0;
    for (const part of parts) {
      line.set(part, offset);
      offset += part.byteLength;
    }
    const text = decoder.decode(line).trim();
    if (!text) {
      return undefined;
    }
    let value: unknown;
    try {
      value = JSON.parse(text);
    } catch {
      throw new Error(`OpenMed stream ${this.label} event is not valid JSON.`);
    }
    if (!isRecord(value) || Array.isArray(value)) {
      throw new Error(`OpenMed stream ${this.label} event is not a JSON object.`);
    }
    if (typeof value.type !== "string" || !value.type.trim()) {
      throw new Error(`OpenMed stream ${this.label} event has no type.`);
    }
    return value as StreamEvent;
  }
}

/**
 * Transport shared by every generated method. Extended by `OpenMedClient`;
 * construct the client rather than this class.
 */
export class RestClientBase {
  private readonly baseUrl: string;
  private readonly fetchImpl: FetchLike;
  private readonly maxStreamEventBytes: number;
  private readonly workflows: GovernedWorkflowClient;

  constructor(options: OpenMedClientOptions) {
    const baseUrl = options.baseUrl.trim().replace(/\/+$/, "");
    if (!baseUrl) {
      throw new Error("OpenMedClient requires a non-empty baseUrl.");
    }
    const fetchImpl = options.fetch ?? globalThis.fetch;
    if (typeof fetchImpl !== "function") {
      throw new Error("OpenMedClient requires a fetch implementation.");
    }
    const maxStreamEventBytes =
      options.maxStreamEventBytes ?? DEFAULT_MAX_STREAM_EVENT_BYTES;
    if (!Number.isSafeInteger(maxStreamEventBytes) || maxStreamEventBytes <= 0) {
      throw new Error("OpenMedClient maxStreamEventBytes must be a positive integer.");
    }
    this.baseUrl = baseUrl;
    this.fetchImpl = options.fetch ?? (fetchImpl.bind(globalThis) as FetchLike);
    this.maxStreamEventBytes = maxStreamEventBytes;
    this.workflows = new GovernedWorkflowClient(this.baseUrl, this.fetchImpl);
  }

  /**
   * Poll `POST /v1/workflows/status` until the run waits for review, completes
   * or aborts. Bounded by request count and elapsed time.
   */
  async pollWorkflow(
    request: GovernedWorkflowReference,
    options?: WorkflowPollOptions,
  ): Promise<WorkflowSnapshot> {
    return this.workflows.poll(request, options);
  }

  /** Send one JSON request and return the decoded 2xx body. */
  protected async call<T>(spec: RequestSpec, options?: RequestOptions): Promise<T> {
    const response = await this.send(spec, "application/json", options);
    const payload = parsePayloadText(await response.text());
    if (!response.ok) {
      throw new OpenMedApiError(
        response.status,
        toOpenMedErrorEnvelope(payload, response.status),
      );
    }
    return payload as T;
  }

  /** Send one request to an NDJSON route and return its event stream. */
  protected async stream(
    spec: RequestSpec,
    options?: RequestOptions,
  ): Promise<EventStream> {
    const response = await this.send(spec, "application/x-ndjson", options);
    if (!response.ok) {
      const payload = parsePayloadText(await response.text());
      throw new OpenMedApiError(
        response.status,
        toOpenMedErrorEnvelope(payload, response.status),
      );
    }
    if (!isNDJSONContentType(response.headers.get("content-type"))) {
      await response.body?.cancel().catch(() => {});
      throw new Error(`OpenMed stream ${spec.path} returned a non-NDJSON response.`);
    }
    return new EventStream(response, spec.path, this.maxStreamEventBytes);
  }

  /** Inspect a governed workflow run; retries only when `maxAttempts` allows. */
  protected async workflowRead(
    path: string,
    body: GovernedWorkflowReference,
    options?: WorkflowReadOptions,
  ): Promise<WorkflowSnapshot> {
    return this.workflows.read(path, body, options);
  }

  /** Submit one governed workflow mutation; never retried. */
  protected async workflowMutate(
    path: string,
    body: GovernedWorkflowMutation | GovernedWorkflowReview,
    options?: WorkflowMutationOptions,
  ): Promise<WorkflowSnapshot> {
    return this.workflows.mutate(path, body, options);
  }

  private async send(
    spec: RequestSpec,
    accept: string,
    options: RequestOptions = {},
  ): Promise<Response> {
    const headers: Record<string, string> = { accept };
    for (const [name, value] of Object.entries(spec.headers ?? {})) {
      if (value !== undefined && value !== null) {
        headers[name.toLowerCase()] = value;
      }
    }
    const init: RequestInit = { method: spec.method, headers };
    if (spec.body !== undefined) {
      headers["content-type"] = "application/json";
      init.body = JSON.stringify(spec.body);
    }
    if (options.signal !== undefined) {
      init.signal = options.signal;
    }
    return this.fetchImpl(this.url(spec), init);
  }

  private url(spec: RequestSpec): string {
    const path = spec.path.replace(/\{([^}]+)\}/g, (_, name: string) => {
      const value = spec.pathParams?.[name];
      if (typeof value !== "string" || value === "" || value === "." || value === "..") {
        throw new Error(
          `OpenMed path parameter ${name} must be a non-empty string and not a dot segment.`,
        );
      }
      return encodeURIComponent(value);
    });
    const query = new URLSearchParams();
    for (const [name, value] of Object.entries(spec.query ?? {})) {
      if (value !== undefined && value !== null) {
        query.set(name, String(value));
      }
    }
    const search = query.toString();
    return `${this.baseUrl}${path}${search ? `?${search}` : ""}`;
  }
}

function parsePayloadText(text: string): unknown {
  if (!text) {
    return null;
  }
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

function isNDJSONContentType(contentType: string | null): boolean {
  if (!contentType) {
    return false;
  }
  const mediaType = contentType.split(";", 1)[0]?.trim().toLowerCase();
  return mediaType === "application/x-ndjson" || mediaType === "application/ndjson";
}

function toOpenMedErrorEnvelope(payload: unknown, status: number): OpenMedErrorEnvelope {
  if (isRecord(payload) && isRecord(payload.error)) {
    const code = payload.error.code;
    const message = payload.error.message;
    if (typeof code === "string" && typeof message === "string") {
      return {
        error: {
          code,
          message,
          details: "details" in payload.error ? payload.error.details : null,
        },
      };
    }
  }
  // An unrecognized body (for example a proxy error page) is never retained:
  // it may echo clinical text or credentials.
  return {
    error: {
      code: "http_error",
      message: `Request failed with status ${status}`,
      details: null,
    },
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
