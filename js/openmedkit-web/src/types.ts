import type { ReviewOptions } from "./disclaimer";

import {
  CANONICAL_LABELS,
  POLICY_LABELS,
  SPAN_ACTIONS,
  type CanonicalLabel,
  type PolicyLabel,
  type SpanAction,
} from "./generated/contract-types";

// Label, policy and action lists are generated from span.schema.json by
// scripts/codegen/emit_ts_types.py; edit the schema and regenerate instead.
export { CANONICAL_LABELS, POLICY_LABELS, SPAN_ACTIONS };
export type { CanonicalLabel, PolicyLabel, SpanAction };

export const OPENMED_SPAN_SCHEMA_VERSION = 2 as const;
export const OPENMED_EVIDENCE_REF_SCHEMA_VERSION = 1 as const;

export type TextHash = `hmac-sha256:${string}`;

/** `[start, end)` offsets of a `text_span` locator; `end` is greater than `start`. */
export interface EvidenceLocation {
  start: number;
  end: number;
}

/**
 * Value-free reference to span evidence (platform contract item E1,
 * `evidence_ref.schema.json`). It carries offsets and digests, never text.
 * A span's own locator is a `text_span` whose `digest` is the span's
 * `text_hash` and whose `location` repeats the span's `start` and `end`.
 */
export interface EvidenceRef {
  schema_version: typeof OPENMED_EVIDENCE_REF_SCHEMA_VERSION;
  /** `digest` references a whole artifact; `text_span` a range inside one. */
  kind: "digest" | "text_span";
  /** Controlled token naming what the evidence is, such as `text`. */
  evidence_type: string;
  digest: `sha256:${string}` | `hmac-sha256:${string}`;
  media_type?: string;
  evidence_schema?: string;
  /** Opaque id of the artifact in a local store; never a path or URL. */
  locator?: string;
  /** Set only for `text_span`. */
  location?: EvidenceLocation;
}

export interface OpenMedSpan {
  schema_version: typeof OPENMED_SPAN_SCHEMA_VERSION;
  doc_id: string;
  start: number;
  end: number;
  text_hash: TextHash;
  entity_type: string;
  canonical_label: CanonicalLabel;
  policy_label: PolicyLabel;
  regulatory_tags: string[];
  score: number | null;
  detector: string | null;
  /** Source locators; how the detector found the span is in `metadata.detection`. */
  evidence: EvidenceRef[];
  action: SpanAction;
  replacement: string | null;
  reversible_id: string | null;
  section: string | null;
  metadata: Record<string, unknown>;
}

export interface TokenClassificationEntity {
  entity?: string;
  entity_group?: string;
  score?: number;
  word?: string;
  start: number;
  end: number;
  index?: number;
}

/** Unaligned runtime input; public aligned entities retain numeric offsets. */
export type RawTokenClassificationEntity =
  Omit<TokenClassificationEntity, "start" | "end"> & {
    start?: number;
    end?: number;
  };

export type TokenClassificationOutput =
  | TokenClassificationEntity[]
  | TokenClassificationEntity[][];

export type RawTokenClassificationOutput =
  | RawTokenClassificationEntity[]
  | RawTokenClassificationEntity[][];

export interface TokenClassificationCallOptions {
  aggregation_strategy?: "none" | "simple" | "first" | "average" | "max";
  ignore_labels?: string[];
  [key: string]: unknown;
}

export type TokenClassificationPipeline = ((
  text: string,
  options?: TokenClassificationCallOptions,
) => TokenClassificationOutput | Promise<TokenClassificationOutput>) & {
  dispose?: () => Promise<void> | void;
};

export type RawTokenClassificationPipeline = (
  text: string,
  options?: TokenClassificationCallOptions,
) => RawTokenClassificationOutput | Promise<RawTokenClassificationOutput>;

export interface DecodedEntitySpan {
  entity_type: string;
  canonical_label: CanonicalLabel;
  policy_label: PolicyLabel;
  start: number;
  end: number;
  score: number | null;
  token_count: number;
}

export interface ExtractPiiOptions {
  review?: ReviewOptions;
  pipeline?: RawTokenClassificationPipeline;
  model?: string;
  modelLoader?: ModelLoader;
  loaderOptions?: LoadModelOptions;
  threshold?: number;
  docId?: string;
  /** Non-empty private key for stable hashes; omitted keys are random per call. */
  hashSecret?: string | Uint8Array;
  detector?: string | null;
  lang?: string;
  section?: string | null;
  regulatoryTags?: string[];
  metadata?: Record<string, unknown>;
  pipelineOptions?: TokenClassificationCallOptions;
  /** Refuse Hub IDs and remote assets before any loader runs. */
  offlineOnly?: boolean;
}

export interface DeidentifyOptions extends ExtractPiiOptions {
  replacement?: (span: OpenMedSpan) => string;
}

export interface OpenMedDeidentifyResult {
  text: string;
  deidentifiedText: string;
  spans: OpenMedSpan[];
}

export interface LoadModelOptions {
  localFilesOnly?: boolean;
  allowRemoteModels?: boolean;
  revision?: string;
  quantized?: boolean;
  dtype?: string;
  device?: string;
  runtime?: RawTransformersRuntime | (() => Promise<RawTransformersRuntime>);
  pipelineOptions?: Record<string, unknown>;
  /** Load from local files only; Hub IDs and remote assets are refused. */
  offlineOnly?: boolean;
  /** Local ONNX Runtime WebAssembly location; replaces the CDN default. */
  wasmPaths?: OnnxWasmPaths;
}

/** Directory prefix, or `{ mjs, wasm }` file locations, for ONNX Runtime Web. */
export type OnnxWasmPaths = string | { mjs?: string; wasm?: string };

export type OpenMedOnnxVariant = "int8" | "fp32" | "fp16";

export interface LoadOnnxModelOptions extends LoadModelOptions {
  variant?: OpenMedOnnxVariant;
}

export interface TransformersRuntime {
  pipeline: (
    task: "token-classification",
    model: string,
    options?: Record<string, unknown>,
  ) => Promise<TokenClassificationPipeline> | TokenClassificationPipeline;
  env?: {
    allowRemoteModels?: boolean;
    allowLocalModels?: boolean;
    [key: string]: unknown;
  };
}

/** Runtime input that may omit offsets; model loaders align their output. */
export interface RawTransformersRuntime extends Omit<TransformersRuntime, "pipeline"> {
  pipeline: (
    task: "token-classification",
    model: string,
    options?: Record<string, unknown>,
  ) => Promise<RawTokenClassificationPipeline> | RawTokenClassificationPipeline;
}

export type ModelLoader = (
  model: string,
  options?: LoadModelOptions,
) => Promise<TokenClassificationPipeline>;

/** Effective operational tier for an intended-use declaration. */
export type RegulatoryTier = "non_clinical" | "informational" | "assistive_review" | "restricted";

export interface IntendedUse {
  readonly schema_version: string;
  readonly regulatory_tier: RegulatoryTier;
  readonly purpose: string;
  readonly intended_users: readonly string[];
  readonly excluded_uses: readonly string[];
  readonly input_modalities: readonly string[];
  readonly languages: readonly string[];
  readonly human_oversight: string;
  readonly autonomous_clinical_action: false;
  readonly summary?: string;
  readonly obligations: readonly string[];
}
