// Code generated from docs/api/openapi.json with scripts/generate_rest_clients.py. DO NOT EDIT.
// Regenerate with `npm run generate` after docs/api/openapi.json changes.

import {
  RestClientBase,
  type EventStream,
  type RequestOptions,
} from "./runtime.js";
import type {
  WorkflowMutationOptions,
  WorkflowReadOptions,
  WorkflowSnapshot,
} from "./workflow-client.js";

/** Version of the OpenAPI document this client was rendered from. */
export const OPENAPI_VERSION = "4.3.0";

// Shared enums

export type AggregationStrategy = "simple" | "first" | "average" | "max";

export type DeidentificationMethod =
  | "mask"
  | "remove"
  | "replace"
  | "hash"
  | "shift_dates";

export type PIILanguage =
  | "am"
  | "as"
  | "bn"
  | "en"
  | "fr"
  | "de"
  | "it"
  | "es"
  | "nl"
  | "hi"
  | "gu"
  | "kn"
  | "ml"
  | "mr"
  | "ne"
  | "or"
  | "pl"
  | "pa"
  | "si"
  | "ta"
  | "te"
  | "ur"
  | "pt"
  | "ar"
  | "fa"
  | "he"
  | "ja"
  | "tr"
  | "id"
  | "th"
  | "ko"
  | "ro"
  | "ru"
  | "sv"
  | "da"
  | "no"
  | "sw"
  | "zu"
  | "xh"
  | "zh"
  | "uk"
  | "cs"
  | "el"
  | "vi";

// Component schemas

/** Request schema for /analyze. */
export interface AnalyzeRequest {
  aggregation_strategy?: AggregationStrategy | null;
  confidence_threshold?: number | null;
  group_entities?: boolean;
  keep_alive?: number | string | null;
  model_name?: string;
  sentence_clean?: boolean;
  sentence_detection?: boolean;
  sentence_language?: string;
  text: string;
  use_fast_tokenizer?: boolean;
}

/** Bounded local brief request; review configuration stays server-owned. */
export interface BriefRequest {
  model?: "mlx" | "extractive" | "maple" | "maple-preview";
  profile?: "bhc" | "brief_hospital_course" | "clinical_handoff" | "discharge_summary" | "problem_oriented";
  review_id?: string | null;
  text: string;
}

/** Protected brief response; never use this model as an access-log payload. */
export interface BriefResponse {
  backend_id: string | null;
  citations: Array<Record<string, unknown>>;
  claim_bindings?: Array<Record<string, unknown>> | null;
  digest: string;
  envelope: Record<string, unknown>;
  generation_contract?: Record<string, unknown> | null;
  metrics: Record<string, unknown>;
  profile_digest: string | null;
  provenance: Record<string, unknown>;
  refusal_reason: string | null;
  review_packet: Record<string, unknown>;
  schema_version: 1;
  stages: Array<string>;
  status: "needs_review" | "refused";
  summary: string;
  summary_characters: number;
  summary_digest: string;
  verdicts: Array<Record<string, unknown>>;
}

/** Request schema for in-memory ``POST /cohort/resolve``. */
export interface CohortResolveRequest {
  completeness_floor?: number | null;
  concept_ancestors?: Array<ConceptAncestorRequest>;
  phenotype: Record<string, unknown>;
  records_jsonl: string;
  required_fields?: Array<string>;
}

/** One caller-supplied concept hierarchy edge. */
export interface ConceptAncestorRequest {
  ancestor_concept_id: number;
  descendant_concept_id: number;
}

/** One document in an async de-identification job. */
export interface DeidentifyJobDocument {
  id?: string | null;
  text: string;
}

/** Request schema for POST /jobs. */
export interface DeidentifyJobRequest {
  confidence_threshold?: number;
  date_shift_days?: number | null;
  documents: Array<DeidentifyJobDocument>;
  keep_alive?: number | string | null;
  keep_mapping?: boolean;
  keep_year?: boolean;
  lang?: PIILanguage;
  method?: DeidentificationMethod;
  model_name?: string;
  normalize_accents?: boolean | null;
  payload_retention_seconds?: number | null;
  policy?: string | null;
  /** @deprecated Deprecated in the OpenAPI document. */
  shift_dates?: boolean | null;
  subject_ref_digest?: string | null;
  use_safety_sweep?: boolean;
  use_smart_merging?: boolean;
  webhook?: JobWebhookRequest | null;
}

/** Value-free reference to evidence by digest (platform contract item E1). It never carries the evidence, a path, a URL or a raw value. */
export interface EvidenceRef {
  /** sha256 or keyed hmac-sha256 digest of the referenced content. */
  digest: string;
  /** Controlled schema identifier of the referenced document. */
  evidence_schema?: string;
  /** Controlled token naming what the evidence is. */
  evidence_type: string;
  /** digest references a whole artifact; text_span a [start, end) range of Unicode scalar offsets inside one. */
  kind: "digest" | "text_span";
  /** Journey text_span coordinates; end must be greater than start. */
  location?: {
    end: number;
    start: number;
  };
  /** Opaque id of the artifact in a local store; never a path or URL. */
  locator?: string;
  media_type?: string;
  schema_version: 1;
}

/**
 * Canonical bounded request for ``POST /v1/decisions``.
 *
 * The OpenAPI component is the canonical decision request schema; the core
 * contract performs the full validation, including question sets.
 */
export interface FixedOptionDecisionRequest {
  calibration_id?: string;
  compatibility_policy?: "same_major";
  input_format?: "text" | "json";
  input_text: string;
  /** Optional question wording passed to the backend. */
  instructions?: string | null;
  /** Ordered scalar_score levels, lowest first. */
  levels?: Array<string>;
  /** Input character bound; 8192 when omitted. */
  max_input_chars?: number;
  media?: Array<{
    byte_size: number;
    data: string;
    media_type: "image/png" | "image/jpeg" | "video/mp4" | "audio/wav";
    sha256: string;
  }>;
  mode: "fixed_choice" | "boolean_choice" | "ordered_preference" | "scalar_score" | "multi_label" | "question_set";
  namespace?: string;
  /** Optional descriptions aligned with options; null marks an option without a description. */
  option_descriptions?: Array<string | null>;
  options?: Array<string>;
  purpose?: string;
  question_id?: string;
  /** Named questions scored against the one input. */
  questions?: Array<{
    /** Optional question wording passed to the backend. */
    instructions?: string | null;
    /** Ordered scalar_score levels, lowest first. */
    levels?: Array<string>;
    mode: "fixed_choice" | "boolean_choice" | "ordered_preference" | "scalar_score" | "multi_label";
    /** Optional descriptions aligned with options; null marks an option without a description. */
    option_descriptions?: Array<string | null>;
    options?: Array<string>;
    question_id: string;
  }>;
  /** Omitted, it resolves to the lowest version carrying every field present: 1.2.0 with media, 1.1.0 with another extension field and 1.0.0 otherwise. */
  schema_version?: "1.0.0" | "1.1.0" | "1.2.0";
  timeout_ms?: number;
}

export interface GovernedWorkflowError {
  error: {
    code: string;
    details: Array<unknown> | Record<string, unknown> | null;
    message: string;
    request_id?: string;
  };
}

export interface GovernedWorkflowMutation {
  action_digest: string;
  expected_state_digest: string;
  request_id: string;
  run_id: string;
  schema_version: "openmed.service.workflow_request.v1";
  workflow_id: string;
}

export interface GovernedWorkflowReference {
  action_digest: string;
  expected_state_digest: string | null;
  request_id: string | null;
  run_id: string;
  schema_version: "openmed.service.workflow_request.v1";
  workflow_id: string;
}

export interface GovernedWorkflowReview {
  action_digest: string;
  expected_state_digest: string;
  receipt: {
    action_digest: string;
    code: "approved";
    schema_version: "openmed.agent.approval_receipt.v2";
    token_digest: string;
  };
  request_id: string;
  run_id: string;
  schema_version: "openmed.service.workflow_request.v1";
  workflow_id: string;
}

export interface GovernedWorkflowView {
  action_digest: string;
  cancellation_requested: boolean;
  committed_effect_count: number;
  effects: Array<{
    commit_evidence_digest?: null;
    state?: "pending";
  } | {
    commit_evidence_digest?: string;
    state?: "committed";
  }>;
  outcome: {
    outcome_class: "success";
    reason_code: "completed";
    schema_version: "openmed.agent.outcome.v1";
  } | {
    outcome_class: "abstained";
    reason_code: "insufficient_evidence" | "low_confidence" | "out_of_scope";
    schema_version: "openmed.agent.outcome.v1";
  } | {
    outcome_class: "review_required";
    reason_code: "conflicting_evidence" | "human_gate" | "safety_review";
    schema_version: "openmed.agent.outcome.v1";
  } | {
    outcome_class: "policy_denied";
    reason_code: "consent_required" | "phi_policy" | "purpose_mismatch";
    schema_version: "openmed.agent.outcome.v1";
  } | {
    outcome_class: "failed";
    reason_code: "invalid_input" | "timeout" | "tool_error";
    schema_version: "openmed.agent.outcome.v1";
  } | null;
  phase: "queued" | "preflight" | "ready" | "running" | "waiting-review" | "completed" | "aborted";
  preview_digest: string;
  proposed_effect_count: number;
  receipt_digest: string | null;
  run_id: string;
  schema_version: "openmed.service.workflow_response.v1";
  state_digest: string;
  workflow_id: string;
}

/** One coded terminology candidate in a grounding response. */
export interface GroundCandidateResponse {
  code: string;
  confidence: number;
  display: string;
  match_kind?: string | null;
  matched_alias?: string | null;
  score: number;
  source: string;
  source_language: string;
  system: string;
  system_uri?: string | null;
  vocab_version?: string | null;
}

/** Request schema for the offline terminology grounding route. */
export interface GroundRequest {
  entities?: Array<Record<string, unknown>> | null;
  offline?: boolean;
  source_language?: string;
  systems?: Array<string>;
  text?: string | null;
  top_k?: number;
}

/** Response schema mirroring the grounding facade's span result shape. */
export interface GroundResponse {
  offline: boolean;
  results: Array<GroundedSpanResponse>;
  schema_version: "openmed.grounding.v1";
  snapshots: Record<string, Record<string, unknown>>;
  systems: Array<string>;
}

/** One grounded source span with provenance and ranked candidates. */
export interface GroundedSpanResponse {
  abstained: boolean;
  alternatives: Array<GroundCandidateResponse>;
  assertion?: Record<string, unknown> | null;
  calibrated_score?: number | null;
  candidates: Array<GroundCandidateResponse>;
  canonical_label?: string | null;
  code?: string | null;
  codes: Record<string, string>;
  confidence: number;
  cui?: string | null;
  display?: string | null;
  end: number;
  metadata: Record<string, unknown>;
  provenance: Record<string, unknown>;
  ranked_alternatives: Array<GroundCandidateResponse>;
  score: number;
  section?: string | null;
  section_context?: string | null;
  snapshot_provenance: Record<string, Record<string, unknown>>;
  source_language: string;
  start: number;
  system?: string | null;
  system_uri?: string | null;
  text: string;
}

export interface HTTPValidationError {
  detail?: Array<ValidationError>;
}

/** Webhook callback configuration for async jobs. */
export interface JobWebhookRequest {
  backoff_seconds?: number;
  max_attempts?: number;
  secret: string;
  url: string;
}

/** Cursor metadata for one bounded Journey resource page. */
export interface JourneyPageInfoResponse {
  end_cursor: string | null;
  has_next_page: boolean;
  page_size: number;
  snapshot_digest: string;
}

/** Complete access context and response-policy decision. */
export interface JourneyPolicyResponse {
  allowed_fields: Array<string>;
  attributes: Array<string>;
  code: string | null;
  consent_state: "active" | "unknown" | "withdrawn";
  decision_id: string;
  export_policy: string;
  namespace: string;
  policy_version: "1.0.0";
  purpose: string;
  request_digest: string;
  role: string;
  state: "success" | "denied";
}

/** Versioned Journey resource families exposed by public read surfaces. */
export type JourneyResourceKind =
  | "artifact"
  | "job"
  | "fact"
  | "conflict"
  | "journey"
  | "cohort"
  | "dataset"
  | "registry"
  | "measure"
  | "trial_review"
  | "evidence"
  | "current_fact"
  | "journey_event"
  | "mapping"
  | "cohort_run"
  | "dataset_manifest";

/** Typed response shared by versioned Journey list endpoints. */
export interface JourneyResourcePageResponse {
  code: string | null;
  compatibility_policy: "same_major";
  page_info: JourneyPageInfoResponse;
  policy: JourneyPolicyResponse;
  resources: Array<JourneyResourceResponse>;
  schema_version: "1.0.0";
  state: "success" | "partial" | "empty" | "unknown" | "conflict" | "unsupported" | "denied" | "failure";
}

/** One versioned, field-filtered Journey resource. */
export interface JourneyResourceResponse {
  compatibility_policy: "same_major";
  data: Record<string, unknown>;
  extensions: Record<string, unknown>;
  namespace: string;
  resource_id: string;
  resource_type: "artifact" | "job" | "fact" | "conflict" | "journey" | "cohort" | "dataset" | "registry" | "measure" | "trial_review" | "evidence" | "current_fact" | "journey_event" | "mapping" | "cohort_run" | "dataset_manifest";
  revision: number;
  schema_version: "1.0.0";
  state: "success" | "partial" | "empty" | "unknown" | "conflict" | "unsupported" | "denied" | "failure";
  version: number;
}

/** Request schema for /models/unload. */
export interface ModelUnloadRequest {
  all?: boolean;
  model_name?: string | null;
}

/** Request schema for /omop/load. */
export interface OmopLoadRequest {
  completeness_floor?: number | null;
  records_jsonl: string;
  required_fields?: Array<string>;
  validate_constraints?: boolean;
  vocabulary_version?: string | null;
}

/**
 * Text-only OpenAI-compatible Decisions body for ``POST /v1/decisions``.
 *
 * The OpenAPI component is the canonical OpenAI-compatible request schema.
 * The converter performs the full validation of each question; the service
 * applies the default policy fields and input bound.
 */
export interface OpenAIDecisionsRequest {
  /** Text input; messages and media are refused. */
  input: string;
  /** Must name the model the service decides with. */
  model: string;
  questions: Array<{
    /** Optional question wording passed to the backend. */
    instructions?: string | null;
    name: string;
    type: "predicate";
  } | {
    choices: Array<{
      description?: string | null;
      value: string;
    }>;
    /** Optional question wording passed to the backend. */
    instructions?: string | null;
    name: string;
    type: "choice";
  } | {
    /** Optional question wording passed to the backend. */
    instructions?: string | null;
    levels: Array<{
      label: string;
    }>;
    name: string;
    type: "score";
  }>;
}

export interface OpenMedSpan {
  action: "keep" | "redact" | "replace" | "mask" | "hash" | "format_preserve";
  canonical_label: "ACCOUNT_NUMBER" | "AGE" | "AMOUNT" | "API_KEY" | "BIC" | "BITCOIN_ADDRESS" | "BUILDING_NUMBER" | "CREDIT_CARD" | "CREDIT_CARD_ISSUER" | "CURRENCY" | "CVV" | "DATE" | "DATE_OF_BIRTH" | "EMAIL" | "ETHEREUM_ADDRESS" | "EYE_COLOR" | "FIRST_NAME" | "GENDER" | "GPS_COORDINATES" | "HEIGHT" | "IBAN" | "ID_NUM" | "IMEI" | "IP_ADDRESS" | "JOB_DEPARTMENT" | "JOB_TITLE" | "LAST_NAME" | "LITECOIN_ADDRESS" | "LOCATION" | "MAC_ADDRESS" | "MASKED_NUMBER" | "MIDDLE_NAME" | "OCCUPATION" | "ORDINAL_DIRECTION" | "ORGANIZATION" | "OTHER" | "PASSWORD" | "PERSON" | "PHONE" | "PIN" | "PREFIX" | "SSN" | "STREET_ADDRESS" | "TIME" | "URL" | "USER_AGENT" | "USERNAME" | "VEHICLE_REGISTRATION" | "VIN" | "ZIPCODE";
  detector: string | null;
  doc_id: string;
  end: number;
  entity_type: string;
  /** Source locators of the span: EvidenceRef objects (evidence_ref.schema.json), such as a text_span locator over [start, end) whose digest is the span text_hash. Locators carry offsets and digests, never text. How a detector found the span belongs in metadata.detection. */
  evidence: Array<EvidenceRef>;
  /** Detector and pipeline details. The detection member records how a detector found the span, for example rule, patterns_version, custom_recognizer, structure_valid, validator, sources or threshold. */
  metadata: Record<string, unknown>;
  policy_label: "DIRECT_IDENTIFIER" | "QUASI_IDENTIFIER" | "SENSITIVE_ATTRIBUTE" | "CLINICAL_CONCEPT";
  regulatory_tags: Array<string>;
  replacement: string | null;
  reversible_id: string | null;
  schema_version: 2;
  score: number | null;
  section: string | null;
  start: number;
  text_hash: string;
}

/** Request schema for /pii/deidentify. */
export interface PIIDeidentifyRequest {
  confidence_threshold?: number;
  date_shift_days?: number | null;
  keep_alive?: number | string | null;
  keep_mapping?: boolean;
  keep_year?: boolean;
  lang?: PIILanguage;
  method?: DeidentificationMethod;
  model_name?: string;
  normalize_accents?: boolean | null;
  policy?: string | null;
  /** @deprecated Deprecated in the OpenAPI document. */
  shift_dates?: boolean | null;
  text: string;
  use_safety_sweep?: boolean;
  use_smart_merging?: boolean;
}

/** Request schema for ``/pii/deidentify/stream``. */
export interface PIIDeidentifyStreamRequest {
  chunk_size?: number;
  confidence_threshold?: number;
  date_shift_days?: number | null;
  keep_alive?: number | string | null;
  keep_mapping?: boolean;
  keep_year?: boolean;
  lang?: PIILanguage;
  method?: DeidentificationMethod;
  model_name?: string;
  normalize_accents?: boolean | null;
  policy?: string | null;
  /** @deprecated Deprecated in the OpenAPI document. */
  shift_dates?: boolean | null;
  text: string;
  use_safety_sweep?: boolean;
  use_smart_merging?: boolean;
}

/** Request schema for /pii/extract. */
export interface PIIExtractRequest {
  confidence_threshold?: number;
  keep_alive?: number | string | null;
  lang?: PIILanguage;
  model_name?: string;
  normalize_accents?: boolean | null;
  text: string;
  use_smart_merging?: boolean;
}

/** Request schema for /pii/extract/stream. */
export interface PIIExtractStreamRequest {
  chunk_size?: number;
  confidence_threshold?: number;
  include_text?: boolean;
  keep_alive?: number | string | null;
  lang?: PIILanguage;
  max_entity_chars?: number;
  model_name?: string;
  normalize_accents?: boolean | null;
  text: string;
  tokenizer_context_chars?: number;
  use_smart_merging?: boolean;
  window_chars?: number;
}

/** Request schema for /privacy-gateway/complete. */
export interface PrivacyGatewayRequest {
  confidence_threshold?: number;
  detector_confidence_floor?: number;
  disallowed_entity_categories?: Array<string>;
  keep_alive?: number | string | null;
  lang?: PIILanguage;
  model_name?: string;
  normalize_accents?: boolean | null;
  policy?: string;
  text: string;
  use_smart_merging?: boolean;
}

/** Request schema for the PHI-free quality profile route. */
export interface ProfileRequest {
  athena_index?: Record<string, unknown> | null;
  completeness_floor?: number;
  records_jsonl: string;
  required_fields?: Array<string>;
}

/** Request schema for starting SMART backend-services ingestion. */
export interface SMARTBackendIngestionRequest {
  checkpoint_path?: string | null;
  client_id: string;
  confidence_threshold?: number;
  export_path?: string;
  fhir_base_url: string;
  keep_alive?: number | string | null;
  key_id?: string | null;
  lang?: PIILanguage;
  max_inflight_downloads?: number;
  method?: DeidentificationMethod;
  model_name?: string;
  normalize_accents?: boolean | null;
  output_dir: string;
  policy?: string | null;
  poll_interval_seconds?: number;
  private_key_pem: string;
  request_timeout_seconds?: number;
  scope?: string;
  token_url: string;
  use_safety_sweep?: boolean;
  use_smart_merging?: boolean;
}

/** Text or structured state and named questions for protected local decisions. */
export interface SystemOneRequest {
  questions: Record<string, Record<string, unknown>>;
  state: string | Record<string, unknown> | Array<unknown>;
}

export interface ValidationError {
  ctx?: Record<string, unknown>;
  input?: unknown;
  loc: Array<string | number>;
  msg: string;
  type: string;
}

// Operation types

/** Response body of `POST /analyze`. */
export type AnalyzeResponse = Record<string, unknown>;

/** Response body of `POST /cohort/resolve`. */
export type CohortResolveResponse = Record<string, unknown>;

/** Query and header parameters of `POST /fhir/smart-backend/ingestions`. */
export interface StartSmartBackendIngestionParams {
  /**
   * Optional client key that makes retries of this start return the original job instead of starting another one. Scoped to the authenticated principal; reusing it with a different request body returns 409 idempotency_key_conflict.
   *
   * Sent as the `Idempotency-Key` header.
   */
  idempotencyKey?: string;
}

/** Response body of `POST /fhir/smart-backend/ingestions`. */
export type StartSmartBackendIngestionResponse = Record<string, unknown>;

/** Response body of `GET /fhir/smart-backend/ingestions/{job_id}`. */
export type SmartBackendIngestionStatusResponse = Record<string, unknown>;

/** Response body of `GET /fhir/smart-backend/ingestions/{job_id}/summary`. */
export type SmartBackendIngestionSummaryResponse = Record<string, unknown>;

/** Response body of `GET /health`. */
export type HealthResponse = Record<string, string>;

/** Query and header parameters of `POST /jobs`. */
export interface CreateJobParams {
  /**
   * Optional client key that makes retries of this start return the original job instead of starting another one. Scoped to the authenticated principal; reusing it with a different request body returns 409 idempotency_key_conflict.
   *
   * Sent as the `Idempotency-Key` header.
   */
  idempotencyKey?: string;
}

/** Response body of `POST /jobs`. */
export type CreateJobResponse = Record<string, unknown>;

/** Response body of `GET /jobs/{job_id}`. */
export type GetJobResponse = Record<string, unknown>;

/** Response body of `GET /livez`. */
export type LivezResponse = Record<string, string>;

/** Response body of `GET /models/loaded`. */
export type LoadedModelsResponse = Record<string, unknown>;

/** Response body of `POST /models/unload`. */
export type UnloadModelsResponse = Record<string, unknown>;

/** Response body of `POST /omop/load`. */
export type OMOPLoadResponse = Record<string, unknown>;

/** Query and header parameters of `POST /pii/deidentify`. */
export interface PIIDeidentifyParams {
  /** Accepted for 4.3 clients and ignored: every de-identification response carries a `receipt` member. */
  include_receipt?: boolean;
}

/**
 * Response body of `POST /pii/deidentify`.
 *
 * De-identification result with its value-free policy receipt in `receipt`.
 */
export interface PIIDeidentifyResponse {
  /** Policy receipt (platform contract item P1) for this de-identification: policy, method, model, detectors and span counts by canonical label, never text. Signed with HMAC-SHA256 when the service has a receipt signing key; otherwise `signature` is null. */
  receipt: {
    count_bands: Record<string, string>;
    counts: Record<string, number>;
    decision: string;
    digests: Record<string, string>;
    /** Evidence references in canonical order. */
    evidence: Array<{
      /** sha256 or keyed hmac-sha256 digest of the referenced content. */
      digest: string;
      /** Controlled schema identifier of the referenced document. */
      evidence_schema?: string;
      /** Controlled token naming what the evidence is. */
      evidence_type: string;
      /** digest references a whole artifact; text_span a [start, end) range of Unicode scalar offsets inside one. */
      kind: "digest" | "text_span";
      /** Journey text_span coordinates; end must be greater than start. */
      location?: {
        end: number;
        start: number;
      };
      /** Opaque id of the artifact in a local store; never a path or URL. */
      locator?: string;
      media_type?: string;
      schema_version: 1;
    }>;
    flags: Record<string, boolean>;
    issued_at: null | string;
    labels: Record<string, string>;
    policy: null | {
      digest: null | string;
      policy_id: string;
      version: null | string;
    };
    /** Sorted, unique controlled reason codes. */
    reason_codes: Array<string>;
    /** Dotted controlled name of what the receipt attests. */
    receipt_type: string;
    schema_version: 1;
    signature: null | {
      algorithm: "HMAC-SHA256";
      key_id: string;
      value: string;
    };
    source_schema: null | string;
  };
  [key: string]: unknown;
}

/** Response body of `POST /pii/extract`. */
export type PIIExtractResponse = Record<string, unknown>;

/**
 * Response body of `POST /privacy-gateway/complete`.
 *
 * Privacy-gateway round trip. Only `redacted_prompt` left the process; `reidentified_text` restores the request's values in the model response.
 */
export interface PrivacyGatewayCompleteResponse {
  entity_counts: Record<string, number>;
  external_response: string;
  placeholder_hashes: Array<string>;
  /** Policy receipt (platform contract item P1) of the forwarded request. Signed with HMAC-SHA256 when the service has a receipt signing key; otherwise `signature` is null. */
  receipt: {
    count_bands: Record<string, string>;
    counts: Record<string, number>;
    decision: string;
    digests: Record<string, string>;
    /** Evidence references in canonical order. */
    evidence: Array<{
      /** sha256 or keyed hmac-sha256 digest of the referenced content. */
      digest: string;
      /** Controlled schema identifier of the referenced document. */
      evidence_schema?: string;
      /** Controlled token naming what the evidence is. */
      evidence_type: string;
      /** digest references a whole artifact; text_span a [start, end) range of Unicode scalar offsets inside one. */
      kind: "digest" | "text_span";
      /** Journey text_span coordinates; end must be greater than start. */
      location?: {
        end: number;
        start: number;
      };
      /** Opaque id of the artifact in a local store; never a path or URL. */
      locator?: string;
      media_type?: string;
      schema_version: 1;
    }>;
    flags: Record<string, boolean>;
    issued_at: null | string;
    labels: Record<string, string>;
    policy: null | {
      digest: null | string;
      policy_id: string;
      version: null | string;
    };
    /** Sorted, unique controlled reason codes. */
    reason_codes: Array<string>;
    /** Dotted controlled name of what the receipt attests. */
    receipt_type: string;
    schema_version: 1;
    signature: null | {
      algorithm: "HMAC-SHA256";
      key_id: string;
      value: string;
    };
    source_schema: null | string;
  };
  redacted_prompt: string;
  reidentified_text: string;
  request_id: string;
}

/** Response body of `POST /profile`. */
export type ProfileResponse = Record<string, unknown>;

/** Response body of `GET /readyz`. */
export type ReadyzResponse = unknown;

/**
 * Response body of `GET /v1/capabilities`.
 *
 * Value-free description of what one OpenMed runtime supports: installed optional backends and transport surfaces, served public model ids, canonical record schema versions and bundled policy profiles, sealed by a digest of its canonical JSON form. It never carries hostnames, filesystem paths, cache locations, environment values or credentials.
 */
export interface CapabilitiesResponse {
  /** Every registered optional backend, sorted by name, with whether all of its modules are importable. */
  backends: Array<{
    available: boolean;
    extra: string;
    name: "coreml" | "gliformer" | "gliner" | "gliner2" | "hf" | "langchain" | "llamaindex" | "mcp" | "medspacy" | "mlx" | "multimodal" | "onnx" | "openvino" | "philter" | "presidio" | "pydeid" | "service" | "spacy" | "triton";
  }>;
  /** Enabled clinical capabilities and declarations from the bundled intended-use registry. */
  capabilities?: Array<{
    code: string;
    excluded_uses: Array<"diagnosis" | "treatment_selection" | "triage_without_review" | "autonomous_action" | "emergency_detection">;
    intended_use_digest: string;
    obligations: Array<"notice_required" | "acknowledgement_required" | "clinician_mode_required" | "crisis_routing_required">;
    regulatory_tier: "non_clinical" | "informational" | "assistive_review" | "restricted";
  }>;
  /** sha256 of the canonical JSON form (sorted keys, compact separators, ASCII escapes) of every other field. */
  digest: string;
  /** Sorted canonical names of the bundled de-identification policy profiles. */
  policy_profiles: Array<string>;
  schema: "openmed.capabilities";
  schema_version: 1;
  /** Version of every canonical record schema, sorted by name. */
  schema_versions: Array<{
    name: string;
    version: number;
  }>;
  /** Sorted public model ids the reporting runtime serves; empty for the Python API and the CLI. Local paths are never listed. */
  served_models: Array<string>;
  /** Every OpenMed surface, sorted by name, with whether the packages it needs are installed. */
  surfaces: Array<{
    available: boolean;
    name: "cli" | "graphql" | "grpc" | "mcp" | "python" | "rest";
  }>;
}

/** Request body of `POST /v1/decisions`. */
export type FixedOptionDecisionBody =
  | FixedOptionDecisionRequest
  | OpenAIDecisionsRequest;

/** OpenMed Fixed-Option Decision Result */
export interface OpenMedFixedOptionDecisionResult {
  access: {
    allowed: boolean;
    code: string | null;
    namespace: string;
    policy_version: string;
    purpose: string;
  };
  advisory: "Decision scores are assistive review evidence, not a diagnosis, treatment recommendation, enrollment decision, or autonomous clinical action.";
  autonomous_action: false;
  backend: {
    backend_id: string;
    deterministic: boolean;
    kind: "deterministic" | "encoder" | "cross_encoder" | "specialist";
    license_id: string;
    license_sha256?: string;
    local: true;
    model_id: string;
    revision: string;
    runtime: string;
  };
  calibration: {
    calibration_id: string;
    in_domain_digest: string;
    method: string;
    minimum_confidence: number;
    minimum_margin: number;
    multi_label_threshold: number;
    out_of_domain_digest: string;
    version: string;
  };
  choice: string | null;
  choices: Array<string>;
  code: string | null;
  compatibility_policy: "same_major";
  confidence: number | null;
  expected_level: number | null;
  extensions: Record<string, unknown>;
  level_scores: Array<{
    index: number;
    level: string;
    score: number;
  }>;
  margin: number | null;
  mode: "fixed_choice" | "boolean_choice" | "ordered_preference" | "scalar_score" | "multi_label" | "question_set";
  option_scores: Array<{
    index: number;
    option: string;
    score: number;
  }>;
  questions: Array<{
    choice: string | null;
    choices: Array<string>;
    code: string | null;
    confidence: number | null;
    expected_level: number | null;
    level_scores: Array<{
      index: number;
      level: string;
      score: number;
    }>;
    margin: number | null;
    mode: "fixed_choice" | "boolean_choice" | "ordered_preference" | "scalar_score" | "multi_label";
    option_scores: Array<{
      index: number;
      option: string;
      score: number;
    }>;
    question_id: string;
    ranking: Array<string>;
    review: {
      reasons: Array<string>;
      required: true;
    };
    scalar_score: number | null;
    state: "success" | "abstained" | "partial" | "unknown" | "conflict" | "unsupported" | "denied" | "failure";
    warnings: Array<string>;
  }>;
  ranking: Array<string>;
  /** Value-free policy receipt of the decision (platform contract item P1). Signed with HMAC-SHA256 when the issuing service has a receipt signing key; otherwise `signature` is null. */
  receipt: {
    count_bands: Record<string, string>;
    counts: Record<string, number>;
    decision: string;
    digests: Record<string, string>;
    /** Evidence references in canonical order. */
    evidence: Array<{
      /** sha256 or keyed hmac-sha256 digest of the referenced content. */
      digest: string;
      /** Controlled schema identifier of the referenced document. */
      evidence_schema?: string;
      /** Controlled token naming what the evidence is. */
      evidence_type: string;
      /** digest references a whole artifact; text_span a [start, end) range of Unicode scalar offsets inside one. */
      kind: "digest" | "text_span";
      /** Journey text_span coordinates; end must be greater than start. */
      location?: {
        end: number;
        start: number;
      };
      /** Opaque id of the artifact in a local store; never a path or URL. */
      locator?: string;
      media_type?: string;
      schema_version: 1;
    }>;
    flags: Record<string, boolean>;
    issued_at: null | string;
    labels: Record<string, string>;
    policy: null | {
      digest: null | string;
      policy_id: string;
      version: null | string;
    };
    /** Sorted, unique controlled reason codes. */
    reason_codes: Array<string>;
    /** Dotted controlled name of what the receipt attests. */
    receipt_type: string;
    schema_version: 1;
    signature: null | {
      algorithm: "HMAC-SHA256";
      key_id: string;
      value: string;
    };
    source_schema: null | string;
  };
  review: {
    reasons: Array<string>;
    required: true;
  };
  scalar_score: number | null;
  schema_version: "2.0.0";
  state: "success" | "abstained" | "partial" | "unknown" | "conflict" | "unsupported" | "denied" | "failure";
  warnings: Array<string>;
}

/** OpenAI-compatible Decisions Response */
export interface OpenAICompatibleDecisionsResponse {
  answers: Array<{
    code?: string | null;
    name: string;
    probability: number | null;
    state?: "abstained" | "partial" | "unknown" | "conflict" | "unsupported" | "denied" | "failure";
    type: "predicate";
  } | {
    choice: string | null;
    code?: string | null;
    confidence: number | null;
    name: string;
    probabilities?: Array<{
      probability: number;
      value: string;
    }>;
    state?: "abstained" | "partial" | "unknown" | "conflict" | "unsupported" | "denied" | "failure";
    type: "choice";
  } | {
    code?: string | null;
    confidence: number | null;
    name: string;
    probabilities?: Array<{
      label: string;
      probability: number;
      value: number;
    }>;
    score: number | null;
    state?: "abstained" | "partial" | "unknown" | "conflict" | "unsupported" | "denied" | "failure";
    type: "score";
  }>;
  model: string;
  openmed?: {
    access: {
      allowed: boolean;
      code: string | null;
      namespace: string;
      policy_version: string;
      purpose: string;
    };
    advisory: "Decision scores are assistive review evidence, not a diagnosis, treatment recommendation, enrollment decision, or autonomous clinical action.";
    autonomous_action: false;
    backend: {
      backend_id: string;
      deterministic: boolean;
      kind: "deterministic" | "encoder" | "cross_encoder" | "specialist";
      license_id: string;
      license_sha256?: string;
      local: true;
      model_id: string;
      revision: string;
      runtime: string;
    };
    calibration: {
      calibration_id: string;
      in_domain_digest: string;
      method: string;
      minimum_confidence: number;
      minimum_margin: number;
      multi_label_threshold: number;
      out_of_domain_digest: string;
      version: string;
    };
    code: string | null;
    compatibility_policy: "same_major";
    review: {
      reasons: Array<string>;
      required: true;
    };
    schema_version: "1.0.0" | "1.1.0" | "1.2.0";
    state: "success" | "abstained" | "partial" | "unknown" | "conflict" | "unsupported" | "denied" | "failure";
    warnings: Array<string>;
  };
  /** Policy receipt (platform contract item P1) of the decision. Signed with HMAC-SHA256 when the service has a receipt signing key; otherwise `signature` is null. */
  receipt: {
    count_bands: Record<string, string>;
    counts: Record<string, number>;
    decision: string;
    digests: Record<string, string>;
    /** Evidence references in canonical order. */
    evidence: Array<{
      /** sha256 or keyed hmac-sha256 digest of the referenced content. */
      digest: string;
      /** Controlled schema identifier of the referenced document. */
      evidence_schema?: string;
      /** Controlled token naming what the evidence is. */
      evidence_type: string;
      /** digest references a whole artifact; text_span a [start, end) range of Unicode scalar offsets inside one. */
      kind: "digest" | "text_span";
      /** Journey text_span coordinates; end must be greater than start. */
      location?: {
        end: number;
        start: number;
      };
      /** Opaque id of the artifact in a local store; never a path or URL. */
      locator?: string;
      media_type?: string;
      schema_version: 1;
    }>;
    flags: Record<string, boolean>;
    issued_at: null | string;
    labels: Record<string, string>;
    policy: null | {
      digest: null | string;
      policy_id: string;
      version: null | string;
    };
    /** Sorted, unique controlled reason codes. */
    reason_codes: Array<string>;
    /** Dotted controlled name of what the receipt attests. */
    receipt_type: string;
    schema_version: 1;
    signature: null | {
      algorithm: "HMAC-SHA256";
      key_id: string;
      value: string;
    };
    source_schema: null | string;
  };
}

/** Response body of `POST /v1/decisions`. */
export type FixedOptionDecisionResponse = OpenMedFixedOptionDecisionResult | OpenAICompatibleDecisionsResponse;

/** Query and header parameters of `GET /v1/journey/resources`. */
export interface ListJourneyResourcesParams {
  resource_type: JourneyResourceKind;
  namespace?: string | null;
  purpose?: string | null;
  role?: string | null;
  attributes?: string | null;
  consent_state?: string | null;
  export_policy?: string | null;
  first?: number;
  after?: string | null;
  fields?: string | null;
}

/** Response body of `POST /v1/systemone`. */
export interface PrivateSystemOneResponse {
  answers: Record<string, unknown>;
  decision_id: string;
  model: string;
}

/**
 * Client for the OpenMed REST service with one method per OpenAPI operation.
 *
 * Construct it with `new OpenMedClient({ baseUrl, fetch })`. Non-2xx
 * responses reject with `OpenMedApiError`; governed workflow methods reject
 * with `WorkflowClientError`.
 */
export class OpenMedClient extends RestClientBase {
  /** `POST /analyze` (operation `analyze_analyze_post`). */
  async analyze(
    body: AnalyzeRequest,
    options?: RequestOptions,
  ): Promise<AnalyzeResponse> {
    return this.call<AnalyzeResponse>(
      {
        method: "POST",
        path: "/analyze",
        body,
      },
      options,
    );
  }

  /**
   * Return the shared local brief without recording protected content.
   *
   * `POST /brief` (operation `brief_route_brief_post`).
   */
  async brief(
    body: BriefRequest,
    options?: RequestOptions,
  ): Promise<BriefResponse> {
    return this.call<BriefResponse>(
      {
        method: "POST",
        path: "/brief",
        body,
      },
      options,
    );
  }

  /** `POST /cohort/resolve` (operation `cohort_resolve_cohort_resolve_post`). */
  async cohortResolve(
    body: CohortResolveRequest,
    options?: RequestOptions,
  ): Promise<CohortResolveResponse> {
    return this.call<CohortResolveResponse>(
      {
        method: "POST",
        path: "/cohort/resolve",
        body,
      },
      options,
    );
  }

  /** `POST /fhir/smart-backend/ingestions` (operation `start_smart_backend_ingestion_fhir_smart_backend_ingestions_post`). */
  async startSmartBackendIngestion(
    body: SMARTBackendIngestionRequest,
    params?: StartSmartBackendIngestionParams,
    options?: RequestOptions,
  ): Promise<StartSmartBackendIngestionResponse> {
    return this.call<StartSmartBackendIngestionResponse>(
      {
        method: "POST",
        path: "/fhir/smart-backend/ingestions",
        body,
        headers: {
          "Idempotency-Key": params?.idempotencyKey,
        },
      },
      options,
    );
  }

  /** `GET /fhir/smart-backend/ingestions/{job_id}` (operation `smart_backend_ingestion_status_fhir_smart_backend_ingestions__job_id__get`). */
  async smartBackendIngestionStatus(
    jobId: string,
    options?: RequestOptions,
  ): Promise<SmartBackendIngestionStatusResponse> {
    return this.call<SmartBackendIngestionStatusResponse>(
      {
        method: "GET",
        path: "/fhir/smart-backend/ingestions/{job_id}",
        pathParams: { job_id: jobId },
      },
      options,
    );
  }

  /** `GET /fhir/smart-backend/ingestions/{job_id}/summary` (operation `smart_backend_ingestion_summary_fhir_smart_backend_ingestions__job_id__summary_get`). */
  async smartBackendIngestionSummary(
    jobId: string,
    options?: RequestOptions,
  ): Promise<SmartBackendIngestionSummaryResponse> {
    return this.call<SmartBackendIngestionSummaryResponse>(
      {
        method: "GET",
        path: "/fhir/smart-backend/ingestions/{job_id}/summary",
        pathParams: { job_id: jobId },
      },
      options,
    );
  }

  /**
   * Ground text or pre-extracted entities against local snapshots.
   *
   * `POST /ground` (operation `ground_route_ground_post`).
   */
  async ground(
    body: GroundRequest,
    options?: RequestOptions,
  ): Promise<GroundResponse> {
    return this.call<GroundResponse>(
      {
        method: "POST",
        path: "/ground",
        body,
      },
      options,
    );
  }

  /** `GET /health` (operation `health_health_get`). */
  async health(
    options?: RequestOptions,
  ): Promise<HealthResponse> {
    return this.call<HealthResponse>(
      {
        method: "GET",
        path: "/health",
      },
      options,
    );
  }

  /** `POST /jobs` (operation `create_job_jobs_post`). */
  async createJob(
    body: DeidentifyJobRequest,
    params?: CreateJobParams,
    options?: RequestOptions,
  ): Promise<CreateJobResponse> {
    return this.call<CreateJobResponse>(
      {
        method: "POST",
        path: "/jobs",
        body,
        headers: {
          "Idempotency-Key": params?.idempotencyKey,
        },
      },
      options,
    );
  }

  /** `GET /jobs/{job_id}` (operation `get_job_jobs__job_id__get`). */
  async getJob(
    jobId: string,
    options?: RequestOptions,
  ): Promise<GetJobResponse> {
    return this.call<GetJobResponse>(
      {
        method: "GET",
        path: "/jobs/{job_id}",
        pathParams: { job_id: jobId },
      },
      options,
    );
  }

  /** `GET /livez` (operation `livez_livez_get`). */
  async livez(
    options?: RequestOptions,
  ): Promise<LivezResponse> {
    return this.call<LivezResponse>(
      {
        method: "GET",
        path: "/livez",
      },
      options,
    );
  }

  /** `GET /models/loaded` (operation `loaded_models_models_loaded_get`). */
  async loadedModels(
    options?: RequestOptions,
  ): Promise<LoadedModelsResponse> {
    return this.call<LoadedModelsResponse>(
      {
        method: "GET",
        path: "/models/loaded",
      },
      options,
    );
  }

  /** `POST /models/unload` (operation `unload_models_models_unload_post`). */
  async unloadModels(
    body: ModelUnloadRequest,
    options?: RequestOptions,
  ): Promise<UnloadModelsResponse> {
    return this.call<UnloadModelsResponse>(
      {
        method: "POST",
        path: "/models/unload",
        body,
      },
      options,
    );
  }

  /** `POST /omop/load` (operation `omop_load_omop_load_post`). */
  async omopLoad(
    body: OmopLoadRequest,
    options?: RequestOptions,
  ): Promise<OMOPLoadResponse> {
    return this.call<OMOPLoadResponse>(
      {
        method: "POST",
        path: "/omop/load",
        body,
      },
      options,
    );
  }

  /** `POST /pii/deidentify` (operation `pii_deidentify_pii_deidentify_post`). */
  async piiDeidentify(
    body: PIIDeidentifyRequest,
    params?: PIIDeidentifyParams,
    options?: RequestOptions,
  ): Promise<PIIDeidentifyResponse> {
    return this.call<PIIDeidentifyResponse>(
      {
        method: "POST",
        path: "/pii/deidentify",
        body,
        query: {
          include_receipt: params?.include_receipt,
        },
      },
      options,
    );
  }

  /** `POST /pii/deidentify/stream` (operation `pii_deidentify_stream_pii_deidentify_stream_post`). */
  async piiDeidentifyStream(
    body: PIIDeidentifyStreamRequest,
    options?: RequestOptions,
  ): Promise<EventStream> {
    return this.stream(
      {
        method: "POST",
        path: "/pii/deidentify/stream",
        body,
      },
      options,
    );
  }

  /** `POST /pii/extract` (operation `pii_extract_pii_extract_post`). */
  async piiExtract(
    body: PIIExtractRequest,
    options?: RequestOptions,
  ): Promise<PIIExtractResponse> {
    return this.call<PIIExtractResponse>(
      {
        method: "POST",
        path: "/pii/extract",
        body,
      },
      options,
    );
  }

  /** `POST /pii/extract/stream` (operation `pii_extract_stream_pii_extract_stream_post`). */
  async piiExtractStream(
    body: PIIExtractStreamRequest,
    options?: RequestOptions,
  ): Promise<EventStream> {
    return this.stream(
      {
        method: "POST",
        path: "/pii/extract/stream",
        body,
      },
      options,
    );
  }

  /** `POST /privacy-gateway/complete` (operation `privacy_gateway_complete_privacy_gateway_complete_post`). */
  async privacyGatewayComplete(
    body: PrivacyGatewayRequest,
    options?: RequestOptions,
  ): Promise<PrivacyGatewayCompleteResponse> {
    return this.call<PrivacyGatewayCompleteResponse>(
      {
        method: "POST",
        path: "/privacy-gateway/complete",
        body,
      },
      options,
    );
  }

  /**
   * Profile extracted output without returning note text or values.
   *
   * `POST /profile` (operation `profile_route_profile_post`).
   */
  async profile(
    body: ProfileRequest,
    options?: RequestOptions,
  ): Promise<ProfileResponse> {
    return this.call<ProfileResponse>(
      {
        method: "POST",
        path: "/profile",
        body,
      },
      options,
    );
  }

  /** `GET /readyz` (operation `readyz_readyz_get`). */
  async readyz(
    options?: RequestOptions,
  ): Promise<ReadyzResponse> {
    return this.call<ReadyzResponse>(
      {
        method: "GET",
        path: "/readyz",
      },
      options,
    );
  }

  /**
   * Return the capability descriptor without paths or settings.
   *
   * `GET /v1/capabilities` (operation `capabilities_v1_capabilities_get`).
   */
  async capabilities(
    options?: RequestOptions,
  ): Promise<CapabilitiesResponse> {
    return this.call<CapabilitiesResponse>(
      {
        method: "GET",
        path: "/v1/capabilities",
      },
      options,
    );
  }

  /**
   * Evaluate a bounded local decision and return a typed review result.
   *
   * The body is either an OpenMed decision request or an OpenAI-compatible
   * Decisions body; the response uses the same shape as the request and
   * carries a policy receipt.
   *
   * `POST /v1/decisions` (operation `fixed_option_decision_v1_decisions_post`).
   */
  async fixedOptionDecision(
    body: FixedOptionDecisionBody,
    options?: RequestOptions,
  ): Promise<FixedOptionDecisionResponse> {
    return this.call<FixedOptionDecisionResponse>(
      {
        method: "POST",
        path: "/v1/decisions",
        body,
      },
      options,
    );
  }

  /**
   * List a bounded, principal-bound page of versioned Journey resources.
   *
   * Access context comes from the authenticated principal. The namespace,
   * purpose, role, attribute, consent, and export parameters may only
   * narrow that context; anything wider returns a typed denied page.
   *
   * `GET /v1/journey/resources` (operation `list_journey_resources_v1_journey_resources_get`).
   */
  async listJourneyResources(
    params: ListJourneyResourcesParams,
    options?: RequestOptions,
  ): Promise<JourneyResourcePageResponse> {
    return this.call<JourneyResourcePageResponse>(
      {
        method: "GET",
        path: "/v1/journey/resources",
        query: {
          resource_type: params.resource_type,
          namespace: params.namespace,
          purpose: params.purpose,
          role: params.role,
          attributes: params.attributes,
          consent_state: params.consent_state,
          export_policy: params.export_policy,
          first: params.first,
          after: params.after,
          fields: params.fields,
        },
      },
      options,
    );
  }

  /**
   * De-identify state and every question before scoring with the configured local backend.
   *
   * `POST /v1/systemone` (operation `private_system_one_v1_systemone_post`).
   */
  async privateSystemOne(
    body: SystemOneRequest,
    options?: RequestOptions,
  ): Promise<PrivateSystemOneResponse> {
    return this.call<PrivateSystemOneResponse>(
      {
        method: "POST",
        path: "/v1/systemone",
        body,
      },
      options,
    );
  }

  /** `POST /v1/workflows/cancel` (operation `workflow_cancel_v1_workflows_cancel_post`). */
  async workflowCancel(
    body: GovernedWorkflowMutation,
    options?: WorkflowMutationOptions,
  ): Promise<WorkflowSnapshot> {
    return this.workflowMutate("/v1/workflows/cancel", body, options);
  }

  /** `POST /v1/workflows/preflight` (operation `workflow_preflight_v1_workflows_preflight_post`). */
  async workflowPreflight(
    body: GovernedWorkflowReference,
    options?: WorkflowReadOptions,
  ): Promise<WorkflowSnapshot> {
    return this.workflowRead("/v1/workflows/preflight", body, options);
  }

  /** `POST /v1/workflows/preview` (operation `workflow_preview_v1_workflows_preview_post`). */
  async workflowPreview(
    body: GovernedWorkflowReference,
    options?: WorkflowReadOptions,
  ): Promise<WorkflowSnapshot> {
    return this.workflowRead("/v1/workflows/preview", body, options);
  }

  /** `POST /v1/workflows/review-receipts` (operation `workflow_review_receipts_v1_workflows_review_receipts_post`). */
  async workflowReviewReceipts(
    body: GovernedWorkflowReview,
    options?: WorkflowMutationOptions,
  ): Promise<WorkflowSnapshot> {
    return this.workflowMutate("/v1/workflows/review-receipts", body, options);
  }

  /** `POST /v1/workflows/status` (operation `workflow_status_v1_workflows_status_post`). */
  async workflowStatus(
    body: GovernedWorkflowReference,
    options?: WorkflowReadOptions,
  ): Promise<WorkflowSnapshot> {
    return this.workflowRead("/v1/workflows/status", body, options);
  }
}
