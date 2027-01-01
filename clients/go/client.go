// Package openmed provides a dependency-light Go client for the OpenMed REST
// service. It is built on the standard library net/http package and tracks the
// operations and request schemas published in the committed OpenAPI spec
// (docs/api/openapi.json), with typed representations for stable responses.
//
// The client keeps enums (deidentification method, PII language, aggregation
// strategy) as typed string constants so callers get compile-time help, and it
// surfaces non-2xx responses as a typed *APIError carrying the service error
// envelope. Every request method takes a context.Context for cancellation and
// deadlines.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
package openmed

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"mime"
	"net"
	"net/http"
	"net/url"
	"strings"
)

// DefaultBaseURL is the base URL assumed when none is provided.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const DefaultBaseURL = "http://localhost:8080"

// DefaultMaxResponseBodyBytes bounds buffered JSON responses. Streaming
// responses are read incrementally and are not subject to this total limit.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const DefaultMaxResponseBodyBytes int64 = 64 << 20

// DefaultMaxStreamEventBytes bounds one NDJSON event returned by a streaming
// PII endpoint. The total stream remains unbounded and is consumed
// incrementally.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const DefaultMaxStreamEventBytes = 4 << 20

const maxErrorBodyBytes int64 = 1 << 20

// ErrResponseTooLarge is returned when a buffered success response exceeds the
// configured response-body limit.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
var ErrResponseTooLarge = errors.New("openmed: response body exceeds configured limit")

// Path templates for the endpoints that take a path parameter. The {job_id}
// placeholder mirrors the OpenAPI path exactly and is substituted with the
// URL-escaped job identifier at call time.
const (
	pathGetJob                       = "/jobs/{job_id}"
	pathSMARTBackendIngestionStatus  = "/fhir/smart-backend/ingestions/{job_id}"
	pathSMARTBackendIngestionSummary = "/fhir/smart-backend/ingestions/{job_id}/summary"
)

// idempotencyKeyHeader deduplicates retried job starts on the service.
const idempotencyKeyHeader = "Idempotency-Key"

// AggregationStrategy selects how token-level predictions are grouped by the
// /analyze endpoint.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type AggregationStrategy string

// Aggregation strategies accepted by /analyze.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const (
	AggregationSimple  AggregationStrategy = "simple"
	AggregationFirst   AggregationStrategy = "first"
	AggregationAverage AggregationStrategy = "average"
	AggregationMax     AggregationStrategy = "max"
)

// PIILanguage is one of the languages supported by the PII endpoints.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIILanguage string

// Languages supported by the PII endpoints.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const (
	LangAM PIILanguage = "am"
	LangAS PIILanguage = "as"
	LangBN PIILanguage = "bn"
	LangEN PIILanguage = "en"
	LangFR PIILanguage = "fr"
	LangDE PIILanguage = "de"
	LangIT PIILanguage = "it"
	LangES PIILanguage = "es"
	LangNL PIILanguage = "nl"
	LangHI PIILanguage = "hi"
	LangGU PIILanguage = "gu"
	LangKN PIILanguage = "kn"
	LangML PIILanguage = "ml"
	LangMR PIILanguage = "mr"
	LangNE PIILanguage = "ne"
	LangOR PIILanguage = "or"
	LangPL PIILanguage = "pl"
	LangPA PIILanguage = "pa"
	LangSI PIILanguage = "si"
	LangTA PIILanguage = "ta"
	LangTE PIILanguage = "te"
	LangUR PIILanguage = "ur"
	LangPT PIILanguage = "pt"
	LangAR PIILanguage = "ar"
	LangFA PIILanguage = "fa"
	LangHE PIILanguage = "he"
	LangJA PIILanguage = "ja"
	LangTR PIILanguage = "tr"
	LangID PIILanguage = "id"
	LangTH PIILanguage = "th"
	LangKO PIILanguage = "ko"
	LangRO PIILanguage = "ro"
	LangRU PIILanguage = "ru"
	LangSV PIILanguage = "sv"
	LangDA PIILanguage = "da"
	LangNO PIILanguage = "no"
	LangSW PIILanguage = "sw"
	LangZU PIILanguage = "zu"
	LangXH PIILanguage = "xh"
	LangZH PIILanguage = "zh"
	LangUK PIILanguage = "uk"
	LangCS PIILanguage = "cs"
	LangEL PIILanguage = "el"
	LangVI PIILanguage = "vi"
)

// DeidentificationMethod selects how detected PII spans are transformed by the
// /pii/deidentify endpoint and de-identification jobs.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type DeidentificationMethod string

// De-identification methods accepted by /pii/deidentify.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const (
	MethodMask       DeidentificationMethod = "mask"
	MethodRemove     DeidentificationMethod = "remove"
	MethodReplace    DeidentificationMethod = "replace"
	MethodHash       DeidentificationMethod = "hash"
	MethodShiftDates DeidentificationMethod = "shift_dates"
)

// PrivacyPolicy names a redaction policy for /pii/deidentify and
// /privacy-gateway/complete.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PrivacyPolicy string

// Built-in privacy policies. Callers may also pass any custom policy name the
// service recognizes.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const (
	PolicyStrict   PrivacyPolicy = "strict"
	PolicyBalanced PrivacyPolicy = "balanced"
	PolicyMinimal  PrivacyPolicy = "minimal"
)

// DecisionMode selects one bounded fixed-output decision shape.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type DecisionMode string

// Decision modes accepted by POST /v1/decisions.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const (
	DecisionFixedChoice       DecisionMode = "fixed_choice"
	DecisionBooleanChoice     DecisionMode = "boolean_choice"
	DecisionOrderedPreference DecisionMode = "ordered_preference"
	DecisionScalarScore       DecisionMode = "scalar_score"
	DecisionMultiLabel        DecisionMode = "multi_label"
	DecisionQuestionSet       DecisionMode = "question_set"
)

// DecisionState reports whether a decision succeeded or stopped safely.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type DecisionState string

// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const (
	DecisionSuccess     DecisionState = "success"
	DecisionAbstained   DecisionState = "abstained"
	DecisionPartial     DecisionState = "partial"
	DecisionUnknown     DecisionState = "unknown"
	DecisionConflict    DecisionState = "conflict"
	DecisionUnsupported DecisionState = "unsupported"
	DecisionDenied      DecisionState = "denied"
	DecisionFailure     DecisionState = "failure"
)

// JourneyResourceType selects a versioned Journey resource family.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JourneyResourceType string

// Journey resource families supported by the versioned read contract.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const (
	JourneyArtifact        JourneyResourceType = "artifact"
	JourneyJob             JourneyResourceType = "job"
	JourneyFact            JourneyResourceType = "fact"
	JourneyConflict        JourneyResourceType = "conflict"
	Journey                JourneyResourceType = "journey"
	JourneyCohort          JourneyResourceType = "cohort"
	JourneyDataset         JourneyResourceType = "dataset"
	JourneyRegistry        JourneyResourceType = "registry"
	JourneyMeasure         JourneyResourceType = "measure"
	JourneyTrialReview     JourneyResourceType = "trial_review"
	JourneyEvidence        JourneyResourceType = "evidence"
	JourneyCurrentFact     JourneyResourceType = "current_fact"
	JourneyEvent           JourneyResourceType = "journey_event"
	JourneyMapping         JourneyResourceType = "mapping"
	JourneyCohortRun       JourneyResourceType = "cohort_run"
	JourneyDatasetManifest JourneyResourceType = "dataset_manifest"
)

// JobStatus enumerates the lifecycle states of a de-identification job.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobStatus string

// De-identification job statuses.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
const (
	JobQueued    JobStatus = "queued"
	JobRunning   JobStatus = "running"
	JobDone      JobStatus = "done"
	JobFailed    JobStatus = "failed"
	JobCancelled JobStatus = "cancelled"
	JobWithdrawn JobStatus = "withdrawn"
)

// JSONObject is an untyped JSON object, used for open-ended metadata fields.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JSONObject = map[string]any

// ---------------------------------------------------------------------------
// Request types
// ---------------------------------------------------------------------------

// GovernedWorkflowReference contains opaque custody references, never action content.
// Null state/key fields are allowed only for inspection.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type GovernedWorkflowReference struct {
	SchemaVersion       string  `json:"schema_version"`
	RunID               string  `json:"run_id"`
	WorkflowID          string  `json:"workflow_id"`
	ActionDigest        string  `json:"action_digest"`
	ExpectedStateDigest *string `json:"expected_state_digest"`
	RequestID           *string `json:"request_id"`
}

// GovernedWorkflowMutation requires explicit state and idempotency metadata.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type GovernedWorkflowMutation struct {
	SchemaVersion       string `json:"schema_version"`
	RunID               string `json:"run_id"`
	WorkflowID          string `json:"workflow_id"`
	ActionDigest        string `json:"action_digest"`
	ExpectedStateDigest string `json:"expected_state_digest"`
	RequestID           string `json:"request_id"`
}

// GovernedWorkflowReview transports an existing consumed receipt. Receipt
// metadata is not approval authority; the server must verify trusted custody.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type GovernedWorkflowReview struct {
	SchemaVersion       string     `json:"schema_version"`
	RunID               string     `json:"run_id"`
	WorkflowID          string     `json:"workflow_id"`
	ActionDigest        string     `json:"action_digest"`
	ExpectedStateDigest string     `json:"expected_state_digest"`
	RequestID           string     `json:"request_id"`
	Receipt             JSONObject `json:"receipt"`
}

// AnalyzeRequest is the request body for POST /analyze.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type AnalyzeRequest struct {
	Text                string               `json:"text"`
	ModelName           string               `json:"model_name,omitempty"`
	ConfidenceThreshold *float64             `json:"confidence_threshold,omitempty"`
	GroupEntities       bool                 `json:"group_entities,omitempty"`
	AggregationStrategy *AggregationStrategy `json:"aggregation_strategy,omitempty"`
	SentenceDetection   *bool                `json:"sentence_detection,omitempty"`
	SentenceLanguage    string               `json:"sentence_language,omitempty"`
	SentenceClean       bool                 `json:"sentence_clean,omitempty"`
	UseFastTokenizer    *bool                `json:"use_fast_tokenizer,omitempty"`
	KeepAlive           any                  `json:"keep_alive,omitempty"`
}

// BriefRequest requests a local guarded brief; review remains application-owned.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type BriefRequest struct {
	Text     string  `json:"text"`
	Model    string  `json:"model,omitempty"`
	Profile  string  `json:"profile,omitempty"`
	ReviewID *string `json:"review_id,omitempty"`
}

// GroundRequest is the request body for POST /ground.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type GroundRequest struct {
	Entities       []JSONObject `json:"entities,omitempty"`
	Offline        *bool        `json:"offline,omitempty"`
	SourceLanguage string       `json:"source_language,omitempty"`
	Systems        []string     `json:"systems,omitempty"`
	Text           *string      `json:"text,omitempty"`
	TopK           int          `json:"top_k,omitempty"`
}

// PIIExtractRequest is the request body for POST /pii/extract.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIExtractRequest struct {
	Text                string      `json:"text"`
	ModelName           string      `json:"model_name,omitempty"`
	ConfidenceThreshold *float64    `json:"confidence_threshold,omitempty"`
	UseSmartMerging     *bool       `json:"use_smart_merging,omitempty"`
	Lang                PIILanguage `json:"lang,omitempty"`
	NormalizeAccents    *bool       `json:"normalize_accents,omitempty"`
	KeepAlive           any         `json:"keep_alive,omitempty"`
}

// PIIExtractStreamRequest is the request body for POST /pii/extract/stream.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIExtractStreamRequest struct {
	Text                  string      `json:"text"`
	ModelName             string      `json:"model_name,omitempty"`
	ConfidenceThreshold   *float64    `json:"confidence_threshold,omitempty"`
	UseSmartMerging       *bool       `json:"use_smart_merging,omitempty"`
	Lang                  PIILanguage `json:"lang,omitempty"`
	NormalizeAccents      *bool       `json:"normalize_accents,omitempty"`
	KeepAlive             any         `json:"keep_alive,omitempty"`
	ChunkSize             int         `json:"chunk_size,omitempty"`
	WindowChars           int         `json:"window_chars,omitempty"`
	TokenizerContextChars *int        `json:"tokenizer_context_chars,omitempty"`
	MaxEntityChars        int         `json:"max_entity_chars,omitempty"`
	IncludeText           *bool       `json:"include_text,omitempty"`
}

// PIIDeidentifyRequest is the request body for POST /pii/deidentify.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIDeidentifyRequest struct {
	Text                string                 `json:"text"`
	Method              DeidentificationMethod `json:"method,omitempty"`
	ModelName           string                 `json:"model_name,omitempty"`
	ConfidenceThreshold *float64               `json:"confidence_threshold,omitempty"`
	KeepYear            bool                   `json:"keep_year,omitempty"`
	ShiftDates          *bool                  `json:"shift_dates,omitempty"`
	DateShiftDays       *int                   `json:"date_shift_days,omitempty"`
	KeepMapping         bool                   `json:"keep_mapping,omitempty"`
	Policy              PrivacyPolicy          `json:"policy,omitempty"`
	UseSmartMerging     *bool                  `json:"use_smart_merging,omitempty"`
	UseSafetySweep      *bool                  `json:"use_safety_sweep,omitempty"`
	Lang                PIILanguage            `json:"lang,omitempty"`
	NormalizeAccents    *bool                  `json:"normalize_accents,omitempty"`
	KeepAlive           any                    `json:"keep_alive,omitempty"`
}

// PIIDeidentifyStreamRequest is the request body for
// POST /pii/deidentify/stream.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIDeidentifyStreamRequest struct {
	Text                string                 `json:"text"`
	Method              DeidentificationMethod `json:"method,omitempty"`
	ModelName           string                 `json:"model_name,omitempty"`
	ConfidenceThreshold *float64               `json:"confidence_threshold,omitempty"`
	KeepYear            bool                   `json:"keep_year,omitempty"`
	ShiftDates          *bool                  `json:"shift_dates,omitempty"`
	DateShiftDays       *int                   `json:"date_shift_days,omitempty"`
	KeepMapping         bool                   `json:"keep_mapping,omitempty"`
	Policy              PrivacyPolicy          `json:"policy,omitempty"`
	UseSmartMerging     *bool                  `json:"use_smart_merging,omitempty"`
	UseSafetySweep      *bool                  `json:"use_safety_sweep,omitempty"`
	Lang                PIILanguage            `json:"lang,omitempty"`
	NormalizeAccents    *bool                  `json:"normalize_accents,omitempty"`
	KeepAlive           any                    `json:"keep_alive,omitempty"`
	ChunkSize           int                    `json:"chunk_size,omitempty"`
}

// PrivacyGatewayRequest is the request body for POST /privacy-gateway/complete.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PrivacyGatewayRequest struct {
	Text                       string        `json:"text"`
	ModelName                  string        `json:"model_name,omitempty"`
	ConfidenceThreshold        *float64      `json:"confidence_threshold,omitempty"`
	DetectorConfidenceFloor    *float64      `json:"detector_confidence_floor,omitempty"`
	Policy                     PrivacyPolicy `json:"policy,omitempty"`
	DisallowedEntityCategories []string      `json:"disallowed_entity_categories,omitempty"`
	UseSmartMerging            *bool         `json:"use_smart_merging,omitempty"`
	Lang                       PIILanguage   `json:"lang,omitempty"`
	NormalizeAccents           *bool         `json:"normalize_accents,omitempty"`
	KeepAlive                  any           `json:"keep_alive,omitempty"`
}

// FixedOptionDecisionRequest is the OpenMed request body for POST
// /v1/decisions. The fields after CompatibilityPolicy are optional extension
// fields (schema 1.1.0, and 1.2.0 for Media); Questions holds named question
// objects for DecisionQuestionSet requests.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type FixedOptionDecisionRequest struct {
	Mode                DecisionMode `json:"mode"`
	InputText           string       `json:"input_text"`
	Options             []string     `json:"options,omitempty"`
	Namespace           string       `json:"namespace,omitempty"`
	Purpose             string       `json:"purpose,omitempty"`
	CalibrationID       string       `json:"calibration_id,omitempty"`
	TimeoutMS           int          `json:"timeout_ms,omitempty"`
	SchemaVersion       string       `json:"schema_version,omitempty"`
	CompatibilityPolicy string       `json:"compatibility_policy,omitempty"`
	QuestionID          string       `json:"question_id,omitempty"`
	Instructions        *string      `json:"instructions,omitempty"`
	OptionDescriptions  []*string    `json:"option_descriptions,omitempty"`
	Levels              []string     `json:"levels,omitempty"`
	Questions           []JSONObject `json:"questions,omitempty"`
	Media               []JSONObject `json:"media,omitempty"`
	InputFormat         string       `json:"input_format,omitempty"`
	MaxInputChars       int          `json:"max_input_chars,omitempty"`
}

// OpenAIDecisionsRequest is the text-only OpenAI-compatible Decisions body
// for POST /v1/decisions. Model must name the model the service decides with;
// Questions holds predicate, choice or score question objects.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type OpenAIDecisionsRequest struct {
	Model     string       `json:"model"`
	Input     string       `json:"input"`
	Questions []JSONObject `json:"questions"`
}

// PIIExtractStreamSpan is one entity span in a streaming PII event.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIExtractStreamSpan struct {
	ID        string  `json:"id"`
	Label     string  `json:"label"`
	Start     int     `json:"start"`
	End       int     `json:"end"`
	ByteStart *int    `json:"byte_start"`
	ByteEnd   *int    `json:"byte_end"`
	Score     float64 `json:"score"`
	Text      *string `json:"text,omitempty"`
}

// PIIExtractStreamEvent is one NDJSON object returned by
// POST /pii/extract/stream.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIExtractStreamEvent struct {
	Type        string                 `json:"type"`
	EntityID    *string                `json:"entity_id,omitempty"`
	Span        *PIIExtractStreamSpan  `json:"span,omitempty"`
	Reason      *string                `json:"reason,omitempty"`
	FinalSpans  []PIIExtractStreamSpan `json:"final_spans,omitempty"`
	LatencyMS   *float64               `json:"latency_ms,omitempty"`
	WindowChars *int                   `json:"window_chars,omitempty"`
	Audit       JSONObject             `json:"audit"`
}

// PIIDeidentifyStreamEvent is one NDJSON object returned by
// POST /pii/deidentify/stream. Mapping is present only when reversible mapping
// was explicitly requested and must be handled as PHI.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIDeidentifyStreamEvent struct {
	Type         string            `json:"type"`
	Index        *int              `json:"index,omitempty"`
	RedactedText string            `json:"redacted_text,omitempty"`
	Audit        JSONObject        `json:"audit,omitempty"`
	Spans        []JSONObject      `json:"spans,omitempty"`
	Mapping      map[string]string `json:"mapping,omitempty"`
	Error        *ErrorBody        `json:"error,omitempty"`
}

// ModelUnloadRequest is the request body for POST /models/unload. Provide a
// ModelName to unload a single model, or set All to unload every inactive
// model.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type ModelUnloadRequest struct {
	ModelName string `json:"model_name,omitempty"`
	All       bool   `json:"all,omitempty"`
}

// DeidentifyJobDocument is a single document submitted to a batch job.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type DeidentifyJobDocument struct {
	Text string `json:"text"`
	ID   string `json:"id,omitempty"`
}

// JobWebhookRequest configures an optional completion webhook for a job.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobWebhookRequest struct {
	URL            string   `json:"url"`
	Secret         string   `json:"secret"`
	MaxAttempts    int      `json:"max_attempts,omitempty"`
	BackoffSeconds *float64 `json:"backoff_seconds,omitempty"`
}

// DeidentifyJobRequest is the request body for POST /jobs.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type DeidentifyJobRequest struct {
	Documents           []DeidentifyJobDocument `json:"documents"`
	Webhook             *JobWebhookRequest      `json:"webhook,omitempty"`
	Method              DeidentificationMethod  `json:"method,omitempty"`
	ModelName           string                  `json:"model_name,omitempty"`
	ConfidenceThreshold *float64                `json:"confidence_threshold,omitempty"`
	KeepYear            bool                    `json:"keep_year,omitempty"`
	ShiftDates          *bool                   `json:"shift_dates,omitempty"`
	DateShiftDays       *int                    `json:"date_shift_days,omitempty"`
	KeepMapping         bool                    `json:"keep_mapping,omitempty"`
	Policy              PrivacyPolicy           `json:"policy,omitempty"`
	UseSmartMerging     *bool                   `json:"use_smart_merging,omitempty"`
	UseSafetySweep      *bool                   `json:"use_safety_sweep,omitempty"`
	Lang                PIILanguage             `json:"lang,omitempty"`
	NormalizeAccents    *bool                   `json:"normalize_accents,omitempty"`
	KeepAlive           any                     `json:"keep_alive,omitempty"`
	// PayloadRetentionSeconds requests a retention period for the job's
	// protected payloads; it may not exceed the service maximum.
	PayloadRetentionSeconds *int `json:"payload_retention_seconds,omitempty"`
	// SubjectRefDigest tags the whole job with an opaque sha256: or
	// hmac-sha256: subject reference digest for subject withdrawal.
	SubjectRefDigest *string `json:"subject_ref_digest,omitempty"`
}

// SMARTBackendIngestionRequest is the request body for
// POST /fhir/smart-backend/ingestions.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type SMARTBackendIngestionRequest struct {
	FHIRBaseURL           string                 `json:"fhir_base_url"`
	TokenURL              string                 `json:"token_url"`
	ClientID              string                 `json:"client_id"`
	PrivateKeyPEM         string                 `json:"private_key_pem"`
	OutputDir             string                 `json:"output_dir"`
	CheckpointPath        string                 `json:"checkpoint_path,omitempty"`
	KeyID                 string                 `json:"key_id,omitempty"`
	Scope                 string                 `json:"scope,omitempty"`
	ExportPath            string                 `json:"export_path,omitempty"`
	MaxInflightDownloads  int                    `json:"max_inflight_downloads,omitempty"`
	PollIntervalSeconds   *float64               `json:"poll_interval_seconds,omitempty"`
	RequestTimeoutSeconds float64                `json:"request_timeout_seconds,omitempty"`
	Policy                PrivacyPolicy          `json:"policy,omitempty"`
	Method                DeidentificationMethod `json:"method,omitempty"`
	ModelName             string                 `json:"model_name,omitempty"`
	ConfidenceThreshold   *float64               `json:"confidence_threshold,omitempty"`
	UseSmartMerging       *bool                  `json:"use_smart_merging,omitempty"`
	UseSafetySweep        *bool                  `json:"use_safety_sweep,omitempty"`
	Lang                  PIILanguage            `json:"lang,omitempty"`
	NormalizeAccents      *bool                  `json:"normalize_accents,omitempty"`
	KeepAlive             any                    `json:"keep_alive,omitempty"`
}

// OMOPLoadRequest is the request body for POST /omop/load. RecordsJSONL carries
// newline-delimited grounded note records and the response is a PHI-free load
// summary.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type OMOPLoadRequest struct {
	RecordsJSONL        string   `json:"records_jsonl"`
	VocabularyVersion   string   `json:"vocabulary_version,omitempty"`
	ValidateConstraints bool     `json:"validate_constraints,omitempty"`
	CompletenessFloor   *float64 `json:"completeness_floor,omitempty"`
	RequiredFields      []string `json:"required_fields,omitempty"`
}

// ConceptAncestorRequest is one caller-supplied Athena hierarchy edge.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type ConceptAncestorRequest struct {
	AncestorConceptID   int `json:"ancestor_concept_id"`
	DescendantConceptID int `json:"descendant_concept_id"`
}

// CohortResolveRequest is the request body for POST /cohort/resolve.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type CohortResolveRequest struct {
	Phenotype         JSONObject               `json:"phenotype"`
	RecordsJSONL      string                   `json:"records_jsonl"`
	ConceptAncestors  []ConceptAncestorRequest `json:"concept_ancestors,omitempty"`
	CompletenessFloor *float64                 `json:"completeness_floor,omitempty"`
	RequiredFields    []string                 `json:"required_fields,omitempty"`
}

// ProfileRequest is the request body for POST /profile.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type ProfileRequest struct {
	RecordsJSONL      string     `json:"records_jsonl"`
	CompletenessFloor float64    `json:"completeness_floor,omitempty"`
	RequiredFields    []string   `json:"required_fields,omitempty"`
	AthenaIndex       JSONObject `json:"athena_index,omitempty"`
}

// ---------------------------------------------------------------------------
// Response types
// ---------------------------------------------------------------------------

// EntityPrediction is a single detected span in an /analyze or /pii/extract
// response.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type EntityPrediction struct {
	Text       string     `json:"text"`
	Label      string     `json:"label"`
	Confidence float64    `json:"confidence"`
	Start      *int       `json:"start"`
	End        *int       `json:"end"`
	Metadata   JSONObject `json:"metadata"`
}

// PredictionResult is the response for both /analyze and /pii/extract.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PredictionResult struct {
	Text           string             `json:"text"`
	Entities       []EntityPrediction `json:"entities"`
	ModelName      string             `json:"model_name"`
	Timestamp      string             `json:"timestamp"`
	ProcessingTime *float64           `json:"processing_time"`
	Metadata       JSONObject         `json:"metadata"`
}

// AnalyzeResponse is returned by /analyze.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type AnalyzeResponse = PredictionResult

// GroundResponse is the open grounding result returned by /ground.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type GroundResponse = JSONObject

// ProfileResponse is the structured quality report returned by /profile.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type ProfileResponse = JSONObject

// PIIExtractResponse is returned by /pii/extract.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIExtractResponse = PredictionResult

// PIIDeidentifiedEntity describes one redacted span in a /pii/deidentify
// response.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIDeidentifiedEntity struct {
	Text           string     `json:"text"`
	Label          string     `json:"label"`
	Confidence     float64    `json:"confidence"`
	Start          *int       `json:"start"`
	End            *int       `json:"end"`
	Metadata       JSONObject `json:"metadata"`
	EntityType     string     `json:"entity_type"`
	RedactedText   *string    `json:"redacted_text"`
	CanonicalLabel *string    `json:"canonical_label"`
	Sources        []string   `json:"sources"`
	Evidence       JSONObject `json:"evidence"`
	Threshold      *float64   `json:"threshold"`
	Action         *string    `json:"action"`
	Surrogate      *string    `json:"surrogate"`
	ReversibleID   string     `json:"reversible_id,omitempty"`
}

// PIIDeidentifyResponse is returned by /pii/deidentify.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIDeidentifyResponse struct {
	OriginalText        string                  `json:"original_text"`
	DeidentifiedText    string                  `json:"deidentified_text"`
	PIIEntities         []PIIDeidentifiedEntity `json:"pii_entities"`
	Method              string                  `json:"method"`
	Timestamp           string                  `json:"timestamp"`
	NumEntitiesRedacted int                     `json:"num_entities_redacted"`
	Metadata            JSONObject              `json:"metadata"`
	AuditReport         JSONObject              `json:"audit_report"`
	Mapping             map[string]string       `json:"mapping,omitempty"`
}

// PrivacyGatewayResponse is returned by /privacy-gateway/complete. Since 5.0
// Receipt holds the value-free policy receipt of the forwarded request in
// place of the in-process audit hash.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PrivacyGatewayResponse struct {
	RequestID         string         `json:"request_id"`
	RedactedPrompt    string         `json:"redacted_prompt"`
	ExternalResponse  string         `json:"external_response"`
	ReidentifiedText  string         `json:"reidentified_text"`
	EntityCounts      map[string]int `json:"entity_counts"`
	PlaceholderHashes []string       `json:"placeholder_hashes"`
	Receipt           JSONObject     `json:"receipt"`
}

// DecisionOptionScore preserves a caller option's original position and score.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type DecisionOptionScore struct {
	Index  int     `json:"index"`
	Option string  `json:"option"`
	Score  float64 `json:"score"`
}

// DecisionLevelScore preserves an ordered score level's position and score.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type DecisionLevelScore struct {
	Index int     `json:"index"`
	Level string  `json:"level"`
	Score float64 `json:"score"`
}

// DecisionQuestionResult is the calibrated outcome of one named question in a
// question-set result. Each question carries its own state.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type DecisionQuestionResult struct {
	QuestionID    string                `json:"question_id"`
	Mode          DecisionMode          `json:"mode"`
	State         DecisionState         `json:"state"`
	Code          *string               `json:"code"`
	OptionScores  []DecisionOptionScore `json:"option_scores"`
	Choice        *string               `json:"choice"`
	Choices       []string              `json:"choices"`
	Ranking       []string              `json:"ranking"`
	ScalarScore   *float64              `json:"scalar_score"`
	Confidence    *float64              `json:"confidence"`
	Margin        *float64              `json:"margin"`
	LevelScores   []DecisionLevelScore  `json:"level_scores"`
	ExpectedLevel *float64              `json:"expected_level"`
	Warnings      []string              `json:"warnings"`
	Review        JSONObject            `json:"review"`
}

// FixedOptionDecisionResult is the calibrated, explicitly review-only result
// returned by POST /v1/decisions for an OpenMed request. Schema 1.1.0 and
// later results also carry LevelScores, ExpectedLevel and Questions. Since
// 5.0 the service answers with result document 2.0.0, whose Receipt holds the
// value-free policy receipt.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type FixedOptionDecisionResult struct {
	Mode                DecisionMode             `json:"mode"`
	State               DecisionState            `json:"state"`
	Code                *string                  `json:"code"`
	OptionScores        []DecisionOptionScore    `json:"option_scores"`
	Choice              *string                  `json:"choice"`
	Choices             []string                 `json:"choices"`
	Ranking             []string                 `json:"ranking"`
	ScalarScore         *float64                 `json:"scalar_score"`
	Confidence          *float64                 `json:"confidence"`
	Margin              *float64                 `json:"margin"`
	LevelScores         []DecisionLevelScore     `json:"level_scores,omitempty"`
	ExpectedLevel       *float64                 `json:"expected_level,omitempty"`
	Questions           []DecisionQuestionResult `json:"questions,omitempty"`
	Calibration         JSONObject               `json:"calibration"`
	Backend             JSONObject               `json:"backend"`
	Access              JSONObject               `json:"access"`
	Warnings            []string                 `json:"warnings"`
	Review              JSONObject               `json:"review"`
	Advisory            string                   `json:"advisory"`
	AutonomousAction    bool                     `json:"autonomous_action"`
	SchemaVersion       string                   `json:"schema_version"`
	CompatibilityPolicy string                   `json:"compatibility_policy"`
	Extensions          JSONObject               `json:"extensions"`
	Receipt             JSONObject               `json:"receipt,omitempty"`
}

// OpenAIDecisionsAnswer is one answer of an OpenAI-compatible Decisions
// response. Predicate answers set Probability, choice answers Choice and
// score answers Score; a question that did not succeed carries a nil
// selection plus its OpenMed State and Code.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type OpenAIDecisionsAnswer struct {
	Type          string         `json:"type"`
	Name          string         `json:"name"`
	Probability   *float64       `json:"probability,omitempty"`
	Choice        *string        `json:"choice,omitempty"`
	Score         *float64       `json:"score,omitempty"`
	Confidence    *float64       `json:"confidence,omitempty"`
	Probabilities []JSONObject   `json:"probabilities,omitempty"`
	State         *DecisionState `json:"state,omitempty"`
	Code          *string        `json:"code,omitempty"`
}

// OpenAIDecisionsResponse is returned by POST /v1/decisions for an
// OpenAI-compatible body. OpenMed carries the review requirement, advisory,
// calibration, backend provenance and schema version of the result, and
// Receipt the value-free policy receipt.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type OpenAIDecisionsResponse struct {
	Model   string                  `json:"model"`
	Answers []OpenAIDecisionsAnswer `json:"answers"`
	OpenMed JSONObject              `json:"openmed,omitempty"`
	Receipt JSONObject              `json:"receipt,omitempty"`
}

// HealthResponse is returned by /health. Version and Profile are reported
// only by the dev profile; other profiles leave them empty.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type HealthResponse struct {
	Status  string `json:"status"`
	Service string `json:"service"`
	Version string `json:"version"`
	Profile string `json:"profile"`
}

// ProbeResponse is returned by the /livez and /readyz probes.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type ProbeResponse struct {
	Status  string `json:"status"`
	Service string `json:"service"`
}

// LoadedModelsResponse is returned by /models/loaded. The service returns an
// open-ended map of runtime statistics, so the exposed struct captures the
// stable top-level fields and keeps the rest in Raw.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type LoadedModelsResponse struct {
	DefaultKeepAliveSeconds *float64              `json:"default_keep_alive_seconds"`
	MaxResidentModels       *int                  `json:"max_resident_models"`
	WarmModels              []string              `json:"warm_models"`
	Models                  map[string]JSONObject `json:"models"`
	Raw                     JSONObject            `json:"-"`
}

// CapabilityBackend reports whether one optional backend is installed.
type CapabilityBackend struct {
	Name      string `json:"name"`
	Extra     string `json:"extra"`
	Available bool   `json:"available"`
}

// CapabilitySurface reports whether one OpenMed surface is installed.
type CapabilitySurface struct {
	Name      string `json:"name"`
	Available bool   `json:"available"`
}

// CapabilitySchemaVersion is the version of one canonical record schema.
type CapabilitySchemaVersion struct {
	Name    string `json:"name"`
	Version int    `json:"version"`
}

// CapabilityDescriptor is the value-free descriptor returned by
// /v1/capabilities. Digest covers every other field.
type CapabilityDescriptor struct {
	Schema         string                    `json:"schema"`
	SchemaVersion  int                       `json:"schema_version"`
	Backends       []CapabilityBackend       `json:"backends"`
	Surfaces       []CapabilitySurface       `json:"surfaces"`
	ServedModels   []string                  `json:"served_models"`
	SchemaVersions []CapabilitySchemaVersion `json:"schema_versions"`
	PolicyProfiles []string                  `json:"policy_profiles"`
	Digest         string                    `json:"digest"`
}

// ModelUnloadResponse is returned by /models/unload.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type ModelUnloadResponse struct {
	Unloaded       *bool              `json:"unloaded"`
	ModelName      string             `json:"model_name"`
	Released       map[string]float64 `json:"released"`
	ActiveRequests *int               `json:"active_requests"`
	Raw            JSONObject         `json:"-"`
}

// SMARTBackendFileResult describes one exported FHIR file in a job summary.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type SMARTBackendFileResult struct {
	Index                 int    `json:"index"`
	ResourceType          string `json:"resource_type"`
	OutputFile            string `json:"output_file"`
	ExpectedCount         *int   `json:"expected_count"`
	LinesProcessed        int    `json:"lines_processed"`
	ResourcesDeidentified int    `json:"resources_deidentified"`
	BlankLines            int    `json:"blank_lines"`
	ErrorCount            int    `json:"error_count"`
	OutputSHA256          string `json:"output_sha256"`
	Resumed               bool   `json:"resumed"`
}

// SMARTBackendIngestionSummary is returned by
// /fhir/smart-backend/ingestions/{job_id}/summary.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type SMARTBackendIngestionSummary struct {
	JobID                        string                   `json:"job_id"`
	Status                       string                   `json:"status"`
	FilesTotal                   int                      `json:"files_total"`
	FilesCompleted               int                      `json:"files_completed"`
	ResourcesDeidentified        int                      `json:"resources_deidentified"`
	LinesProcessed               int                      `json:"lines_processed"`
	ErrorCount                   int                      `json:"error_count"`
	OutputSHA256                 string                   `json:"output_sha256"`
	MaxInflightDownloadsObserved int                      `json:"max_inflight_downloads_observed"`
	StartedAt                    float64                  `json:"started_at"`
	FinishedAt                   float64                  `json:"finished_at"`
	Files                        []SMARTBackendFileResult `json:"files"`
}

// SMARTBackendJobStatus is returned by POST /fhir/smart-backend/ingestions and
// GET /fhir/smart-backend/ingestions/{job_id}.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type SMARTBackendJobStatus struct {
	JobID     string                        `json:"job_id"`
	Status    string                        `json:"status"`
	CreatedAt float64                       `json:"created_at"`
	UpdatedAt float64                       `json:"updated_at"`
	Summary   *SMARTBackendIngestionSummary `json:"summary"`
	Error     *string                       `json:"error"`
}

// KeyedDigest is a keyed, domain-separated HMAC-SHA256 digest. Values are
// comparable only between digests that share a KeyID.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type KeyedDigest struct {
	Alg   string `json:"alg"`
	KeyID string `json:"key_id"`
	Value string `json:"value"`
}

// JobDigests describes how the digests in a job record were made. Mode is
// "keyed" (Alg and KeyID are set) or "omitted" (Reason is
// "digest_key_unconfigured" or "legacy_digests_removed", and every digest in
// the record is nil).
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobDigests struct {
	Mode   string  `json:"mode"`
	Alg    *string `json:"alg"`
	KeyID  *string `json:"key_id"`
	Reason *string `json:"reason"`
}

// JobDocumentMetadata describes one document in a job response. Document text
// is represented by its length and a keyed digest, which is nil when digests
// are omitted. ID echoes the caller-supplied identifier, so callers should
// keep document identifiers free of PHI.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobDocumentMetadata struct {
	ID         string       `json:"id"`
	Length     int          `json:"length"`
	TextDigest *KeyedDigest `json:"text_digest"`
}

// JobSpan is a detected span in a job response, carrying offsets and a keyed
// digest instead of plaintext; TextDigest is nil when digests are omitted.
// DocumentID echoes the caller-supplied document ID.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobSpan struct {
	DocumentID string       `json:"document_id"`
	Start      int          `json:"start"`
	End        int          `json:"end"`
	Label      string       `json:"label"`
	TextDigest *KeyedDigest `json:"text_digest"`
	Confidence *float64     `json:"confidence"`
}

// JobWebhookMetadata reports webhook configuration on a job. The callback URL
// is represented only by a keyed digest, nil when digests are omitted.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobWebhookMetadata struct {
	Configured     bool         `json:"configured"`
	URLDigest      *KeyedDigest `json:"url_digest"`
	MaxAttempts    int          `json:"max_attempts"`
	BackoffSeconds float64      `json:"backoff_seconds"`
}

// JobWebhookAttemptReceipt is the value-free record of one delivery attempt.
// KeyID is a public signing key id, never key material.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobWebhookAttemptReceipt struct {
	Attempt    int     `json:"attempt"`
	KeyID      *string `json:"key_id"`
	SignedAt   *int64  `json:"signed_at"`
	StatusCode *int    `json:"status_code"`
	Error      *string `json:"error"`
}

// JobWebhookDelivery reports the outcome of a webhook delivery attempt.
// Error is a value-free code; DeliveryID is the opaque id sent on every retry;
// PayloadRef names the immutable terminal-event payload the delivery used.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobWebhookDelivery struct {
	Success          bool                       `json:"success"`
	Attempts         int                        `json:"attempts"`
	StatusCode       *int                       `json:"status_code"`
	Error            *string                    `json:"error"`
	DeliveryID       *string                    `json:"delivery_id,omitempty"`
	SignatureVersion *string                    `json:"signature_version,omitempty"`
	AttemptReceipts  []JobWebhookAttemptReceipt `json:"attempt_receipts,omitempty"`
	PayloadRef       *string                    `json:"payload_ref,omitempty"`
}

// JobErrorSummary describes a job-level error with a value-free code.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobErrorSummary struct {
	Code    string `json:"code,omitempty"`
	Type    string `json:"type"`
	Message string `json:"message"`
}

// JobPayloadRef is an opaque reference to one protected job payload.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobPayloadRef struct {
	Ref           string  `json:"ref"`
	SchemaVersion int     `json:"schema_version"`
	State         string  `json:"state"`
	CreatedAt     string  `json:"created_at"`
	ExpiresAt     string  `json:"expires_at"`
	Digest        *string `json:"digest"`
	Reason        *string `json:"reason"`
}

// JobPayloads reports the lifecycle of a job's protected payloads.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobPayloads struct {
	SchemaVersion    int            `json:"schema_version"`
	Mode             string         `json:"mode"`
	RetentionSeconds int            `json:"retention_seconds"`
	Input            *JobPayloadRef `json:"input"`
	TerminalEvent    *JobPayloadRef `json:"terminal_event"`
}

// JobResponse is returned by POST /jobs and GET /jobs/{job_id}. SchemaVersion
// is 3 for records that carry keyed digests.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JobResponse struct {
	SchemaVersion   int                   `json:"schema_version"`
	ID              string                `json:"id"`
	Status          JobStatus             `json:"status"`
	ProgressPercent float64               `json:"progress_percent"`
	DocumentCount   int                   `json:"document_count"`
	ProcessedCount  int                   `json:"processed_count"`
	FailedCount     int                   `json:"failed_count"`
	LabelHistogram  map[string]int        `json:"label_histogram"`
	Digests         *JobDigests           `json:"digests"`
	Spans           []JobSpan             `json:"spans"`
	Documents       []JobDocumentMetadata `json:"documents"`
	Error           *JobErrorSummary      `json:"error"`
	Webhook         *JobWebhookMetadata   `json:"webhook"`
	WebhookDelivery *JobWebhookDelivery   `json:"webhook_delivery"`
	Payloads        *JobPayloads          `json:"payloads,omitempty"`
	CreatedAt       string                `json:"created_at"`
	UpdatedAt       string                `json:"updated_at"`
	StartedAt       *string               `json:"started_at"`
	CompletedAt     *string               `json:"completed_at"`
	ExpiresAt       string                `json:"expires_at"`
	StatusURL       string                `json:"status_url,omitempty"`
}

// OMOPRejectedSpan is a PHI-free rejection detail from an /omop/load summary.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type OMOPRejectedSpan struct {
	Reason         string  `json:"reason"`
	SourceNoteHash string  `json:"source_note_hash"`
	Start          *int    `json:"start"`
	End            *int    `json:"end"`
	Domain         *string `json:"domain"`
}

// OMOPConstraintViolations summarizes CDM constraint violations by reason.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type OMOPConstraintViolations struct {
	Count    int            `json:"count"`
	ByReason map[string]int `json:"by_reason"`
}

// OMOPLoadResponse is the PHI-free summary returned by POST /omop/load.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type OMOPLoadResponse struct {
	RowCounts            map[string]int            `json:"row_counts"`
	RejectionCounts      map[string]int            `json:"rejection_counts"`
	RejectedSpans        []OMOPRejectedSpan        `json:"rejected_spans"`
	SourceNoteHashes     []string                  `json:"source_note_hashes"`
	ConstraintViolations *OMOPConstraintViolations `json:"constraint_violations,omitempty"`
}

// CohortEvidencePointer identifies matched grounded evidence without raw text.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type CohortEvidencePointer struct {
	CriterionID    string `json:"criterion_id"`
	ConceptSetID   string `json:"concept_set_id"`
	ConceptID      int64  `json:"concept_id"`
	Vocabulary     string `json:"vocabulary"`
	DomainTable    string `json:"domain_table"`
	EventID        int64  `json:"event_id"`
	NoteID         int64  `json:"note_id"`
	NoteNLPID      int64  `json:"note_nlp_id"`
	SourceNoteHash string `json:"source_note_hash"`
	Start          int64  `json:"start"`
	End            int64  `json:"end"`
}

// CohortPatientEvidence groups matched pointers by internal patient ID.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type CohortPatientEvidence struct {
	PatientID int64                   `json:"patient_id"`
	Matches   []CohortEvidencePointer `json:"matches"`
}

// CohortResolveResponse is the privacy-minimized cohort result.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type CohortResolveResponse struct {
	SchemaVersion string                  `json:"schema_version"`
	Advisory      string                  `json:"advisory"`
	PatientIDs    []int64                 `json:"patient_ids"`
	Evidence      []CohortPatientEvidence `json:"evidence"`
	Provenance    JSONObject              `json:"provenance"`
}

// JourneyResourceQuery selects one bounded, policy-aware resource page.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JourneyResourceQuery struct {
	ResourceType JourneyResourceType
	Namespace    string
	Purpose      string
	First        int
	After        string
	Fields       []string
}

// JourneyResource is one versioned, field-filtered read model.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JourneyResource struct {
	ResourceType        JourneyResourceType `json:"resource_type"`
	ResourceID          string              `json:"resource_id"`
	Namespace           string              `json:"namespace"`
	Data                JSONObject          `json:"data"`
	State               string              `json:"state"`
	Version             int                 `json:"version"`
	Revision            int                 `json:"revision"`
	SchemaVersion       string              `json:"schema_version"`
	CompatibilityPolicy string              `json:"compatibility_policy"`
	Extensions          JSONObject          `json:"extensions"`
}

// JourneyResourcePage is the cross-surface bounded list response.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type JourneyResourcePage struct {
	State     string            `json:"state"`
	Code      *string           `json:"code"`
	Resources []JourneyResource `json:"resources"`
	PageInfo  struct {
		HasNextPage    bool    `json:"has_next_page"`
		EndCursor      *string `json:"end_cursor"`
		PageSize       int     `json:"page_size"`
		SnapshotDigest string  `json:"snapshot_digest"`
	} `json:"page_info"`
	Policy struct {
		State         string   `json:"state"`
		Namespace     string   `json:"namespace"`
		Purpose       string   `json:"purpose"`
		AllowedFields []string `json:"allowed_fields"`
		Code          *string  `json:"code"`
		PolicyVersion string   `json:"policy_version"`
	} `json:"policy"`
	SchemaVersion       string `json:"schema_version"`
	CompatibilityPolicy string `json:"compatibility_policy"`
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

// ErrorEnvelope mirrors the standardized service error body: {"error": {...}}.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type ErrorEnvelope struct {
	Error ErrorBody `json:"error"`
}

// ErrorBody is the inner error payload returned by the service.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type ErrorBody struct {
	Code      string `json:"code"`
	Message   string `json:"message"`
	Details   any    `json:"details"`
	RequestID string `json:"request_id,omitempty"`
}

// APIError is returned for any non-2xx response. It preserves the HTTP status
// code and the parsed service error envelope.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type APIError struct {
	StatusCode int
	Envelope   ErrorEnvelope
}

// Error implements the error interface with a status-only summary. Service
// messages and details remain available on Envelope but are omitted here so
// routine error logging does not copy possible clinical text.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (e *APIError) Error() string {
	return fmt.Sprintf("openmed: request failed with status %d", e.StatusCode)
}

// Code returns the service error code from the envelope.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (e *APIError) Code() string { return e.Envelope.Error.Code }

// Details returns the service error details from the envelope.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (e *APIError) Details() any { return e.Envelope.Error.Details }

// AsAPIError reports whether err is (or wraps) an *APIError and returns it.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func AsAPIError(err error) (*APIError, bool) {
	var apiErr *APIError
	if errors.As(err, &apiErr) {
		return apiErr, true
	}
	return nil, false
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

// Client is a REST client for the OpenMed de-identification service. The zero
// value is not ready for use; construct one with New.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type Client struct {
	baseURL              string
	httpClient           *http.Client
	maxResponseBodyBytes int64
	maxStreamEventBytes  int
	allowInsecureHTTP    bool
}

// PIIExtractStream incrementally decodes the NDJSON response from
// /pii/extract/stream. Callers must close the stream, normally with defer.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIExtractStream struct {
	body    io.ReadCloser
	scanner *bufio.Scanner
	event   PIIExtractStreamEvent
	err     error
	closed  bool
}

// PIIDeidentifyStream incrementally decodes the NDJSON response from
// /pii/deidentify/stream. Callers must close the stream, normally with defer.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type PIIDeidentifyStream struct {
	body    io.ReadCloser
	scanner *bufio.Scanner
	event   PIIDeidentifyStreamEvent
	err     error
	closed  bool
}

// Next advances to the next event. It returns false at EOF or after an error.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (s *PIIExtractStream) Next() bool {
	if s == nil || s.closed || s.err != nil {
		return false
	}
	if !s.scanner.Scan() {
		if err := s.scanner.Err(); err != nil {
			s.err = fmt.Errorf("openmed: read /pii/extract/stream event: %w", err)
		}
		_ = s.closeBody()
		return false
	}

	var event PIIExtractStreamEvent
	if err := decodeJSONObject(
		"/pii/extract/stream event",
		s.scanner.Bytes(),
		&event,
	); err != nil {
		s.err = err
		_ = s.closeBody()
		return false
	}
	if strings.TrimSpace(event.Type) == "" {
		s.err = errors.New("openmed: /pii/extract/stream event has no type")
		_ = s.closeBody()
		return false
	}
	s.event = event
	return true
}

// Event returns the event decoded by the most recent successful Next call.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (s *PIIExtractStream) Event() PIIExtractStreamEvent {
	if s == nil {
		return PIIExtractStreamEvent{}
	}
	return s.event
}

// Err returns the first stream scanning or JSON decoding error, if any.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (s *PIIExtractStream) Err() error {
	if s == nil {
		return nil
	}
	return s.err
}

// Close closes the response body. It is safe to call more than once.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (s *PIIExtractStream) Close() error {
	if s == nil {
		return nil
	}
	return s.closeBody()
}

func (s *PIIExtractStream) closeBody() error {
	if s.closed {
		return nil
	}
	s.closed = true
	return s.body.Close()
}

// Next advances to the next de-identification event. It returns false at EOF
// or after an error.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (s *PIIDeidentifyStream) Next() bool {
	if s == nil || s.closed || s.err != nil {
		return false
	}
	if !s.scanner.Scan() {
		if err := s.scanner.Err(); err != nil {
			s.err = fmt.Errorf("openmed: read /pii/deidentify/stream event: %w", err)
		}
		_ = s.closeBody()
		return false
	}

	var event PIIDeidentifyStreamEvent
	if err := decodeJSONObject(
		"/pii/deidentify/stream event",
		s.scanner.Bytes(),
		&event,
	); err != nil {
		s.err = err
		_ = s.closeBody()
		return false
	}
	if strings.TrimSpace(event.Type) == "" {
		s.err = errors.New("openmed: /pii/deidentify/stream event has no type")
		_ = s.closeBody()
		return false
	}
	s.event = event
	return true
}

// Event returns the event decoded by the most recent successful Next call.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (s *PIIDeidentifyStream) Event() PIIDeidentifyStreamEvent {
	if s == nil {
		return PIIDeidentifyStreamEvent{}
	}
	return s.event
}

// Err returns the first stream scanning or JSON decoding error, if any.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (s *PIIDeidentifyStream) Err() error {
	if s == nil {
		return nil
	}
	return s.err
}

// Close closes the response body. It is safe to call more than once.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (s *PIIDeidentifyStream) Close() error {
	if s == nil {
		return nil
	}
	return s.closeBody()
}

func (s *PIIDeidentifyStream) closeBody() error {
	if s.closed {
		return nil
	}
	s.closed = true
	return s.body.Close()
}

// Option configures a Client.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type Option func(*Client)

// WithHTTPClient sets a custom *http.Client (for timeouts, transports, redirect
// policy, or test doubles). A nil client is ignored. The configuration is
// copied without copying the client's internal synchronization state. When the
// supplied client has no CheckRedirect policy, redirects remain disabled. A
// non-nil policy is treated as an explicit override.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func WithHTTPClient(hc *http.Client) Option {
	return func(c *Client) {
		if hc != nil {
			cloned := &http.Client{
				Transport:     hc.Transport,
				CheckRedirect: hc.CheckRedirect,
				Jar:           hc.Jar,
				Timeout:       hc.Timeout,
			}
			if cloned.CheckRedirect == nil {
				cloned.CheckRedirect = refuseRedirect
			}
			c.httpClient = cloned
		}
	}
}

// WithInsecureHTTP explicitly permits cleartext HTTP for a non-loopback base
// URL. Prefer HTTPS. This option is intended only for trusted, isolated
// networks where transport security is provided outside the application.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func WithInsecureHTTP() Option {
	return func(c *Client) {
		c.allowInsecureHTTP = true
	}
}

// WithMaxResponseBodyBytes sets the maximum size of a buffered JSON success
// response. Non-positive values are ignored. Streaming endpoint bodies are not
// buffered and are governed by WithMaxStreamEventBytes instead.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func WithMaxResponseBodyBytes(limit int64) Option {
	return func(c *Client) {
		if limit > 0 {
			c.maxResponseBodyBytes = limit
		}
	}
}

// WithMaxStreamEventBytes sets the maximum size of one NDJSON event. The total
// stream is consumed incrementally and is not capped. Non-positive values are
// ignored.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func WithMaxStreamEventBytes(limit int) Option {
	return func(c *Client) {
		if limit > 0 {
			c.maxStreamEventBytes = limit
		}
	}
}

// New constructs a Client for the given base URL (for example
// "http://localhost:8080"). If baseURL is empty, DefaultBaseURL is used.
// Cleartext HTTP is accepted for loopback hosts only unless WithInsecureHTTP is
// passed. Redirects are disabled unless a custom client supplies an explicit
// CheckRedirect policy.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func New(baseURL string, opts ...Option) (*Client, error) {
	trimmed := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if trimmed == "" {
		trimmed = DefaultBaseURL
	}
	parsed, err := url.ParseRequestURI(trimmed)
	if err != nil {
		return nil, errors.New("openmed: invalid base URL: malformed URL")
	}
	if (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Hostname() == "" {
		return nil, errors.New(
			"openmed: invalid base URL: expected an absolute HTTP(S) URL",
		)
	}
	if parsed.User != nil {
		return nil, errors.New(
			"openmed: invalid base URL: user information is not supported",
		)
	}
	if parsed.RawQuery != "" || parsed.ForceQuery || parsed.Fragment != "" {
		return nil, errors.New(
			"openmed: invalid base URL: query parameters and fragments are not supported",
		)
	}
	for _, segment := range strings.Split(parsed.Path, "/") {
		if segment == "." || segment == ".." {
			return nil, errors.New(
				"openmed: invalid base URL: dot path segments are not supported",
			)
		}
	}
	c := &Client{
		baseURL: trimmed,
		httpClient: &http.Client{
			CheckRedirect: refuseRedirect,
		},
		maxResponseBodyBytes: DefaultMaxResponseBodyBytes,
		maxStreamEventBytes:  DefaultMaxStreamEventBytes,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(c)
		}
	}
	if parsed.Scheme == "http" &&
		!isLoopbackHost(parsed.Hostname()) &&
		!c.allowInsecureHTTP {
		return nil, errors.New(
			"openmed: invalid base URL: use HTTPS for non-loopback hosts or explicitly pass WithInsecureHTTP",
		)
	}
	return c, nil
}

func refuseRedirect(_ *http.Request, _ []*http.Request) error {
	return http.ErrUseLastResponse
}

func isLoopbackHost(host string) bool {
	normalized := strings.TrimSuffix(strings.ToLower(host), ".")
	if normalized == "localhost" {
		return true
	}
	if zone := strings.LastIndexByte(normalized, '%'); zone >= 0 {
		normalized = normalized[:zone]
	}
	ip := net.ParseIP(normalized)
	return ip != nil && ip.IsLoopback()
}

// BaseURL returns the normalized base URL the client targets.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) BaseURL() string { return c.baseURL }

// Analyze calls POST /analyze.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) Analyze(ctx context.Context, req AnalyzeRequest) (*AnalyzeResponse, error) {
	var out AnalyzeResponse
	if err := c.post(ctx, "/analyze", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Brief calls POST /brief. The response contains protected summary content.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) Brief(ctx context.Context, req BriefRequest) (*JSONObject, error) {
	var out JSONObject
	if err := c.post(ctx, "/brief", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Ground calls POST /ground.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) Ground(ctx context.Context, req GroundRequest) (*GroundResponse, error) {
	var out GroundResponse
	if err := c.post(ctx, "/ground", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// WorkflowPreflight reads permission/policy findings without dispatching effects.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) WorkflowPreflight(ctx context.Context, req GovernedWorkflowReference) (*JSONObject, error) {
	var out JSONObject
	if err := c.post(ctx, "/v1/workflows/preflight", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// WorkflowPreview inspects content-free effect metadata without execution.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) WorkflowPreview(ctx context.Context, req GovernedWorkflowReference) (*JSONObject, error) {
	var out JSONObject
	if err := c.post(ctx, "/v1/workflows/preview", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// WorkflowStatus reads current custody metadata without retry or polling.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) WorkflowStatus(ctx context.Context, req GovernedWorkflowReference) (*JSONObject, error) {
	var out JSONObject
	if err := c.post(ctx, "/v1/workflows/status", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// WorkflowSubmitReceipt submits existing metadata; it does not issue an approval.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) WorkflowSubmitReceipt(ctx context.Context, req GovernedWorkflowReview) (*JSONObject, error) {
	var out JSONObject
	if err := c.post(ctx, "/v1/workflows/review-receipts", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// WorkflowCancel requests cancellation intent without compensation or automatic retry.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) WorkflowCancel(ctx context.Context, req GovernedWorkflowMutation) (*JSONObject, error) {
	var out JSONObject
	if err := c.post(ctx, "/v1/workflows/cancel", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// ExtractPII calls POST /pii/extract.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) ExtractPII(ctx context.Context, req PIIExtractRequest) (*PIIExtractResponse, error) {
	var out PIIExtractResponse
	if err := c.post(ctx, "/pii/extract", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// ExtractPIIStream calls POST /pii/extract/stream and returns an incremental,
// bounded-per-event NDJSON decoder. The caller must close the returned stream.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) ExtractPIIStream(ctx context.Context, req PIIExtractStreamRequest) (*PIIExtractStream, error) {
	resp, err := c.do(
		ctx,
		http.MethodPost,
		"/pii/extract/stream",
		req,
		"application/x-ndjson",
	)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		defer resp.Body.Close()
		return nil, apiErrorFromResponse(resp)
	}
	if !isNDJSONContentType(resp.Header.Get("Content-Type")) {
		_ = resp.Body.Close()
		return nil, errors.New(
			"openmed: /pii/extract/stream returned a non-NDJSON response",
		)
	}

	scanner := bufio.NewScanner(resp.Body)
	initialBufferSize := 64 << 10
	if c.maxStreamEventBytes < initialBufferSize {
		initialBufferSize = c.maxStreamEventBytes
	}
	scanner.Buffer(make([]byte, initialBufferSize), c.maxStreamEventBytes)
	return &PIIExtractStream{body: resp.Body, scanner: scanner}, nil
}

// Deidentify calls POST /pii/deidentify.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) Deidentify(ctx context.Context, req PIIDeidentifyRequest) (*PIIDeidentifyResponse, error) {
	var out PIIDeidentifyResponse
	if err := c.post(ctx, "/pii/deidentify", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// DeidentifyStream calls POST /pii/deidentify/stream and returns an
// incremental, bounded-per-event NDJSON decoder. The caller must close the
// returned stream.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) DeidentifyStream(ctx context.Context, req PIIDeidentifyStreamRequest) (*PIIDeidentifyStream, error) {
	resp, err := c.do(
		ctx,
		http.MethodPost,
		"/pii/deidentify/stream",
		req,
		"application/x-ndjson",
	)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		defer resp.Body.Close()
		return nil, apiErrorFromResponse(resp)
	}
	if !isNDJSONContentType(resp.Header.Get("Content-Type")) {
		_ = resp.Body.Close()
		return nil, errors.New(
			"openmed: /pii/deidentify/stream returned a non-NDJSON response",
		)
	}

	scanner := bufio.NewScanner(resp.Body)
	initialBufferSize := 64 << 10
	if c.maxStreamEventBytes < initialBufferSize {
		initialBufferSize = c.maxStreamEventBytes
	}
	scanner.Buffer(make([]byte, initialBufferSize), c.maxStreamEventBytes)
	return &PIIDeidentifyStream{body: resp.Body, scanner: scanner}, nil
}

// PrivacyGateway calls POST /privacy-gateway/complete.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) PrivacyGateway(ctx context.Context, req PrivacyGatewayRequest) (*PrivacyGatewayResponse, error) {
	var out PrivacyGatewayResponse
	if err := c.post(ctx, "/privacy-gateway/complete", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// SystemOneRequest carries protected state and named questions.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
type SystemOneRequest struct {
	State     any        `json:"state"`
	Questions JSONObject `json:"questions"`
}

// SystemOne calls the optional de-identifying decision route.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) SystemOne(ctx context.Context, req SystemOneRequest) (*JSONObject, error) {
	var out JSONObject
	if err := c.post(ctx, "/v1/systemone", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Decision calls POST /v1/decisions with an OpenMed decision request.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) Decision(ctx context.Context, req FixedOptionDecisionRequest) (*FixedOptionDecisionResult, error) {
	var out FixedOptionDecisionResult
	if err := c.post(ctx, "/v1/decisions", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// OpenAIDecisions calls POST /v1/decisions with an OpenAI-compatible
// Decisions body; the service answers in the same shape.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) OpenAIDecisions(ctx context.Context, req OpenAIDecisionsRequest) (*OpenAIDecisionsResponse, error) {
	var out OpenAIDecisionsResponse
	if err := c.post(ctx, "/v1/decisions", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Health calls GET /health.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) Health(ctx context.Context) (*HealthResponse, error) {
	var out HealthResponse
	if err := c.get(ctx, "/health", &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Livez calls GET /livez.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) Livez(ctx context.Context) (*ProbeResponse, error) {
	var out ProbeResponse
	if err := c.get(ctx, "/livez", &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Readyz calls GET /readyz.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) Readyz(ctx context.Context) (*ProbeResponse, error) {
	var out ProbeResponse
	if err := c.get(ctx, "/readyz", &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// LoadedModels calls GET /models/loaded.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) LoadedModels(ctx context.Context) (*LoadedModelsResponse, error) {
	body, err := c.raw(ctx, http.MethodGet, "/models/loaded", nil)
	if err != nil {
		return nil, err
	}
	var out LoadedModelsResponse
	if err := decodeInto("/models/loaded", body, &out); err != nil {
		return nil, err
	}
	if err := decodeInto("/models/loaded", body, &out.Raw); err != nil {
		return nil, err
	}
	return &out, nil
}

// Capabilities calls GET /v1/capabilities.
func (c *Client) Capabilities(ctx context.Context) (*CapabilityDescriptor, error) {
	var out CapabilityDescriptor
	if err := c.get(ctx, "/v1/capabilities", &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// JourneyResources calls GET /v1/journey/resources.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) JourneyResources(ctx context.Context, query JourneyResourceQuery) (*JourneyResourcePage, error) {
	parameters := url.Values{}
	parameters.Set("resource_type", string(query.ResourceType))
	if query.Namespace == "" {
		query.Namespace = "default"
	}
	if query.Purpose == "" {
		query.Purpose = "care_review"
	}
	if query.First == 0 {
		query.First = 20
	}
	parameters.Set("namespace", query.Namespace)
	parameters.Set("purpose", query.Purpose)
	parameters.Set("first", fmt.Sprintf("%d", query.First))
	if query.After != "" {
		parameters.Set("after", query.After)
	}
	if len(query.Fields) > 0 {
		parameters.Set("fields", strings.Join(query.Fields, ","))
	}
	path := "/v1/journey/resources"
	path += "?" + parameters.Encode()
	var out JourneyResourcePage
	if err := c.get(ctx, path, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// UnloadModels calls POST /models/unload.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) UnloadModels(ctx context.Context, req ModelUnloadRequest) (*ModelUnloadResponse, error) {
	body, err := c.raw(ctx, http.MethodPost, "/models/unload", req)
	if err != nil {
		return nil, err
	}
	var out ModelUnloadResponse
	if err := decodeInto("/models/unload", body, &out); err != nil {
		return nil, err
	}
	if err := decodeInto("/models/unload", body, &out.Raw); err != nil {
		return nil, err
	}
	return &out, nil
}

// LoadOMOP calls POST /omop/load and returns a PHI-free CDM load summary.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) LoadOMOP(ctx context.Context, req OMOPLoadRequest) (*OMOPLoadResponse, error) {
	var out OMOPLoadResponse
	if err := c.post(ctx, "/omop/load", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Profile calls POST /profile and returns the PHI-free quality report.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) Profile(ctx context.Context, req ProfileRequest) (*ProfileResponse, error) {
	var out ProfileResponse
	if err := c.post(ctx, "/profile", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// ResolveCohort calls POST /cohort/resolve and returns PHI-free match pointers.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) ResolveCohort(ctx context.Context, req CohortResolveRequest) (*CohortResolveResponse, error) {
	var out CohortResolveResponse
	if err := c.post(ctx, "/cohort/resolve", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// CreateJob calls POST /jobs.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) CreateJob(ctx context.Context, req DeidentifyJobRequest) (*JobResponse, error) {
	var out JobResponse
	if err := c.post(ctx, "/jobs", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// GetJob calls GET /jobs/{job_id}.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) GetJob(ctx context.Context, jobID string) (*JobResponse, error) {
	path, err := fillJobID(pathGetJob, jobID)
	if err != nil {
		return nil, err
	}
	var out JobResponse
	if err := c.get(ctx, path, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// StartSMARTBackendIngestion calls POST /fhir/smart-backend/ingestions.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) StartSMARTBackendIngestion(ctx context.Context, req SMARTBackendIngestionRequest) (*SMARTBackendJobStatus, error) {
	var out SMARTBackendJobStatus
	if err := c.post(ctx, "/fhir/smart-backend/ingestions", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// StartSMARTBackendIngestionWithIdempotencyKey calls
// POST /fhir/smart-backend/ingestions with an Idempotency-Key header. Retrying
// with the same key and request returns the original job instead of starting
// another export; reusing the key for a different request fails with HTTP 409.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) StartSMARTBackendIngestionWithIdempotencyKey(
	ctx context.Context,
	req SMARTBackendIngestionRequest,
	idempotencyKey string,
) (*SMARTBackendJobStatus, error) {
	if strings.TrimSpace(idempotencyKey) == "" {
		return nil, errors.New("openmed: idempotency key must not be empty")
	}
	var out SMARTBackendJobStatus
	header := http.Header{}
	header.Set(idempotencyKeyHeader, idempotencyKey)
	if err := c.postWithHeader(ctx, "/fhir/smart-backend/ingestions", req, &out, header); err != nil {
		return nil, err
	}
	return &out, nil
}

// SMARTBackendIngestionStatus calls GET /fhir/smart-backend/ingestions/{job_id}.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) SMARTBackendIngestionStatus(ctx context.Context, jobID string) (*SMARTBackendJobStatus, error) {
	path, err := fillJobID(pathSMARTBackendIngestionStatus, jobID)
	if err != nil {
		return nil, err
	}
	var out SMARTBackendJobStatus
	if err := c.get(ctx, path, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// SMARTBackendIngestionSummary calls
// GET /fhir/smart-backend/ingestions/{job_id}/summary.
//
// Deprecated: Since 4.3. Migrate to the OpenAPI-generated client for 5.0.
func (c *Client) SMARTBackendIngestionSummary(ctx context.Context, jobID string) (*SMARTBackendIngestionSummary, error) {
	path, err := fillJobID(pathSMARTBackendIngestionSummary, jobID)
	if err != nil {
		return nil, err
	}
	var out SMARTBackendIngestionSummary
	if err := c.get(ctx, path, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// ---------------------------------------------------------------------------
// Transport helpers
// ---------------------------------------------------------------------------

func (c *Client) get(ctx context.Context, path string, out any) error {
	body, err := c.raw(ctx, http.MethodGet, path, nil)
	if err != nil {
		return err
	}
	return decodeInto(path, body, out)
}

func (c *Client) post(ctx context.Context, path string, in, out any) error {
	body, err := c.raw(ctx, http.MethodPost, path, in)
	if err != nil {
		return err
	}
	return decodeInto(path, body, out)
}

func (c *Client) postWithHeader(
	ctx context.Context,
	path string,
	in, out any,
	header http.Header,
) error {
	body, err := c.rawWithHeader(ctx, http.MethodPost, path, in, "application/json", header)
	if err != nil {
		return err
	}
	return decodeInto(path, body, out)
}

// fillJobID substitutes the {job_id} placeholder in a path template with the
// URL-escaped job identifier.
func fillJobID(template, jobID string) (string, error) {
	if strings.TrimSpace(jobID) == "" || jobID == "." || jobID == ".." {
		return "", errors.New("openmed: job ID must not be empty or a dot path segment")
	}
	return strings.Replace(template, "{job_id}", url.PathEscape(jobID), 1), nil
}

func decodeInto(path string, body []byte, out any) error {
	if out == nil {
		return nil
	}
	return decodeJSONObject(endpointLabel(path)+" response", body, out)
}

func decodeJSONObject(label string, body []byte, out any) error {
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return fmt.Errorf("openmed: %s is not a JSON object", label)
	}
	if err := json.Unmarshal(trimmed, out); err != nil {
		return fmt.Errorf("openmed: decode %s: %w", label, err)
	}
	return nil
}

// raw issues a request and returns the response body for 2xx responses, or an
// *APIError for any non-2xx response.
func (c *Client) raw(ctx context.Context, method, path string, in any) ([]byte, error) {
	return c.rawWithAccept(ctx, method, path, in, "application/json")
}

func (c *Client) rawWithAccept(
	ctx context.Context,
	method, path string,
	in any,
	accept string,
) ([]byte, error) {
	return c.rawWithHeader(ctx, method, path, in, accept, nil)
}

func (c *Client) rawWithHeader(
	ctx context.Context,
	method, path string,
	in any,
	accept string,
	header http.Header,
) ([]byte, error) {
	resp, err := c.doWithHeader(ctx, method, path, in, accept, header)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, apiErrorFromResponse(resp)
	}
	body, err := readBounded(resp.Body, c.maxResponseBodyBytes)
	if err != nil {
		return nil, fmt.Errorf(
			"openmed: read %s response: %w",
			endpointLabel(path),
			err,
		)
	}
	return body, nil
}

func (c *Client) do(
	ctx context.Context,
	method, path string,
	in any,
	accept string,
) (*http.Response, error) {
	return c.doWithHeader(ctx, method, path, in, accept, nil)
}

func (c *Client) doWithHeader(
	ctx context.Context,
	method, path string,
	in any,
	accept string,
	header http.Header,
) (*http.Response, error) {
	label := endpointLabel(path)
	var reader io.Reader
	if in != nil {
		encoded, err := json.Marshal(in)
		if err != nil {
			return nil, fmt.Errorf("openmed: encode %s request: %w", label, err)
		}
		reader = bytes.NewReader(encoded)
	}

	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, reader)
	if err != nil {
		return nil, fmt.Errorf("openmed: build %s request", label)
	}
	for name, values := range header {
		for _, value := range values {
			req.Header.Add(name, value)
		}
	}
	req.Header.Set("Accept", accept)
	if in != nil {
		req.Header.Set("Content-Type", "application/json")
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf(
			"openmed: %s %s: %w",
			method,
			label,
			transportErrorCause(err),
		)
	}
	return resp, nil
}

func endpointLabel(path string) string {
	if strings.HasPrefix(path, "/jobs/") {
		return pathGetJob
	}
	if strings.HasPrefix(path, "/fhir/smart-backend/ingestions/") {
		if strings.HasSuffix(path, "/summary") {
			return pathSMARTBackendIngestionSummary
		}
		return pathSMARTBackendIngestionStatus
	}
	return path
}

func transportErrorCause(err error) error {
	var urlErr *url.Error
	if errors.As(err, &urlErr) && urlErr.Err != nil {
		return urlErr.Err
	}
	return err
}

func readBounded(reader io.Reader, limit int64) ([]byte, error) {
	if limit == math.MaxInt64 {
		return io.ReadAll(reader)
	}
	body, err := io.ReadAll(io.LimitReader(reader, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(body)) > limit {
		return nil, ErrResponseTooLarge
	}
	return body, nil
}

func apiErrorFromResponse(resp *http.Response) *APIError {
	mediaType, _, err := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if err != nil || mediaType != "application/json" {
		return newAPIError(resp.StatusCode, nil)
	}
	body, err := readBounded(resp.Body, maxErrorBodyBytes)
	if err != nil {
		body = nil
	}
	return newAPIError(resp.StatusCode, body)
}

func isNDJSONContentType(value string) bool {
	mediaType, _, err := mime.ParseMediaType(value)
	if err != nil {
		return false
	}
	return mediaType == "application/x-ndjson" || mediaType == "application/ndjson"
}

func newAPIError(status int, body []byte) *APIError {
	apiErr := &APIError{StatusCode: status}
	var envelope ErrorEnvelope
	if len(body) > 0 &&
		json.Unmarshal(body, &envelope) == nil &&
		envelope.Error.Code != "" &&
		envelope.Error.Message != "" {
		apiErr.Envelope = envelope
		return apiErr
	}
	// Fall back to a synthetic envelope when the body is not a recognized
	// service error (for example, an upstream proxy error page). Never retain
	// an unrecognized body: it may contain raw clinical text or credentials.
	apiErr.Envelope = ErrorEnvelope{
		Error: ErrorBody{
			Code:    "http_error",
			Message: fmt.Sprintf("request failed with status %d", status),
			Details: nil,
		},
	}
	return apiErr
}
