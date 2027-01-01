// Code generated from docs/api/openapi.json with scripts/generate_rest_clients.py. DO NOT EDIT.
// Regenerate with `go generate` after docs/api/openapi.json changes.

package openmed

import (
	"context"
	"encoding/json"
)

// OpenAPIVersion is the version of the OpenAPI document this client was
// generated from.
const OpenAPIVersion = "4.3.0"

// AggregationStrategy is a value the service accepts wherever the schemas use this list.
type AggregationStrategy string

// Values of AggregationStrategy.
const (
	AggregationStrategySimple  AggregationStrategy = "simple"
	AggregationStrategyFirst   AggregationStrategy = "first"
	AggregationStrategyAverage AggregationStrategy = "average"
	AggregationStrategyMax     AggregationStrategy = "max"
)

// DeidentificationMethod is a value the service accepts wherever the schemas use this list.
type DeidentificationMethod string

// Values of DeidentificationMethod.
const (
	DeidentificationMethodMask       DeidentificationMethod = "mask"
	DeidentificationMethodRemove     DeidentificationMethod = "remove"
	DeidentificationMethodReplace    DeidentificationMethod = "replace"
	DeidentificationMethodHash       DeidentificationMethod = "hash"
	DeidentificationMethodShiftDates DeidentificationMethod = "shift_dates"
)

// PIILanguage is a value the service accepts wherever the schemas use this list.
type PIILanguage string

// Values of PIILanguage.
const (
	PIILanguageAm PIILanguage = "am"
	PIILanguageAs PIILanguage = "as"
	PIILanguageBn PIILanguage = "bn"
	PIILanguageEn PIILanguage = "en"
	PIILanguageFr PIILanguage = "fr"
	PIILanguageDe PIILanguage = "de"
	PIILanguageIt PIILanguage = "it"
	PIILanguageEs PIILanguage = "es"
	PIILanguageNl PIILanguage = "nl"
	PIILanguageHi PIILanguage = "hi"
	PIILanguageGu PIILanguage = "gu"
	PIILanguageKn PIILanguage = "kn"
	PIILanguageMl PIILanguage = "ml"
	PIILanguageMr PIILanguage = "mr"
	PIILanguageNe PIILanguage = "ne"
	PIILanguageOr PIILanguage = "or"
	PIILanguagePl PIILanguage = "pl"
	PIILanguagePa PIILanguage = "pa"
	PIILanguageSi PIILanguage = "si"
	PIILanguageTa PIILanguage = "ta"
	PIILanguageTe PIILanguage = "te"
	PIILanguageUr PIILanguage = "ur"
	PIILanguagePt PIILanguage = "pt"
	PIILanguageAr PIILanguage = "ar"
	PIILanguageFa PIILanguage = "fa"
	PIILanguageHe PIILanguage = "he"
	PIILanguageJa PIILanguage = "ja"
	PIILanguageTr PIILanguage = "tr"
	PIILanguageId PIILanguage = "id"
	PIILanguageTh PIILanguage = "th"
	PIILanguageKo PIILanguage = "ko"
	PIILanguageRo PIILanguage = "ro"
	PIILanguageRu PIILanguage = "ru"
	PIILanguageSv PIILanguage = "sv"
	PIILanguageDa PIILanguage = "da"
	PIILanguageNo PIILanguage = "no"
	PIILanguageSw PIILanguage = "sw"
	PIILanguageZu PIILanguage = "zu"
	PIILanguageXh PIILanguage = "xh"
	PIILanguageZh PIILanguage = "zh"
	PIILanguageUk PIILanguage = "uk"
	PIILanguageCs PIILanguage = "cs"
	PIILanguageEl PIILanguage = "el"
	PIILanguageVi PIILanguage = "vi"
)

// AnalyzeRequest is the AnalyzeRequest schema of the OpenAPI document.
//
// Request schema for /analyze.
type AnalyzeRequest struct {
	// Server default when omitted: "simple".
	AggregationStrategy *AggregationStrategy `json:"aggregation_strategy,omitempty"`
	// Server default when omitted: 0.0.
	ConfidenceThreshold *float64 `json:"confidence_threshold,omitempty"`
	// Server default when omitted: false.
	GroupEntities bool `json:"group_entities,omitempty"`
	KeepAlive     any  `json:"keep_alive,omitempty"`
	// Server default when omitted: "disease_detection_superclinical".
	ModelName string `json:"model_name,omitempty"`
	// Server default when omitted: false.
	SentenceClean bool `json:"sentence_clean,omitempty"`
	// Server default when omitted: true.
	SentenceDetection *bool `json:"sentence_detection,omitempty"`
	// Server default when omitted: "en".
	SentenceLanguage string `json:"sentence_language,omitempty"`
	Text             string `json:"text"`
	// Server default when omitted: true.
	UseFastTokenizer *bool `json:"use_fast_tokenizer,omitempty"`
}

// BriefRequest is the BriefRequest schema of the OpenAPI document.
//
// Bounded local brief request; review configuration stays server-owned.
type BriefRequest struct {
	// Server default when omitted: "mlx".
	Model string `json:"model,omitempty"`
	// Server default when omitted: "bhc".
	Profile  string  `json:"profile,omitempty"`
	ReviewID *string `json:"review_id,omitempty"`
	Text     string  `json:"text"`
}

// BriefResponse is the BriefResponse schema of the OpenAPI document.
//
// Protected brief response; never use this model as an access-log payload.
type BriefResponse struct {
	BackendID          *string      `json:"backend_id"`
	Citations          []JSONObject `json:"citations"`
	ClaimBindings      []JSONObject `json:"claim_bindings,omitempty"`
	Digest             string       `json:"digest"`
	Envelope           JSONObject   `json:"envelope"`
	GenerationContract JSONObject   `json:"generation_contract,omitempty"`
	Metrics            JSONObject   `json:"metrics"`
	ProfileDigest      *string      `json:"profile_digest"`
	Provenance         JSONObject   `json:"provenance"`
	RefusalReason      *string      `json:"refusal_reason"`
	ReviewPacket       JSONObject   `json:"review_packet"`
	// Always 1.
	SchemaVersion     int          `json:"schema_version"`
	Stages            []string     `json:"stages"`
	Status            string       `json:"status"`
	Summary           string       `json:"summary"`
	SummaryCharacters int          `json:"summary_characters"`
	SummaryDigest     string       `json:"summary_digest"`
	Verdicts          []JSONObject `json:"verdicts"`
}

// CohortResolveRequest is the CohortResolveRequest schema of the OpenAPI document.
//
// Request schema for in-memory POST /cohort/resolve.
type CohortResolveRequest struct {
	CompletenessFloor *float64                 `json:"completeness_floor,omitempty"`
	ConceptAncestors  []ConceptAncestorRequest `json:"concept_ancestors,omitempty"`
	Phenotype         JSONObject               `json:"phenotype"`
	RecordsJSONL      string                   `json:"records_jsonl"`
	RequiredFields    []string                 `json:"required_fields,omitempty"`
}

// ConceptAncestorRequest is the ConceptAncestorRequest schema of the OpenAPI document.
//
// One caller-supplied concept hierarchy edge.
type ConceptAncestorRequest struct {
	AncestorConceptID   int `json:"ancestor_concept_id"`
	DescendantConceptID int `json:"descendant_concept_id"`
}

// DeidentifyJobDocument is the DeidentifyJobDocument schema of the OpenAPI document.
//
// One document in an async de-identification job.
type DeidentifyJobDocument struct {
	ID   *string `json:"id,omitempty"`
	Text string  `json:"text"`
}

// DeidentifyJobRequest is the DeidentifyJobRequest schema of the OpenAPI document.
//
// Request schema for POST /jobs.
type DeidentifyJobRequest struct {
	// Server default when omitted: 0.7.
	ConfidenceThreshold *float64                `json:"confidence_threshold,omitempty"`
	DateShiftDays       *int                    `json:"date_shift_days,omitempty"`
	Documents           []DeidentifyJobDocument `json:"documents"`
	KeepAlive           any                     `json:"keep_alive,omitempty"`
	// Server default when omitted: false.
	KeepMapping bool `json:"keep_mapping,omitempty"`
	// Server default when omitted: false.
	KeepYear bool `json:"keep_year,omitempty"`
	// Server default when omitted: "en".
	Lang PIILanguage `json:"lang,omitempty"`
	// Server default when omitted: "mask".
	Method DeidentificationMethod `json:"method,omitempty"`
	// Server default when omitted: "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1".
	ModelName               string  `json:"model_name,omitempty"`
	NormalizeAccents        *bool   `json:"normalize_accents,omitempty"`
	PayloadRetentionSeconds *int    `json:"payload_retention_seconds,omitempty"`
	Policy                  *string `json:"policy,omitempty"`
	// Deprecated: Deprecated in the OpenAPI document.
	ShiftDates       *bool   `json:"shift_dates,omitempty"`
	SubjectRefDigest *string `json:"subject_ref_digest,omitempty"`
	// Server default when omitted: true.
	UseSafetySweep *bool `json:"use_safety_sweep,omitempty"`
	// Server default when omitted: true.
	UseSmartMerging *bool              `json:"use_smart_merging,omitempty"`
	Webhook         *JobWebhookRequest `json:"webhook,omitempty"`
}

// EvidenceRef is the EvidenceRef schema of the OpenAPI document.
//
// Value-free reference to evidence by digest (platform contract item E1). It never carries the evidence, a path, a URL or a raw value.
type EvidenceRef struct {
	// sha256 or keyed hmac-sha256 digest of the referenced content.
	Digest string `json:"digest"`
	// Controlled schema identifier of the referenced document.
	EvidenceSchema string `json:"evidence_schema,omitempty"`
	// Controlled token naming what the evidence is.
	EvidenceType string `json:"evidence_type"`
	// digest references a whole artifact; text_span a [start, end) range of Unicode scalar offsets inside one.
	Kind string `json:"kind"`
	// Journey text_span coordinates; end must be greater than start.
	Location *EvidenceRefLocation `json:"location,omitempty"`
	// Opaque id of the artifact in a local store; never a path or URL.
	Locator   string `json:"locator,omitempty"`
	MediaType string `json:"media_type,omitempty"`
	// Always 1.
	SchemaVersion int `json:"schema_version"`
}

// EvidenceRefLocation is the location property of EvidenceRef.
//
// Journey text_span coordinates; end must be greater than start.
type EvidenceRefLocation struct {
	End   int `json:"end"`
	Start int `json:"start"`
}

// FixedOptionDecisionRequest is the FixedOptionDecisionRequest schema of the OpenAPI document.
//
// Canonical bounded request for POST /v1/decisions.
//
// The OpenAPI component is the canonical decision request schema; the core
// contract performs the full validation, including question sets.
type FixedOptionDecisionRequest struct {
	// Server default when omitted: "openmed.synthetic.fixed_option.v1".
	CalibrationID string `json:"calibration_id,omitempty"`
	// Always "same_major".
	CompatibilityPolicy string `json:"compatibility_policy,omitempty"`
	// Server default when omitted: "text".
	InputFormat string `json:"input_format,omitempty"`
	InputText   string `json:"input_text"`
	// Optional question wording passed to the backend.
	Instructions *string `json:"instructions,omitempty"`
	// Ordered scalar_score levels, lowest first.
	Levels []string `json:"levels,omitempty"`
	// Input character bound; 8192 when omitted.
	MaxInputChars int                                   `json:"max_input_chars,omitempty"`
	Media         []FixedOptionDecisionRequestMediaItem `json:"media,omitempty"`
	Mode          string                                `json:"mode"`
	// Server default when omitted: "default".
	Namespace string `json:"namespace,omitempty"`
	// Optional descriptions aligned with options; null marks an option without a description.
	OptionDescriptions []*string `json:"option_descriptions,omitempty"`
	// Server default when omitted: [].
	Options []string `json:"options,omitempty"`
	// Server default when omitted: "care_review".
	Purpose    string `json:"purpose,omitempty"`
	QuestionID string `json:"question_id,omitempty"`
	// Named questions scored against the one input.
	Questions []FixedOptionDecisionRequestQuestionsItem `json:"questions,omitempty"`
	// Omitted, it resolves to the lowest version carrying every field present: 1.2.0 with media, 1.1.0 with another extension field and 1.0.0 otherwise.
	SchemaVersion string `json:"schema_version,omitempty"`
	// Server default when omitted: 5000.
	TimeoutMs int `json:"timeout_ms,omitempty"`
}

// FixedOptionDecisionRequestMediaItem is one element of the media property of FixedOptionDecisionRequest.
type FixedOptionDecisionRequestMediaItem struct {
	ByteSize  int    `json:"byte_size"`
	Data      string `json:"data"`
	MediaType string `json:"media_type"`
	Sha256    string `json:"sha256"`
}

// FixedOptionDecisionRequestQuestionsItem is one element of the questions property of FixedOptionDecisionRequest.
type FixedOptionDecisionRequestQuestionsItem struct {
	// Optional question wording passed to the backend.
	Instructions *string `json:"instructions,omitempty"`
	// Ordered scalar_score levels, lowest first.
	Levels []string `json:"levels,omitempty"`
	Mode   string   `json:"mode"`
	// Optional descriptions aligned with options; null marks an option without a description.
	OptionDescriptions []*string `json:"option_descriptions,omitempty"`
	// Server default when omitted: [].
	Options    []string `json:"options,omitempty"`
	QuestionID string   `json:"question_id"`
}

// GovernedWorkflowError is the GovernedWorkflowError schema of the OpenAPI document.
type GovernedWorkflowError struct {
	Error GovernedWorkflowErrorError `json:"error"`
}

// GovernedWorkflowErrorError is the error property of GovernedWorkflowError.
type GovernedWorkflowErrorError struct {
	Code      string `json:"code"`
	Details   any    `json:"details"`
	Message   string `json:"message"`
	RequestID string `json:"request_id,omitempty"`
}

// GovernedWorkflowMutation is the GovernedWorkflowMutation schema of the OpenAPI document.
type GovernedWorkflowMutation struct {
	ActionDigest        string `json:"action_digest"`
	ExpectedStateDigest string `json:"expected_state_digest"`
	RequestID           string `json:"request_id"`
	RunID               string `json:"run_id"`
	// Always "openmed.service.workflow_request.v1".
	SchemaVersion string `json:"schema_version"`
	WorkflowID    string `json:"workflow_id"`
}

// GovernedWorkflowReference is the GovernedWorkflowReference schema of the OpenAPI document.
type GovernedWorkflowReference struct {
	ActionDigest        string  `json:"action_digest"`
	ExpectedStateDigest *string `json:"expected_state_digest"`
	RequestID           *string `json:"request_id"`
	RunID               string  `json:"run_id"`
	// Always "openmed.service.workflow_request.v1".
	SchemaVersion string `json:"schema_version"`
	WorkflowID    string `json:"workflow_id"`
}

// GovernedWorkflowReview is the GovernedWorkflowReview schema of the OpenAPI document.
type GovernedWorkflowReview struct {
	ActionDigest        string                        `json:"action_digest"`
	ExpectedStateDigest string                        `json:"expected_state_digest"`
	Receipt             GovernedWorkflowReviewReceipt `json:"receipt"`
	RequestID           string                        `json:"request_id"`
	RunID               string                        `json:"run_id"`
	// Always "openmed.service.workflow_request.v1".
	SchemaVersion string `json:"schema_version"`
	WorkflowID    string `json:"workflow_id"`
}

// GovernedWorkflowReviewReceipt is the receipt property of GovernedWorkflowReview.
type GovernedWorkflowReviewReceipt struct {
	ActionDigest string `json:"action_digest"`
	// Always "approved".
	Code string `json:"code"`
	// Always "openmed.agent.approval_receipt.v2".
	SchemaVersion string `json:"schema_version"`
	TokenDigest   string `json:"token_digest"`
}

// GovernedWorkflowView is the GovernedWorkflowView schema of the OpenAPI document.
type GovernedWorkflowView struct {
	ActionDigest          string  `json:"action_digest"`
	CancellationRequested bool    `json:"cancellation_requested"`
	CommittedEffectCount  int     `json:"committed_effect_count"`
	Effects               []any   `json:"effects"`
	Outcome               any     `json:"outcome"`
	Phase                 string  `json:"phase"`
	PreviewDigest         string  `json:"preview_digest"`
	ProposedEffectCount   int     `json:"proposed_effect_count"`
	ReceiptDigest         *string `json:"receipt_digest"`
	RunID                 string  `json:"run_id"`
	// Always "openmed.service.workflow_response.v1".
	SchemaVersion string `json:"schema_version"`
	StateDigest   string `json:"state_digest"`
	WorkflowID    string `json:"workflow_id"`
}

// GroundCandidateResponse is the GroundCandidateResponse schema of the OpenAPI document.
//
// One coded terminology candidate in a grounding response.
type GroundCandidateResponse struct {
	Code           string  `json:"code"`
	Confidence     float64 `json:"confidence"`
	Display        string  `json:"display"`
	MatchKind      *string `json:"match_kind,omitempty"`
	MatchedAlias   *string `json:"matched_alias,omitempty"`
	Score          float64 `json:"score"`
	Source         string  `json:"source"`
	SourceLanguage string  `json:"source_language"`
	System         string  `json:"system"`
	SystemURI      *string `json:"system_uri,omitempty"`
	VocabVersion   *string `json:"vocab_version,omitempty"`
}

// GroundRequest is the GroundRequest schema of the OpenAPI document.
//
// Request schema for the offline terminology grounding route.
type GroundRequest struct {
	Entities []JSONObject `json:"entities,omitempty"`
	// Server default when omitted: true.
	Offline *bool `json:"offline,omitempty"`
	// Server default when omitted: "en".
	SourceLanguage string   `json:"source_language,omitempty"`
	Systems        []string `json:"systems,omitempty"`
	Text           *string  `json:"text,omitempty"`
	// Server default when omitted: 5.
	TopK int `json:"top_k,omitempty"`
}

// GroundResponse is the GroundResponse schema of the OpenAPI document.
//
// Response schema mirroring the grounding facade's span result shape.
type GroundResponse struct {
	Offline bool                   `json:"offline"`
	Results []GroundedSpanResponse `json:"results"`
	// Always "openmed.grounding.v1".
	SchemaVersion string                `json:"schema_version"`
	Snapshots     map[string]JSONObject `json:"snapshots"`
	Systems       []string              `json:"systems"`
}

// GroundedSpanResponse is the GroundedSpanResponse schema of the OpenAPI document.
//
// One grounded source span with provenance and ranked candidates.
type GroundedSpanResponse struct {
	Abstained          bool                      `json:"abstained"`
	Alternatives       []GroundCandidateResponse `json:"alternatives"`
	Assertion          JSONObject                `json:"assertion,omitempty"`
	CalibratedScore    *float64                  `json:"calibrated_score,omitempty"`
	Candidates         []GroundCandidateResponse `json:"candidates"`
	CanonicalLabel     *string                   `json:"canonical_label,omitempty"`
	Code               *string                   `json:"code,omitempty"`
	Codes              map[string]string         `json:"codes"`
	Confidence         float64                   `json:"confidence"`
	Cui                *string                   `json:"cui,omitempty"`
	Display            *string                   `json:"display,omitempty"`
	End                int                       `json:"end"`
	Metadata           JSONObject                `json:"metadata"`
	Provenance         JSONObject                `json:"provenance"`
	RankedAlternatives []GroundCandidateResponse `json:"ranked_alternatives"`
	Score              float64                   `json:"score"`
	Section            *string                   `json:"section,omitempty"`
	SectionContext     *string                   `json:"section_context,omitempty"`
	SnapshotProvenance map[string]JSONObject     `json:"snapshot_provenance"`
	SourceLanguage     string                    `json:"source_language"`
	Start              int                       `json:"start"`
	System             *string                   `json:"system,omitempty"`
	SystemURI          *string                   `json:"system_uri,omitempty"`
	Text               string                    `json:"text"`
}

// HTTPValidationError is the HTTPValidationError schema of the OpenAPI document.
type HTTPValidationError struct {
	Detail []ValidationError `json:"detail,omitempty"`
}

// JobWebhookRequest is the JobWebhookRequest schema of the OpenAPI document.
//
// Webhook callback configuration for async jobs.
type JobWebhookRequest struct {
	// Server default when omitted: 0.5.
	BackoffSeconds *float64 `json:"backoff_seconds,omitempty"`
	// Server default when omitted: 3.
	MaxAttempts int    `json:"max_attempts,omitempty"`
	Secret      string `json:"secret"`
	URL         string `json:"url"`
}

// JourneyPageInfoResponse is the JourneyPageInfoResponse schema of the OpenAPI document.
//
// Cursor metadata for one bounded Journey resource page.
type JourneyPageInfoResponse struct {
	EndCursor      *string `json:"end_cursor"`
	HasNextPage    bool    `json:"has_next_page"`
	PageSize       int     `json:"page_size"`
	SnapshotDigest string  `json:"snapshot_digest"`
}

// JourneyPolicyResponse is the JourneyPolicyResponse schema of the OpenAPI document.
//
// Complete access context and response-policy decision.
type JourneyPolicyResponse struct {
	AllowedFields []string `json:"allowed_fields"`
	Attributes    []string `json:"attributes"`
	Code          *string  `json:"code"`
	ConsentState  string   `json:"consent_state"`
	DecisionID    string   `json:"decision_id"`
	ExportPolicy  string   `json:"export_policy"`
	Namespace     string   `json:"namespace"`
	// Always "1.0.0".
	PolicyVersion string `json:"policy_version"`
	Purpose       string `json:"purpose"`
	RequestDigest string `json:"request_digest"`
	Role          string `json:"role"`
	State         string `json:"state"`
}

// JourneyResourceKind is the JourneyResourceKind schema of the OpenAPI document.
//
// Versioned Journey resource families exposed by public read surfaces.
type JourneyResourceKind string

// Values of JourneyResourceKind.
const (
	JourneyResourceKindArtifact        JourneyResourceKind = "artifact"
	JourneyResourceKindJob             JourneyResourceKind = "job"
	JourneyResourceKindFact            JourneyResourceKind = "fact"
	JourneyResourceKindConflict        JourneyResourceKind = "conflict"
	JourneyResourceKindJourney         JourneyResourceKind = "journey"
	JourneyResourceKindCohort          JourneyResourceKind = "cohort"
	JourneyResourceKindDataset         JourneyResourceKind = "dataset"
	JourneyResourceKindRegistry        JourneyResourceKind = "registry"
	JourneyResourceKindMeasure         JourneyResourceKind = "measure"
	JourneyResourceKindTrialReview     JourneyResourceKind = "trial_review"
	JourneyResourceKindEvidence        JourneyResourceKind = "evidence"
	JourneyResourceKindCurrentFact     JourneyResourceKind = "current_fact"
	JourneyResourceKindJourneyEvent    JourneyResourceKind = "journey_event"
	JourneyResourceKindMapping         JourneyResourceKind = "mapping"
	JourneyResourceKindCohortRun       JourneyResourceKind = "cohort_run"
	JourneyResourceKindDatasetManifest JourneyResourceKind = "dataset_manifest"
)

// JourneyResourcePageResponse is the JourneyResourcePageResponse schema of the OpenAPI document.
//
// Typed response shared by versioned Journey list endpoints.
type JourneyResourcePageResponse struct {
	Code *string `json:"code"`
	// Always "same_major".
	CompatibilityPolicy string                    `json:"compatibility_policy"`
	PageInfo            JourneyPageInfoResponse   `json:"page_info"`
	Policy              JourneyPolicyResponse     `json:"policy"`
	Resources           []JourneyResourceResponse `json:"resources"`
	// Always "1.0.0".
	SchemaVersion string `json:"schema_version"`
	State         string `json:"state"`
}

// JourneyResourceResponse is the JourneyResourceResponse schema of the OpenAPI document.
//
// One versioned, field-filtered Journey resource.
type JourneyResourceResponse struct {
	// Always "same_major".
	CompatibilityPolicy string     `json:"compatibility_policy"`
	Data                JSONObject `json:"data"`
	Extensions          JSONObject `json:"extensions"`
	Namespace           string     `json:"namespace"`
	ResourceID          string     `json:"resource_id"`
	ResourceType        string     `json:"resource_type"`
	Revision            int        `json:"revision"`
	// Always "1.0.0".
	SchemaVersion string `json:"schema_version"`
	State         string `json:"state"`
	Version       int    `json:"version"`
}

// ModelUnloadRequest is the ModelUnloadRequest schema of the OpenAPI document.
//
// Request schema for /models/unload.
type ModelUnloadRequest struct {
	// Server default when omitted: false.
	All       bool    `json:"all,omitempty"`
	ModelName *string `json:"model_name,omitempty"`
}

// OMOPLoadRequest is the OmopLoadRequest schema of the OpenAPI document.
//
// Request schema for /omop/load.
type OMOPLoadRequest struct {
	CompletenessFloor *float64 `json:"completeness_floor,omitempty"`
	RecordsJSONL      string   `json:"records_jsonl"`
	RequiredFields    []string `json:"required_fields,omitempty"`
	// Server default when omitted: false.
	ValidateConstraints bool    `json:"validate_constraints,omitempty"`
	VocabularyVersion   *string `json:"vocabulary_version,omitempty"`
}

// OpenAIDecisionsRequest is the OpenAIDecisionsRequest schema of the OpenAPI document.
//
// Text-only OpenAI-compatible Decisions body for POST /v1/decisions.
//
// The OpenAPI component is the canonical OpenAI-compatible request schema.
// The converter performs the full validation of each question; the service
// applies the default policy fields and input bound.
type OpenAIDecisionsRequest struct {
	// Text input; messages and media are refused.
	Input string `json:"input"`
	// Must name the model the service decides with.
	Model     string `json:"model"`
	Questions []any  `json:"questions"`
}

// OpenMedSpan is the OpenMedSpan schema of the OpenAPI document.
type OpenMedSpan struct {
	Action         string  `json:"action"`
	CanonicalLabel string  `json:"canonical_label"`
	Detector       *string `json:"detector"`
	DocID          string  `json:"doc_id"`
	End            int     `json:"end"`
	EntityType     string  `json:"entity_type"`
	// Source locators of the span: EvidenceRef objects (evidence_ref.schema.json), such as a text_span locator over [start, end) whose digest is the span text_hash. Locators carry offsets and digests, never text. How a detector found the span belongs in metadata.detection.
	Evidence []EvidenceRef `json:"evidence"`
	// Detector and pipeline details. The detection member records how a detector found the span, for example rule, patterns_version, custom_recognizer, structure_valid, validator, sources or threshold.
	Metadata       JSONObject `json:"metadata"`
	PolicyLabel    string     `json:"policy_label"`
	RegulatoryTags []string   `json:"regulatory_tags"`
	Replacement    *string    `json:"replacement"`
	ReversibleID   *string    `json:"reversible_id"`
	// Always 2.
	SchemaVersion int      `json:"schema_version"`
	Score         *float64 `json:"score"`
	Section       *string  `json:"section"`
	Start         int      `json:"start"`
	TextHash      string   `json:"text_hash"`
}

// PIIDeidentifyRequest is the PIIDeidentifyRequest schema of the OpenAPI document.
//
// Request schema for /pii/deidentify.
type PIIDeidentifyRequest struct {
	// Server default when omitted: 0.7.
	ConfidenceThreshold *float64 `json:"confidence_threshold,omitempty"`
	DateShiftDays       *int     `json:"date_shift_days,omitempty"`
	KeepAlive           any      `json:"keep_alive,omitempty"`
	// Server default when omitted: false.
	KeepMapping bool `json:"keep_mapping,omitempty"`
	// Server default when omitted: false.
	KeepYear bool `json:"keep_year,omitempty"`
	// Server default when omitted: "en".
	Lang PIILanguage `json:"lang,omitempty"`
	// Server default when omitted: "mask".
	Method DeidentificationMethod `json:"method,omitempty"`
	// Server default when omitted: "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1".
	ModelName        string  `json:"model_name,omitempty"`
	NormalizeAccents *bool   `json:"normalize_accents,omitempty"`
	Policy           *string `json:"policy,omitempty"`
	// Deprecated: Deprecated in the OpenAPI document.
	ShiftDates *bool  `json:"shift_dates,omitempty"`
	Text       string `json:"text"`
	// Server default when omitted: true.
	UseSafetySweep *bool `json:"use_safety_sweep,omitempty"`
	// Server default when omitted: true.
	UseSmartMerging *bool `json:"use_smart_merging,omitempty"`
}

// PIIDeidentifyStreamRequest is the PIIDeidentifyStreamRequest schema of the OpenAPI document.
//
// Request schema for /pii/deidentify/stream.
type PIIDeidentifyStreamRequest struct {
	// Server default when omitted: 1024.
	ChunkSize int `json:"chunk_size,omitempty"`
	// Server default when omitted: 0.7.
	ConfidenceThreshold *float64 `json:"confidence_threshold,omitempty"`
	DateShiftDays       *int     `json:"date_shift_days,omitempty"`
	KeepAlive           any      `json:"keep_alive,omitempty"`
	// Server default when omitted: false.
	KeepMapping bool `json:"keep_mapping,omitempty"`
	// Server default when omitted: false.
	KeepYear bool `json:"keep_year,omitempty"`
	// Server default when omitted: "en".
	Lang PIILanguage `json:"lang,omitempty"`
	// Server default when omitted: "mask".
	Method DeidentificationMethod `json:"method,omitempty"`
	// Server default when omitted: "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1".
	ModelName        string  `json:"model_name,omitempty"`
	NormalizeAccents *bool   `json:"normalize_accents,omitempty"`
	Policy           *string `json:"policy,omitempty"`
	// Deprecated: Deprecated in the OpenAPI document.
	ShiftDates *bool  `json:"shift_dates,omitempty"`
	Text       string `json:"text"`
	// Server default when omitted: true.
	UseSafetySweep *bool `json:"use_safety_sweep,omitempty"`
	// Server default when omitted: true.
	UseSmartMerging *bool `json:"use_smart_merging,omitempty"`
}

// PIIExtractRequest is the PIIExtractRequest schema of the OpenAPI document.
//
// Request schema for /pii/extract.
type PIIExtractRequest struct {
	// Server default when omitted: 0.5.
	ConfidenceThreshold *float64 `json:"confidence_threshold,omitempty"`
	KeepAlive           any      `json:"keep_alive,omitempty"`
	// Server default when omitted: "en".
	Lang PIILanguage `json:"lang,omitempty"`
	// Server default when omitted: "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1".
	ModelName        string `json:"model_name,omitempty"`
	NormalizeAccents *bool  `json:"normalize_accents,omitempty"`
	Text             string `json:"text"`
	// Server default when omitted: true.
	UseSmartMerging *bool `json:"use_smart_merging,omitempty"`
}

// PIIExtractStreamRequest is the PIIExtractStreamRequest schema of the OpenAPI document.
//
// Request schema for /pii/extract/stream.
type PIIExtractStreamRequest struct {
	// Server default when omitted: 1024.
	ChunkSize int `json:"chunk_size,omitempty"`
	// Server default when omitted: 0.5.
	ConfidenceThreshold *float64 `json:"confidence_threshold,omitempty"`
	// Server default when omitted: true.
	IncludeText *bool `json:"include_text,omitempty"`
	KeepAlive   any   `json:"keep_alive,omitempty"`
	// Server default when omitted: "en".
	Lang PIILanguage `json:"lang,omitempty"`
	// Server default when omitted: 512.
	MaxEntityChars int `json:"max_entity_chars,omitempty"`
	// Server default when omitted: "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1".
	ModelName        string `json:"model_name,omitempty"`
	NormalizeAccents *bool  `json:"normalize_accents,omitempty"`
	Text             string `json:"text"`
	// Server default when omitted: 128.
	TokenizerContextChars *int `json:"tokenizer_context_chars,omitempty"`
	// Server default when omitted: true.
	UseSmartMerging *bool `json:"use_smart_merging,omitempty"`
	// Server default when omitted: 4096.
	WindowChars int `json:"window_chars,omitempty"`
}

// PrivacyGatewayRequest is the PrivacyGatewayRequest schema of the OpenAPI document.
//
// Request schema for /privacy-gateway/complete.
type PrivacyGatewayRequest struct {
	// Server default when omitted: 0.85.
	ConfidenceThreshold *float64 `json:"confidence_threshold,omitempty"`
	// Server default when omitted: 0.0.
	DetectorConfidenceFloor    float64  `json:"detector_confidence_floor,omitempty"`
	DisallowedEntityCategories []string `json:"disallowed_entity_categories,omitempty"`
	KeepAlive                  any      `json:"keep_alive,omitempty"`
	// Server default when omitted: "en".
	Lang PIILanguage `json:"lang,omitempty"`
	// Server default when omitted: "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1".
	ModelName        string `json:"model_name,omitempty"`
	NormalizeAccents *bool  `json:"normalize_accents,omitempty"`
	// Server default when omitted: "strict".
	Policy string `json:"policy,omitempty"`
	Text   string `json:"text"`
	// Server default when omitted: true.
	UseSmartMerging *bool `json:"use_smart_merging,omitempty"`
}

// ProfileRequest is the ProfileRequest schema of the OpenAPI document.
//
// Request schema for the PHI-free quality profile route.
type ProfileRequest struct {
	AthenaIndex JSONObject `json:"athena_index,omitempty"`
	// Server default when omitted: 0.0.
	CompletenessFloor float64  `json:"completeness_floor,omitempty"`
	RecordsJSONL      string   `json:"records_jsonl"`
	RequiredFields    []string `json:"required_fields,omitempty"`
}

// SMARTBackendIngestionRequest is the SMARTBackendIngestionRequest schema of the OpenAPI document.
//
// Request schema for starting SMART backend-services ingestion.
type SMARTBackendIngestionRequest struct {
	CheckpointPath *string `json:"checkpoint_path,omitempty"`
	ClientID       string  `json:"client_id"`
	// Server default when omitted: 0.7.
	ConfidenceThreshold *float64 `json:"confidence_threshold,omitempty"`
	// Server default when omitted: "$export".
	ExportPath  string  `json:"export_path,omitempty"`
	FHIRBaseURL string  `json:"fhir_base_url"`
	KeepAlive   any     `json:"keep_alive,omitempty"`
	KeyID       *string `json:"key_id,omitempty"`
	// Server default when omitted: "en".
	Lang PIILanguage `json:"lang,omitempty"`
	// Server default when omitted: 2.
	MaxInflightDownloads int `json:"max_inflight_downloads,omitempty"`
	// Server default when omitted: "replace".
	Method DeidentificationMethod `json:"method,omitempty"`
	// Server default when omitted: "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1".
	ModelName        string `json:"model_name,omitempty"`
	NormalizeAccents *bool  `json:"normalize_accents,omitempty"`
	OutputDir        string `json:"output_dir"`
	// Server default when omitted: "hipaa_safe_harbor".
	Policy *string `json:"policy,omitempty"`
	// Server default when omitted: 1.0.
	PollIntervalSeconds float64 `json:"poll_interval_seconds,omitempty"`
	PrivateKeyPEM       string  `json:"private_key_pem"`
	// Server default when omitted: 30.0.
	RequestTimeoutSeconds float64 `json:"request_timeout_seconds,omitempty"`
	// Server default when omitted: "system/*.read".
	Scope    string `json:"scope,omitempty"`
	TokenURL string `json:"token_url"`
	// Server default when omitted: true.
	UseSafetySweep *bool `json:"use_safety_sweep,omitempty"`
	// Server default when omitted: true.
	UseSmartMerging *bool `json:"use_smart_merging,omitempty"`
}

// SystemOneRequest is the SystemOneRequest schema of the OpenAPI document.
//
// Text or structured state and named questions for protected local decisions.
type SystemOneRequest struct {
	Questions map[string]JSONObject `json:"questions"`
	State     any                   `json:"state"`
}

// ValidationError is the ValidationError schema of the OpenAPI document.
type ValidationError struct {
	Ctx   JSONObject `json:"ctx,omitempty"`
	Input any        `json:"input,omitempty"`
	Loc   []any      `json:"loc"`
	Msg   string     `json:"msg"`
	Type  string     `json:"type"`
}

// AnalyzeResponse is the response body of POST /analyze.
type AnalyzeResponse = JSONObject

// CohortResolveResponse is the response body of POST /cohort/resolve.
type CohortResolveResponse = JSONObject

// StartSmartBackendIngestionParams holds the query and header parameters of POST /fhir/smart-backend/ingestions.
type StartSmartBackendIngestionParams struct {
	// IdempotencyKey is sent as the Idempotency-Key header when set.
	//
	// Optional client key that makes retries of this start return the original job instead of starting another one. Scoped to the authenticated principal; reusing it with a different request body returns 409 idempotency_key_conflict.
	IdempotencyKey string
}

// StartSmartBackendIngestionResponse is the response body of POST /fhir/smart-backend/ingestions.
type StartSmartBackendIngestionResponse = JSONObject

// SmartBackendIngestionStatusResponse is the response body of GET /fhir/smart-backend/ingestions/{job_id}.
type SmartBackendIngestionStatusResponse = JSONObject

// SmartBackendIngestionSummaryResponse is the response body of GET /fhir/smart-backend/ingestions/{job_id}/summary.
type SmartBackendIngestionSummaryResponse = JSONObject

// HealthResponse is the response body of GET /health.
type HealthResponse = map[string]string

// CreateJobParams holds the query and header parameters of POST /jobs.
type CreateJobParams struct {
	// IdempotencyKey is sent as the Idempotency-Key header when set.
	//
	// Optional client key that makes retries of this start return the original job instead of starting another one. Scoped to the authenticated principal; reusing it with a different request body returns 409 idempotency_key_conflict.
	IdempotencyKey string
}

// CreateJobResponse is the response body of POST /jobs.
type CreateJobResponse = JSONObject

// GetJobResponse is the response body of GET /jobs/{job_id}.
type GetJobResponse = JSONObject

// LivezResponse is the response body of GET /livez.
type LivezResponse = map[string]string

// LoadedModelsResponse is the response body of GET /models/loaded.
type LoadedModelsResponse = JSONObject

// UnloadModelsResponse is the response body of POST /models/unload.
type UnloadModelsResponse = JSONObject

// OMOPLoadResponse is the response body of POST /omop/load.
type OMOPLoadResponse = JSONObject

// PIIDeidentifyParams holds the query and header parameters of POST /pii/deidentify.
type PIIDeidentifyParams struct {
	// IncludeReceipt is sent as the include_receipt query parameter when set.
	//
	// Accepted for 4.3 clients and ignored: every de-identification response carries a `receipt` member.
	IncludeReceipt *bool
}

// PIIDeidentifyResponse is the response body of POST /pii/deidentify.
//
// De-identification result with its value-free policy receipt in `receipt`.
type PIIDeidentifyResponse struct {
	// Policy receipt (platform contract item P1) for this de-identification: policy, method, model, detectors and span counts by canonical label, never text. Signed with HMAC-SHA256 when the service has a receipt signing key; otherwise `signature` is null.
	Receipt PIIDeidentifyResponseReceipt `json:"receipt"`
	// Extra holds the properties the schema does not declare.
	Extra map[string]any `json:"-"`
}

// MarshalJSON encodes the declared fields and Extra.
func (v PIIDeidentifyResponse) MarshalJSON() ([]byte, error) {
	type declared PIIDeidentifyResponse
	return marshalWithExtra(declared(v), v.Extra)
}

// UnmarshalJSON decodes the declared fields and keeps the rest in Extra.
func (v *PIIDeidentifyResponse) UnmarshalJSON(data []byte) error {
	type declared PIIDeidentifyResponse
	extra, err := unmarshalWithExtra(data, (*declared)(v), []string{"receipt"})
	if err != nil {
		return err
	}
	v.Extra = extra
	return nil
}

// PIIDeidentifyResponseReceipt is the receipt property of PIIDeidentifyResponse.
//
// Policy receipt (platform contract item P1) for this de-identification: policy, method, model, detectors and span counts by canonical label, never text. Signed with HMAC-SHA256 when the service has a receipt signing key; otherwise `signature` is null.
type PIIDeidentifyResponseReceipt struct {
	CountBands map[string]string `json:"count_bands"`
	Counts     map[string]int    `json:"counts"`
	Decision   string            `json:"decision"`
	Digests    map[string]string `json:"digests"`
	// Evidence references in canonical order.
	Evidence []PIIDeidentifyResponseReceiptEvidenceItem `json:"evidence"`
	Flags    map[string]bool                            `json:"flags"`
	IssuedAt *string                                    `json:"issued_at"`
	Labels   map[string]string                          `json:"labels"`
	Policy   *PIIDeidentifyResponseReceiptPolicy        `json:"policy"`
	// Sorted, unique controlled reason codes.
	ReasonCodes []string `json:"reason_codes"`
	// Dotted controlled name of what the receipt attests.
	ReceiptType string `json:"receipt_type"`
	// Always 1.
	SchemaVersion int                                    `json:"schema_version"`
	Signature     *PIIDeidentifyResponseReceiptSignature `json:"signature"`
	SourceSchema  *string                                `json:"source_schema"`
}

// PIIDeidentifyResponseReceiptEvidenceItem is one element of the evidence property of PIIDeidentifyResponseReceipt.
type PIIDeidentifyResponseReceiptEvidenceItem struct {
	// sha256 or keyed hmac-sha256 digest of the referenced content.
	Digest string `json:"digest"`
	// Controlled schema identifier of the referenced document.
	EvidenceSchema string `json:"evidence_schema,omitempty"`
	// Controlled token naming what the evidence is.
	EvidenceType string `json:"evidence_type"`
	// digest references a whole artifact; text_span a [start, end) range of Unicode scalar offsets inside one.
	Kind string `json:"kind"`
	// Journey text_span coordinates; end must be greater than start.
	Location *PIIDeidentifyResponseReceiptEvidenceItemLocation `json:"location,omitempty"`
	// Opaque id of the artifact in a local store; never a path or URL.
	Locator   string `json:"locator,omitempty"`
	MediaType string `json:"media_type,omitempty"`
	// Always 1.
	SchemaVersion int `json:"schema_version"`
}

// PIIDeidentifyResponseReceiptEvidenceItemLocation is the location property of PIIDeidentifyResponseReceiptEvidenceItem.
//
// Journey text_span coordinates; end must be greater than start.
type PIIDeidentifyResponseReceiptEvidenceItemLocation struct {
	End   int `json:"end"`
	Start int `json:"start"`
}

// PIIDeidentifyResponseReceiptPolicy is the policy property of PIIDeidentifyResponseReceipt.
type PIIDeidentifyResponseReceiptPolicy struct {
	Digest   *string `json:"digest"`
	PolicyID string  `json:"policy_id"`
	Version  *string `json:"version"`
}

// PIIDeidentifyResponseReceiptSignature is the signature property of PIIDeidentifyResponseReceipt.
type PIIDeidentifyResponseReceiptSignature struct {
	// Always "HMAC-SHA256".
	Algorithm string `json:"algorithm"`
	KeyID     string `json:"key_id"`
	Value     string `json:"value"`
}

// PIIExtractResponse is the response body of POST /pii/extract.
type PIIExtractResponse = JSONObject

// PrivacyGatewayCompleteResponse is the response body of POST /privacy-gateway/complete.
//
// Privacy-gateway round trip. Only `redacted_prompt` left the process; `reidentified_text` restores the request's values in the model response.
type PrivacyGatewayCompleteResponse struct {
	EntityCounts      map[string]int `json:"entity_counts"`
	ExternalResponse  string         `json:"external_response"`
	PlaceholderHashes []string       `json:"placeholder_hashes"`
	// Policy receipt (platform contract item P1) of the forwarded request. Signed with HMAC-SHA256 when the service has a receipt signing key; otherwise `signature` is null.
	Receipt          PrivacyGatewayCompleteResponseReceipt `json:"receipt"`
	RedactedPrompt   string                                `json:"redacted_prompt"`
	ReidentifiedText string                                `json:"reidentified_text"`
	RequestID        string                                `json:"request_id"`
}

// PrivacyGatewayCompleteResponseReceipt is the receipt property of PrivacyGatewayCompleteResponse.
//
// Policy receipt (platform contract item P1) of the forwarded request. Signed with HMAC-SHA256 when the service has a receipt signing key; otherwise `signature` is null.
type PrivacyGatewayCompleteResponseReceipt struct {
	CountBands map[string]string `json:"count_bands"`
	Counts     map[string]int    `json:"counts"`
	Decision   string            `json:"decision"`
	Digests    map[string]string `json:"digests"`
	// Evidence references in canonical order.
	Evidence []PrivacyGatewayCompleteResponseReceiptEvidenceItem `json:"evidence"`
	Flags    map[string]bool                                     `json:"flags"`
	IssuedAt *string                                             `json:"issued_at"`
	Labels   map[string]string                                   `json:"labels"`
	Policy   *PrivacyGatewayCompleteResponseReceiptPolicy        `json:"policy"`
	// Sorted, unique controlled reason codes.
	ReasonCodes []string `json:"reason_codes"`
	// Dotted controlled name of what the receipt attests.
	ReceiptType string `json:"receipt_type"`
	// Always 1.
	SchemaVersion int                                             `json:"schema_version"`
	Signature     *PrivacyGatewayCompleteResponseReceiptSignature `json:"signature"`
	SourceSchema  *string                                         `json:"source_schema"`
}

// PrivacyGatewayCompleteResponseReceiptEvidenceItem is one element of the evidence property of PrivacyGatewayCompleteResponseReceipt.
type PrivacyGatewayCompleteResponseReceiptEvidenceItem struct {
	// sha256 or keyed hmac-sha256 digest of the referenced content.
	Digest string `json:"digest"`
	// Controlled schema identifier of the referenced document.
	EvidenceSchema string `json:"evidence_schema,omitempty"`
	// Controlled token naming what the evidence is.
	EvidenceType string `json:"evidence_type"`
	// digest references a whole artifact; text_span a [start, end) range of Unicode scalar offsets inside one.
	Kind string `json:"kind"`
	// Journey text_span coordinates; end must be greater than start.
	Location *PrivacyGatewayCompleteResponseReceiptEvidenceItemLocation `json:"location,omitempty"`
	// Opaque id of the artifact in a local store; never a path or URL.
	Locator   string `json:"locator,omitempty"`
	MediaType string `json:"media_type,omitempty"`
	// Always 1.
	SchemaVersion int `json:"schema_version"`
}

// PrivacyGatewayCompleteResponseReceiptEvidenceItemLocation is the location property of PrivacyGatewayCompleteResponseReceiptEvidenceItem.
//
// Journey text_span coordinates; end must be greater than start.
type PrivacyGatewayCompleteResponseReceiptEvidenceItemLocation struct {
	End   int `json:"end"`
	Start int `json:"start"`
}

// PrivacyGatewayCompleteResponseReceiptPolicy is the policy property of PrivacyGatewayCompleteResponseReceipt.
type PrivacyGatewayCompleteResponseReceiptPolicy struct {
	Digest   *string `json:"digest"`
	PolicyID string  `json:"policy_id"`
	Version  *string `json:"version"`
}

// PrivacyGatewayCompleteResponseReceiptSignature is the signature property of PrivacyGatewayCompleteResponseReceipt.
type PrivacyGatewayCompleteResponseReceiptSignature struct {
	// Always "HMAC-SHA256".
	Algorithm string `json:"algorithm"`
	KeyID     string `json:"key_id"`
	Value     string `json:"value"`
}

// ProfileResponse is the response body of POST /profile.
type ProfileResponse = JSONObject

// ReadyzResponse is the response body of GET /readyz.
type ReadyzResponse = any

// CapabilitiesResponse is the response body of GET /v1/capabilities.
//
// Value-free description of what one OpenMed runtime supports: installed optional backends and transport surfaces, served public model ids, canonical record schema versions and bundled policy profiles, sealed by a digest of its canonical JSON form. It never carries hostnames, filesystem paths, cache locations, environment values or credentials.
type CapabilitiesResponse struct {
	// Every registered optional backend, sorted by name, with whether all of its modules are importable.
	Backends []CapabilitiesResponseBackendsItem `json:"backends"`
	// Enabled clinical capabilities and declarations from the bundled intended-use registry.
	Capabilities []CapabilitiesResponseCapabilitiesItem `json:"capabilities,omitempty"`
	// sha256 of the canonical JSON form (sorted keys, compact separators, ASCII escapes) of every other field.
	Digest string `json:"digest"`
	// Sorted canonical names of the bundled de-identification policy profiles.
	PolicyProfiles []string `json:"policy_profiles"`
	// Always "openmed.capabilities".
	Schema string `json:"schema"`
	// Always 1.
	SchemaVersion int `json:"schema_version"`
	// Version of every canonical record schema, sorted by name.
	SchemaVersions []CapabilitiesResponseSchemaVersionsItem `json:"schema_versions"`
	// Sorted public model ids the reporting runtime serves; empty for the Python API and the CLI. Local paths are never listed.
	ServedModels []string `json:"served_models"`
	// Every OpenMed surface, sorted by name, with whether the packages it needs are installed.
	Surfaces []CapabilitiesResponseSurfacesItem `json:"surfaces"`
}

// CapabilitiesResponseBackendsItem is one element of the backends property of CapabilitiesResponse.
type CapabilitiesResponseBackendsItem struct {
	Available bool   `json:"available"`
	Extra     string `json:"extra"`
	Name      string `json:"name"`
}

// CapabilitiesResponseCapabilitiesItem is one element of the capabilities property of CapabilitiesResponse.
type CapabilitiesResponseCapabilitiesItem struct {
	Code              string   `json:"code"`
	ExcludedUses      []string `json:"excluded_uses"`
	IntendedUseDigest string   `json:"intended_use_digest"`
	Obligations       []string `json:"obligations"`
	RegulatoryTier    string   `json:"regulatory_tier"`
}

// CapabilitiesResponseSchemaVersionsItem is one element of the schema_versions property of CapabilitiesResponse.
type CapabilitiesResponseSchemaVersionsItem struct {
	Name    string `json:"name"`
	Version int    `json:"version"`
}

// CapabilitiesResponseSurfacesItem is one element of the surfaces property of CapabilitiesResponse.
type CapabilitiesResponseSurfacesItem struct {
	Available bool   `json:"available"`
	Name      string `json:"name"`
}

// FixedOptionDecisionBody is the request body of POST /v1/decisions: one of FixedOptionDecisionRequest, OpenAIDecisionsRequest.
type FixedOptionDecisionBody interface {
	isFixedOptionDecisionBody()
}

func (FixedOptionDecisionRequest) isFixedOptionDecisionBody() {}

func (OpenAIDecisionsRequest) isFixedOptionDecisionBody() {}

// FixedOptionDecisionResponse is the response body of POST /v1/decisions: one of OpenMedFixedOptionDecisionResult, OpenAICompatibleDecisionsResponse, in the shape of the request that was sent. Decode it with the As method for that shape.
type FixedOptionDecisionResponse struct {
	raw json.RawMessage
}

// MarshalJSON returns the response body unchanged.
func (v FixedOptionDecisionResponse) MarshalJSON() ([]byte, error) {
	return marshalRaw(v.raw)
}

// UnmarshalJSON keeps a copy of the response body.
func (v *FixedOptionDecisionResponse) UnmarshalJSON(data []byte) error {
	v.raw = cloneRaw(data)
	return nil
}

// Raw returns a copy of the response body.
func (v FixedOptionDecisionResponse) Raw() json.RawMessage {
	return cloneRaw(v.raw)
}

// AsOpenMedFixedOptionDecisionResult decodes the response as OpenMedFixedOptionDecisionResult.
func (v FixedOptionDecisionResponse) AsOpenMedFixedOptionDecisionResult() (*OpenMedFixedOptionDecisionResult, error) {
	var out OpenMedFixedOptionDecisionResult
	if err := decodeVariant(v.raw, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// AsOpenAICompatibleDecisionsResponse decodes the response as OpenAICompatibleDecisionsResponse.
func (v FixedOptionDecisionResponse) AsOpenAICompatibleDecisionsResponse() (*OpenAICompatibleDecisionsResponse, error) {
	var out OpenAICompatibleDecisionsResponse
	if err := decodeVariant(v.raw, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// OpenMedFixedOptionDecisionResult is one shape of the response body of POST /v1/decisions.
type OpenMedFixedOptionDecisionResult struct {
	Access OpenMedFixedOptionDecisionResultAccess `json:"access"`
	// Always "Decision scores are assistive review evidence, not a diagnosis, treatment recommendation, enrollment decision, or autonomous clinical action.".
	Advisory string `json:"advisory"`
	// Always false.
	AutonomousAction bool                                        `json:"autonomous_action"`
	Backend          OpenMedFixedOptionDecisionResultBackend     `json:"backend"`
	Calibration      OpenMedFixedOptionDecisionResultCalibration `json:"calibration"`
	Choice           *string                                     `json:"choice"`
	Choices          []string                                    `json:"choices"`
	Code             *string                                     `json:"code"`
	// Always "same_major".
	CompatibilityPolicy string                                             `json:"compatibility_policy"`
	Confidence          *float64                                           `json:"confidence"`
	ExpectedLevel       *float64                                           `json:"expected_level"`
	Extensions          JSONObject                                         `json:"extensions"`
	LevelScores         []OpenMedFixedOptionDecisionResultLevelScoresItem  `json:"level_scores"`
	Margin              *float64                                           `json:"margin"`
	Mode                string                                             `json:"mode"`
	OptionScores        []OpenMedFixedOptionDecisionResultOptionScoresItem `json:"option_scores"`
	Questions           []OpenMedFixedOptionDecisionResultQuestionsItem    `json:"questions"`
	Ranking             []string                                           `json:"ranking"`
	// Value-free policy receipt of the decision (platform contract item P1). Signed with HMAC-SHA256 when the issuing service has a receipt signing key; otherwise `signature` is null.
	Receipt       OpenMedFixedOptionDecisionResultReceipt `json:"receipt"`
	Review        OpenMedFixedOptionDecisionResultReview  `json:"review"`
	ScalarScore   *float64                                `json:"scalar_score"`
	SchemaVersion string                                  `json:"schema_version"`
	State         string                                  `json:"state"`
	Warnings      []string                                `json:"warnings"`
}

// OpenMedFixedOptionDecisionResultAccess is the access property of OpenMedFixedOptionDecisionResult.
type OpenMedFixedOptionDecisionResultAccess struct {
	Allowed       bool    `json:"allowed"`
	Code          *string `json:"code"`
	Namespace     string  `json:"namespace"`
	PolicyVersion string  `json:"policy_version"`
	Purpose       string  `json:"purpose"`
}

// OpenMedFixedOptionDecisionResultBackend is the backend property of OpenMedFixedOptionDecisionResult.
type OpenMedFixedOptionDecisionResultBackend struct {
	BackendID     string `json:"backend_id"`
	Deterministic bool   `json:"deterministic"`
	Kind          string `json:"kind"`
	LicenseID     string `json:"license_id"`
	LicenseSha256 string `json:"license_sha256,omitempty"`
	// Always true.
	Local    bool   `json:"local"`
	ModelID  string `json:"model_id"`
	Revision string `json:"revision"`
	Runtime  string `json:"runtime"`
}

// OpenMedFixedOptionDecisionResultCalibration is the calibration property of OpenMedFixedOptionDecisionResult.
type OpenMedFixedOptionDecisionResultCalibration struct {
	CalibrationID       string  `json:"calibration_id"`
	InDomainDigest      string  `json:"in_domain_digest"`
	Method              string  `json:"method"`
	MinimumConfidence   float64 `json:"minimum_confidence"`
	MinimumMargin       float64 `json:"minimum_margin"`
	MultiLabelThreshold float64 `json:"multi_label_threshold"`
	OutOfDomainDigest   string  `json:"out_of_domain_digest"`
	Version             string  `json:"version"`
}

// OpenMedFixedOptionDecisionResultLevelScoresItem is one element of the level_scores property of OpenMedFixedOptionDecisionResult.
type OpenMedFixedOptionDecisionResultLevelScoresItem struct {
	Index int     `json:"index"`
	Level string  `json:"level"`
	Score float64 `json:"score"`
}

// OpenMedFixedOptionDecisionResultOptionScoresItem is one element of the option_scores property of OpenMedFixedOptionDecisionResult.
type OpenMedFixedOptionDecisionResultOptionScoresItem struct {
	Index  int     `json:"index"`
	Option string  `json:"option"`
	Score  float64 `json:"score"`
}

// OpenMedFixedOptionDecisionResultQuestionsItem is one element of the questions property of OpenMedFixedOptionDecisionResult.
type OpenMedFixedOptionDecisionResultQuestionsItem struct {
	Choice        *string                                                         `json:"choice"`
	Choices       []string                                                        `json:"choices"`
	Code          *string                                                         `json:"code"`
	Confidence    *float64                                                        `json:"confidence"`
	ExpectedLevel *float64                                                        `json:"expected_level"`
	LevelScores   []OpenMedFixedOptionDecisionResultQuestionsItemLevelScoresItem  `json:"level_scores"`
	Margin        *float64                                                        `json:"margin"`
	Mode          string                                                          `json:"mode"`
	OptionScores  []OpenMedFixedOptionDecisionResultQuestionsItemOptionScoresItem `json:"option_scores"`
	QuestionID    string                                                          `json:"question_id"`
	Ranking       []string                                                        `json:"ranking"`
	Review        OpenMedFixedOptionDecisionResultQuestionsItemReview             `json:"review"`
	ScalarScore   *float64                                                        `json:"scalar_score"`
	State         string                                                          `json:"state"`
	Warnings      []string                                                        `json:"warnings"`
}

// OpenMedFixedOptionDecisionResultQuestionsItemLevelScoresItem is one element of the level_scores property of OpenMedFixedOptionDecisionResultQuestionsItem.
type OpenMedFixedOptionDecisionResultQuestionsItemLevelScoresItem struct {
	Index int     `json:"index"`
	Level string  `json:"level"`
	Score float64 `json:"score"`
}

// OpenMedFixedOptionDecisionResultQuestionsItemOptionScoresItem is one element of the option_scores property of OpenMedFixedOptionDecisionResultQuestionsItem.
type OpenMedFixedOptionDecisionResultQuestionsItemOptionScoresItem struct {
	Index  int     `json:"index"`
	Option string  `json:"option"`
	Score  float64 `json:"score"`
}

// OpenMedFixedOptionDecisionResultQuestionsItemReview is the review property of OpenMedFixedOptionDecisionResultQuestionsItem.
type OpenMedFixedOptionDecisionResultQuestionsItemReview struct {
	Reasons []string `json:"reasons"`
	// Always true.
	Required bool `json:"required"`
}

// OpenMedFixedOptionDecisionResultReceipt is the receipt property of OpenMedFixedOptionDecisionResult.
//
// Value-free policy receipt of the decision (platform contract item P1). Signed with HMAC-SHA256 when the issuing service has a receipt signing key; otherwise `signature` is null.
type OpenMedFixedOptionDecisionResultReceipt struct {
	CountBands map[string]string `json:"count_bands"`
	Counts     map[string]int    `json:"counts"`
	Decision   string            `json:"decision"`
	Digests    map[string]string `json:"digests"`
	// Evidence references in canonical order.
	Evidence []OpenMedFixedOptionDecisionResultReceiptEvidenceItem `json:"evidence"`
	Flags    map[string]bool                                       `json:"flags"`
	IssuedAt *string                                               `json:"issued_at"`
	Labels   map[string]string                                     `json:"labels"`
	Policy   *OpenMedFixedOptionDecisionResultReceiptPolicy        `json:"policy"`
	// Sorted, unique controlled reason codes.
	ReasonCodes []string `json:"reason_codes"`
	// Dotted controlled name of what the receipt attests.
	ReceiptType string `json:"receipt_type"`
	// Always 1.
	SchemaVersion int                                               `json:"schema_version"`
	Signature     *OpenMedFixedOptionDecisionResultReceiptSignature `json:"signature"`
	SourceSchema  *string                                           `json:"source_schema"`
}

// OpenMedFixedOptionDecisionResultReceiptEvidenceItem is one element of the evidence property of OpenMedFixedOptionDecisionResultReceipt.
type OpenMedFixedOptionDecisionResultReceiptEvidenceItem struct {
	// sha256 or keyed hmac-sha256 digest of the referenced content.
	Digest string `json:"digest"`
	// Controlled schema identifier of the referenced document.
	EvidenceSchema string `json:"evidence_schema,omitempty"`
	// Controlled token naming what the evidence is.
	EvidenceType string `json:"evidence_type"`
	// digest references a whole artifact; text_span a [start, end) range of Unicode scalar offsets inside one.
	Kind string `json:"kind"`
	// Journey text_span coordinates; end must be greater than start.
	Location *OpenMedFixedOptionDecisionResultReceiptEvidenceItemLocation `json:"location,omitempty"`
	// Opaque id of the artifact in a local store; never a path or URL.
	Locator   string `json:"locator,omitempty"`
	MediaType string `json:"media_type,omitempty"`
	// Always 1.
	SchemaVersion int `json:"schema_version"`
}

// OpenMedFixedOptionDecisionResultReceiptEvidenceItemLocation is the location property of OpenMedFixedOptionDecisionResultReceiptEvidenceItem.
//
// Journey text_span coordinates; end must be greater than start.
type OpenMedFixedOptionDecisionResultReceiptEvidenceItemLocation struct {
	End   int `json:"end"`
	Start int `json:"start"`
}

// OpenMedFixedOptionDecisionResultReceiptPolicy is the policy property of OpenMedFixedOptionDecisionResultReceipt.
type OpenMedFixedOptionDecisionResultReceiptPolicy struct {
	Digest   *string `json:"digest"`
	PolicyID string  `json:"policy_id"`
	Version  *string `json:"version"`
}

// OpenMedFixedOptionDecisionResultReceiptSignature is the signature property of OpenMedFixedOptionDecisionResultReceipt.
type OpenMedFixedOptionDecisionResultReceiptSignature struct {
	// Always "HMAC-SHA256".
	Algorithm string `json:"algorithm"`
	KeyID     string `json:"key_id"`
	Value     string `json:"value"`
}

// OpenMedFixedOptionDecisionResultReview is the review property of OpenMedFixedOptionDecisionResult.
type OpenMedFixedOptionDecisionResultReview struct {
	Reasons []string `json:"reasons"`
	// Always true.
	Required bool `json:"required"`
}

// OpenAICompatibleDecisionsResponse is one shape of the response body of POST /v1/decisions.
type OpenAICompatibleDecisionsResponse struct {
	Answers []any                                     `json:"answers"`
	Model   string                                    `json:"model"`
	Openmed *OpenAICompatibleDecisionsResponseOpenmed `json:"openmed,omitempty"`
	// Policy receipt (platform contract item P1) of the decision. Signed with HMAC-SHA256 when the service has a receipt signing key; otherwise `signature` is null.
	Receipt OpenAICompatibleDecisionsResponseReceipt `json:"receipt"`
}

// OpenAICompatibleDecisionsResponseOpenmed is the openmed property of OpenAICompatibleDecisionsResponse.
type OpenAICompatibleDecisionsResponseOpenmed struct {
	Access OpenAICompatibleDecisionsResponseOpenmedAccess `json:"access"`
	// Always "Decision scores are assistive review evidence, not a diagnosis, treatment recommendation, enrollment decision, or autonomous clinical action.".
	Advisory string `json:"advisory"`
	// Always false.
	AutonomousAction bool                                                `json:"autonomous_action"`
	Backend          OpenAICompatibleDecisionsResponseOpenmedBackend     `json:"backend"`
	Calibration      OpenAICompatibleDecisionsResponseOpenmedCalibration `json:"calibration"`
	Code             *string                                             `json:"code"`
	// Always "same_major".
	CompatibilityPolicy string                                         `json:"compatibility_policy"`
	Review              OpenAICompatibleDecisionsResponseOpenmedReview `json:"review"`
	SchemaVersion       string                                         `json:"schema_version"`
	State               string                                         `json:"state"`
	Warnings            []string                                       `json:"warnings"`
}

// OpenAICompatibleDecisionsResponseOpenmedAccess is the access property of OpenAICompatibleDecisionsResponseOpenmed.
type OpenAICompatibleDecisionsResponseOpenmedAccess struct {
	Allowed       bool    `json:"allowed"`
	Code          *string `json:"code"`
	Namespace     string  `json:"namespace"`
	PolicyVersion string  `json:"policy_version"`
	Purpose       string  `json:"purpose"`
}

// OpenAICompatibleDecisionsResponseOpenmedBackend is the backend property of OpenAICompatibleDecisionsResponseOpenmed.
type OpenAICompatibleDecisionsResponseOpenmedBackend struct {
	BackendID     string `json:"backend_id"`
	Deterministic bool   `json:"deterministic"`
	Kind          string `json:"kind"`
	LicenseID     string `json:"license_id"`
	LicenseSha256 string `json:"license_sha256,omitempty"`
	// Always true.
	Local    bool   `json:"local"`
	ModelID  string `json:"model_id"`
	Revision string `json:"revision"`
	Runtime  string `json:"runtime"`
}

// OpenAICompatibleDecisionsResponseOpenmedCalibration is the calibration property of OpenAICompatibleDecisionsResponseOpenmed.
type OpenAICompatibleDecisionsResponseOpenmedCalibration struct {
	CalibrationID       string  `json:"calibration_id"`
	InDomainDigest      string  `json:"in_domain_digest"`
	Method              string  `json:"method"`
	MinimumConfidence   float64 `json:"minimum_confidence"`
	MinimumMargin       float64 `json:"minimum_margin"`
	MultiLabelThreshold float64 `json:"multi_label_threshold"`
	OutOfDomainDigest   string  `json:"out_of_domain_digest"`
	Version             string  `json:"version"`
}

// OpenAICompatibleDecisionsResponseOpenmedReview is the review property of OpenAICompatibleDecisionsResponseOpenmed.
type OpenAICompatibleDecisionsResponseOpenmedReview struct {
	Reasons []string `json:"reasons"`
	// Always true.
	Required bool `json:"required"`
}

// OpenAICompatibleDecisionsResponseReceipt is the receipt property of OpenAICompatibleDecisionsResponse.
//
// Policy receipt (platform contract item P1) of the decision. Signed with HMAC-SHA256 when the service has a receipt signing key; otherwise `signature` is null.
type OpenAICompatibleDecisionsResponseReceipt struct {
	CountBands map[string]string `json:"count_bands"`
	Counts     map[string]int    `json:"counts"`
	Decision   string            `json:"decision"`
	Digests    map[string]string `json:"digests"`
	// Evidence references in canonical order.
	Evidence []OpenAICompatibleDecisionsResponseReceiptEvidenceItem `json:"evidence"`
	Flags    map[string]bool                                        `json:"flags"`
	IssuedAt *string                                                `json:"issued_at"`
	Labels   map[string]string                                      `json:"labels"`
	Policy   *OpenAICompatibleDecisionsResponseReceiptPolicy        `json:"policy"`
	// Sorted, unique controlled reason codes.
	ReasonCodes []string `json:"reason_codes"`
	// Dotted controlled name of what the receipt attests.
	ReceiptType string `json:"receipt_type"`
	// Always 1.
	SchemaVersion int                                                `json:"schema_version"`
	Signature     *OpenAICompatibleDecisionsResponseReceiptSignature `json:"signature"`
	SourceSchema  *string                                            `json:"source_schema"`
}

// OpenAICompatibleDecisionsResponseReceiptEvidenceItem is one element of the evidence property of OpenAICompatibleDecisionsResponseReceipt.
type OpenAICompatibleDecisionsResponseReceiptEvidenceItem struct {
	// sha256 or keyed hmac-sha256 digest of the referenced content.
	Digest string `json:"digest"`
	// Controlled schema identifier of the referenced document.
	EvidenceSchema string `json:"evidence_schema,omitempty"`
	// Controlled token naming what the evidence is.
	EvidenceType string `json:"evidence_type"`
	// digest references a whole artifact; text_span a [start, end) range of Unicode scalar offsets inside one.
	Kind string `json:"kind"`
	// Journey text_span coordinates; end must be greater than start.
	Location *OpenAICompatibleDecisionsResponseReceiptEvidenceItemLocation `json:"location,omitempty"`
	// Opaque id of the artifact in a local store; never a path or URL.
	Locator   string `json:"locator,omitempty"`
	MediaType string `json:"media_type,omitempty"`
	// Always 1.
	SchemaVersion int `json:"schema_version"`
}

// OpenAICompatibleDecisionsResponseReceiptEvidenceItemLocation is the location property of OpenAICompatibleDecisionsResponseReceiptEvidenceItem.
//
// Journey text_span coordinates; end must be greater than start.
type OpenAICompatibleDecisionsResponseReceiptEvidenceItemLocation struct {
	End   int `json:"end"`
	Start int `json:"start"`
}

// OpenAICompatibleDecisionsResponseReceiptPolicy is the policy property of OpenAICompatibleDecisionsResponseReceipt.
type OpenAICompatibleDecisionsResponseReceiptPolicy struct {
	Digest   *string `json:"digest"`
	PolicyID string  `json:"policy_id"`
	Version  *string `json:"version"`
}

// OpenAICompatibleDecisionsResponseReceiptSignature is the signature property of OpenAICompatibleDecisionsResponseReceipt.
type OpenAICompatibleDecisionsResponseReceiptSignature struct {
	// Always "HMAC-SHA256".
	Algorithm string `json:"algorithm"`
	KeyID     string `json:"key_id"`
	Value     string `json:"value"`
}

// ListJourneyResourcesParams holds the query and header parameters of GET /v1/journey/resources.
type ListJourneyResourcesParams struct {
	// ResourceType is sent as the resource_type query parameter.
	ResourceType JourneyResourceKind
	// Namespace is sent as the namespace query parameter when set.
	Namespace string
	// Purpose is sent as the purpose query parameter when set.
	Purpose string
	// Role is sent as the role query parameter when set.
	Role string
	// Attributes is sent as the attributes query parameter when set.
	Attributes string
	// ConsentState is sent as the consent_state query parameter when set.
	ConsentState string
	// ExportPolicy is sent as the export_policy query parameter when set.
	ExportPolicy string
	// First is sent as the first query parameter when set.
	First *int
	// After is sent as the after query parameter when set.
	After string
	// Fields is sent as the fields query parameter when set.
	Fields string
}

// PrivateSystemOneResponse is the response body of POST /v1/systemone.
type PrivateSystemOneResponse struct {
	Answers    JSONObject `json:"answers"`
	DecisionID string     `json:"decision_id"`
	Model      string     `json:"model"`
}

// Analyze calls POST /analyze (operation analyze_analyze_post).
func (c *Client) Analyze(ctx context.Context, body AnalyzeRequest) (AnalyzeResponse, error) {
	req := newRequest("POST", "/analyze")
	req.setBody(body)
	var out AnalyzeResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// Brief calls POST /brief (operation brief_route_brief_post).
//
// Return the shared local brief without recording protected content.
func (c *Client) Brief(ctx context.Context, body BriefRequest) (*BriefResponse, error) {
	req := newRequest("POST", "/brief")
	req.setBody(body)
	var out BriefResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// CohortResolve calls POST /cohort/resolve (operation cohort_resolve_cohort_resolve_post).
func (c *Client) CohortResolve(
	ctx context.Context,
	body CohortResolveRequest,
) (CohortResolveResponse, error) {
	req := newRequest("POST", "/cohort/resolve")
	req.setBody(body)
	var out CohortResolveResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// StartSmartBackendIngestion calls POST /fhir/smart-backend/ingestions (operation start_smart_backend_ingestion_fhir_smart_backend_ingestions_post).
func (c *Client) StartSmartBackendIngestion(
	ctx context.Context,
	body SMARTBackendIngestionRequest,
	params *StartSmartBackendIngestionParams,
) (StartSmartBackendIngestionResponse, error) {
	req := newRequest("POST", "/fhir/smart-backend/ingestions")
	req.setBody(body)
	if params != nil {
		req.setHeader("Idempotency-Key", params.IdempotencyKey)
	}
	var out StartSmartBackendIngestionResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// SmartBackendIngestionStatus calls GET /fhir/smart-backend/ingestions/{job_id} (operation smart_backend_ingestion_status_fhir_smart_backend_ingestions__job_id__get).
func (c *Client) SmartBackendIngestionStatus(
	ctx context.Context,
	jobID string,
) (SmartBackendIngestionStatusResponse, error) {
	req := newRequest("GET", "/fhir/smart-backend/ingestions/{job_id}")
	req.pathParam("job_id", jobID)
	var out SmartBackendIngestionStatusResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// SmartBackendIngestionSummary calls GET /fhir/smart-backend/ingestions/{job_id}/summary (operation smart_backend_ingestion_summary_fhir_smart_backend_ingestions__job_id__summary_get).
func (c *Client) SmartBackendIngestionSummary(
	ctx context.Context,
	jobID string,
) (SmartBackendIngestionSummaryResponse, error) {
	req := newRequest("GET", "/fhir/smart-backend/ingestions/{job_id}/summary")
	req.pathParam("job_id", jobID)
	var out SmartBackendIngestionSummaryResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// Ground calls POST /ground (operation ground_route_ground_post).
//
// Ground text or pre-extracted entities against local snapshots.
func (c *Client) Ground(ctx context.Context, body GroundRequest) (*GroundResponse, error) {
	req := newRequest("POST", "/ground")
	req.setBody(body)
	var out GroundResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Health calls GET /health (operation health_health_get).
func (c *Client) Health(ctx context.Context) (HealthResponse, error) {
	req := newRequest("GET", "/health")
	var out HealthResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// CreateJob calls POST /jobs (operation create_job_jobs_post).
func (c *Client) CreateJob(
	ctx context.Context,
	body DeidentifyJobRequest,
	params *CreateJobParams,
) (CreateJobResponse, error) {
	req := newRequest("POST", "/jobs")
	req.setBody(body)
	if params != nil {
		req.setHeader("Idempotency-Key", params.IdempotencyKey)
	}
	var out CreateJobResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// GetJob calls GET /jobs/{job_id} (operation get_job_jobs__job_id__get).
func (c *Client) GetJob(ctx context.Context, jobID string) (GetJobResponse, error) {
	req := newRequest("GET", "/jobs/{job_id}")
	req.pathParam("job_id", jobID)
	var out GetJobResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// Livez calls GET /livez (operation livez_livez_get).
func (c *Client) Livez(ctx context.Context) (LivezResponse, error) {
	req := newRequest("GET", "/livez")
	var out LivezResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// LoadedModels calls GET /models/loaded (operation loaded_models_models_loaded_get).
func (c *Client) LoadedModels(ctx context.Context) (LoadedModelsResponse, error) {
	req := newRequest("GET", "/models/loaded")
	var out LoadedModelsResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// UnloadModels calls POST /models/unload (operation unload_models_models_unload_post).
func (c *Client) UnloadModels(
	ctx context.Context,
	body ModelUnloadRequest,
) (UnloadModelsResponse, error) {
	req := newRequest("POST", "/models/unload")
	req.setBody(body)
	var out UnloadModelsResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// OMOPLoad calls POST /omop/load (operation omop_load_omop_load_post).
func (c *Client) OMOPLoad(ctx context.Context, body OMOPLoadRequest) (OMOPLoadResponse, error) {
	req := newRequest("POST", "/omop/load")
	req.setBody(body)
	var out OMOPLoadResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// PIIDeidentify calls POST /pii/deidentify (operation pii_deidentify_pii_deidentify_post).
func (c *Client) PIIDeidentify(
	ctx context.Context,
	body PIIDeidentifyRequest,
	params *PIIDeidentifyParams,
) (*PIIDeidentifyResponse, error) {
	req := newRequest("POST", "/pii/deidentify")
	req.setBody(body)
	if params != nil {
		req.queryBool("include_receipt", params.IncludeReceipt)
	}
	var out PIIDeidentifyResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// PIIDeidentifyStream calls POST /pii/deidentify/stream (operation pii_deidentify_stream_pii_deidentify_stream_post).
//
// The response is NDJSON, read one event at a time; close the returned stream when done.
func (c *Client) PIIDeidentifyStream(
	ctx context.Context,
	body PIIDeidentifyStreamRequest,
) (*EventStream, error) {
	req := newRequest("POST", "/pii/deidentify/stream")
	req.setBody(body)
	return c.stream(ctx, req)
}

// PIIExtract calls POST /pii/extract (operation pii_extract_pii_extract_post).
func (c *Client) PIIExtract(
	ctx context.Context,
	body PIIExtractRequest,
) (PIIExtractResponse, error) {
	req := newRequest("POST", "/pii/extract")
	req.setBody(body)
	var out PIIExtractResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// PIIExtractStream calls POST /pii/extract/stream (operation pii_extract_stream_pii_extract_stream_post).
//
// The response is NDJSON, read one event at a time; close the returned stream when done.
func (c *Client) PIIExtractStream(
	ctx context.Context,
	body PIIExtractStreamRequest,
) (*EventStream, error) {
	req := newRequest("POST", "/pii/extract/stream")
	req.setBody(body)
	return c.stream(ctx, req)
}

// PrivacyGatewayComplete calls POST /privacy-gateway/complete (operation privacy_gateway_complete_privacy_gateway_complete_post).
func (c *Client) PrivacyGatewayComplete(
	ctx context.Context,
	body PrivacyGatewayRequest,
) (*PrivacyGatewayCompleteResponse, error) {
	req := newRequest("POST", "/privacy-gateway/complete")
	req.setBody(body)
	var out PrivacyGatewayCompleteResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Profile calls POST /profile (operation profile_route_profile_post).
//
// Profile extracted output without returning note text or values.
func (c *Client) Profile(ctx context.Context, body ProfileRequest) (ProfileResponse, error) {
	req := newRequest("POST", "/profile")
	req.setBody(body)
	var out ProfileResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// Readyz calls GET /readyz (operation readyz_readyz_get).
func (c *Client) Readyz(ctx context.Context) (ReadyzResponse, error) {
	req := newRequest("GET", "/readyz")
	var out ReadyzResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// Capabilities calls GET /v1/capabilities (operation capabilities_v1_capabilities_get).
//
// Return the capability descriptor without paths or settings.
func (c *Client) Capabilities(ctx context.Context) (*CapabilitiesResponse, error) {
	req := newRequest("GET", "/v1/capabilities")
	var out CapabilitiesResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// FixedOptionDecision calls POST /v1/decisions (operation fixed_option_decision_v1_decisions_post).
//
// Evaluate a bounded local decision and return a typed review result.
//
// The body is either an OpenMed decision request or an OpenAI-compatible
// Decisions body; the response uses the same shape as the request and
// carries a policy receipt.
func (c *Client) FixedOptionDecision(
	ctx context.Context,
	body FixedOptionDecisionBody,
) (*FixedOptionDecisionResponse, error) {
	req := newRequest("POST", "/v1/decisions")
	req.setBody(body)
	var out FixedOptionDecisionResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// ListJourneyResources calls GET /v1/journey/resources (operation list_journey_resources_v1_journey_resources_get).
//
// List a bounded, principal-bound page of versioned Journey resources.
//
// Access context comes from the authenticated principal. The namespace,
// purpose, role, attribute, consent, and export parameters may only
// narrow that context; anything wider returns a typed denied page.
func (c *Client) ListJourneyResources(
	ctx context.Context,
	params ListJourneyResourcesParams,
) (*JourneyResourcePageResponse, error) {
	req := newRequest("GET", "/v1/journey/resources")
	req.queryRequired("resource_type", string(params.ResourceType))
	req.queryString("namespace", params.Namespace)
	req.queryString("purpose", params.Purpose)
	req.queryString("role", params.Role)
	req.queryString("attributes", params.Attributes)
	req.queryString("consent_state", params.ConsentState)
	req.queryString("export_policy", params.ExportPolicy)
	req.queryInt("first", params.First)
	req.queryString("after", params.After)
	req.queryString("fields", params.Fields)
	var out JourneyResourcePageResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// PrivateSystemOne calls POST /v1/systemone (operation private_system_one_v1_systemone_post).
//
// De-identify state and every question before scoring with the configured local backend.
func (c *Client) PrivateSystemOne(
	ctx context.Context,
	body SystemOneRequest,
) (*PrivateSystemOneResponse, error) {
	req := newRequest("POST", "/v1/systemone")
	req.setBody(body)
	var out PrivateSystemOneResponse
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// WorkflowCancel calls POST /v1/workflows/cancel (operation workflow_cancel_v1_workflows_cancel_post).
func (c *Client) WorkflowCancel(
	ctx context.Context,
	body GovernedWorkflowMutation,
) (*GovernedWorkflowView, error) {
	req := newRequest("POST", "/v1/workflows/cancel")
	req.setBody(body)
	var out GovernedWorkflowView
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// WorkflowPreflight calls POST /v1/workflows/preflight (operation workflow_preflight_v1_workflows_preflight_post).
func (c *Client) WorkflowPreflight(
	ctx context.Context,
	body GovernedWorkflowReference,
) (*GovernedWorkflowView, error) {
	req := newRequest("POST", "/v1/workflows/preflight")
	req.setBody(body)
	var out GovernedWorkflowView
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// WorkflowPreview calls POST /v1/workflows/preview (operation workflow_preview_v1_workflows_preview_post).
func (c *Client) WorkflowPreview(
	ctx context.Context,
	body GovernedWorkflowReference,
) (*GovernedWorkflowView, error) {
	req := newRequest("POST", "/v1/workflows/preview")
	req.setBody(body)
	var out GovernedWorkflowView
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// WorkflowReviewReceipts calls POST /v1/workflows/review-receipts (operation workflow_review_receipts_v1_workflows_review_receipts_post).
func (c *Client) WorkflowReviewReceipts(
	ctx context.Context,
	body GovernedWorkflowReview,
) (*GovernedWorkflowView, error) {
	req := newRequest("POST", "/v1/workflows/review-receipts")
	req.setBody(body)
	var out GovernedWorkflowView
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// WorkflowStatus calls POST /v1/workflows/status (operation workflow_status_v1_workflows_status_post).
func (c *Client) WorkflowStatus(
	ctx context.Context,
	body GovernedWorkflowReference,
) (*GovernedWorkflowView, error) {
	req := newRequest("POST", "/v1/workflows/status")
	req.setBody(body)
	var out GovernedWorkflowView
	if err := c.call(ctx, req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}
